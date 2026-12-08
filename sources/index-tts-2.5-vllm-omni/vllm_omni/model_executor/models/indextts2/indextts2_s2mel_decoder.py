# Local inference extension: this file differs from the recorded upstream base; see DISTRIBUTION.md.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IndexTTS2 Stage 1: S2Mel decoder + BigVGAN vocoder.

Receives mel_codes + latent from Stage 0 (GPT AR talker), runs flow matching
to synthesize mel spectrogram, then BigVGAN to produce waveform audio.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.model_loader.hub_prefetch import _repo_prefetch_lock
from vllm_omni.model_executor.models.output_templates import OmniOutput

from .configuration_indextts2 import (
    INDEXTTS25_MAX_DURATION_FACTOR,
    INDEXTTS25_MIN_DURATION_FACTOR,
    IndexTTS2Config,
)
from .preprocess_utils import (
    load_semantic_codec,
    resolve_model_directory,
    resolve_model_file,
)
from .s2mel.modules.commons import AttrDict, MyModel
from .s2mel.modules.flow_matching import build_cfm_unpad_data

logger = init_logger(__name__)


# The stop token is sampled, so it can come early and end a request while its
# last sample is far from zero (index-tts/index-tts#633). The step plays as a
# click. Upstream index-tts#806 ramps the last 20 ms of each output to zero; a
# tail that is already silent stays the same. Here the ramp goes on the last
# audio of each request only: a fade in the middle of a stream would be audible.
TAIL_FADE_MS = 20.0
OUTPUT_SAMPLE_RATE = 22050


def _fade_out_tail(wav: torch.Tensor, fade_ms: float) -> torch.Tensor:
    """Return a copy of ``wav`` whose last ``fade_ms`` ramp to zero (raised cosine)."""
    n = min(int(OUTPUT_SAMPLE_RATE * fade_ms / 1000.0), wav.shape[-1])
    if n <= 1:
        return wav
    # A raised cosine has zero slope at both ends, so the ramp adds no new kink.
    ramp = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, n, device=wav.device)))
    out = wav.clone()
    out[..., -n:] = (out[..., -n:].float() * ramp).to(wav.dtype)
    return out


# ---------------------------------------------------------------------------
# Lazy loaders for external models
# ---------------------------------------------------------------------------

_bigvgan_models: dict[tuple[str, str], nn.Module] = {}


@dataclass(frozen=True)
class _StreamingWindowPlan:
    """Bookkeeping for one approximate bounded-window decode round."""

    request_id: str
    total_frames: int
    keep_frames: int
    window_start: int
    reference_frames: int
    seed: int | None = None
    duration_factor: float = 1.0

    @property
    def context_frames(self) -> int:
        return self.keep_frames - self.window_start

    @property
    def generated_frames(self) -> int:
        return self.total_frames - self.keep_frames


def _raise_if_cuda_runtime_error(error: BaseException) -> None:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        raise error
    if not isinstance(error, RuntimeError):
        return
    message = str(error).lower()
    cuda_markers = (
        "cuda error",
        "device-side assert",
        "illegal memory access",
        "out of memory",
        "cublas",
        "cudnn",
        "cufft",
    )
    if any(marker in message for marker in cuda_markers):
        raise error


def _resolve_bigvgan_source(model_path: str, vocoder_name: str) -> str:
    if os.path.isdir(vocoder_name):
        return vocoder_name
    local_dir = resolve_model_directory(
        model_path,
        "bigvgan",
        os.path.join("hf_cache", "bigvgan"),
    )
    if local_dir is not None:
        return local_dir
    if os.path.isdir(model_path):
        raise FileNotFoundError(f"IndexTTS BigVGAN assets are missing from local bundle {model_path!r}")
    return vocoder_name


def _patch_bigvgan_compat(cls):
    """Monkey-patch BigVGAN._from_pretrained for huggingface_hub>=1.0 compat."""
    if getattr(cls._from_pretrained, "_hf1_patched", False):
        return
    orig = cls._from_pretrained.__func__

    @classmethod
    def _compat(klass, *, proxies=None, resume_download=False, **kw):
        return orig(klass, proxies=proxies, resume_download=resume_download, **kw)

    _compat._hf1_patched = True
    cls._from_pretrained = _compat


def _strip_weight_norm(root: nn.Module) -> list[str]:
    """Bake legacy weight_norm (weight_g/weight_v) into plain weights.

    The DiT final-layer WaveNet (and any other S2Mel submodule) keeps
    torch.nn.utils.weight_norm forward pre-hooks after loading, so every
    CFM estimator step recomputes the normalization (~217 calls/request
    in profiling). Inference never updates these weights, so we fold the
    parametrization once at load time. Hooks live on the innermost conv
    (e.g. SConv1d.conv.conv), hence the generic module walk instead of
    the per-class remove_weight_norm() helpers.

    Returns the qualified names (relative to ``root``) of the plain
    weight parameters created by the fold, so callers can mark them as
    checkpoint-initialized for vLLM's loader validation.
    """
    from torch.nn.utils import remove_weight_norm

    folded: list[str] = []
    for mod_name, module in root.named_modules():
        for hook in list(module._forward_pre_hooks.values()):
            if hook.__class__.__name__ == "WeightNorm":
                remove_weight_norm(module, name=hook.name)
                folded.append(f"{mod_name}.{hook.name}" if mod_name else hook.name)
    return folded


def _precast_cfm_estimator_bf16(
    estimator: nn.Module,
    *,
    enabled: bool,
) -> int:
    """Pre-cast CFM GEMM/conv parameters while keeping other layers in fp32."""
    if not enabled:
        return 0

    parameter_count = 0
    for module in estimator.modules():
        if not isinstance(module, (nn.Linear, nn.Conv1d)):
            continue
        for parameter in module.parameters(recurse=False):
            parameter.data = parameter.data.to(dtype=torch.bfloat16)
            parameter_count += parameter.numel()
    return parameter_count


def _load_bigvgan(vocoder_name: str, device: torch.device, dtype: torch.dtype = torch.float32):
    cache_key = (vocoder_name, str(device), str(dtype))
    if cache_key in _bigvgan_models:
        return _bigvgan_models[cache_key]

    lock = _repo_prefetch_lock(vocoder_name) if not os.path.isdir(vocoder_name) else None
    if lock is not None:
        lock.__enter__()
    try:
        with set_default_torch_dtype(torch.float32):
            try:
                from .s2mel.modules import bigvgan as bigvgan_mod

                _patch_bigvgan_compat(bigvgan_mod.BigVGAN)
                bigvgan_model = bigvgan_mod.BigVGAN.from_pretrained(vocoder_name)
            except (ImportError, ModuleNotFoundError):
                import bigvgan

                _patch_bigvgan_compat(bigvgan.BigVGAN)
                bigvgan_model = bigvgan.BigVGAN.from_pretrained(vocoder_name)
            # Fold weight norm while its normalization is still computed in
            # fp32. The vLLM model loader may otherwise leave the process-wide
            # default dtype set to the stage's low-precision model dtype here.
            bigvgan_model.remove_weight_norm()
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)
    bigvgan_model = bigvgan_model.to(device=device, dtype=dtype).eval()
    for p in bigvgan_model.parameters():
        p.requires_grad_(False)
    _bigvgan_models[cache_key] = bigvgan_model
    return bigvgan_model


# ---------------------------------------------------------------------------
# Stage 1 Decoder
# ---------------------------------------------------------------------------


class IndexTTS2S2MelDecoder(nn.Module):
    """S2Mel + BigVGAN decoder for IndexTTS2 Stage 1.

    Receives from Stage 0:
      - mel_codes: [T] mel code sequence
      - latent: [T, 1280] hidden states from GPT AR
      - S_ref: speaker semantic embeddings (from Wav2Vec2 → RepCodec)
      - ref_mel: [80, T_ref] reference mel spectrogram
      - style: [192] CAMPPlus style vector
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config
        self.model_path = vllm_config.model_config.model
        self.config: IndexTTS2Config = vllm_config.model_config.hf_config  # type: ignore[assignment]
        self._resolved_vocoder_source: str | None = None
        self.use_gpt_latent = bool(getattr(self.config, "use_gpt_latent", True))
        self.semantic_codec_type = str(getattr(self.config, "semantic_codec_type", "repcodec"))

        # --- Flags for vLLM-Omni framework ---
        self.have_multimodal_outputs = True
        self.has_preprocess = False
        self.has_postprocess = False
        self.enable_update_additional_information = True
        self.requires_raw_input_tokens = True

        # --- Build S2Mel model (CFM + LengthRegulator + gpt_layer) ---
        s2mel_cfg = self.config.s2mel
        s2mel_args = AttrDict(s2mel_cfg)
        # Ensure nested dicts are also AttrDicts
        for key in ["DiT", "wavenet", "length_regulator", "style_encoder", "preprocess_params"]:
            if key in s2mel_args and isinstance(s2mel_args[key], dict):
                s2mel_args[key] = AttrDict(s2mel_args[key])

        self.s2mel = MyModel(
            s2mel_args,
            use_emovec=False,
            use_gpt_latent=self.use_gpt_latent,
        )

        # Diffusion config — configurable via deploy YAML hf_overrides
        self.diffusion_steps: int = getattr(self.config, "diffusion_steps", 25)
        self.first_chunk_diffusion_steps: int = int(getattr(self.config, "first_chunk_diffusion_steps", self.diffusion_steps))
        if not 1 <= self.first_chunk_diffusion_steps <= self.diffusion_steps:
            raise ValueError("first_chunk_diffusion_steps must be within [1, diffusion_steps]")
        self.streaming_pcm_policy = getattr(self.config, "streaming_pcm_policy", "short_transition")
        if self.streaming_pcm_policy not in {"short_transition", "index2_equal_power"}:
            raise ValueError("unsupported streaming_pcm_policy")
        self.inference_cfg_rate: float = getattr(self.config, "inference_cfg_rate", 0.7)
        self.mel_code_to_frame_ratio: float = 1.72
        self.s2mel_cfm_batch_size: int = int(getattr(self.config, "s2mel_cfm_batch_size", 1))
        if self.s2mel_cfm_batch_size < 1:
            raise ValueError("s2mel_cfm_batch_size must be at least 1")

        # Run the DiT estimator under bf16 autocast (flash attention + faster
        # GEMMs); the CFM Euler solver stays float32. Disable via deploy YAML
        # hf_overrides `s2mel_dit_bf16: false` if quality regresses.
        self.s2mel_dit_bf16: bool = getattr(self.config, "s2mel_dit_bf16", True)
        # Run BigVGAN vocoding under bf16 autocast (conv-heavy, ~2x faster).
        # Disable via deploy YAML hf_overrides `s2mel_vocoder_bf16: false`.
        self.s2mel_vocoder_bf16: bool = getattr(self.config, "s2mel_vocoder_bf16", True)
        # Capture BigVGAN into bucketed CUDA graphs (collapses the Snake/conv
        # small-op launch storm). Enable via `s2mel_vocoder_cuda_graph: true`.
        self.s2mel_vocoder_cuda_graph: bool = getattr(self.config, "s2mel_vocoder_cuda_graph", False)
        self.s2mel_vocoder_torch_compile: bool = getattr(
            self.config,
            "s2mel_vocoder_torch_compile",
            False,
        )
        self._vocoder_graph: Any = None
        self._compiled_vocoder: Any = None
        # Capture the DiT transformer core into per-shape CUDA graphs.
        # Enable via `s2mel_dit_cuda_graph: true`.
        self.s2mel_dit_cuda_graph: bool = getattr(self.config, "s2mel_dit_cuda_graph", False)
        self.s2mel_dit_torch_compile: bool = getattr(
            self.config,
            "s2mel_dit_torch_compile",
            False,
        )
        self.s2mel_dit_torch_compile_mode: str = str(
            getattr(
                self.config,
                "s2mel_dit_torch_compile_mode",
                "default",
            )
        )
        self._dit_runtime_configured = False
        self.s2mel_dit_cuda_graph_max_graphs: int = int(getattr(self.config, "s2mel_dit_cuda_graph_max_graphs", 8))
        self.s2mel_vocoder_capture_sizes: list[int] | None = getattr(self.config, "s2mel_vocoder_capture_sizes", None)
        self.s2mel_vocoder_compile_shapes: list[int] | None = getattr(self.config, "s2mel_vocoder_compile_shapes", None)
        self.streaming_overlap_mel_frames: int = int(getattr(self.config, "streaming_overlap_mel_frames", 8))
        if self.streaming_overlap_mel_frames < 1:
            raise ValueError("streaming_overlap_mel_frames must be at least 1")
        self.streaming_crossfade_mel_frames: int = int(
            getattr(self.config, "streaming_crossfade_mel_frames", 1)
        )
        self.streaming_decode_mode: str = str(getattr(self.config, "streaming_decode_mode", "cumulative_exact"))
        self.streaming_cfm_context_frames: int = int(getattr(self.config, "streaming_cfm_context_frames", 128))
        self.streaming_cfm_redo_frames: int = int(getattr(self.config, "streaming_cfm_redo_frames", 16))
        self.streaming_vocoder_margin_frames: int = int(getattr(self.config, "streaming_vocoder_margin_frames", 16))
        preprocess_params = s2mel_cfg.get("preprocess_params", {})
        spect_params = preprocess_params.get("spect_params", {}) if isinstance(preprocess_params, dict) else {}
        self.streaming_hop_length: int = int(spect_params.get("hop_length", 256))
        self._validate_streaming_decode_config()
        self._stream_audio_state: dict[str, dict[str, Any]] = {}
        self._stream_decode_state: dict[str, dict[str, Any]] = {}
        self._stream_forward_count = 0
        logger.info(
            "[S2Mel] dit_bf16=%s, vocoder_bf16=%s, "
            "vocoder_cuda_graph=%s, vocoder_torch_compile=%s, "
            "dit_cuda_graph=%s, dit_torch_compile=%s, dit_compile_mode=%s, "
            "dit_graph_lru=%d, cfm_batch_size=%d, vocoder_buckets=%s, "
            "vocoder_compile_shapes=%s, streaming_decode_mode=%s, "
            "streaming_cfm_context=%d, streaming_cfm_redo=%d, "
            "streaming_crossfade=%d, "
            "streaming_vocoder_margin=%d",
            self.s2mel_dit_bf16,
            self.s2mel_vocoder_bf16,
            self.s2mel_vocoder_cuda_graph,
            self.s2mel_vocoder_torch_compile,
            self.s2mel_dit_cuda_graph,
            self.s2mel_dit_torch_compile,
            self.s2mel_dit_torch_compile_mode,
            self.s2mel_dit_cuda_graph_max_graphs,
            self.s2mel_cfm_batch_size,
            self.s2mel_vocoder_capture_sizes,
            self.s2mel_vocoder_compile_shapes,
            self.streaming_decode_mode,
            self.streaming_cfm_context_frames,
            self.streaming_cfm_redo_frames,
            self.streaming_crossfade_mel_frames,
            self.streaming_vocoder_margin_frames,
        )

    # ------------------------------------------------------------------
    # vLLM hooks
    # ------------------------------------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        if input_ids.numel() == 0:
            return torch.empty((0, 1), device=input_ids.device, dtype=torch.float32)
        return torch.zeros((input_ids.shape[0], 1), device=input_ids.device, dtype=torch.float32)

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        """Release per-request streaming tails after normal finish or abort."""
        for request_id in finished_req_ids:
            self._stream_audio_state.pop(str(request_id), None)
            self._stream_decode_state.pop(str(request_id), None)

    def _validate_streaming_decode_config(self) -> None:
        if self.streaming_decode_mode not in {
            "cumulative_exact",
            "bounded_window_fast",
        }:
            raise ValueError("streaming_decode_mode must be 'cumulative_exact' or 'bounded_window_fast'")
        if self.streaming_decode_mode != "bounded_window_fast":
            return
        if not 0 <= self.streaming_crossfade_mel_frames <= self.streaming_overlap_mel_frames:
            raise ValueError(
                "streaming_crossfade_mel_frames must be between 0 and "
                "streaming_overlap_mel_frames"
            )
        if self.streaming_cfm_context_frames < 0:
            raise ValueError("streaming_cfm_context_frames must be non-negative")
        if self.streaming_cfm_redo_frames < self.streaming_overlap_mel_frames:
            raise ValueError("streaming_cfm_redo_frames must be at least streaming_overlap_mel_frames")
        if self.streaming_vocoder_margin_frames < 0:
            raise ValueError("streaming_vocoder_margin_frames must be non-negative")
        if self.streaming_hop_length < 1:
            raise ValueError("streaming_hop_length must be at least 1")

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | OmniOutput:
        """Run S2Mel flow matching + BigVGAN vocoding."""
        model_intermediate_buffer = kwargs.get("model_intermediate_buffer")
        if model_intermediate_buffer is None:
            model_intermediate_buffer = runtime_additional_information
        if runtime_additional_information is not None and "model_intermediate_buffer" not in kwargs:
            logger.warning_once("runtime_additional_information is deprecated, use model_intermediate_buffer")

        request_infos: list[dict[str, Any]] = []
        if model_intermediate_buffer:
            request_infos = [
                self._normalize_streaming_info(info) for info in model_intermediate_buffer if isinstance(info, dict)
            ]
        original_request_infos = request_infos
        terminal_indices = [
            index for index, info in enumerate(original_request_infos) if self._stream_terminal_marker(info)
        ]
        active_indices = [index for index in range(len(original_request_infos)) if index not in terminal_indices]
        for index in terminal_indices:
            # Validate before consuming any state so a malformed mixed batch
            # cannot discard another request's held-back audio.
            self._stream_terminal_tail(original_request_infos[index], consume=False)
        if terminal_indices and not active_indices:
            terminal_wavs = [
                self._stream_terminal_tail(original_request_infos[index], consume=True) for index in terminal_indices
            ]
            return self._audio_output(terminal_wavs)
        if terminal_indices:
            request_infos = [original_request_infos[index] for index in active_indices]
        additional_information: dict[str, Any] = request_infos[0] if request_infos else {}
        self._validate_payload_policy(request_infos)
        self._validate_payload_contract(request_infos)

        device = input_ids.device
        model_dtype = self._s2mel_model_dtype()

        logger.debug(
            "[S2Mel forward] model_intermediate_buffer len=%d, keys=%s",
            len(model_intermediate_buffer) if model_intermediate_buffer else 0,
            list(additional_information.keys()) if additional_information else [],
        )
        for k, v in additional_information.items():
            if isinstance(v, torch.Tensor):
                logger.debug("[S2Mel forward] %s: shape=%s, dtype=%s", k, v.shape, v.dtype)

        # Extract Stage 0 outputs and pad multiple ready Stage-1 requests into
        # one S2Mel batch. The runner can split list-valued multimodal outputs
        # back to per-request payloads, so never silently drop batched items.
        if len(request_infos) > 1:
            (
                mel_codes,
                latent,
                code_lens,
                code_lens_list,
                s_ref,
                ref_mel,
                style,
                ref_lengths_list,
            ) = self._build_batched_inputs(
                request_infos,
                device=device,
                model_dtype=model_dtype,
            )
            code_lens_raw = code_lens
        else:
            # Extract Stage 0 outputs and cast to model dtype
            latent = (
                self._get_tensor(additional_information, "latent", device, model_dtype) if self.use_gpt_latent else None
            )
            mel_codes = self._get_tensor(additional_information, "mel_codes", device)
            code_lens_raw = additional_information.get("code_lens")
            s_ref = self._get_tensor(additional_information, "S_ref", device)
            ref_mel = self._get_tensor(additional_information, "ref_mel", device, model_dtype)
            style = self._get_tensor(additional_information, "style", device, model_dtype)
            ref_lengths_list = self._ref_mel_lengths([ref_mel])

        if mel_codes is None or (self.use_gpt_latent and latent is None):
            if not request_infos:
                # vLLM profiles generation stages once with synthetic token
                # inputs and no upstream payload during engine initialization.
                return OmniOutput(
                    text_hidden_states=torch.zeros(1, device=device),
                    multimodal_outputs={"audio": torch.zeros(1, device=device), "sr": 22050},
                )
            raise ValueError("S2Mel decoder requires mel_codes" + (" and latent" if self.use_gpt_latent else ""))

        logger.debug(
            "[S2Mel] extracted tensors — mel_codes=%s latent=%s code_lens=%s s_ref=%s ref_mel=%s style=%s",
            mel_codes.shape if mel_codes is not None else None,
            latent.shape if latent is not None else None,
            code_lens_raw,
            s_ref.shape if isinstance(s_ref, torch.Tensor) else None,
            ref_mel.shape if isinstance(ref_mel, torch.Tensor) else None,
            style.shape if isinstance(style, torch.Tensor) else None,
        )

        # Ensure batch dimension
        if mel_codes.ndim == 1:
            mel_codes = mel_codes.unsqueeze(0)
        if latent is not None and latent.ndim == 2:
            latent = latent.unsqueeze(0)

        # Compute code_lens
        if code_lens_raw is not None:
            if isinstance(code_lens_raw, torch.Tensor):
                if "code_lens_list" not in locals():
                    code_lens_list = [int(x) for x in code_lens_raw.detach().cpu().reshape(-1).tolist()]
                code_lens = code_lens_raw.to(device=device, dtype=torch.long)
            else:
                code_lens_list = [int(x) for x in code_lens_raw]
                code_lens = torch.tensor(code_lens_list, device=device, dtype=torch.long)
        else:
            # Strip stop token (8193) and compute actual length
            stop_token = self.config.gpt.get("stop_mel_token", 8193)
            code_lens_list = []
            for i in range(mel_codes.shape[0]):
                stop_mask = (mel_codes[i] == stop_token).nonzero(as_tuple=False)
                if stop_mask.numel() > 0:
                    code_lens_list.append(stop_mask[0].item())
                else:
                    code_lens_list.append(mel_codes.shape[1])
            code_lens = torch.tensor(code_lens_list, device=device, dtype=torch.long)
        duration_factors = self._duration_factors(request_infos, len(code_lens_list))

        # Trim to actual length
        max_len = max(code_lens_list)
        mel_codes = mel_codes[:, :max_len]
        if latent is not None:
            latent = latent[:, :max_len, :]
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[S2Mel] after trim — mel_codes=%s latent=%s code_lens=%s max_len=%d",
                mel_codes.shape,
                latent.shape if latent is not None else None,
                code_lens.tolist(),
                max_len,
            )

        # --- S2Mel pipeline ---
        semantic_codec = load_semantic_codec(
            self.model_path,
            self.config.semantic_codec,
            device,
            codec_type=self.semantic_codec_type,
            checkpoint_name=getattr(
                self.config,
                "semantic_codec_checkpoint",
                None,
            ),
        )
        codebook_size = self.config.semantic_codec.get("codebook_size", 8192)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "mel_codes debug: shape=%s, min=%d, max=%d",
                mel_codes.shape,
                mel_codes.min().item(),
                mel_codes.max().item(),
            )
        if getattr(self.config, "s2mel_validate_code_range", False) and torch.any(
            (mel_codes < 0) | (mel_codes >= codebook_size)
        ):
            raise ValueError(f"IndexTTS2 generated mel code outside semantic codebook range [0, {codebook_size - 1}]")
        S_infer = self._build_semantic_embedding(
            codec=semantic_codec,
            mel_codes=mel_codes,
            latent=latent,
            dtype=model_dtype,
        )
        logger.debug(
            "[S2Mel] semantic decode → S_infer=%s dtype=%s codec=%s latent=%s",
            S_infer.shape,
            S_infer.dtype,
            self.semantic_codec_type,
            self.use_gpt_latent,
        )

        # 3. Length regulate: codes → mel frames
        semantic_time_scale = (
            int(getattr(semantic_codec, "downsample_scale", 1) or 1) if self.semantic_codec_type == "enhanced" else 1
        )
        target_lengths_list = self._target_lengths(
            code_lens_list,
            semantic_time_scale=semantic_time_scale,
            mel_code_to_frame_ratio=self.mel_code_to_frame_ratio,
            duration_factors=duration_factors,
        )
        target_lengths = torch.tensor(target_lengths_list, device=device, dtype=torch.long)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[S2Mel] step3 length_regulator target_lengths=%s", target_lengths_list)
        cond = self.s2mel.models["length_regulator"](S_infer, ylens=target_lengths, n_quantizers=3, f0=None)[
            0
        ]  # [B, T_mel, 512]
        logger.debug("[S2Mel] step3 length_regulator → cond=%s", cond.shape)

        # 4. Reference prompt conditioning
        if s_ref is not None and ref_mel is not None:
            if ref_mel.ndim == 2:
                ref_mel = ref_mel.unsqueeze(0)

            if s_ref.ndim == 3:
                # Official infer_v2.py uses the quantized embedding returned by
                # semantic_codec.quantize() directly as S_ref.
                s_ref_emb = s_ref.to(device=device, dtype=model_dtype)
            else:
                # Backward-compatible path for older payloads that carried
                # codebook indices instead of quantized embeddings.
                s_ref_codes = s_ref.long()
                if s_ref_codes.ndim == 1:
                    s_ref_codes = s_ref_codes.unsqueeze(0)  # [1, T]
                codebook_size = self.config.semantic_codec.get("codebook_size", 8192)
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "S_ref debug: shape=%s, min=%d, max=%d, codebook_size=%d",
                        s_ref_codes.shape,
                        s_ref_codes.min().item(),
                        s_ref_codes.max().item(),
                        codebook_size,
                    )
                s_ref_codes = s_ref_codes.clamp(0, codebook_size - 1)
                if self.semantic_codec_type != "repcodec":
                    raise ValueError("IndexTTS 2.5 expects W2V-BERT reference embeddings, not semantic-code indices")
                with torch.no_grad():
                    s_ref_emb = semantic_codec.quantizer.vq2emb(s_ref_codes.unsqueeze(1))
                s_ref_emb = s_ref_emb.transpose(1, 2).to(dtype=model_dtype)

            ref_batch_size = int(ref_mel.shape[0])
            if len(ref_lengths_list) == 1 and ref_batch_size > 1:
                ref_lengths_list = ref_lengths_list * ref_batch_size
            if len(ref_lengths_list) != ref_batch_size:
                raise ValueError(
                    "IndexTTS reference-mel length/batch mismatch: "
                    f"lengths={len(ref_lengths_list)} batch={ref_batch_size}"
                )
            ref_target_lengths = torch.tensor(
                ref_lengths_list,
                device=device,
                dtype=torch.long,
            )
            prompt_condition = self.s2mel.models["length_regulator"](
                s_ref_emb, ylens=ref_target_lengths, n_quantizers=3, f0=None
            )[0]
            cat_condition = torch.cat([prompt_condition, cond], dim=1)
            logger.debug(
                "[S2Mel] step4 ref conditioning — s_ref_emb=%s prompt_condition=%s cat_condition=%s",
                s_ref_emb.shape,
                prompt_condition.shape,
                cat_condition.shape,
            )
        else:
            raise RuntimeError("IndexTTS Stage 1 payload validation allowed missing S_ref or ref_mel")

        if style is None:
            raise RuntimeError("IndexTTS Stage 1 payload validation allowed missing style")
        if style.ndim == 1:
            style = style.unsqueeze(0)

        logger.debug(
            "[S2Mel] step5 CFM input — cat_condition=%s ref_mel=%s style=%s steps=%d cfg_rate=%.2f",
            cat_condition.shape,
            ref_mel.shape,
            style.shape,
            self.diffusion_steps,
            self.inference_cfg_rate,
        )

        # 5. Flow matching inference (Euler ODE steps, CFG rate configurable)
        # CFM ODE solver runs in float32 — fp16 Euler steps diverge to noise.
        # The DiT estimator itself may run under bf16 autocast (see below).
        self._configure_dit_runtime(device)
        cfm = self.s2mel.models["cfm"]
        cfm.estimator_autocast_dtype = torch.bfloat16 if self.s2mel_dit_bf16 else None
        cond = cond.float()
        if prompt_condition is not None:
            prompt_condition = prompt_condition.float()
        cat_condition = cat_condition.float()
        ref_mel = ref_mel.float()
        style = style.float()

        (
            cfm_cond,
            cfm_prompt_condition,
            cfm_ref_mel,
            cfm_target_lengths,
            cfm_ref_lengths,
            streaming_window_plans,
        ) = self._prepare_bounded_window_cfm_inputs(
            cond=cond,
            prompt_condition=prompt_condition,
            ref_mel=ref_mel,
            target_lengths=target_lengths_list,
            ref_lengths=ref_lengths_list,
            request_infos=request_infos,
        )

        cfm_batch_size = int(cfm_cond.shape[0])
        if prompt_condition is None:
            cfm_ref_lengths = [0] * cfm_batch_size
        elif len(cfm_ref_lengths) != cfm_batch_size:
            raise ValueError(
                f"IndexTTS CFM reference-length/batch mismatch: lengths={len(cfm_ref_lengths)} batch={cfm_batch_size}"
            )

        estimator = cfm.estimator
        max_cfm_group_size = min(cfm_batch_size, self.s2mel_cfm_batch_size)
        required_cache_batch = max(2, max_cfm_group_size * (2 if self.inference_cfg_rate > 0 else 1))
        if (
            estimator.transformer.freqs_cis is None
            or getattr(estimator.transformer, "max_batch_size", -1) < required_cache_batch
        ):
            estimator.setup_caches(max_batch_size=required_cache_batch, max_seq_length=16384)
            logger.info("[S2Mel] DiT caches initialized (freqs_cis + causal_mask)")
        cfm_seeds = self._cfm_request_seeds(
            request_infos,
            batch_size=cfm_batch_size,
        )
        cfm_prefix_stable_noise = self._cfm_prefix_stable_noise_flags(
            request_infos,
            batch_size=cfm_batch_size,
        )
        generated_mels = self._run_cfm_groups(
            cfm=cfm,
            cond=cfm_cond,
            prompt_condition=cfm_prompt_condition,
            ref_mel=cfm_ref_mel,
            style=style,
            target_lengths=cfm_target_lengths,
            ref_lengths=cfm_ref_lengths,
            seeds=cfm_seeds,
            prefix_stable_noise=cfm_prefix_stable_noise,
            diffusion_steps=[self._stream_cfm_steps(info) for info in request_infos]
            if request_infos else None,
            max_group_size=self.s2mel_cfm_batch_size,
        )
        mel = self._rebuild_bounded_window_mels(
            generated_mels=generated_mels,
            plans=streaming_window_plans,
        )
        logger.debug("[S2Mel] step5 CFM done → mel=%s", [tuple(item.shape) for item in mel])

        # 6. BigVGAN vocoding
        vocoder_name = self._get_resolved_vocoder_source()
        voc_dtype = torch.bfloat16 if (self.s2mel_vocoder_bf16 and device.type == "cuda") else torch.float32
        bigvgan = _load_bigvgan(vocoder_name, device, voc_dtype)
        vocode = self._get_vocoder_runner(bigvgan, device, voc_dtype)
        with torch.no_grad():
            if any(plan is not None for plan in streaming_window_plans):
                wavs, pending_decode_states = self._vocode_bounded_window_mels(
                    mels=mel,
                    plans=streaming_window_plans,
                    vocode=vocode,
                    voc_dtype=voc_dtype,
                )
            else:
                wavs = self._vocode_mels(
                    mels=mel,
                    vocode=vocode,
                    voc_dtype=voc_dtype,
                )
                pending_decode_states = {}
        wavs = self._slice_streaming_wavs(wavs, request_infos)
        self._commit_bounded_window_states(
            pending_states=pending_decode_states,
            request_infos=request_infos,
        )
        if terminal_indices:
            active_wavs = dict(zip(active_indices, wavs))
            terminal_wavs = {
                index: self._stream_terminal_tail(original_request_infos[index], consume=True)
                for index in terminal_indices
            }
            wavs = [
                terminal_wavs[index] if index in terminal_wavs else active_wavs[index]
                for index in range(len(original_request_infos))
            ]
        wav: torch.Tensor | list[torch.Tensor] = wavs[0] if len(wavs) == 1 else wavs

        # Keep the public vLLM-Omni audio contract as normalized float. This is
        # numerically equivalent to official infer_v2.py before its int16 save
        # step, while avoiding double scaling in OpenAI/soundfile encoders.
        if isinstance(wav, torch.Tensor) and wav.ndim == 0:
            wav = wav.unsqueeze(0)

        if logger.isEnabledFor(logging.DEBUG):
            nonempty_wavs = [item.reshape(-1) for item in (wav if isinstance(wav, list) else [wav]) if item.numel()]
            logger.debug(
                "[S2Mel] step6 BigVGAN done → wav=%s min=%.1f max=%.1f sr=22050",
                wav.shape if isinstance(wav, torch.Tensor) else [w.shape for w in wav],
                min(item.min().item() for item in nonempty_wavs) if nonempty_wavs else float("nan"),
                max(item.max().item() for item in nonempty_wavs) if nonempty_wavs else float("nan"),
            )

        return self._audio_output(wavs)

    def compute_logits(self, hidden_states: Any, sampling_metadata: Any = None) -> None:
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_streaming_info(info: dict[str, Any]) -> dict[str, Any]:
        """Flatten the async connector payload into the existing S2Mel contract."""
        normalized = dict(info)
        codes = info.get("codes")
        if "mel_codes" not in normalized:
            if isinstance(codes, dict) and isinstance(codes.get("audio"), torch.Tensor):
                normalized["mel_codes"] = codes["audio"]
            elif isinstance(info.get("codes.audio"), torch.Tensor):
                normalized["mel_codes"] = info["codes.audio"]

        kv_metadata = info.get("kv_metadata")
        private = kv_metadata.get("indextts2") if isinstance(kv_metadata, dict) else None
        if isinstance(private, dict):
            for key in (
                "S_ref",
                "ref_mel",
                "style",
                "duration_factor",
                "use_gpt_latent",
                "seed",
            ):
                if key not in normalized and private.get(key) is not None:
                    normalized[key] = private[key]

        meta = info.get("meta")
        if isinstance(meta, dict):
            for key in ("req_id", "left_context_size", "stream_finished", "finished"):
                if key not in normalized and meta.get(key) is not None:
                    normalized[key] = meta[key]
        return normalized

    @staticmethod
    def _stream_request_id(info: dict[str, Any]) -> str | None:
        value = info.get("req_id")
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if isinstance(value, torch.Tensor):
            value = value.reshape(-1)[0].item() if value.numel() else None
        return str(value) if value is not None else None

    @staticmethod
    def _stream_finished(info: dict[str, Any]) -> bool:
        value = info.get("stream_finished", info.get("finished", False))
        if isinstance(value, torch.Tensor):
            return bool(value.reshape(-1)[0].item()) if value.numel() else False
        if isinstance(value, (list, tuple)):
            return bool(value[0]) if value else False
        return bool(value)

    @classmethod
    def _stream_terminal_marker(cls, info: dict[str, Any]) -> bool:
        """Return whether an empty final payload only flushes cached PCM."""
        mel_codes = info.get("mel_codes")
        return cls._stream_finished(info) and isinstance(mel_codes, torch.Tensor) and mel_codes.numel() == 0

    def _stream_terminal_tail(
        self,
        info: dict[str, Any],
        *,
        consume: bool,
    ) -> torch.Tensor:
        request_id = self._stream_request_id(info)
        if request_id is None:
            raise ValueError("IndexTTS terminal stream marker is missing a non-empty req_id")
        state = self._stream_audio_state.get(request_id)
        if state is None:
            raise RuntimeError(f"IndexTTS terminal stream marker has no cached waveform tail: req={request_id}")
        tail = state.get("tail")
        if not isinstance(tail, torch.Tensor):
            raise RuntimeError(f"IndexTTS terminal stream state has an invalid waveform tail: req={request_id}")
        output = tail.detach().float().reshape(-1).clone()
        if consume:
            output = _fade_out_tail(output, self._tail_fade_ms())
            self._stream_audio_state.pop(request_id, None)
            self._stream_decode_state.pop(request_id, None)
        return output

    def _tail_fade_ms(self) -> float:
        return float(getattr(self, "tail_fade_ms", TAIL_FADE_MS))

    @staticmethod
    def _audio_output(wavs: list[torch.Tensor]) -> OmniOutput:
        if not wavs:
            raise RuntimeError("IndexTTS audio output requires at least one waveform")
        wav: torch.Tensor | list[torch.Tensor] = wavs[0] if len(wavs) == 1 else wavs
        if isinstance(wav, torch.Tensor) and wav.ndim == 0:
            wav = wav.unsqueeze(0)
        audio_cpu = [item.cpu() for item in wav] if isinstance(wav, list) else wav.cpu()
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "audio": audio_cpu,
                "sr": torch.tensor(22050, dtype=torch.int32),
            },
        )

    def _is_bounded_window_request(self, info: dict[str, Any]) -> bool:
        """Gate the approximate fast path behind an explicit stream marker."""
        if self.streaming_decode_mode != "bounded_window_fast":
            return False
        if "stream_finished" not in info:
            return False
        if self._stream_request_id(info) is None:
            raise ValueError("IndexTTS bounded-window streaming payload is missing a non-empty req_id")
        return True

    def _stream_cfm_steps(self, info: dict[str, Any]) -> int:
        """IndexTTS2 contract: first decode only uses reduced diffusion steps."""
        if self._is_bounded_window_request(info):
            request_id = self._stream_request_id(info)
            if request_id not in self._stream_decode_state:
                return getattr(self, "first_chunk_diffusion_steps", self.diffusion_steps)
        return self.diffusion_steps

    def _plan_bounded_window(
        self,
        *,
        request_id: str,
        cached_frames: int,
        total_frames: int,
        reference_frames: int,
        seed: int | None = None,
        duration_factor: float = 1.0,
    ) -> _StreamingWindowPlan:
        if cached_frames < 0 or total_frames < 0 or reference_frames < 0:
            raise ValueError("IndexTTS bounded-window frame counts must be non-negative")
        if total_frames < cached_frames:
            raise RuntimeError(
                "IndexTTS bounded-window cumulative mel length shrank: "
                f"req={request_id} cached={cached_frames} total={total_frames}"
            )
        keep_frames = max(0, cached_frames - self.streaming_cfm_redo_frames)
        window_start = max(
            0,
            keep_frames - self.streaming_cfm_context_frames,
        )
        return _StreamingWindowPlan(
            request_id=request_id,
            total_frames=total_frames,
            keep_frames=keep_frames,
            window_start=window_start,
            reference_frames=reference_frames,
            seed=seed,
            duration_factor=duration_factor,
        )

    @staticmethod
    def _stream_state_mel_2d(
        state: dict[str, Any] | None,
        *,
        request_id: str,
    ) -> torch.Tensor | None:
        if state is None:
            return None
        mel = state.get("mel")
        if not isinstance(mel, torch.Tensor):
            raise RuntimeError(f"IndexTTS bounded-window state has no cached mel: req={request_id}")
        if mel.ndim == 3 and mel.shape[0] == 1:
            mel = mel[0]
        if mel.ndim != 2:
            raise RuntimeError(
                f"IndexTTS bounded-window cached mel must be [C, T]: req={request_id} shape={tuple(mel.shape)}"
            )
        return mel

    @staticmethod
    def _validate_bounded_window_state_metadata(
        state: dict[str, Any],
        *,
        request_id: str,
        seed: int | None,
        duration_factor: float,
        reference_frames: int,
        mel_channels: int,
    ) -> None:
        expected = {
            "seed": seed,
            "duration_factor": duration_factor,
            "reference_frames": reference_frames,
            "mel_channels": mel_channels,
        }
        for key, value in expected.items():
            if key not in state:
                raise RuntimeError(
                    f"IndexTTS bounded-window state is missing request metadata: req={request_id} key={key}"
                )
            if state[key] != value:
                raise RuntimeError(
                    "IndexTTS bounded-window request metadata changed between chunks: "
                    f"req={request_id} key={key} cached={state[key]!r} "
                    f"current={value!r}"
                )

    def _prepare_bounded_window_cfm_inputs(
        self,
        *,
        cond: torch.Tensor,
        prompt_condition: torch.Tensor | None,
        ref_mel: torch.Tensor,
        target_lengths: list[int],
        ref_lengths: list[int],
        request_infos: list[dict[str, Any]],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        list[int],
        list[int],
        list[_StreamingWindowPlan | None],
    ]:
        """Pack full-reference plus cached-context prompts for ragged CFM."""
        batch_size = int(cond.shape[0])
        plans: list[_StreamingWindowPlan | None] = [None] * batch_size
        if self.streaming_decode_mode != "bounded_window_fast" or not request_infos:
            return (
                cond,
                prompt_condition,
                ref_mel,
                target_lengths,
                ref_lengths,
                plans,
            )
        if len(request_infos) != batch_size:
            raise ValueError(
                f"IndexTTS bounded-window request/batch mismatch: requests={len(request_infos)} batch={batch_size}"
            )
        fast_rows = [self._is_bounded_window_request(info) for info in request_infos]
        if not any(fast_rows):
            return (
                cond,
                prompt_condition,
                ref_mel,
                target_lengths,
                ref_lengths,
                plans,
            )
        fast_request_ids = [
            self._stream_request_id(info) for info, use_fast_path in zip(request_infos, fast_rows) if use_fast_path
        ]
        if len(fast_request_ids) != len(set(fast_request_ids)):
            raise ValueError("IndexTTS bounded-window batch contains a duplicate request id")
        if prompt_condition is None:
            raise ValueError("IndexTTS bounded-window mode requires reference conditioning")
        if not (
            len(target_lengths)
            == len(ref_lengths)
            == batch_size
            == int(prompt_condition.shape[0])
            == int(ref_mel.shape[0])
        ):
            raise ValueError(
                "IndexTTS bounded-window CFM input batch mismatch: "
                f"batch={batch_size} target={len(target_lengths)} "
                f"ref={len(ref_lengths)} prompt={prompt_condition.shape[0]} "
                f"ref_mel={ref_mel.shape[0]}"
            )

        target_rows: list[torch.Tensor] = []
        prompt_rows: list[torch.Tensor] = []
        prompt_mel_rows: list[torch.Tensor] = []
        packed_target_lengths: list[int] = []
        packed_ref_lengths: list[int] = []
        for index, (target_len, ref_len, use_fast_path) in enumerate(zip(target_lengths, ref_lengths, fast_rows)):
            if target_len < 0 or target_len > cond.shape[1]:
                raise ValueError(
                    "IndexTTS bounded-window target length out of range: "
                    f"row={index} target={target_len} padded={cond.shape[1]}"
                )
            if ref_len < 0 or ref_len > prompt_condition.shape[1] or ref_len > ref_mel.shape[2]:
                raise ValueError(f"IndexTTS bounded-window reference length out of range: row={index} ref={ref_len}")

            if not use_fast_path:
                target_rows.append(cond[index, :target_len])
                prompt_rows.append(prompt_condition[index, :ref_len])
                prompt_mel_rows.append(ref_mel[index, :, :ref_len])
                packed_target_lengths.append(target_len)
                packed_ref_lengths.append(ref_len)
                continue

            request_id = self._stream_request_id(request_infos[index])
            assert request_id is not None
            cached_state = self._stream_decode_state.get(request_id)
            cached_mel = self._stream_state_mel_2d(
                cached_state,
                request_id=request_id,
            )
            request_seed = self._cfm_request_seeds(
                [request_infos[index]],
                batch_size=1,
            )[0]
            duration_factor = self._duration_factors(
                [request_infos[index]],
                1,
            )[0]
            if cached_state is not None:
                self._validate_bounded_window_state_metadata(
                    cached_state,
                    request_id=request_id,
                    seed=request_seed,
                    duration_factor=duration_factor,
                    reference_frames=ref_len,
                    mel_channels=int(ref_mel.shape[1]),
                )
            cached_frames = int(cached_mel.shape[-1]) if cached_mel is not None else 0
            plan = self._plan_bounded_window(
                request_id=request_id,
                cached_frames=cached_frames,
                total_frames=target_len,
                reference_frames=ref_len,
                seed=request_seed,
                duration_factor=duration_factor,
            )
            if plan.generated_frames <= 0:
                raise RuntimeError(
                    "IndexTTS bounded-window cumulative mel length did not grow "
                    "enough to regenerate a tail: "
                    f"req={request_id} cached={cached_frames} total={target_len}"
                )

            target_row = cond[index, plan.keep_frames : target_len]
            prompt_row = prompt_condition[index, :ref_len]
            prompt_mel_row = ref_mel[index, :, :ref_len]
            if plan.context_frames:
                if cached_mel is None:
                    raise RuntimeError(f"IndexTTS bounded-window plan requires missing cached mel: req={request_id}")
                if cached_mel.shape[0] != ref_mel.shape[1]:
                    raise RuntimeError(
                        "IndexTTS bounded-window mel-channel mismatch: "
                        f"req={request_id} cached={cached_mel.shape[0]} "
                        f"reference={ref_mel.shape[1]}"
                    )
                prompt_row = torch.cat(
                    [
                        prompt_row,
                        cond[index, plan.window_start : plan.keep_frames],
                    ],
                    dim=0,
                )
                prompt_mel_row = torch.cat(
                    [
                        prompt_mel_row,
                        cached_mel[
                            :,
                            plan.window_start : plan.keep_frames,
                        ].to(device=ref_mel.device, dtype=ref_mel.dtype),
                    ],
                    dim=-1,
                )

            effective_ref_len = ref_len + plan.context_frames
            if int(prompt_row.shape[0]) != effective_ref_len:
                raise RuntimeError("IndexTTS bounded-window prompt-condition length mismatch")
            if int(prompt_mel_row.shape[-1]) != effective_ref_len:
                raise RuntimeError("IndexTTS bounded-window prompt-mel length mismatch")
            if int(target_row.shape[0]) != plan.generated_frames:
                raise RuntimeError("IndexTTS bounded-window target-condition length mismatch")

            target_rows.append(target_row)
            prompt_rows.append(prompt_row)
            prompt_mel_rows.append(prompt_mel_row)
            packed_target_lengths.append(plan.generated_frames)
            packed_ref_lengths.append(effective_ref_len)
            plans[index] = plan

        max_target_length = max(packed_target_lengths)
        max_ref_length = max(packed_ref_lengths)
        packed_cond = cond.new_zeros(
            batch_size,
            max_target_length,
            cond.shape[-1],
        )
        packed_prompt_condition = prompt_condition.new_zeros(
            batch_size,
            max_ref_length,
            prompt_condition.shape[-1],
        )
        packed_ref_mel = ref_mel.new_zeros(
            batch_size,
            ref_mel.shape[1],
            max_ref_length,
        )
        for index, (target_row, prompt_row, prompt_mel_row) in enumerate(
            zip(target_rows, prompt_rows, prompt_mel_rows)
        ):
            packed_cond[index, : target_row.shape[0]].copy_(target_row)
            packed_prompt_condition[index, : prompt_row.shape[0]].copy_(prompt_row)
            packed_ref_mel[index, :, : prompt_mel_row.shape[-1]].copy_(prompt_mel_row)

        return (
            packed_cond,
            packed_prompt_condition,
            packed_ref_mel,
            packed_target_lengths,
            packed_ref_lengths,
            plans,
        )

    def _rebuild_bounded_window_mels(
        self,
        *,
        generated_mels: list[torch.Tensor],
        plans: list[_StreamingWindowPlan | None],
    ) -> list[torch.Tensor]:
        if len(generated_mels) != len(plans):
            raise RuntimeError(
                f"IndexTTS bounded-window mel/plan batch mismatch: mels={len(generated_mels)} plans={len(plans)}"
            )
        rebuilt: list[torch.Tensor] = []
        for generated, plan in zip(generated_mels, plans):
            if plan is None:
                rebuilt.append(generated)
                continue
            if generated.ndim != 2 or generated.shape[-1] != plan.generated_frames:
                raise RuntimeError(
                    "IndexTTS bounded-window generated mel has invalid shape: "
                    f"req={plan.request_id} shape={tuple(generated.shape)} "
                    f"expected_frames={plan.generated_frames}"
                )
            if plan.keep_frames:
                cached_mel = self._stream_state_mel_2d(
                    self._stream_decode_state.get(plan.request_id),
                    request_id=plan.request_id,
                )
                if cached_mel is None or cached_mel.shape[-1] < plan.keep_frames:
                    raise RuntimeError(
                        "IndexTTS bounded-window cached mel is shorter than the kept prefix: "
                        f"req={plan.request_id} keep={plan.keep_frames}"
                    )
                if cached_mel.shape[0] != generated.shape[0]:
                    raise RuntimeError(
                        f"IndexTTS bounded-window generated/cached mel-channel mismatch: req={plan.request_id}"
                    )
                full_mel = torch.cat(
                    [
                        cached_mel[:, : plan.keep_frames].to(
                            device=generated.device,
                            dtype=generated.dtype,
                        ),
                        generated,
                    ],
                    dim=-1,
                )
            else:
                full_mel = generated
            if full_mel.shape[-1] != plan.total_frames:
                raise RuntimeError(
                    "IndexTTS bounded-window rebuilt mel length mismatch: "
                    f"req={plan.request_id} actual={full_mel.shape[-1]} "
                    f"expected={plan.total_frames}"
                )
            rebuilt.append(full_mel)
        return rebuilt

    def _vocode_bounded_window_mels(
        self,
        *,
        mels: list[torch.Tensor],
        plans: list[_StreamingWindowPlan | None],
        vocode: Any,
        voc_dtype: torch.dtype,
    ) -> tuple[list[torch.Tensor], dict[str, dict[str, Any]]]:
        """Vocode only the regenerated suffix and stage state atomically."""
        if len(mels) != len(plans):
            raise RuntimeError(f"IndexTTS bounded-window vocoder batch mismatch: mels={len(mels)} plans={len(plans)}")
        wavs: list[torch.Tensor] = []
        pending_states: dict[str, dict[str, Any]] = {}
        for mel, plan in zip(mels, plans):
            if plan is None:
                wavs.extend(
                    self._vocode_mels(
                        mels=[mel],
                        vocode=vocode,
                        voc_dtype=voc_dtype,
                    )
                )
                continue
            if mel.ndim != 2 or mel.shape[-1] != plan.total_frames:
                raise RuntimeError(
                    "IndexTTS bounded-window vocoder received invalid mel: "
                    f"req={plan.request_id} shape={tuple(mel.shape)}"
                )

            cached_state = self._stream_decode_state.get(plan.request_id)
            cached_wav = cached_state.get("wav") if cached_state is not None else None
            cached_mel = self._stream_state_mel_2d(
                cached_state,
                request_id=plan.request_id,
            )
            samples_per_frame = cached_state.get("samples_per_frame") if cached_state is not None else None
            can_vocode_suffix = (
                plan.keep_frames > 0
                and isinstance(cached_wav, torch.Tensor)
                and isinstance(samples_per_frame, int)
                and not isinstance(samples_per_frame, bool)
                and samples_per_frame == self.streaming_hop_length
                and cached_mel is not None
                and cached_wav.numel() == cached_mel.shape[-1] * samples_per_frame
            )

            wav: torch.Tensor
            if can_vocode_suffix:
                vocoder_start = max(
                    0,
                    plan.keep_frames - self.streaming_vocoder_margin_frames,
                )
                segment = self._vocode_mels(
                    mels=[mel[:, vocoder_start:]],
                    vocode=vocode,
                    voc_dtype=voc_dtype,
                )[0]
                expected_segment_samples = (plan.total_frames - vocoder_start) * samples_per_frame
                if segment.numel() == expected_segment_samples:
                    kept_samples = plan.keep_frames * samples_per_frame
                    discarded_context_samples = (plan.keep_frames - vocoder_start) * samples_per_frame
                    wav = torch.cat(
                        [
                            cached_wav[:kept_samples].to(
                                device=segment.device,
                                dtype=segment.dtype,
                            ),
                            segment[discarded_context_samples:],
                        ]
                    )
                else:
                    wav = self._vocode_mels(
                        mels=[mel],
                        vocode=vocode,
                        voc_dtype=voc_dtype,
                    )[0]
                    samples_per_frame = self._infer_samples_per_frame(
                        wav,
                        plan.total_frames,
                    )
            else:
                wav = self._vocode_mels(
                    mels=[mel],
                    vocode=vocode,
                    voc_dtype=voc_dtype,
                )[0]
                samples_per_frame = self._infer_samples_per_frame(
                    wav,
                    plan.total_frames,
                )

            pending_states[plan.request_id] = {
                "mel": mel.detach(),
                "wav": wav.detach(),
                "samples_per_frame": samples_per_frame,
                "seed": plan.seed,
                "duration_factor": plan.duration_factor,
                "reference_frames": plan.reference_frames,
                "mel_channels": int(mel.shape[0]),
            }
            wavs.append(wav)
        return wavs, pending_states

    def _infer_samples_per_frame(
        self,
        wav: torch.Tensor,
        mel_frames: int,
    ) -> int | None:
        if mel_frames <= 0 or wav.numel() % mel_frames:
            return None
        factor = int(wav.numel() // mel_frames)
        return factor if factor == self.streaming_hop_length else None

    def _commit_bounded_window_states(
        self,
        *,
        pending_states: dict[str, dict[str, Any]],
        request_infos: list[dict[str, Any]],
    ) -> None:
        """Commit decode caches only after CFM, vocoder, and PCM slicing pass."""
        if not pending_states:
            return
        request_finished: dict[str, bool] = {}
        for info in request_infos:
            request_id = self._stream_request_id(info)
            if request_id is None or request_id not in pending_states:
                continue
            if request_id in request_finished:
                raise RuntimeError(f"IndexTTS bounded-window batch contains a duplicate request id: req={request_id}")
            request_finished[request_id] = self._stream_finished(info)
        missing = pending_states.keys() - request_finished.keys()
        if missing:
            raise RuntimeError(
                f"IndexTTS bounded-window pending state has no request payload: requests={sorted(missing)}"
            )

        for request_id, state in pending_states.items():
            if request_finished[request_id]:
                self._stream_decode_state.pop(request_id, None)
            else:
                self._stream_decode_state[request_id] = state

    def _slice_streaming_wavs(
        self,
        wavs: list[torch.Tensor],
        request_infos: list[dict[str, Any]],
    ) -> list[torch.Tensor]:
        """Commit only stable audio from cumulative prefix decodes."""
        self._stream_forward_count += 1
        if len(wavs) != len(request_infos):
            raise RuntimeError(
                f"IndexTTS streaming waveform/request batch mismatch: wavs={len(wavs)} requests={len(request_infos)}"
            )

        outputs: list[torch.Tensor] = []
        overlap_samples = self.streaming_overlap_mel_frames * self.streaming_hop_length
        for waveform, info in zip(wavs, request_infos):
            request_id = self._stream_request_id(info)
            if request_id is None:
                if "stream_finished" in info or "req_id" in info:
                    raise ValueError("IndexTTS streaming payload is missing a non-empty req_id")
                outputs.append(_fade_out_tail(waveform, self._tail_fade_ms()))
                continue

            is_final = self._stream_finished(info)
            state = self._stream_audio_state.setdefault(
                request_id,
                {
                    "committed_samples": 0,
                    "tail": torch.empty(0, dtype=torch.float32),
                    "last_seen": self._stream_forward_count,
                },
            )
            state["last_seen"] = self._stream_forward_count
            audio = waveform.detach().float().reshape(-1)
            committed = int(state["committed_samples"])
            if audio.numel() < committed:
                raise RuntimeError(
                    "IndexTTS streaming cumulative waveform shrank after audio was already committed: "
                    f"req={request_id} audio={audio.numel()} committed={committed}"
                )

            stable_end = int(audio.numel()) if is_final else max(committed, int(audio.numel()) - overlap_samples)
            chunk = audio[committed:stable_end].clone()
            tail = state["tail"]
            overlap_len = min(int(tail.numel()), int(chunk.numel()))
            if overlap_len:
                # Both overlap waveforms describe the same speech but come
                # from separate CFM/vocoder passes. Mixing the full held-back
                # region can sound like two phase-shifted speakers. Keep the
                # old waveform until a short transition at the overlap end.
                index2_policy = getattr(self, "streaming_pcm_policy", "short_transition") == "index2_equal_power"
                old_overlap = (tail[-overlap_len:] if index2_policy else tail[:overlap_len]).to(
                    device=chunk.device,
                    dtype=chunk.dtype,
                )
                crossfade_len = min(
                    overlap_len,
                    overlap_len if index2_policy else self.streaming_crossfade_mel_frames * self.streaming_hop_length,
                )
                stable_old_len = overlap_len - crossfade_len
                if stable_old_len:
                    chunk[:stable_old_len] = old_overlap[:stable_old_len]
                if crossfade_len:
                    phase = torch.linspace(
                        0.0,
                        torch.pi / 2,
                        crossfade_len,
                        dtype=chunk.dtype,
                        device=chunk.device,
                    )
                    transition = slice(stable_old_len, overlap_len)
                    chunk[transition] = old_overlap[transition] * torch.cos(phase) + chunk[transition] * torch.sin(
                        phase
                    )

            state["committed_samples"] = stable_end
            state["tail"] = audio[stable_end:].detach().clone()
            if is_final:
                chunk = _fade_out_tail(chunk, self._tail_fade_ms())
            outputs.append(chunk)
            if is_final:
                self._stream_audio_state.pop(request_id, None)
        return outputs

    def _s2mel_model_dtype(self) -> torch.dtype:
        if self.use_gpt_latent:
            return self.s2mel.models["gpt_layer"][0].weight.dtype
        return next(self.s2mel.models["length_regulator"].parameters()).dtype

    def _validate_payload_policy(self, infos: list[dict[str, Any]]) -> None:
        for index, info in enumerate(infos):
            if "use_gpt_latent" not in info:
                raise ValueError(f"IndexTTS Stage 1 input {index} is missing use_gpt_latent")
            payload_value = info["use_gpt_latent"]
            if bool(payload_value) != self.use_gpt_latent:
                raise ValueError(
                    "IndexTTS Stage 1 use_gpt_latent mismatch for input "
                    f"{index}: payload={bool(payload_value)} "
                    f"stage_config={self.use_gpt_latent}"
                )

    @staticmethod
    def _validate_payload_contract(infos: list[dict[str, Any]]) -> None:
        for index, info in enumerate(infos):
            for key in ("mel_codes", "S_ref", "ref_mel", "style"):
                value = info.get(key)
                if not isinstance(value, torch.Tensor) or value.numel() == 0:
                    raise ValueError(f"IndexTTS Stage 1 input {index} is missing non-empty {key}")

    @staticmethod
    def _duration_factors(infos: list[dict[str, Any]], batch_size: int) -> list[float]:
        factors = [float(info.get("duration_factor", 1.0)) for info in infos] if infos else [1.0] * batch_size
        if len(factors) != batch_size:
            raise ValueError(f"IndexTTS duration-factor batch mismatch: factors={len(factors)} batch={batch_size}")
        if any(
            not math.isfinite(factor) or not INDEXTTS25_MIN_DURATION_FACTOR <= factor <= INDEXTTS25_MAX_DURATION_FACTOR
            for factor in factors
        ):
            raise ValueError("IndexTTS duration_factor values must be finite and between 0.5 and 2.0")
        return factors

    @staticmethod
    def _target_lengths(
        code_lens: list[int],
        *,
        semantic_time_scale: int,
        mel_code_to_frame_ratio: float,
        duration_factors: list[float],
    ) -> list[int]:
        if len(code_lens) != len(duration_factors):
            raise ValueError(
                f"IndexTTS target-length batch mismatch: codes={len(code_lens)} factors={len(duration_factors)}"
            )
        return [
            int(length * semantic_time_scale * mel_code_to_frame_ratio * factor)
            for length, factor in zip(code_lens, duration_factors)
        ]

    def _run_cfm_groups(
        self,
        *,
        cfm: Any,
        cond: torch.Tensor,
        prompt_condition: torch.Tensor | None,
        ref_mel: torch.Tensor,
        style: torch.Tensor,
        target_lengths: list[int],
        ref_lengths: list[int],
        seeds: list[int | None],
        prefix_stable_noise: list[bool] | None = None,
        diffusion_steps: list[int] | None = None,
        max_group_size: int,
    ) -> list[torch.Tensor]:
        """Run tightly packed CFM groups and restore original request order."""
        batch_size = int(cond.shape[0])
        if max_group_size < 1:
            raise ValueError("IndexTTS CFM max_group_size must be at least 1")
        if prefix_stable_noise is None:
            prefix_stable_noise = [False] * batch_size
        if diffusion_steps is None:
            diffusion_steps = [self.diffusion_steps] * batch_size
        if len(diffusion_steps) != batch_size or any(not 1 <= n <= self.diffusion_steps for n in diffusion_steps):
            raise ValueError("IndexTTS CFM diffusion steps/request mismatch or invalid step count")
        if not (len(target_lengths) == len(ref_lengths) == len(seeds) == batch_size):
            raise ValueError(
                "IndexTTS CFM input batch mismatch: "
                f"batch={batch_size} target={len(target_lengths)} "
                f"ref={len(ref_lengths)} seeds={len(seeds)}"
            )
        if len(prefix_stable_noise) != batch_size:
            raise ValueError(
                "IndexTTS CFM prefix-stable-noise/request batch mismatch: "
                f"flags={len(prefix_stable_noise)} batch={batch_size}"
            )
        if batch_size == 0:
            return []

        total_lengths = [ref_len + target_len for ref_len, target_len in zip(ref_lengths, target_lengths)]
        # Python's sort is stable, so equal total lengths preserve arrival order.
        sorted_indices = sorted(
            range(batch_size),
            key=total_lengths.__getitem__,
        )
        outputs: list[torch.Tensor | None] = [None] * batch_size
        estimator = cfm.estimator
        runtime_estimator = getattr(estimator, "_orig_mod", estimator)
        wavenet = getattr(runtime_estimator, "wavenet", None)
        min_ragged_length = int(getattr(wavenet, "ragged_min_length", 1))
        groups = self._cfm_group_indices(
            sorted_indices=sorted_indices,
            total_lengths=total_lengths,
            max_group_size=max_group_size,
            min_ragged_length=min_ragged_length,
        )
        # A new request and a continuing request can share a scheduler batch,
        # but must not accidentally share a 10-step or 25-step solver call.
        groups = [
            [index for index in group if diffusion_steps[index] == steps]
            for group in groups
            for steps in dict.fromkeys(diffusion_steps[index] for index in group)
        ]

        for group_indices in groups:
            group_ref_lengths = [ref_lengths[index] for index in group_indices]
            group_target_lengths = [target_lengths[index] for index in group_indices]
            group_x_lengths = [
                ref_len + target_len for ref_len, target_len in zip(group_ref_lengths, group_target_lengths)
            ]
            group_length = max(group_x_lengths)
            group_prompt_length = max(group_ref_lengths)

            packed_condition = cond.new_zeros(
                len(group_indices),
                group_length,
                cond.shape[-1],
            )
            packed_prompt = ref_mel.new_zeros(
                len(group_indices),
                ref_mel.shape[1],
                group_prompt_length,
            )
            for row, (index, ref_len, target_len) in enumerate(
                zip(group_indices, group_ref_lengths, group_target_lengths)
            ):
                if ref_len:
                    if prompt_condition is None:
                        raise ValueError("IndexTTS CFM reference length requires prompt conditioning")
                    packed_condition[row, :ref_len].copy_(prompt_condition[index, :ref_len])
                    packed_prompt[row, :, :ref_len].copy_(ref_mel[index, :, :ref_len])
                packed_condition[row, ref_len : ref_len + target_len].copy_(cond[index, :target_len])

            group_index_tensor = torch.tensor(
                group_indices,
                device=style.device,
                dtype=torch.long,
            )
            packed_style = style.index_select(0, group_index_tensor)
            x_lens = torch.tensor(
                group_x_lengths,
                device=cond.device,
                dtype=torch.long,
            )
            prompt_lens = torch.tensor(
                group_ref_lengths,
                device=cond.device,
                dtype=torch.long,
            )
            full_mask = all(length == group_length for length in group_x_lengths)
            self._set_dit_full_mask_fast_path(estimator, enabled=full_mask)
            if full_mask:
                self._enable_dit_cuda_graph(estimator)
            unpad_data = None
            if not full_mask:
                token_offset = int(bool(getattr(runtime_estimator, "style_as_token", False))) + int(
                    bool(getattr(runtime_estimator, "time_as_token", False))
                )
                unpad_data = build_cfm_unpad_data(
                    group_x_lengths,
                    padded_length=group_length,
                    token_offset=token_offset,
                    repeat_for_cfg=self.inference_cfg_rate > 0,
                    device=cond.device,
                )

            initial_noise = self._sample_cfm_noise(
                seeds=[seeds[index] for index in group_indices],
                channels=cfm.in_channels,
                length=group_length,
                lengths=group_x_lengths,
                prefix_stable=[prefix_stable_noise[index] for index in group_indices],
                device=cond.device,
                dtype=cond.dtype,
            )
            with torch.no_grad():
                group_mel = cfm.inference(
                    packed_condition,
                    x_lens,
                    packed_prompt,
                    packed_style,
                    None,
                    diffusion_steps[group_indices[0]],
                    inference_cfg_rate=self.inference_cfg_rate,
                    initial_noise=initial_noise,
                    prompt_lens=prompt_lens,
                    unpad_data=unpad_data,
                )

            for row, (index, ref_len, target_len) in enumerate(
                zip(group_indices, group_ref_lengths, group_target_lengths)
            ):
                outputs[index] = group_mel[row, :, ref_len : ref_len + target_len]

        if any(output is None for output in outputs):
            raise RuntimeError("IndexTTS CFM failed to produce every request output")
        return [output for output in outputs if output is not None]

    @staticmethod
    def _cfm_group_indices(
        *,
        sorted_indices: list[int],
        total_lengths: list[int],
        max_group_size: int,
        min_ragged_length: int,
    ) -> list[list[int]]:
        """Build packed groups while preserving exact short-input semantics."""
        groups: list[list[int]] = []
        start = 0
        while start < len(sorted_indices):
            index = sorted_indices[start]
            group_size = 1 if total_lengths[index] < min_ragged_length else max_group_size
            group = sorted_indices[start : start + group_size]
            groups.append(group)
            start += len(group)
        return groups

    @staticmethod
    def _cfm_request_seeds(
        infos: list[dict[str, Any]],
        *,
        batch_size: int,
    ) -> list[int | None]:
        seeds: list[int | None] = []
        for info in infos:
            seed = info.get("seed")
            if isinstance(seed, torch.Tensor):
                seed = seed.reshape(-1)[0].item() if seed.numel() else None
            elif isinstance(seed, (list, tuple)):
                seed = seed[0] if seed else None
            seeds.append(int(seed) if seed is not None else None)

        if not seeds:
            return [None] * batch_size
        if len(seeds) != batch_size:
            raise ValueError(f"IndexTTS CFM seed/request batch mismatch: seeds={len(seeds)} batch={batch_size}")
        return seeds

    @staticmethod
    def _cfm_prefix_stable_noise_flags(
        infos: list[dict[str, Any]],
        *,
        batch_size: int,
    ) -> list[bool]:
        if not infos:
            return [False] * batch_size
        if len(infos) != batch_size:
            raise ValueError(
                "IndexTTS CFM request-info/batch mismatch for prefix-stable noise: "
                f"infos={len(infos)} batch={batch_size}"
            )
        return ["stream_finished" in info for info in infos]

    @staticmethod
    def _sample_cfm_noise(
        *,
        seeds: list[int | None],
        channels: int,
        length: int,
        lengths: list[int] | None = None,
        prefix_stable: list[bool] | None = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not seeds or all(seed is None for seed in seeds):
            return None
        if lengths is not None and len(lengths) != len(seeds):
            raise ValueError(f"IndexTTS CFM noise length/seed mismatch: lengths={len(lengths)} seeds={len(seeds)}")
        if prefix_stable is None:
            prefix_stable = [False] * len(seeds)
        elif len(prefix_stable) != len(seeds):
            raise ValueError(
                f"IndexTTS CFM noise prefix-stable/seed mismatch: flags={len(prefix_stable)} seeds={len(seeds)}"
            )

        rows: list[torch.Tensor] = []
        for index, seed in enumerate(seeds):
            row_length = lengths[index] if lengths is not None else length
            if row_length < 0 or row_length > length:
                raise ValueError(f"IndexTTS CFM noise length out of range: row={row_length} padded={length}")
            generator = None
            if seed is not None:
                generator = torch.Generator(device=device)
                generator.manual_seed(seed)
            if prefix_stable[index]:
                # A cumulative stream reuses one seed as time grows. Sampling
                # time-major makes growth append random values instead of
                # shifting every channel after the first.
                row = torch.randn(
                    (1, row_length, channels),
                    device=device,
                    dtype=dtype,
                    generator=generator,
                ).transpose(1, 2)
            else:
                row = torch.randn(
                    (1, channels, row_length),
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
            rows.append(F.pad(row, (0, length - row_length)))
        return torch.cat(rows, dim=0)

    def _build_semantic_embedding(
        self,
        *,
        codec: Any,
        mel_codes: torch.Tensor,
        latent: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.semantic_codec_type == "enhanced":
            semantic = codec.decode(mel_codes)
        else:
            semantic = codec.quantizer.vq2emb(mel_codes.unsqueeze(1))
            semantic = semantic.transpose(1, 2)
        semantic = semantic.to(device=mel_codes.device, dtype=dtype)

        if not self.use_gpt_latent:
            return semantic
        if latent is None:
            raise ValueError("IndexTTS GPT latent mode requires a latent tensor")

        projected = self.s2mel.forward_gpt(latent.to(device=mel_codes.device, dtype=dtype)).to(dtype=dtype)
        if projected.shape[1] != semantic.shape[1]:
            # EnhancedCodec restores the encoder's temporal downsampling with
            # nearest-neighbor upsampling. Mirror that time mapping for the
            # optional GPT residual before addition.
            projected = F.interpolate(
                projected.transpose(1, 2),
                size=semantic.shape[1],
                mode="nearest",
            ).transpose(1, 2)
        if projected.shape != semantic.shape:
            raise ValueError(
                "IndexTTS semantic/GPT latent shape mismatch after alignment: "
                f"semantic={tuple(semantic.shape)} latent={tuple(projected.shape)}"
            )
        return semantic + projected

    def _build_batched_inputs(
        self,
        infos: list[dict[str, Any]],
        *,
        device: torch.device,
        model_dtype: torch.dtype,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        list[int],
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        list[int],
    ]:
        stop_token = self.config.gpt.get("stop_mel_token", 8193)
        mel_items: list[torch.Tensor] = []
        latent_items: list[torch.Tensor] = []
        code_lens: list[int] = []
        s_ref_items: list[torch.Tensor | None] = []
        ref_mel_items: list[torch.Tensor | None] = []
        style_items: list[torch.Tensor | None] = []

        for idx, info in enumerate(infos):
            mel = self._get_tensor(info, "mel_codes", device)
            latent = self._get_tensor(info, "latent", device, model_dtype) if self.use_gpt_latent else None
            if mel is None or (self.use_gpt_latent and latent is None):
                raise ValueError(
                    f"S2Mel batched input {idx} is missing mel_codes" + (" or latent" if self.use_gpt_latent else "")
                )

            mel = mel.to(device=device, dtype=torch.long).reshape(-1)
            if latent is not None:
                if latent.ndim == 3 and latent.shape[0] == 1:
                    latent = latent[0]
                elif latent.ndim != 2:
                    latent = latent.reshape(-1, latent.shape[-1])

            raw_len = info.get("code_lens")
            if isinstance(raw_len, torch.Tensor) and raw_len.numel() > 0:
                code_len = int(raw_len.reshape(-1)[0].item())
            elif raw_len is not None:
                code_len = int(raw_len[0] if isinstance(raw_len, list) else raw_len)
            else:
                stop_mask = (mel == stop_token).nonzero(as_tuple=False)
                code_len = int(stop_mask[0].item()) if stop_mask.numel() > 0 else int(mel.shape[0])
            code_len = max(0, min(code_len, int(mel.shape[0])))
            if latent is not None:
                if int(latent.shape[0]) != int(mel.shape[0]):
                    raise ValueError(
                        f"S2Mel batched input {idx} mel/latent length mismatch: "
                        f"mel={mel.shape[0]} latent={latent.shape[0]}"
                    )
            mel_items.append(mel[:code_len])
            if latent is not None:
                latent_items.append(latent[:code_len])
            code_lens.append(code_len)

            s_ref = self._get_tensor(info, "S_ref", device)
            if isinstance(s_ref, torch.Tensor) and s_ref.ndim == 3 and s_ref.shape[0] == 1:
                s_ref = s_ref[0]
            s_ref_items.append(s_ref)

            ref_mel = self._get_tensor(info, "ref_mel", device, model_dtype)
            if isinstance(ref_mel, torch.Tensor) and ref_mel.ndim == 3 and ref_mel.shape[0] == 1:
                ref_mel = ref_mel[0]
            ref_mel_items.append(ref_mel)

            style = self._get_tensor(info, "style", device, model_dtype)
            if isinstance(style, torch.Tensor) and style.ndim == 2 and style.shape[0] == 1:
                style = style[0]
            style_items.append(style)

        max_code_len = max(code_lens) if code_lens else 0
        # Padding reaches vq2emb before length masking, so it must be a valid
        # semantic-code index. Actual sequence lengths are still carried by
        # code_lens/target_lengths; stop_token (8193) is outside the codebook.
        mel_batch = torch.zeros((len(mel_items), max_code_len), dtype=torch.long, device=device)
        latent_batch: torch.Tensor | None = None
        if self.use_gpt_latent:
            latent_dim = latent_items[0].shape[-1]
            latent_batch = torch.zeros(
                len(latent_items),
                max_code_len,
                latent_dim,
                device=device,
                dtype=model_dtype,
            )
        for i, mel in enumerate(mel_items):
            mel_batch[i, : mel.shape[0]] = mel
            if latent_batch is not None:
                latent = latent_items[i]
                latent_batch[i, : latent.shape[0]] = latent.to(dtype=model_dtype)

        s_ref_batch = self._stack_optional_sequence(s_ref_items, device=device, dtype=model_dtype)
        ref_lengths = self._ref_mel_lengths(ref_mel_items)
        ref_mel_batch = self._stack_optional_ref_mel(ref_mel_items, device=device, dtype=model_dtype)
        style_batch = self._stack_optional_style(style_items, device=device, dtype=model_dtype)
        return (
            mel_batch,
            latent_batch,
            torch.tensor(code_lens, device=device, dtype=torch.long),
            code_lens,
            s_ref_batch,
            ref_mel_batch,
            style_batch,
            ref_lengths,
        )

    @staticmethod
    def _stack_optional_sequence(
        items: list[torch.Tensor | None],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not items or any(item is None for item in items):
            return None
        tensors = [item.to(device=device) for item in items if item is not None]
        max_len = max(int(t.shape[0]) for t in tensors)
        if tensors[0].ndim == 1:
            out = torch.zeros(len(tensors), max_len, device=device, dtype=tensors[0].dtype)
            for i, t in enumerate(tensors):
                out[i, : t.shape[0]] = t
            return out
        out = torch.zeros(len(tensors), max_len, tensors[0].shape[-1], device=device, dtype=dtype)
        for i, t in enumerate(tensors):
            out[i, : t.shape[0], :] = t.to(dtype=dtype)
        return out

    @staticmethod
    def _stack_optional_ref_mel(
        items: list[torch.Tensor | None],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not items or any(item is None for item in items):
            return None
        tensors = [item.to(device=device, dtype=dtype) for item in items if item is not None]
        max_len = max(int(t.shape[-1]) for t in tensors)
        out = torch.zeros(len(tensors), tensors[0].shape[-2], max_len, device=device, dtype=dtype)
        for i, t in enumerate(tensors):
            out[i, :, : t.shape[-1]] = t
        return out

    @staticmethod
    def _stack_optional_style(
        items: list[torch.Tensor | None],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not items or any(item is None for item in items):
            return None
        return torch.stack(
            [item.to(device=device, dtype=dtype).reshape(-1) for item in items if item is not None],
            dim=0,
        )

    @staticmethod
    def _ref_mel_lengths(items: list[torch.Tensor | None]) -> list[int]:
        """Return unpadded reference lengths without inspecting CUDA values."""
        if not items or any(item is None for item in items):
            return []
        return [int(item.shape[-1]) for item in items if item is not None]

    @staticmethod
    def _get_tensor(
        info: dict,
        key: str,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        """Extract tensor from additional_information, handling nested dicts."""
        val = info.get(key)
        if val is None:
            for sub_key in ["codes", "hidden_states", "meta"]:
                sub = info.get(sub_key)
                if isinstance(sub, dict) and key in sub:
                    val = sub[key]
                    break
        if val is None:
            return None
        if isinstance(val, torch.Tensor):
            return val.to(device=device, dtype=dtype) if dtype else val.to(device=device)
        if isinstance(val, list):
            if val and isinstance(val[0], torch.Tensor):
                return val[0].to(device=device, dtype=dtype) if dtype else val[0].to(device=device)
        return None

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights from s2mel.pth checkpoint.

        Bypasses vllm's default .pt iterator (same reason as talker: raw
        tensor .pt files in model dir). Loads s2mel.pth directly and
        flattens the nested ``state["net"]`` structure:

        - ``net["cfm"][key]`` → ``s2mel.models.cfm.{key}``
        - ``net["length_regulator"][key]`` → ``s2mel.models.length_regulator.{key}``
        - ``net["gpt_layer"][key]`` → ``s2mel.models.gpt_layer.{key}``
        """
        _ = weights

        ckpt_path = resolve_model_file(self.model_path, self.config.s2mel_checkpoint)
        if ckpt_path is None:
            raise FileNotFoundError(f"IndexTTS2 S2Mel checkpoint {self.config.s2mel_checkpoint!r} not found")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net = state["net"] if "net" in state else state

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        prefix_map = {
            "cfm.": "s2mel.models.cfm.",
            "length_regulator.": "s2mel.models.length_regulator.",
            "gpt_layer.": "s2mel.models.gpt_layer.",
        }

        # Flatten nested ModuleDict state: {module: {param: tensor}} → flat iter
        flat_items: Iterable[tuple[str, torch.Tensor]]
        if net and isinstance(next(iter(net.values())), dict):
            flat_items = (
                (f"{mod}.{param}", tensor) for mod, mod_state in net.items() for param, tensor in mod_state.items()
            )
        else:
            flat_items = net.items()

        for name, loaded_weight in flat_items:
            mapped_name = name
            for old_prefix, new_prefix in prefix_map.items():
                if name.startswith(old_prefix):
                    mapped_name = new_prefix + name[len(old_prefix) :]
                    break

            if mapped_name not in params_dict:
                logger.debug("Skipping unrecognized S2Mel weight: %s → %s", name, mapped_name)
                continue

            param = params_dict[mapped_name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(mapped_name)

        logger.info("Loaded %d weights for IndexTTS2S2MelDecoder", len(loaded_params))
        required_prefixes = [
            "s2mel.models.cfm.",
            "s2mel.models.length_regulator.",
        ]
        if self.use_gpt_latent:
            required_prefixes.append("s2mel.models.gpt_layer.")
        missing_prefixes = [
            prefix for prefix in required_prefixes if not any(name.startswith(prefix) for name in loaded_params)
        ]
        if missing_prefixes:
            raise RuntimeError(
                "IndexTTS2 S2Mel checkpoint did not load required parameter groups: " + ", ".join(missing_prefixes)
            )

        stripped = _strip_weight_norm(self.s2mel)
        if stripped:
            # The fold replaces weight_g/weight_v with a plain `weight`
            # parameter; register it as loaded so vLLM's initialization
            # check does not flag it as missing from the checkpoint.
            for name in stripped:
                loaded_params.add(f"s2mel.{name}")
            logger.info("Folded %d weight_norm parametrizations in S2Mel", len(stripped))

        # Keep the CFM ODE solver in float32 once after loading instead of
        # recursively re-casting the module on every request.
        cfm = self.s2mel.models["cfm"]
        cfm.float()
        precast_parameter_count = _precast_cfm_estimator_bf16(
            cfm.estimator,
            enabled=self.s2mel_dit_bf16,
        )
        if self.s2mel_dit_bf16:
            logger.info(
                "Pre-cast %d CFM estimator Linear/Conv1d parameters to bfloat16",
                precast_parameter_count,
            )
        cfm.estimator_autocast_dtype = torch.bfloat16 if self.s2mel_dit_bf16 else None

        self._warmup_external_models()
        return loaded_params

    def _configure_dit_runtime(self, device: torch.device) -> None:
        if self._dit_runtime_configured:
            return
        if self.s2mel_dit_torch_compile and self.s2mel_dit_cuda_graph:
            raise ValueError(
                "s2mel_dit_torch_compile and s2mel_dit_cuda_graph are mutually exclusive",
            )
        if self.s2mel_dit_torch_compile:
            if device.type == "cuda":
                self.s2mel.enable_torch_compile(
                    mode=self.s2mel_dit_torch_compile_mode,
                )
                logger.info(
                    "S2Mel DiT torch.compile enabled with mode=%s",
                    self.s2mel_dit_torch_compile_mode,
                )
            else:
                logger.info(
                    "S2Mel DiT torch.compile skipped on device type %s",
                    device.type,
                )
        self._dit_runtime_configured = True

    def _warmup_external_models(self) -> None:
        """Preload vocoder + semantic codec to eliminate first-request latency."""
        device = next((p.device for p in self.s2mel.parameters()), torch.device("cpu"))
        try:
            vocoder_name = self._get_resolved_vocoder_source()
            voc_dtype = torch.bfloat16 if (self.s2mel_vocoder_bf16 and device.type == "cuda") else torch.float32
            bigvgan = _load_bigvgan(vocoder_name, device, voc_dtype)
            load_semantic_codec(
                self.model_path,
                self.config.semantic_codec,
                device,
                codec_type=self.semantic_codec_type,
                checkpoint_name=getattr(
                    self.config,
                    "semantic_codec_checkpoint",
                    None,
                ),
            )
            if (self.s2mel_vocoder_cuda_graph or self.s2mel_vocoder_torch_compile) and device.type == "cuda":
                self._get_vocoder_runner(bigvgan, device, voc_dtype)
            logger.info("BigVGAN + semantic codec preloaded")
        except Exception as e:
            _raise_if_cuda_runtime_error(e)
            raise RuntimeError("Failed to preload required IndexTTS Stage 1 models") from e

    def _get_resolved_vocoder_source(self) -> str:
        if self._resolved_vocoder_source is None:
            vocoder_name = self.config.vocoder.get(
                "name",
                "nvidia/bigvgan_v2_22khz_80band_256x",
            )
            self._resolved_vocoder_source = _resolve_bigvgan_source(
                self.model_path,
                vocoder_name,
            )
        return self._resolved_vocoder_source

    def _vocode_mels(
        self,
        *,
        mels: list[torch.Tensor],
        vocode: Any,
        voc_dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        """Vocode each already-cropped request at its exact mel length."""
        wavs: list[torch.Tensor] = []
        for mel in mels:
            if mel.ndim == 2:
                mel_input = mel.unsqueeze(0)
            elif mel.ndim == 3 and mel.shape[0] == 1:
                mel_input = mel
            else:
                raise ValueError(f"IndexTTS BigVGAN expects one mel per request, got {tuple(mel.shape)}")
            wav = vocode(mel_input.to(voc_dtype)).float().squeeze(0).squeeze(0)
            wavs.append(torch.clamp(wav, -1.0, 1.0))
        return wavs

    def _get_vocoder_runner(
        self,
        bigvgan: nn.Module,
        device: torch.device,
        dtype: torch.dtype,
    ):
        """Return the selected exact-length BigVGAN execution path."""
        if self.s2mel_vocoder_torch_compile and self.s2mel_vocoder_cuda_graph:
            raise ValueError(
                "s2mel_vocoder_torch_compile and s2mel_vocoder_cuda_graph are mutually exclusive",
            )
        if self.s2mel_vocoder_cuda_graph:
            return self._get_vocoder_graph(bigvgan, device, dtype)
        if not self.s2mel_vocoder_torch_compile or device.type != "cuda":
            return bigvgan
        if self._compiled_vocoder is None:
            self._compiled_vocoder = torch.compile(
                bigvgan.forward,
                mode="default",
                fullgraph=False,
                dynamic=True,
            )
            logger.info(
                "BigVGAN dynamic torch.compile enabled with exact-length inputs",
            )
        return self._compiled_vocoder

    def _get_vocoder_graph(self, bigvgan: nn.Module, device: torch.device, dtype: torch.dtype):
        """Return the CUDA-graph vocoder wrapper, or the eager model when disabled.

        Warmup is lazy (first request) following the GLM-TTS DiT wrapper
        pattern; on warmup failure the wrapper is disabled and all
        subsequent calls fall back to the eager model.
        """
        if not self.s2mel_vocoder_cuda_graph or device.type != "cuda":
            return bigvgan
        if self._vocoder_graph is None:
            from vllm_omni.model_executor.models.indextts2.bigvgan_cuda_graph import (
                CUDAGraphBigVGANWrapper,
            )

            self._vocoder_graph = CUDAGraphBigVGANWrapper(
                bigvgan,
                capture_sizes=self.s2mel_vocoder_capture_sizes,
                compile_shapes=self.s2mel_vocoder_compile_shapes,
            )
            try:
                self._vocoder_graph.warmup(device, dtype)
            except Exception:
                logger.warning("Disabling BigVGAN CUDA graphs after warmup failure", exc_info=True)
                self._vocoder_graph.enabled = False
        return self._vocoder_graph

    @staticmethod
    def _set_dit_full_mask_fast_path(
        estimator: nn.Module,
        *,
        enabled: bool,
    ) -> None:
        """Select dense attention and physical WaveNet reflect boundaries."""
        runtime_estimator = getattr(estimator, "_orig_mod", estimator)
        for layer in runtime_estimator.transformer.layers:
            layer.attention._assume_full_mask = enabled
        if hasattr(runtime_estimator, "wavenet"):
            runtime_estimator.wavenet._assume_full_mask = enabled

        # A graph captured with the dense-attention branch must never replay
        # for a padded input. Keep its cache resident, but route this call
        # through eager execution until a later full-mask call re-enables it.
        graph_runner = getattr(runtime_estimator, "_cuda_graph_runner", None)
        if graph_runner is not None and not enabled:
            graph_runner.enabled = False

    def _enable_dit_cuda_graph(self, estimator: nn.Module) -> None:
        """Attach a per-shape CUDA graph runner to the DiT transformer core.

        Full-mask semantics are enabled independently by
        ``_set_dit_full_mask_fast_path`` so eager execution also avoids
        the per-layer ``torch.any(~mask)`` host synchronization.
        """
        if not self.s2mel_dit_cuda_graph:
            return
        graph_runner = getattr(estimator, "_cuda_graph_runner", None)
        if graph_runner is not None:
            graph_runner.enabled = True
            return
        from vllm_omni.model_executor.models.indextts2.dit_cuda_graph import CUDAGraphDiTRunner

        estimator._cuda_graph_runner = CUDAGraphDiTRunner(
            estimator.transformer,
            max_graphs=self.s2mel_dit_cuda_graph_max_graphs,
        )
        logger.info(
            "S2Mel DiT CUDA graph runner enabled (per-shape capture, LRU=%d)",
            self.s2mel_dit_cuda_graph_max_graphs,
        )
