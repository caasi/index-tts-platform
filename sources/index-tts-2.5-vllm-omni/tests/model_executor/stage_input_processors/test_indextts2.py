# Local inference extension: this file differs from the recorded upstream base; see DISTRIBUTION.md.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.stage_input_processors.indextts2 import (
    _strip_stop_token,
    talker2s2mel_async_chunk,
    talker2s2mel_full_payload,
    talker2s2mel_token_only,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


STOP_MEL_TOKEN = 8193
LATENT_DIM = 16


def _make_talker_output(
    *,
    mel_codes: torch.Tensor,
    latent: torch.Tensor,
    s_ref: torch.Tensor | None = None,
    ref_mel: torch.Tensor | None = None,
    style: torch.Tensor | None = None,
    finished: bool = True,
):
    meta = {}
    if s_ref is not None:
        meta["S_ref"] = s_ref
    if ref_mel is not None:
        meta["ref_mel"] = ref_mel
    if style is not None:
        meta["style"] = style

    mm = {
        "codes": {"mel": mel_codes},
        "hidden_states": {"latent": latent},
        "meta": meta,
    }
    return SimpleNamespace(
        finished=finished,
        outputs=[SimpleNamespace(multimodal_output=mm)],
    )


# ── _strip_stop_token ──


def test_strip_stop_token_basic():
    codes = torch.tensor([10, 20, 30, STOP_MEL_TOKEN, 99])
    latent = torch.randn(5, LATENT_DIM)

    c, lat, lens = _strip_stop_token(codes, latent)

    assert c.shape == (1, 3)
    assert lat.shape == (1, 3, LATENT_DIM)
    assert lens.tolist() == [3]
    assert (c[0] == torch.tensor([10, 20, 30])).all()


def test_strip_stop_token_no_stop():
    codes = torch.tensor([10, 20, 30])
    latent = torch.randn(3, LATENT_DIM)

    c, lat, lens = _strip_stop_token(codes, latent)

    assert c.shape == (1, 3)
    assert lens.tolist() == [3]


def test_strip_stop_token_at_start():
    codes = torch.tensor([STOP_MEL_TOKEN, 10, 20])
    latent = torch.randn(3, LATENT_DIM)

    c, lat, lens = _strip_stop_token(codes, latent)

    assert c.shape == (1, 0)
    assert lat.shape == (1, 0, LATENT_DIM)
    assert lens.tolist() == [0]


def test_strip_stop_token_batch_with_padding():
    codes = torch.tensor(
        [
            [10, 20, STOP_MEL_TOKEN, 0],
            [30, 40, 50, STOP_MEL_TOKEN],
        ]
    )
    latent = torch.randn(2, 4, LATENT_DIM)

    c, lat, lens = _strip_stop_token(codes, latent)

    assert c.shape == (2, 3)
    assert lat.shape == (2, 3, LATENT_DIM)
    assert lens.tolist() == [2, 3]
    assert c[0, 2].item() == 0  # padded with a valid semantic code


def test_strip_stop_token_all_stop():
    codes = torch.tensor([STOP_MEL_TOKEN])
    latent = torch.randn(1, LATENT_DIM)

    c, lat, lens = _strip_stop_token(codes, latent)

    assert lens.tolist() == [0]
    assert c.shape[1] == 0
    assert lat.shape[1] == 0


# ── full-payload connector path ──


def _conditioning_tensors():
    return {
        "use_gpt_latent": True,
        "S_ref": torch.randn(1, 3, LATENT_DIM),
        "ref_mel": torch.randn(1, 80, 5),
        "style": torch.randn(1, 4),
    }


def test_talker2s2mel_token_only_placeholder_finished_only():
    finished = _make_talker_output(mel_codes=torch.tensor([1]), latent=torch.randn(1, LATENT_DIM), finished=True)
    unfinished = _make_talker_output(mel_codes=torch.tensor([2]), latent=torch.randn(1, LATENT_DIM), finished=False)

    outputs = talker2s2mel_token_only([unfinished, finished])

    assert len(outputs) == 1
    assert outputs[0]["prompt_token_ids"] == [0]
    assert outputs[0]["additional_information"] is None
    assert outputs[0]["multi_modal_data"] is None


def test_talker2s2mel_full_payload_flat_keys_builds_s2mel_contract():
    cond = _conditioning_tensors()
    latent = torch.randn(3, LATENT_DIM)
    payload = {
        "codes.mel": torch.tensor([[10], [20], [30]]),
        "hidden_states.latent": latent,
        "meta.S_ref": cond["S_ref"],
        "meta.ref_mel": cond["ref_mel"],
        "meta.style": cond["style"],
        "meta.use_gpt_latent": True,
        "meta.duration_factor": 0.5,
    }

    result = talker2s2mel_full_payload(None, payload, SimpleNamespace(request_id="r-flat"))

    assert result is not None
    assert result["mel_codes"].shape == (1, 3)
    assert result["mel_codes"].tolist() == [[10, 20, 30]]
    assert result["latent"].shape == (1, 3, LATENT_DIM)
    assert result["code_lens"].tolist() == [3]
    assert result["S_ref"].device.type == "cpu"
    assert result["ref_mel"].device.type == "cpu"
    assert result["style"].device.type == "cpu"
    assert result["S_ref"].data_ptr() != cond["S_ref"].data_ptr()
    assert result["duration_factor"] == 0.5


def test_talker2s2mel_full_payload_defaults_missing_duration_factor_to_one():
    cond = _conditioning_tensors()
    payload = {
        "codes.mel": torch.tensor([[10], [20]]),
        "hidden_states.latent": torch.randn(2, LATENT_DIM),
        "meta.S_ref": cond["S_ref"],
        "meta.ref_mel": cond["ref_mel"],
        "meta.style": cond["style"],
        "meta.use_gpt_latent": True,
    }

    result = talker2s2mel_full_payload(None, payload, SimpleNamespace(request_id="r-default-duration"))

    assert result is not None
    assert result["duration_factor"] == 1.0


def test_talker2s2mel_full_payload_preserves_explicit_request_seed():
    cond = _conditioning_tensors()
    payload = {
        "codes.mel": torch.tensor([[10], [20]]),
        "hidden_states.latent": torch.randn(2, LATENT_DIM),
        "meta.S_ref": cond["S_ref"],
        "meta.ref_mel": cond["ref_mel"],
        "meta.style": cond["style"],
        "meta.use_gpt_latent": True,
    }
    request = SimpleNamespace(
        request_id="r-seeded",
        sampling_params=SimpleNamespace(seed=0),
    )

    result = talker2s2mel_full_payload(None, payload, request)

    assert result is not None
    assert result["seed"] == 0


def test_talker2s2mel_full_payload_nested_fallback_input():
    cond = _conditioning_tensors()
    payload = {
        "codes": {"mel": torch.tensor([[4], [5]])},
        "hidden_states": {"latent": torch.randn(2, LATENT_DIM)},
        "meta": cond,
    }

    result = talker2s2mel_full_payload(None, payload, SimpleNamespace(request_id="r-nested"))

    assert result is not None
    assert result["mel_codes"].tolist() == [[4, 5]]
    assert result["latent"].shape == (1, 2, LATENT_DIM)


def test_talker2s2mel_full_payload_normalizes_one_by_t_mel_row():
    cond = _conditioning_tensors()
    payload = {
        "codes.mel": torch.tensor([[7, 8, 9]]),
        "hidden_states.latent": torch.randn(3, LATENT_DIM),
        "meta": cond,
    }

    result = talker2s2mel_full_payload(None, payload, SimpleNamespace(request_id="r-row"))

    assert result is not None
    assert result["mel_codes"].tolist() == [[7, 8, 9]]


def test_talker2s2mel_full_payload_trims_stop_token_and_matching_latent():
    cond = _conditioning_tensors()
    latent = torch.arange(4 * LATENT_DIM, dtype=torch.float32).reshape(4, LATENT_DIM)
    payload = {
        "codes.mel": torch.tensor([[1], [2], [STOP_MEL_TOKEN], [99]]),
        "hidden_states.latent": latent,
        "meta": cond,
    }

    result = talker2s2mel_full_payload(None, payload, SimpleNamespace(request_id="r-stop"))

    assert result is not None
    assert result["mel_codes"].tolist() == [[1, 2]]
    assert result["latent"].shape == (1, 2, LATENT_DIM)
    assert result["latent"][0, 0].tolist() == latent[0].tolist()
    assert result["latent"][0, 1].tolist() == latent[1].tolist()
    assert result["code_lens"].tolist() == [2]


def test_talker2s2mel_full_payload_rejects_mel_latent_length_mismatch():
    cond = _conditioning_tensors()
    payload = {
        "codes.mel": torch.tensor([[1], [2], [3], [4]]),
        "hidden_states.latent": torch.randn(2, LATENT_DIM),
        "meta": cond,
    }

    with pytest.raises(ValueError, match="mel/latent length mismatch"):
        talker2s2mel_full_payload(None, payload, SimpleNamespace(request_id="r-crop"))


def test_talker2s2mel_full_payload_v25_code_only_does_not_invent_latent():
    cond = _conditioning_tensors()
    payload = {
        "meta.use_gpt_latent": False,
        "meta.S_ref": cond["S_ref"],
        "meta.ref_mel": cond["ref_mel"],
        "meta.style": cond["style"],
    }

    request = SimpleNamespace(
        request_id="r-v25",
        output_token_ids=[3, 4, STOP_MEL_TOKEN],
    )
    result = talker2s2mel_full_payload(None, payload, request)

    assert result is not None
    assert result["mel_codes"].tolist() == [[3, 4]]
    assert result["code_lens"].tolist() == [2]
    assert result["use_gpt_latent"] is False
    assert "latent" not in result


def test_talker2s2mel_full_payload_latent_mode_rejects_missing_latent():
    payload = {
        "codes.mel": torch.tensor([[3], [4], [STOP_MEL_TOKEN]]),
        "meta.use_gpt_latent": True,
    }

    with pytest.raises(ValueError, match="missing hidden_states.latent"):
        talker2s2mel_full_payload(None, payload, SimpleNamespace(request_id="r-latent"))


def test_talker2s2mel_full_payload_missing_required_fields_raises():
    with pytest.raises(ValueError, match="missing meta.use_gpt_latent"):
        talker2s2mel_full_payload(None, {"hidden_states.latent": torch.randn(1, LATENT_DIM)}, None)
    with pytest.raises(ValueError, match="missing meta.use_gpt_latent"):
        talker2s2mel_full_payload(None, {"codes.mel": torch.tensor([[1]])}, None)


# ── async-chunk streaming path ──


class _StreamingRequest:
    def __init__(self, request_id: str = "stream-1", seed: int | None = 42):
        self.external_req_id = request_id
        self.output_token_ids: list[int] = []
        self.sampling_params = SimpleNamespace(seed=seed)
        self.finished = False

    def is_finished(self) -> bool:
        return self.finished


def _stream_transfer(
    chunk_tokens: int = 20,
    first_chunk_tokens: int | None = None,
) -> SimpleNamespace:
    extra = {"semantic_chunk_tokens": chunk_tokens}
    if first_chunk_tokens is not None:
        extra["semantic_first_chunk_tokens"] = first_chunk_tokens
    return SimpleNamespace(connector=SimpleNamespace(config={"extra": extra}))


def _stream_conditioning_payload() -> dict:
    return {
        "meta": {
            "S_ref": torch.randn(1, 3, LATENT_DIM),
            "ref_mel": torch.randn(1, 80, 5),
            "style": torch.randn(1, 4),
            "duration_factor": 0.8,
            "use_gpt_latent": False,
        }
    }


def _stream_codes(payload) -> list[int]:
    assert payload.codes is not None
    assert payload.codes.audio is not None
    assert payload.codes.audio.ndim == 2
    assert payload.codes.audio.shape[0] == 1
    return payload.codes.audio[0].tolist()


def test_talker2s2mel_async_chunk_emits_cumulative_prefixes():
    transfer = _stream_transfer(chunk_tokens=20)
    request = _StreamingRequest()
    payloads = []

    for token in range(45):
        request.output_token_ids.append(token)
        payload = talker2s2mel_async_chunk(
            transfer,
            _stream_conditioning_payload() if token == 0 else None,
            request,
        )
        if payload is not None:
            payloads.append(payload)

    assert len(payloads) == 2
    assert tuple(payloads[0].codes.audio.shape) == (1, 20)
    assert _stream_codes(payloads[0]) == list(range(20))
    assert payloads[0].meta.left_context_size == 0
    assert _stream_codes(payloads[1]) == list(range(40))
    assert payloads[1].meta.left_context_size == 20
    assert not bool(payloads[1].meta.stream_finished.item())


def test_talker2s2mel_async_chunk_uses_small_first_chunk_then_larger_chunks():
    transfer = _stream_transfer(chunk_tokens=80, first_chunk_tokens=20)
    request = _StreamingRequest()
    payloads = []

    for token in range(181):
        request.output_token_ids.append(token)
        payload = talker2s2mel_async_chunk(
            transfer,
            _stream_conditioning_payload() if token == 0 else None,
            request,
        )
        if payload is not None:
            payloads.append(payload)

    assert [_stream_codes(payload)[-1] for payload in payloads] == [19, 99, 179]
    assert [payload.meta.left_context_size for payload in payloads] == [0, 20, 100]


def test_talker2s2mel_async_chunk_derives_one_stable_seed_per_request():
    transfer = _stream_transfer(chunk_tokens=20)
    request = _StreamingRequest(request_id="stream-unseeded", seed=None)
    payloads = []

    for token in range(40):
        request.output_token_ids.append(token)
        payload = talker2s2mel_async_chunk(
            transfer,
            _stream_conditioning_payload() if token == 0 else None,
            request,
        )
        if payload is not None:
            payloads.append(payload)

    assert len(payloads) == 2
    seeds = [payload.kv_metadata["indextts2"]["seed"] for payload in payloads]
    assert isinstance(seeds[0], int)
    assert seeds[0] == seeds[1]
    assert seeds[0] >= 0


def test_talker2s2mel_async_chunk_final_flushes_tail_and_stop_token():
    transfer = _stream_transfer(chunk_tokens=20)
    request = _StreamingRequest()
    conditioning = _stream_conditioning_payload()

    for token in range(25):
        request.output_token_ids.append(token)
        talker2s2mel_async_chunk(
            transfer,
            conditioning if token == 0 else None,
            request,
        )

    request.output_token_ids.append(STOP_MEL_TOKEN)
    request.finished = True
    final_payload = talker2s2mel_async_chunk(
        transfer,
        None,
        request,
        is_finished=True,
    )

    assert final_payload is not None
    assert _stream_codes(final_payload) == list(range(25))
    assert final_payload.meta.left_context_size == 20
    assert bool(final_payload.meta.stream_finished.item())
    assert final_payload.kv_metadata["indextts2"]["duration_factor"] == 0.8
    assert final_payload.kv_metadata["indextts2"]["seed"] == 42
    assert (
        talker2s2mel_async_chunk(
            transfer,
            None,
            request,
            is_finished=True,
        )
        is None
    )


def test_talker2s2mel_async_chunk_exact_boundary_emits_terminal_only_marker():
    transfer = _stream_transfer(chunk_tokens=20)
    request = _StreamingRequest(request_id="stream-boundary")
    conditioning = _stream_conditioning_payload()

    emitted_payload = None
    for token in range(20):
        request.output_token_ids.append(token)
        emitted_payload = talker2s2mel_async_chunk(
            transfer,
            conditioning if token == 0 else None,
            request,
        )

    assert emitted_payload is not None
    assert _stream_codes(emitted_payload) == list(range(20))
    assert emitted_payload.kv_metadata is not None

    request.output_token_ids.append(STOP_MEL_TOKEN)
    request.finished = True
    terminal = talker2s2mel_async_chunk(
        transfer,
        None,
        request,
        is_finished=True,
    )

    assert terminal is not None
    assert terminal.codes is not None
    assert terminal.codes.audio is not None
    assert tuple(terminal.codes.audio.shape) == (1, 0)
    assert terminal.codes.audio.numel() == 0
    assert bool(terminal.meta.finished.item())
    assert bool(terminal.meta.stream_finished.item())
    assert terminal.meta.req_id == ["stream-boundary"]
    assert terminal.meta.left_context_size == 20
    assert terminal.kv_metadata is None
    assert (
        talker2s2mel_async_chunk(
            transfer,
            None,
            request,
            is_finished=True,
        )
        is None
    )


def test_talker2s2mel_async_chunk_rejects_invalid_first_chunk_size():
    transfer = _stream_transfer(chunk_tokens=3)
    request = _StreamingRequest()
    request.output_token_ids = list(range(20))

    with pytest.raises(ValueError, match="semantic_first_chunk_tokens"):
        talker2s2mel_async_chunk(
            transfer,
            _stream_conditioning_payload(),
            request,
        )


def test_talker2s2mel_async_chunk_rejects_invalid_steady_chunk_size():
    transfer = _stream_transfer(chunk_tokens=3, first_chunk_tokens=20)
    request = _StreamingRequest()
    request.output_token_ids = list(range(23))
    talker2s2mel_async_chunk(
        transfer,
        _stream_conditioning_payload(),
        request,
    )

    with pytest.raises(ValueError, match="semantic_chunk_tokens"):
        talker2s2mel_async_chunk(
            transfer,
            None,
            request,
        )
