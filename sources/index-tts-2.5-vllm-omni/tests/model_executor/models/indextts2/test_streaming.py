# Local inference extension: this file differs from the recorded upstream base; see DISTRIBUTION.md.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_omni.model_executor.models.indextts2.indextts2_s2mel_decoder import (
    IndexTTS2S2MelDecoder,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _streaming_decoder(overlap_frames: int = 2, hop_length: int = 10) -> IndexTTS2S2MelDecoder:
    decoder = IndexTTS2S2MelDecoder.__new__(IndexTTS2S2MelDecoder)
    torch.nn.Module.__init__(decoder)
    decoder.streaming_overlap_mel_frames = overlap_frames
    decoder.streaming_crossfade_mel_frames = 1
    decoder.streaming_hop_length = hop_length
    decoder.streaming_decode_mode = "cumulative_exact"
    decoder.streaming_cfm_context_frames = 4
    decoder.streaming_cfm_redo_frames = max(2, overlap_frames)
    decoder.streaming_vocoder_margin_frames = 3
    decoder._stream_audio_state = {}
    decoder._stream_decode_state = {}
    decoder._stream_forward_count = 0
    # The tests above the fade tests check slicing alone; the fade tests set this.
    decoder.tail_fade_ms = 0.0
    return decoder


def _stream_info(request_id: str, *, finished: bool = False) -> dict:
    return {
        "req_id": [request_id],
        "stream_finished": torch.tensor(finished, dtype=torch.bool),
    }


def test_normalize_streaming_info_maps_connector_payload_to_s2mel_contract():
    mel_codes = torch.tensor([1, 2, 3])
    s_ref = torch.randn(1, 3, 4)
    ref_mel = torch.randn(1, 80, 5)
    style = torch.randn(1, 4)
    info = {
        "codes": {"audio": mel_codes},
        "meta": {"req_id": ["req-1"], "stream_finished": torch.tensor(False)},
        "kv_metadata": {
            "indextts2": {
                "S_ref": s_ref,
                "ref_mel": ref_mel,
                "style": style,
                "duration_factor": 0.8,
                "use_gpt_latent": False,
                "seed": 42,
            }
        },
    }

    normalized = IndexTTS2S2MelDecoder._normalize_streaming_info(info)

    assert normalized["mel_codes"] is mel_codes
    assert normalized["S_ref"] is s_ref
    assert normalized["ref_mel"] is ref_mel
    assert normalized["style"] is style
    assert normalized["duration_factor"] == 0.8
    assert normalized["use_gpt_latent"] is False
    assert normalized["seed"] == 42
    assert normalized["req_id"] == ["req-1"]


def test_slice_streaming_wavs_commits_stable_prefix_and_flushes_final_tail():
    decoder = _streaming_decoder(overlap_frames=2, hop_length=10)

    first = decoder._slice_streaming_wavs(
        [torch.linspace(-1.0, 1.0, 100)],
        [_stream_info("req-1")],
    )[0]
    second = decoder._slice_streaming_wavs(
        [torch.linspace(-1.0, 1.0, 160)],
        [_stream_info("req-1")],
    )[0]
    final = decoder._slice_streaming_wavs(
        [torch.linspace(-1.0, 1.0, 180)],
        [_stream_info("req-1", finished=True)],
    )[0]

    assert first.numel() == 80
    assert second.numel() == 60
    assert final.numel() == 40
    assert first.numel() + second.numel() + final.numel() == 180
    assert "req-1" not in decoder._stream_audio_state


def test_slice_streaming_wavs_keeps_old_overlap_until_short_transition():
    decoder = _streaming_decoder(overlap_frames=2, hop_length=10)
    first_waveform = torch.arange(100, dtype=torch.float32)
    decoder._slice_streaming_wavs(
        [first_waveform],
        [_stream_info("req-short-crossfade")],
    )
    second_waveform = torch.arange(160, dtype=torch.float32) + 1000.0

    second = decoder._slice_streaming_wavs(
        [second_waveform],
        [_stream_info("req-short-crossfade")],
    )[0]

    # Samples 80..89 come only from the old held-back tail. The old and new
    # versions are mixed only over samples 90..99 (one mel frame).
    assert torch.equal(second[:10], first_waveform[80:90])
    phase = torch.linspace(0.0, torch.pi / 2, 10)
    expected_transition = first_waveform[90:100] * torch.cos(phase) + second_waveform[90:100] * torch.sin(phase)
    assert torch.allclose(second[10:20], expected_transition)
    assert torch.equal(second[20:], second_waveform[100:140])


def test_bounded_window_config_validation_rejects_crossfade_larger_than_overlap():
    decoder = _streaming_decoder(overlap_frames=2)
    decoder.streaming_decode_mode = "bounded_window_fast"
    decoder.streaming_crossfade_mel_frames = 3

    with pytest.raises(ValueError, match="crossfade_mel_frames"):
        decoder._validate_streaming_decode_config()


def test_slice_streaming_wavs_leaves_nonstreaming_output_untouched():
    decoder = _streaming_decoder()
    waveform = torch.randn(123)

    output = decoder._slice_streaming_wavs([waveform], [{}])[0]

    assert output is waveform


def test_slice_streaming_wavs_rejects_batch_mismatch():
    decoder = _streaming_decoder()

    with pytest.raises(RuntimeError, match="waveform/request batch mismatch"):
        decoder._slice_streaming_wavs([torch.randn(100)], [])


def test_slice_streaming_wavs_rejects_missing_stream_request_id():
    decoder = _streaming_decoder()

    with pytest.raises(ValueError, match="missing a non-empty req_id"):
        decoder._slice_streaming_wavs(
            [torch.randn(100)],
            [{"stream_finished": torch.tensor(False)}],
        )


def test_slice_streaming_wavs_rejects_cumulative_waveform_shrink():
    decoder = _streaming_decoder(overlap_frames=2, hop_length=10)
    decoder._slice_streaming_wavs(
        [torch.randn(100)],
        [_stream_info("req-shrink")],
    )

    with pytest.raises(RuntimeError, match="cumulative waveform shrank"):
        decoder._slice_streaming_wavs(
            [torch.randn(60)],
            [_stream_info("req-shrink")],
        )


def test_slice_streaming_wavs_does_not_evict_a_live_idle_request_by_forward_count():
    decoder = _streaming_decoder(overlap_frames=2, hop_length=10)
    decoder._slice_streaming_wavs(
        [torch.randn(100)],
        [_stream_info("req-idle")],
    )

    for index in range(80):
        decoder._slice_streaming_wavs(
            [torch.randn(100 + index)],
            [_stream_info("req-busy")],
        )

    assert "req-idle" in decoder._stream_audio_state


def test_on_requests_finished_cleans_only_completed_or_aborted_streams():
    decoder = _streaming_decoder()
    decoder._stream_audio_state = {
        "req-done": {"tail": torch.randn(20)},
        "req-live": {"tail": torch.randn(20)},
    }
    decoder._stream_decode_state = {
        "req-done": {"mel": torch.randn(80, 10)},
        "req-live": {"mel": torch.randn(80, 10)},
    }

    decoder.on_requests_finished({"req-done", "req-unknown"})

    assert "req-done" not in decoder._stream_audio_state
    assert "req-live" in decoder._stream_audio_state
    assert "req-done" not in decoder._stream_decode_state
    assert "req-live" in decoder._stream_decode_state


def test_empty_final_marker_flushes_cached_tail_without_running_s2mel():
    decoder = _streaming_decoder(overlap_frames=2, hop_length=10)
    waveform = torch.linspace(-1.0, 1.0, 100)
    decoder._stream_decode_state["req-terminal"] = {
        "mel": torch.randn(80, 10),
        "wav": waveform.clone(),
        "samples_per_frame": 10,
    }
    stable = decoder._slice_streaming_wavs(
        [waveform],
        [_stream_info("req-terminal")],
    )[0]
    expected_tail = waveform[stable.numel() :]

    output = decoder.forward(
        input_ids=torch.empty(0, dtype=torch.long),
        model_intermediate_buffer=[
            {
                "codes": {"audio": torch.empty((1, 0), dtype=torch.long)},
                "meta": {
                    "req_id": ["req-terminal"],
                    "stream_finished": torch.tensor(True),
                },
            }
        ],
    )

    assert torch.equal(output.multimodal_outputs["audio"], expected_tail)
    assert output.multimodal_outputs["sr"].item() == 22050
    assert "req-terminal" not in decoder._stream_audio_state
    assert "req-terminal" not in decoder._stream_decode_state


def test_empty_final_marker_requires_existing_request_tail():
    decoder = _streaming_decoder()

    with pytest.raises(RuntimeError, match="no cached waveform tail"):
        decoder.forward(
            input_ids=torch.empty(0, dtype=torch.long),
            model_intermediate_buffer=[
                {
                    "codes": {"audio": torch.empty((1, 0), dtype=torch.long)},
                    "meta": {
                        "req_id": ["req-missing"],
                        "stream_finished": torch.tensor(True),
                    },
                }
            ],
        )


def test_bounded_window_config_validation_rejects_unknown_mode():
    decoder = _streaming_decoder()
    decoder.streaming_decode_mode = "mystery"

    with pytest.raises(ValueError, match="streaming_decode_mode"):
        decoder._validate_streaming_decode_config()


def test_bounded_window_config_validation_requires_redo_to_cover_overlap():
    decoder = _streaming_decoder(overlap_frames=8)
    decoder.streaming_decode_mode = "bounded_window_fast"
    decoder.streaming_cfm_redo_frames = 7

    with pytest.raises(ValueError, match="must be at least"):
        decoder._validate_streaming_decode_config()


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("streaming_cfm_context_frames", -1, "context_frames"),
        ("streaming_vocoder_margin_frames", -1, "margin_frames"),
        ("streaming_hop_length", 0, "hop_length"),
    ],
)
def test_bounded_window_config_validation_rejects_negative_frames(
    attribute: str,
    value: int,
    message: str,
):
    decoder = _streaming_decoder()
    decoder.streaming_decode_mode = "bounded_window_fast"
    setattr(decoder, attribute, value)

    with pytest.raises(ValueError, match=message):
        decoder._validate_streaming_decode_config()


def test_cumulative_exact_ignores_unused_bounded_window_parameters():
    decoder = _streaming_decoder(overlap_frames=8)
    decoder.streaming_decode_mode = "cumulative_exact"
    decoder.streaming_cfm_context_frames = -1
    decoder.streaming_cfm_redo_frames = 0
    decoder.streaming_vocoder_margin_frames = -1

    decoder._validate_streaming_decode_config()


def test_bounded_window_plan_redoes_tail_and_caps_left_context():
    decoder = _streaming_decoder()
    decoder.streaming_cfm_context_frames = 4
    decoder.streaming_cfm_redo_frames = 2

    plan = decoder._plan_bounded_window(
        request_id="req-plan",
        cached_frames=10,
        total_frames=14,
        reference_frames=5,
    )

    assert plan.keep_frames == 8
    assert plan.window_start == 4
    assert plan.context_frames == 4
    assert plan.generated_frames == 6


@pytest.mark.parametrize(
    ("cached_frames", "total_frames", "keep_frames", "window_start"),
    [
        (0, 40, 0, 0),
        (10, 50, 0, 0),
        (300, 300, 284, 156),
        (300, 340, 284, 156),
    ],
)
def test_bounded_window_plan_covers_first_short_final_and_long_prefixes(
    cached_frames: int,
    total_frames: int,
    keep_frames: int,
    window_start: int,
):
    decoder = _streaming_decoder(overlap_frames=8)
    decoder.streaming_cfm_context_frames = 128
    decoder.streaming_cfm_redo_frames = 16

    plan = decoder._plan_bounded_window(
        request_id="req-plan",
        cached_frames=cached_frames,
        total_frames=total_frames,
        reference_frames=600,
    )

    assert plan.keep_frames == keep_frames
    assert plan.window_start == window_start
    assert plan.generated_frames == total_frames - keep_frames


def test_bounded_window_plan_rejects_cumulative_length_shrink():
    decoder = _streaming_decoder()

    with pytest.raises(RuntimeError, match="cumulative mel length shrank"):
        decoder._plan_bounded_window(
            request_id="req-shrink",
            cached_frames=10,
            total_frames=9,
            reference_frames=5,
        )


def test_prepare_bounded_window_inputs_packs_ragged_rows_and_marks_fast_row():
    decoder = _streaming_decoder()
    decoder.streaming_decode_mode = "bounded_window_fast"
    decoder._stream_decode_state["req-fast"] = {
        "mel": 3000.0 + torch.arange(2 * 10).reshape(2, 10),
        "wav": torch.zeros(40),
        "samples_per_frame": 4,
        "seed": None,
        "duration_factor": 1.0,
        "reference_frames": 5,
        "mel_channels": 2,
    }
    cond = torch.arange(2 * 14 * 3, dtype=torch.float32).reshape(2, 14, 3)
    prompt = 1000.0 + torch.arange(2 * 6 * 3, dtype=torch.float32).reshape(2, 6, 3)
    ref_mel = 2000.0 + torch.arange(2 * 2 * 6, dtype=torch.float32).reshape(2, 2, 6)

    (
        packed_cond,
        packed_prompt,
        packed_ref_mel,
        target_lengths,
        ref_lengths,
        plans,
    ) = decoder._prepare_bounded_window_cfm_inputs(
        cond=cond,
        prompt_condition=prompt,
        ref_mel=ref_mel,
        target_lengths=[14, 9],
        ref_lengths=[5, 6],
        request_infos=[_stream_info("req-fast"), {}],
    )

    assert packed_cond.shape == (2, 9, 3)
    assert packed_prompt is not None
    assert packed_prompt.shape == (2, 9, 3)
    assert packed_ref_mel.shape == (2, 2, 9)
    assert target_lengths == [6, 9]
    assert ref_lengths == [9, 6]
    assert plans[0] is not None
    assert plans[0].request_id == "req-fast"
    assert plans[1] is None
    assert torch.equal(packed_cond[0, :6], cond[0, 8:14])
    assert torch.count_nonzero(packed_cond[0, 6:]) == 0
    assert torch.equal(packed_cond[1], cond[1, :9])
    # The complete five-frame speaker reference remains first; cached speech
    # context is appended instead of replacing or truncating it.
    assert torch.equal(packed_prompt[0, :5], prompt[0, :5])
    assert torch.equal(packed_prompt[0, 5:9], cond[0, 4:8])
    assert torch.equal(packed_ref_mel[0, :, :5], ref_mel[0, :, :5])
    assert torch.equal(
        packed_ref_mel[0, :, 5:9],
        decoder._stream_decode_state["req-fast"]["mel"][:, 4:8],
    )
    assert torch.equal(packed_prompt[1, :6], prompt[1, :6])


@pytest.mark.parametrize(
    ("decode_mode", "request_info"),
    [
        ("cumulative_exact", _stream_info("req-exact")),
        ("bounded_window_fast", {}),
    ],
)
def test_prepare_bounded_window_inputs_preserves_exact_and_nonstreaming_paths(
    decode_mode: str,
    request_info: dict,
):
    decoder = _streaming_decoder()
    decoder.streaming_decode_mode = decode_mode
    cond = torch.randn(1, 8, 3)
    prompt = torch.randn(1, 5, 3)
    ref_mel = torch.randn(1, 2, 5)
    target_lengths = [8]
    ref_lengths = [5]

    result = decoder._prepare_bounded_window_cfm_inputs(
        cond=cond,
        prompt_condition=prompt,
        ref_mel=ref_mel,
        target_lengths=target_lengths,
        ref_lengths=ref_lengths,
        request_infos=[request_info],
    )

    assert result[0] is cond
    assert result[1] is prompt
    assert result[2] is ref_mel
    assert result[3] is target_lengths
    assert result[4] is ref_lengths
    assert result[5] == [None]


def test_rebuild_bounded_window_mel_keeps_prefix_and_replaces_redo_tail():
    decoder = _streaming_decoder()
    cached = torch.arange(2 * 10, dtype=torch.float32).reshape(2, 10)
    decoder._stream_decode_state["req-rebuild"] = {"mel": cached.clone()}
    plan = decoder._plan_bounded_window(
        request_id="req-rebuild",
        cached_frames=10,
        total_frames=14,
        reference_frames=5,
    )
    generated = torch.full((2, 6), 0.25)

    rebuilt = decoder._rebuild_bounded_window_mels(
        generated_mels=[generated],
        plans=[plan],
    )[0]

    assert rebuilt.shape == (2, 14)
    assert torch.equal(rebuilt[:, :8], cached[:, :8])
    assert torch.equal(rebuilt[:, 8:], generated)
    assert torch.equal(decoder._stream_decode_state["req-rebuild"]["mel"], cached)


def test_bounded_window_vocoder_reuses_waveform_prefix_and_vocodes_suffix():
    decoder = _streaming_decoder()
    decoder.streaming_hop_length = 4
    cached_wav = torch.full((40,), 0.25)
    decoder._stream_decode_state["req-vocode"] = {
        "mel": torch.zeros(2, 10),
        "wav": cached_wav,
        "samples_per_frame": 4,
    }
    plan = decoder._plan_bounded_window(
        request_id="req-vocode",
        cached_frames=10,
        total_frames=14,
        reference_frames=5,
    )
    mel = torch.linspace(-0.5, 0.5, 28).reshape(2, 14)
    vocoded_frames = []

    def vocode(mel_input: torch.Tensor) -> torch.Tensor:
        vocoded_frames.append(int(mel_input.shape[-1]))
        return mel_input[:, :1].repeat_interleave(4, dim=-1)

    wavs, pending = decoder._vocode_bounded_window_mels(
        mels=[mel],
        plans=[plan],
        vocode=vocode,
        voc_dtype=torch.float32,
    )

    assert vocoded_frames == [9]
    assert wavs[0].shape == (56,)
    assert torch.equal(wavs[0][:32], cached_wav[:32])
    assert pending["req-vocode"]["samples_per_frame"] == 4
    assert torch.equal(pending["req-vocode"]["mel"], mel)
    # State is staged, not mutated before the caller commits the full round.
    assert decoder._stream_decode_state["req-vocode"]["wav"] is cached_wav


def test_bounded_window_vocoder_falls_back_when_segment_ratio_changes():
    decoder = _streaming_decoder()
    decoder.streaming_hop_length = 4
    decoder._stream_decode_state["req-fallback"] = {
        "mel": torch.zeros(2, 10),
        "wav": torch.zeros(40),
        "samples_per_frame": 4,
    }
    plan = decoder._plan_bounded_window(
        request_id="req-fallback",
        cached_frames=10,
        total_frames=14,
        reference_frames=5,
    )
    mel = torch.linspace(-0.5, 0.5, 28).reshape(2, 14)
    vocoded_frames = []

    def changed_ratio_vocoder(mel_input: torch.Tensor) -> torch.Tensor:
        vocoded_frames.append(int(mel_input.shape[-1]))
        factor = 3 if len(vocoded_frames) == 1 else 4
        return mel_input[:, :1].repeat_interleave(factor, dim=-1)

    wavs, pending = decoder._vocode_bounded_window_mels(
        mels=[mel],
        plans=[plan],
        vocode=changed_ratio_vocoder,
        voc_dtype=torch.float32,
    )

    assert vocoded_frames == [9, 14]
    assert wavs[0].shape == (56,)
    assert pending["req-fallback"]["samples_per_frame"] == 4


def test_bounded_window_vocoder_failure_does_not_commit_partial_state():
    decoder = _streaming_decoder()
    decoder.streaming_hop_length = 4
    previous = {
        "mel": torch.zeros(2, 10),
        "wav": torch.zeros(40),
        "samples_per_frame": 4,
    }
    decoder._stream_decode_state["req-fail"] = previous
    plan = decoder._plan_bounded_window(
        request_id="req-fail",
        cached_frames=10,
        total_frames=14,
        reference_frames=5,
    )

    def failing_vocoder(_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("vocoder failed")

    with pytest.raises(RuntimeError, match="vocoder failed"):
        decoder._vocode_bounded_window_mels(
            mels=[torch.zeros(2, 14)],
            plans=[plan],
            vocode=failing_vocoder,
            voc_dtype=torch.float32,
        )

    assert decoder._stream_decode_state["req-fail"] is previous


def test_commit_bounded_window_states_cleans_final_and_isolates_live_request():
    decoder = _streaming_decoder()
    decoder._stream_decode_state = {
        "req-final": {"mel": torch.full((2, 3), -1.0)},
        "req-live": {"mel": torch.full((2, 3), -2.0)},
        "req-other": {"mel": torch.full((2, 3), -3.0)},
    }
    final_state = {"mel": torch.ones(2, 4), "wav": torch.ones(8)}
    live_state = {"mel": torch.full((2, 5), 2.0), "wav": torch.ones(10)}

    decoder._commit_bounded_window_states(
        pending_states={
            "req-final": final_state,
            "req-live": live_state,
        },
        request_infos=[
            _stream_info("req-final", finished=True),
            _stream_info("req-live"),
        ],
    )

    assert "req-final" not in decoder._stream_decode_state
    assert decoder._stream_decode_state["req-live"] is live_state
    assert torch.equal(
        decoder._stream_decode_state["req-other"]["mel"],
        torch.full((2, 3), -3.0),
    )


# The stop token can be sampled early, so a request can end while its last
# sample is far from zero (index-tts/index-tts#633). Each request's last audio
# gets a short fade-out; audio in the middle of a request must not change.
FADE_SAMPLES = 8


def _fading_decoder() -> IndexTTS2S2MelDecoder:
    decoder = _streaming_decoder(overlap_frames=2, hop_length=10)
    decoder.tail_fade_ms = 1000.0 * FADE_SAMPLES / 22050
    return decoder


def _stream(decoder: IndexTTS2S2MelDecoder, request_id: str) -> list[torch.Tensor]:
    full = torch.full((180,), 0.8)
    first = decoder._slice_streaming_wavs([full[:100].clone()], [_stream_info(request_id)])[0]
    final = decoder._slice_streaming_wavs([full.clone()], [_stream_info(request_id, finished=True)])[0]
    return [first, final]


def test_final_stream_chunk_fades_to_zero_and_keeps_earlier_audio():
    plain_first, plain_final = _stream(_streaming_decoder(overlap_frames=2, hop_length=10), "req-plain")
    first, final = _stream(_fading_decoder(), "req-fade")

    assert torch.equal(first, plain_first)
    assert final.numel() == plain_final.numel() == 100
    assert final[-1].abs() < 1e-6
    assert torch.equal(final[:-FADE_SAMPLES], plain_final[:-FADE_SAMPLES])
    assert (final[-FADE_SAMPLES:].diff() <= 1e-6).all()


def test_decoder_without_the_setting_uses_the_upstream_20_ms():
    decoder = IndexTTS2S2MelDecoder.__new__(IndexTTS2S2MelDecoder)

    assert decoder._tail_fade_ms() == 20.0


def test_nonfinal_stream_chunk_is_not_faded():
    decoder = _fading_decoder()

    chunk = decoder._slice_streaming_wavs([torch.full((100,), 0.8)], [_stream_info("req-mid")])[0]

    assert torch.equal(chunk, torch.full((80,), 0.8))


def test_nonstreaming_output_fades_only_its_tail():
    decoder = _fading_decoder()
    waveform = torch.full((123,), -0.5)

    output = decoder._slice_streaming_wavs([waveform], [{}])[0]

    assert output[-1].abs() < 1e-6
    assert torch.equal(output[:-FADE_SAMPLES], waveform[:-FADE_SAMPLES])
    assert torch.equal(waveform, torch.full((123,), -0.5)), "the input tensor must not change"


def test_terminal_marker_fades_the_flushed_tail_once():
    decoder = _fading_decoder()
    decoder._slice_streaming_wavs([torch.full((100,), 0.8)], [_stream_info("req-end")])

    tail = decoder._stream_terminal_tail(_stream_info("req-end"), consume=True)

    assert tail.numel() == 20
    assert tail[-1].abs() < 1e-6
    assert torch.equal(tail[:-FADE_SAMPLES], torch.full((20 - FADE_SAMPLES,), 0.8))


def test_validation_read_of_terminal_tail_does_not_fade_or_consume():
    decoder = _fading_decoder()
    decoder._slice_streaming_wavs([torch.full((100,), 0.8)], [_stream_info("req-peek")])

    peek = decoder._stream_terminal_tail(_stream_info("req-peek"), consume=False)

    assert torch.equal(peek, torch.full((20,), 0.8))
    assert "req-peek" in decoder._stream_audio_state


def test_final_chunk_shorter_than_the_fade_is_faded_whole():
    decoder = _fading_decoder()
    decoder.tail_fade_ms = 1000.0 * 64 / 22050

    decoder._slice_streaming_wavs([torch.full((100,), 0.8)], [_stream_info("req-short")])
    final = decoder._slice_streaming_wavs([torch.full((100,), 0.8)], [_stream_info("req-short", finished=True)])[0]

    assert final.numel() == 20
    assert final[0] == pytest.approx(0.8, abs=1e-6)
    assert final[-1].abs() < 1e-6
