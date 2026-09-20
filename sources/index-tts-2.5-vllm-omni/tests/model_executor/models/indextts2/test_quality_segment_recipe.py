# Local inference extension: this file differs from the recorded upstream base; see DISTRIBUTION.md.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import yaml


def test_quality_segment_recipe_disables_inner_token_streaming():
    recipe_path = (
        Path(__file__).parents[4]
        / "vllm_omni"
        / "deploy"
        / "indextts2_5_quality_segment.yaml"
    )
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))

    assert recipe["pipeline"] == "indextts2_5"
    assert recipe["async_chunk"] is False
    assert recipe["connectors"]["connector_of_shared_memory"]["extra"]["codec_streaming"] is False

    stage0 = recipe["stages"][0]
    quality = stage0["hf_overrides"]
    assert quality["quality_segment_streaming"] is True
    assert quality["quality_segment_first_chars"] < quality["quality_segment_chars"]
    assert quality["quality_segment_chars"] <= quality["quality_segment_max_chars"]
    assert quality["quality_segment_max_chars"] == 120
    assert quality["quality_segment_silence_ms"] == 0
    assert quality["quality_segment_padding_threshold_db"] == -45
    assert quality["quality_segment_leading_keep_ms"] == 100
    assert quality["quality_segment_sentence_pause_ms"] == 450
    assert quality["quality_segment_micro_pause_ms"] == 100

    stage1 = recipe["stages"][1]
    assert "streaming_decode_mode" not in stage1["hf_overrides"]
    assert "streaming_overlap_mel_frames" not in stage1["hf_overrides"]
    assert "streaming_crossfade_mel_frames" not in stage1["hf_overrides"]
