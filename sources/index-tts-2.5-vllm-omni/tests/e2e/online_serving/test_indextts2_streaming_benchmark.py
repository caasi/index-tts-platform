# Local inference extension: this file differs from the recorded upstream base; see DISTRIBUTION.md.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from examples.online_serving.text_to_speech.indextts2.benchmark_streaming import (
    RequestResult,
    percentile,
    summarize,
)


def _result(index: int, *, ttfa_ms: float, e2e_s: float, audio_s: float) -> RequestResult:
    return RequestResult(
        repeat=0,
        request=index,
        ok=True,
        ttfa_ms=ttfa_ms,
        e2e_s=e2e_s,
        audio_s=audio_s,
        rtf=e2e_s / audio_s,
        chunks=8,
        response_bytes=int(audio_s * 22050 * 2),
        content_type="audio/pcm",
    )


def test_percentile_interpolates_small_samples():
    assert percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert percentile([1.0, 2.0], 0.95) == 1.95
    assert percentile([], 0.95) is None


def test_summarize_reports_request_and_audio_throughput():
    report = summarize(
        [
            _result(0, ttfa_ms=200.0, e2e_s=2.0, audio_s=10.0),
            _result(1, ttfa_ms=300.0, e2e_s=3.0, audio_s=11.0),
        ],
        batch_wall_times=[3.5],
    )

    assert report["successful"] == 2
    assert report["ttfa_ms"]["median"] == 250.0
    assert report["throughput_req_s"] == 2 / 3.5
    assert report["audio_realtime_x"] == 21.0 / 3.5
