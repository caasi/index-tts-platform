# Local inference extension: this file differs from the recorded upstream base; see DISTRIBUTION.md.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproducible HTTP benchmark for IndexTTS-2.5 PCM streaming."""

from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

DEFAULT_TEXT = (
    "人工智能技术正在深刻改变我们的生活方式。从语音助手到自动驾驶，"
    "机器学习的应用已经渗透到社会的各个角落。科学研究表明，保持规律的作息"
    "和适度的运动，对身心健康都有显著的益处。随着技术持续发展，我们也需要"
    "重视安全、隐私与真实业务价值，让创新真正服务于每一个人。"
)


@dataclass(frozen=True)
class RequestResult:
    repeat: int
    request: int
    ok: bool
    ttfa_ms: float | None
    e2e_s: float
    audio_s: float
    rtf: float | None
    chunks: int
    response_bytes: int
    content_type: str | None
    audio_file: str | None = None
    error: str | None = None


def percentile(values: list[float], quantile: float) -> float | None:
    """Return a linearly interpolated percentile without third-party deps."""
    if not values:
        return None
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(
    results: list[RequestResult],
    batch_wall_times: list[float],
) -> dict[str, Any]:
    successful = [result for result in results if result.ok]
    ttfa = [result.ttfa_ms for result in successful if result.ttfa_ms is not None]
    e2e = [result.e2e_s for result in successful]
    rtf = [result.rtf for result in successful if result.rtf is not None]
    total_wall = sum(batch_wall_times)
    total_audio = sum(result.audio_s for result in successful)

    def distribution(values: list[float]) -> dict[str, float | None]:
        return {
            "median": statistics.median(values) if values else None,
            "p95": percentile(values, 0.95),
        }

    return {
        "requests": len(results),
        "successful": len(successful),
        "failed": len(results) - len(successful),
        "ttfa_ms": distribution(ttfa),
        "e2e_s": distribution(e2e),
        "rtf": distribution(rtf),
        "chunks_median": (statistics.median(result.chunks for result in successful) if successful else None),
        "batch_wall_s": distribution(batch_wall_times),
        "throughput_req_s": len(successful) / total_wall if total_wall else None,
        "audio_realtime_x": total_audio / total_wall if total_wall else None,
    }


def _audio_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
    }.get(suffix, "application/octet-stream")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _request_once(
    *,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
    sample_rate: int,
    sample_width: int,
    repeat: int,
    request_index: int,
    barrier: threading.Barrier | None,
    audio_dir: Path | None,
) -> RequestResult:
    if barrier is not None:
        barrier.wait()
    started = time.perf_counter()
    first_audio_at: float | None = None
    response_bytes = 0
    chunks = 0
    content_type: str | None = None
    captured_audio = bytearray() if audio_dir is not None and repeat >= 0 else None
    try:
        with requests.post(
            url,
            json=payload,
            headers=headers,
            stream=True,
            timeout=timeout_s,
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type")
            # ``chunk_size=None`` lets urllib3 return each HTTP body fragment
            # as delivered instead of re-slicing it into client-side buffers.
            for chunk in response.iter_content(chunk_size=None):
                if not chunk:
                    continue
                if first_audio_at is None:
                    first_audio_at = time.perf_counter()
                response_bytes += len(chunk)
                chunks += 1
                if captured_audio is not None:
                    captured_audio.extend(chunk)
        ended = time.perf_counter()
        e2e_s = ended - started
        audio_s = response_bytes / (sample_rate * sample_width)
        audio_file = None
        if captured_audio is not None:
            audio_path = audio_dir / f"repeat-{repeat:03d}-request-{request_index:03d}.pcm"
            audio_path.write_bytes(captured_audio)
            audio_file = str(audio_path)
        return RequestResult(
            repeat=repeat,
            request=request_index,
            ok=True,
            ttfa_ms=(first_audio_at - started) * 1000 if first_audio_at else None,
            e2e_s=e2e_s,
            audio_s=audio_s,
            rtf=e2e_s / audio_s if audio_s else None,
            chunks=chunks,
            response_bytes=response_bytes,
            content_type=content_type,
            audio_file=audio_file,
        )
    except Exception as error:  # noqa: BLE001 - benchmark must record every failure
        ended = time.perf_counter()
        return RequestResult(
            repeat=repeat,
            request=request_index,
            ok=False,
            ttfa_ms=None,
            e2e_s=ended - started,
            audio_s=0.0,
            rtf=None,
            chunks=chunks,
            response_bytes=response_bytes,
            content_type=content_type,
            error=f"{type(error).__name__}: {error}",
        )


def _run_batch(
    *,
    concurrency: int,
    repeat: int,
    request_kwargs: dict[str, Any],
) -> tuple[list[RequestResult], float]:
    barrier = threading.Barrier(concurrency) if concurrency > 1 else None
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                _request_once,
                repeat=repeat,
                request_index=index,
                barrier=barrier,
                **request_kwargs,
            )
            for index in range(concurrency)
        ]
        results = [future.result() for future in futures]
    return results, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8092/v1/audio/speech")
    parser.add_argument("--model", required=True)
    parser.add_argument("--ref-audio", type=Path, required=True)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--lang", default="zh")
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--sample-width", type=int, default=2)
    parser.add_argument("--api-key", default="sk-empty")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audio-dir", type=Path)
    args = parser.parse_args()
    if args.concurrency < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("concurrency/repeats must be positive and warmup non-negative")
    if args.sample_rate < 1 or args.sample_width < 1:
        parser.error("sample-rate and sample-width must be positive")
    if args.audio_dir is not None:
        args.audio_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": args.model,
        "input": args.text,
        "response_format": "pcm",
        "stream": True,
        "stream_format": "audio",
        "speed": args.speed,
        "ref_audio": _audio_data_url(args.ref_audio),
        "seed": args.seed,
        "extra_params": {"lang": args.lang, "text_normalization": True},
    }
    request_kwargs = {
        "url": args.url,
        "payload": payload,
        "headers": {"Authorization": f"Bearer {args.api_key}"},
        "timeout_s": args.timeout,
        "sample_rate": args.sample_rate,
        "sample_width": args.sample_width,
        "audio_dir": args.audio_dir,
    }

    warmup_results: list[RequestResult] = []
    for index in range(args.warmup):
        result, _ = _run_batch(
            concurrency=1,
            repeat=-(index + 1),
            request_kwargs=request_kwargs,
        )
        warmup_results.extend(result)

    results: list[RequestResult] = []
    batch_wall_times: list[float] = []
    for repeat in range(args.repeats):
        batch_results, batch_wall = _run_batch(
            concurrency=args.concurrency,
            repeat=repeat,
            request_kwargs=request_kwargs,
        )
        results.extend(batch_results)
        batch_wall_times.append(batch_wall)

    report = {
        "config": {
            "url": args.url,
            "model": args.model,
            "text_chars": len(args.text),
            "lang": args.lang,
            "seed": args.seed,
            "speed": args.speed,
            "concurrency": args.concurrency,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "sample_rate": args.sample_rate,
            "sample_width": args.sample_width,
        },
        "warmup_errors": [result.error for result in warmup_results if not result.ok],
        "summary": summarize(results, batch_wall_times),
        "batch_wall_s": batch_wall_times,
        "results": [asdict(result) for result in results],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
