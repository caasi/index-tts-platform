"""Same-host HTTP concurrency comparison; no GPU or third-party client imports."""
from __future__ import annotations
import argparse
import array
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import io
import json
import math
from pathlib import Path
import subprocess
import threading
import time
import wave

from platform_lib import ROOT, configuration, reference_path
from ttsctl import health, write_json, require_running_profile

TEXTS = [
    '人工智能技术正在深刻改变我们的生活方式。从语音助手到自动驾驶，机器学习的应用已经渗透到社会的各个角落。',
    '清晨的阳光洒在湖面上，微风吹过，泛起一圈圈涟漪。远处的山峦在薄雾中若隐若现，构成一幅宁静的画卷。',
    '科学研究表明，保持规律的作息和适度的运动，对身心健康都有显著的益处，值得每个人长期坚持。',
    '这座城市的历史可以追溯到一千多年前，古老的街巷与现代的高楼交相辉映，讲述着时代变迁的故事。',
]


def quantile(values: list[float], q: float) -> float | None:
    """Linear interpolation, matching numpy's default quantile method."""
    if not values:
        return None
    data = sorted(values)
    pos = (len(data) - 1) * q
    low = math.floor(pos)
    return data[low] + (data[math.ceil(pos)] - data[low]) * (pos - low)


def request(cfg: dict, ref: str, text: str, streaming: bool,
            barrier: threading.Barrier | None = None, cancel: bool = False) -> tuple[dict, bytes]:
    """Measure arrivals at the client; collect errors rather than hiding them."""
    payload = {'model': cfg['model'], 'input': text, 'ref_audio': ref, 'stream': streaming,
               'stream_format': 'audio', 'response_format': 'pcm' if streaming else 'wav',
               'speed': 1.0, 'seed': cfg['seed']}
    conn = http.client.HTTPConnection('127.0.0.1', cfg['port'], timeout=180)
    if barrier:
        barrier.wait(timeout=30)
    started = time.perf_counter()
    row = {'text': text, 'stream': streaming, 'ok': False}
    data, arrivals = [], []
    try:
        conn.request('POST', '/v1/audio/speech', json.dumps(payload), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        row['http_status'] = response.status
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {response.read(1000)!r}')
        while block := response.read1(65536):
            arrivals.append([time.perf_counter() - started, len(block)])
            data.append(block)
            if cancel:
                return dict(row, cancelled_after_first_audio=True, ttfa_s=arrivals[0][0]), b''
        elapsed = time.perf_counter() - started
        body = b''.join(data)
        sr = cfg['sample_rate']
        if streaming:
            pcm = body
        else:
            with wave.open(io.BytesIO(body)) as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                    raise RuntimeError('expected mono PCM16 WAV')
                sr = wav.getframerate()
                pcm = wav.readframes(wav.getnframes())
        if sr != cfg['sample_rate'] or not pcm or len(pcm) % 2:
            raise RuntimeError('missing or malformed audio')
        samples = array.array('h', pcm)
        peak = max(abs(v) for v in samples)
        if peak == 0:
            raise RuntimeError('silent audio')
        duration = len(pcm) / (sr * 2)
        before, required = 0.0, 0.0
        if streaming:
            for arrival, size in arrivals:
                required = max(required, arrival - arrivals[0][0] - before)
                before += size / (sr * 2)
        row.update(ok=True, ttfa_s=arrivals[0][0] if streaming else elapsed, elapsed_s=elapsed,
                   audio_s=duration, rtf=elapsed / duration, sample_rate=sr, pcm_bytes=len(pcm),
                   peak=peak / 32768, rms=math.sqrt(sum(v*v for v in samples) / len(samples)) / 32768,
                   clipped_fraction=sum(abs(v) >= 32767 for v in samples) / len(samples),
                   extra_playout_buffer_s=required, arrivals=arrivals)
        return row, pcm
    except Exception as exc:
        row.update(error=repr(exc), elapsed_s=time.perf_counter() - started)
        return row, b''
    finally:
        conn.close()


def summarize(rows: list[dict]) -> dict:
    good = [r for r in rows if r['ok']]
    summary = {'requests': len(rows), 'success': len(good), 'errors': [r.get('error') for r in rows if not r['ok']]}
    for name in ['ttfa_s', 'elapsed_s', 'audio_s', 'rtf', 'extra_playout_buffer_s']:
        values = [r[name] for r in good]
        summary[name] = {'p50': quantile(values, .5), 'p95': quantile(values, .95), 'max': max(values) if values else None}
    return summary


def main(version: str, rounds: int, levels: list[int]) -> None:
    """Warm all texts, benchmark sequential modes, save evidence after every group."""
    cfg = configuration(version)
    ref_bytes = reference_path(cfg).read_bytes()
    ref = 'data:audio/wav;base64,' + base64.b64encode(ref_bytes).decode()
    launch = require_running_profile(cfg)
    out = ROOT / 'results/concurrency' / time.strftime('%Y%m%d-%H%M%S') / version
    out.mkdir(parents=True, exist_ok=False)
    state = {'version': version, 'started': time.time(), 'configuration': cfg, 'rounds': rounds,
             'profile_fingerprint': launch['profile_fingerprint'], 'launch': launch, 'profile_verified': True,
             'levels': levels, 'reference_sha256': hashlib.sha256(ref_bytes).hexdigest(),
             'texts': TEXTS, 'groups': {}, 'warmups': {}, 'gpu_samples': [],
             'scope': 'HTTP system comparison, fixed reference, four repeated short texts; not sustained capacity or MOS'}
    def checked_request(*args, **kwargs):
        require_running_profile(cfg, launch)
        return request(cfg, ref, *args, **kwargs)

    def checkpoint():
        require_running_profile(cfg, launch)
        write_json(out / 'results.json', state)

    conn = http.client.HTTPConnection('127.0.0.1', cfg['port'], timeout=5)
    try:
        conn.request('GET', '/health')
        response = conn.getresponse()
        state['health_at_start'] = {'status': response.status, 'body': response.read().decode()}
    finally:
        conn.close()
    require_running_profile(cfg, launch)
    write_json(ROOT / f'state/benchmark-{version}.json', {'phase': 'running', 'result': str(out)})
    ended = threading.Event()

    def monitor() -> None:
        while not ended.is_set():
            proc = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True)
            if proc.returncode == 0:
                state['gpu_samples'].append([time.time(), proc.stdout.strip()])
            ended.wait(1)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    phase = 'failed'
    try:
        for mode, streaming in [('stream', True), ('full', False)]:
            warmups = [checked_request(text, streaming)[0] for text in TEXTS]
            state['warmups'][mode] = warmups
            if not all(r['ok'] for r in warmups):
                checkpoint()
                continue
            for concurrency in levels:
                rows = []
                for repeat in range(rounds):
                    barrier = threading.Barrier(concurrency)
                    with ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [pool.submit(checked_request, TEXTS[(i+repeat) % 4], streaming, barrier) for i in range(concurrency)]
                        for i, future in enumerate(futures):
                            row, pcm = future.result()
                            rows.append(dict(row, repeat=repeat, index=i))
                            if pcm and repeat == 0 and i == 0:
                                with wave.open(str(out / f'{mode}-c{concurrency}.wav'), 'wb') as wav:
                                    wav.setparams((1, 2, cfg['sample_rate'], 0, 'NONE', 'not compressed'))
                                    wav.writeframes(pcm)
                key = f'{mode}-c{concurrency}'
                state['groups'][key] = {'summary': summarize(rows), 'rows': rows}
                checkpoint()
                print(json.dumps({'group': key, **state['groups'][key]['summary']}, ensure_ascii=False), flush=True)
                if not all(r['ok'] for r in rows):
                    break
        # Long text exercises sentence streaming and the 2/2.5 token stream tails.
        long_rows = []
        for _ in range(3):
            row, pcm = checked_request(''.join(TEXTS), True)
            long_rows.append(row)
        state['long_stream'] = {'summary': summarize(long_rows), 'rows': long_rows}
        cancelled, _ = checked_request(''.join(TEXTS) * 3, True, cancel=True)
        time.sleep(2)
        followup, _ = checked_request(TEXTS[0], True)
        state['cancel_probe'] = {'cancel': cancelled, 'followup': followup, 'healthy': health(cfg['port']),
                                 'scope': 'client disconnected after first bytes; followup health only, no proof of immediate GPU reclamation'}
        phase = 'completed'
    finally:
        ended.set()
        watcher.join(5)
        state['ended'] = time.time()
        validation_error = None
        try:
            require_running_profile(cfg, launch)
        except RuntimeError as exc:
            validation_error = exc
            phase = 'failed'
            state.pop('profile_fingerprint', None)
            state.update(profile_verified=False, validation_error=str(exc))
        write_json(out / 'results.json', state)
        write_json(ROOT / f'state/benchmark-{version}.json', {'phase': phase, 'result': str(out), 'ended': state['ended']})
        if validation_error is not None:
            raise validation_error


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('version', choices=['1.5', '2', '2.5'])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--levels', default='1,2,4,8,16')
    args = parser.parse_args()
    main(args.version, args.rounds, [int(x) for x in args.levels.split(',')])
