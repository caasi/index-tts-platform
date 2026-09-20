"""Single-version lifecycle and real streaming smoke checks for local IndexTTS deployments."""
from __future__ import annotations
import argparse
import base64
import errno
import fcntl
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import wave

from platform_lib import ROOT, configuration, profile_fingerprint, config_override_path, reference_path


def emit(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def identity(pid: int) -> str | None:
    """Linux start ticks protect against terminating a reused PID."""
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def missing(cfg: dict) -> list[str]:
    absent = []
    for key in ['python', 'source', 'model', 'reference']:
        value = cfg.get(key)
        valid = value and (Path(value).is_dir() if key in ['source', 'model'] else Path(value).is_file())
        if not valid:
            absent.append(key)
    for key in ['deploy_config', 'cuda_home', 'ffmpeg_lib']:
        if cfg.get(key) and not (Path(cfg[key]).is_file() if key == 'deploy_config' else Path(cfg[key]).is_dir()):
            absent.append(key)
    if 'python' not in absent and not os.access(cfg['python'], os.X_OK):
        absent.append('python (not executable)')
    if cfg.get('version'):
        required = ['config.json'] if cfg['version'] == '2.5' else ['config.yaml', 'bpe.model', 'gpt/config.json']
        for relative in required:
            if not (Path(cfg['model']) / relative).is_file():
                absent.append('model/' + relative)
    return absent


def status(version: str) -> dict:
    cfg = configuration(version)
    saved = runtime_record(version)
    active = owned_process(saved)
    fingerprint = profile_fingerprint(cfg)
    validation = ROOT / f'state/validation/{version}.json'
    smoke_record = json.loads(validation.read_text()) if validation.exists() else None
    smoke_current = bool(smoke_record and smoke_record.get('profile_fingerprint') == profile_fingerprint(cfg))
    return {'version': version, 'backend': cfg['backend'], 'streaming': cfg['streaming'],
            'port': cfg['port'], 'missing': missing(cfg), 'running': active,
            'running_port': saved.get('port') if active else None,
            'running_profile_matches': bool(active and saved.get('profile_fingerprint') == fingerprint),
            'smoke_matches_current_profile': smoke_current,
            'smoke': smoke_record if smoke_current else 'not_validated_for_current_profile'}


def environment(cfg: dict) -> dict:
    """Keep GPU environments separate and use only explicit toolchain overrides."""
    env = dict(os.environ)
    paths = [str(Path(cfg['python']).parent)]
    env.update(PYTHONPATH=os.pathsep.join([cfg['source'], str(ROOT / 'sources/index-tts-2.5-native')]),
               PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               VLLM_WORKER_MULTIPROC_METHOD='spawn', INDEX_TTS_VERSION=cfg['version'])
    override = config_override_path()
    if override:
        env['INDEX_TTS_CONFIG'] = str(override)
    if cfg.get('cuda_home'):
        env['CUDA_HOME'] = cfg['cuda_home']
        paths.append(str(Path(cfg['cuda_home']) / 'bin'))
    env['PATH'] = os.pathsep.join(paths + [env.get('PATH', '')])
    if cfg.get('ffmpeg_lib'):
        env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, [cfg['ffmpeg_lib'], env.get('LD_LIBRARY_PATH')]))
    return env


def owned_process(saved: dict) -> bool:
    ticks = saved.get('start_ticks')
    pid = saved.get('pid')
    return bool(ticks and isinstance(pid, int) and pid > 1 and identity(pid) == ticks)


def doctor(version: str) -> None:
    cfg = configuration(version)
    result = status(version)
    if result['missing']:
        emit(result)
        raise SystemExit(1)
    if not result['missing']:
        code = ('import json,torch,vllm;print(json.dumps(dict(torch=torch.__version__,vllm=vllm.__version__,cuda=torch.cuda.is_available())));'
                'assert torch.cuda.is_available(), "CUDA unavailable";'
                'assert vllm.__version__ == ' + repr(cfg['expected_vllm']) + ', "unexpected vLLM version"')
        check = subprocess.run([cfg['python'], '-c', code], env=environment(cfg), capture_output=True, text=True, timeout=120)
        result.update(import_exit=check.returncode, import_output=check.stdout, import_error=check.stderr[-2000:])
        if check.returncode:
            emit(result)
            raise SystemExit(1)
        if version == '2.5':
            command = [cfg['python'], '-c', 'import vllm_omni.outputs; import vllm_omni.entrypoints.cli.main; print("omni imports: OK")']
        else:
            command = [cfg['python'], str(ROOT / 'serve_tts12.py'), '--version', version, '--check-spawn-registration']
        deep = subprocess.run(command, env=environment(cfg), capture_output=True, text=True, timeout=120)
        result.update(worker_check_exit=deep.returncode, worker_check_output=deep.stdout[-1500:], worker_check_error=deep.stderr[-1500:])
        if deep.returncode:
            emit(result)
            raise SystemExit(1)
        if version in ['1.5', '2', '2.5']:
            probe = 'import torchaudio; x,sr=torchaudio.load(' + repr(str(reference_path(cfg))) + '); assert x.numel()>0 and 0 < x.shape[-1]/sr <= 60, "reference must contain 0-60 seconds of audio"; print(sr,tuple(x.shape))'
            audio = subprocess.run([cfg['python'], '-c', probe], env=environment(cfg), capture_output=True, text=True, timeout=60)
            result.update(audio_check_exit=audio.returncode, audio_check_output=audio.stdout, audio_check_error=audio.stderr[-1500:])
            if audio.returncode:
                emit(result)
                raise SystemExit(1)
    emit(result)


def health(port: int) -> bool:
    try:
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
        connection.request('GET', '/health')
        response = connection.getresponse()
        ok = response.status == 200
        response.read()
        connection.close()
        return ok
    except OSError:
        return False


@contextmanager
def lifecycle_lock(version: str):
    """Exclude overlapping lifecycle commands without waiting through model load."""
    path = ROOT / f'runtime/{version}.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'lifecycle operation for {version} already in progress; retry after it finishes') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def runtime_record(version: str) -> dict:
    path = ROOT / f'runtime/{version}.json'
    return json.loads(path.read_text()) if path.exists() else {}


def require_running_profile(cfg: dict, captured: dict | None = None) -> dict:
    """Bind measurements to a live, owned launch and reject changes mid-run."""
    saved = runtime_record(cfg['version'])
    keys = ('pid', 'start_ticks', 'port', 'profile_fingerprint')
    launch = {key: saved.get(key) for key in keys}
    if (not owned_process(saved) or saved.get('port') != cfg['port']
            or saved.get('profile_fingerprint') != profile_fingerprint(cfg)
            or (captured is not None and launch != captured)):
        raise RuntimeError(f'running profile for {cfg["version"]} is missing, mismatched, or changed; '
                           'start the selected profile with ttsctl and retry the measurement')
    return launch


def start(version: str) -> None:
    with lifecycle_lock(version):
        _start_locked(version)


def _start_locked(version: str) -> None:
    cfg = configuration(version)
    fingerprint = profile_fingerprint(cfg)
    saved = runtime_record(version)
    if owned_process(saved):
        if saved.get('profile_fingerprint') != fingerprint:
            raise RuntimeError(f'{version} is running with a different profile on port {saved.get("port", "unknown")}; '
                               f'run ttsctl.py stop {version}, then ttsctl.py start {version} to use the selected profile')
        emit({'already_running': version, 'pid': saved['pid'], 'port': saved['port']})
        return
    absent = missing(cfg)
    if absent:
        raise RuntimeError(f'missing local prerequisites: {absent}; configure paths with INDEX_TTS_CONFIG')
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', cfg['port']))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                raise RuntimeError('port already used; refusing to replace another service') from exc
            raise
    free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])
    if free < cfg['required_free_mib']:
        raise RuntimeError(f'GPU free {free} MiB < required {cfg["required_free_mib"]}; stop only authorized workloads first')
    if version == '2.5':
        command = [cfg['python'], str(Path(cfg['python']).parent / 'vllm'), 'serve', cfg['model'],
                   '--host', '127.0.0.1', '--port', str(cfg['port']), '--omni', '--trust-remote-code',
                   '--deploy-config', cfg['deploy_config']]
    else:
        command = [cfg['python'], str(ROOT / 'serve_tts12.py'), '--version', version]
    (ROOT / 'logs').mkdir(exist_ok=True)
    with (ROOT / f'logs/{version}.log').open('a') as log:
        process = subprocess.Popen(command, cwd=cfg['source'], env=environment(cfg), stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    launched = {'pid': process.pid, 'start_ticks': identity(process.pid), 'command': command,
                'profile_fingerprint': fingerprint, 'port': cfg['port']}
    try:
        write_json(ROOT / f'runtime/{version}.json', launched)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'server exited with {process.returncode}; see logs/{version}.log')
            if health(cfg['port']):
                emit({'started': version, 'pid': process.pid, 'port': cfg['port']})
                return
            time.sleep(2)
        raise TimeoutError('service startup timeout')
    except BaseException:
        # Never reload a shared PID record when cleaning up this launch.
        _stop_owned(version, launched)
        raise


def stop(version: str) -> None:
    with lifecycle_lock(version):
        _stop_owned(version, runtime_record(version))


def _stop_owned(version: str, saved: dict) -> None:
    """Signal only the captured process identity, even if profiles have changed."""
    if not owned_process(saved):
        return
    try:
        os.killpg(saved['pid'], signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 45
    while identity(saved['pid']) == saved['start_ticks'] and time.monotonic() < deadline:
        time.sleep(.5)
    emit({'stop_sent': version, 'pid': saved['pid'], 'still_present': identity(saved['pid']) == saved['start_ticks']})


def smoke(version: str) -> None:
    """Save actual audio and timing; transport chunks are not semantic segments."""
    cfg = configuration(version)
    text = ('人工智能技术正在深刻改变我们的生活方式。从语音助手到自动驾驶，机器学习的应用已经渗透到社会的各个角落。'
            '科学研究表明，保持规律的作息和适度的运动，对身心健康都有显著的益处，值得每个人长期坚持。'
            '这座城市的历史可以追溯到一千多年前，古老的街巷与现代的高楼交相辉映，讲述着时代变迁的故事。')
    ref = base64.b64encode((reference_path(cfg)).read_bytes()).decode()
    launch = require_running_profile(cfg)
    payload = {'model': cfg['model'], 'input': text, 'stream': True, 'stream_format': 'audio',
               'response_format': 'pcm', 'speed': 1.0, 'seed': cfg['seed'], 'ref_audio': 'data:audio/wav;base64,' + ref}
    conn = http.client.HTTPConnection('127.0.0.1', cfg['port'], timeout=180)
    started = time.perf_counter()
    conn.request('POST', '/v1/audio/speech', body=json.dumps(payload), headers={'Content-Type': 'application/json'})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(f'HTTP {response.status}: {response.read()[:1000]}')
    chunks, arrivals = [], []
    while block := response.read1(65536):
        arrivals.append([time.perf_counter() - started, len(block)])
        chunks.append(block)
    elapsed = time.perf_counter() - started
    conn.close()
    pcm = b''.join(chunks)
    if not pcm or len(pcm) % 2 or not any(pcm):
        raise RuntimeError('empty or invalid PCM16')
    require_running_profile(cfg, launch)
    out = ROOT / 'results/smoke'
    out.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out / f'{version}.wav'), 'wb') as wav:
        wav.setparams((1, 2, cfg['sample_rate'], 0, 'NONE', 'not compressed'))
        wav.writeframes(pcm)
    duration = len(pcm) / (2 * cfg['sample_rate'])
    result = {'at': time.time(), 'version': version, 'ok': True, 'text': text,
              'profile_fingerprint': launch['profile_fingerprint'], 'launch': launch, 'configuration': cfg,
              'ttfa_s': arrivals[0][0], 'elapsed_s': elapsed, 'audio_s': duration,
              'rtf': elapsed / duration, 'transport_arrivals': arrivals,
              'first_audio_precedes_completion_s': elapsed - arrivals[0][0],
              'quality_validation': 'not_performed', 'concurrency_validation': 'not_performed'}
    require_running_profile(cfg, launch)
    write_json(ROOT / f'state/validation/{version}.json', result)
    emit(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['list', 'doctor', 'start', 'stop', 'smoke'])
    parser.add_argument('version', nargs='?', choices=['1.5', '2', '2.5'])
    args = parser.parse_args()
    if args.action == 'list':
        emit([status(v) for v in ['1.5', '2', '2.5']])
    elif args.version is None:
        parser.error('version required')
    else:
        globals()[args.action](args.version)
