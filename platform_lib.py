"""Shared configuration and deterministic sentence segmentation, no GPU imports."""
from __future__ import annotations
import json
import hashlib
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


PATH_KEYS = ('source', 'model', 'python', 'reference', 'deploy_config', 'cuda_home', 'ffmpeg_lib')


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def config_override_path() -> Path | None:
    value = os.environ.get('INDEX_TTS_CONFIG')
    return resolve_path(value) if value else None


def configuration(version: str) -> dict:
    """Merge optional local profiles; all relative paths belong to this release."""
    profiles = json.loads((ROOT / 'versions.json').read_text())['versions']
    if version not in profiles:
        raise ValueError(f'unsupported version: {version}')
    cfg = dict(profiles[version])
    override = config_override_path()
    if override:
        local = json.loads(override.read_text())
        cfg.update(local.get('versions', {}).get(version, {}))
    cfg['version'] = version
    for key in PATH_KEYS:
        if cfg.get(key):
            cfg[key] = str(resolve_path(cfg[key]))
    port = cfg.get('port')
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError('port must be an integer between 1 and 65535')
    return cfg


def reference_path(cfg: dict) -> Path:
    """Require user-supplied reference audio; no voice assets are distributed."""
    value = cfg.get('reference')
    if not value or not Path(value).is_file():
        raise FileNotFoundError('reference audio is required; supply a WAV file and set '
                                'versions.<version>.reference in INDEX_TTS_CONFIG')
    return Path(value)


def profile_fingerprint(cfg: dict) -> str:
    """Prevent an old strategy's passing smoke from certifying a new strategy."""
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    paths = [ROOT / 'serve_tts12.py'] if cfg['version'] != '2.5' else [
        Path(cfg['deploy_config']),
        Path(cfg['source']) / 'vllm_omni/model_executor/models/indextts2/indextts2_s2mel_decoder.py',
    ]
    if cfg['version'] == '1.5':
        paths += [ROOT / 'sentence_frontend.py', ROOT / 'sentence_stream.py']
    for path in paths:
        digest.update(path.read_bytes() if path.exists() else b'missing')
    return digest.hexdigest()


def split_segments(text: str, first: int = 24, steady: int = 80) -> list[str]:
    """Split punctuation-delimited phrases; keep short remainders merged.

    Pronunciation markup is deliberately not parsed here; native version 1.5
    text normalization remains in the source model. Text is preserved exactly.
    """
    if first < 1 or steady < 1:
        raise ValueError('segment limits must be positive')
    units = re.findall(r'[^。！？!?；;，,]+[。！？!?；;，,]*|[。！？!?；;，,]+', text)
    result, current = [], ''
    for unit in units:
        current += unit
        target = first if not result else steady
        if len(current) >= target:
            result.append(current)
            current = ''
    if current:
        if result and len(current) < 8:
            result[-1] += current
        else:
            result.append(current)
    assert ''.join(result) == text
    return result
