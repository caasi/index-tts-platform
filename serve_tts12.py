"""Unified localhost PCM/WAV API for the copied IndexTTS-vLLM 1.5 and 2 models."""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys

from platform_lib import ROOT, configuration

# multiprocessing spawn re-imports this module in every vLLM worker. Register
# the custom architecture and sampler/position patches there as well, before
# the worker resolves the model configuration. Do not load model weights here.
_version = os.environ.get('INDEX_TTS_VERSION', '1.5')
if '--version' in sys.argv:
    _version = sys.argv[sys.argv.index('--version') + 1]
sys.path.insert(0, configuration(_version)['source'])
import patch_vllm


def check_worker_registry(queue) -> None:
    """Regression probe executed in a fresh spawned process, without a model."""
    from vllm import ModelRegistry
    queue.put('GPT2InferenceModel' in ModelRegistry.get_supported_archs())


async def main(version: str) -> None:
    """Load one model; keep gradients disabled across concurrent coroutine scopes."""
    cfg = configuration(version)
    sys.path.insert(0, cfg['source'])
    import numpy as np
    import soundfile as sf
    import torch
    import uvicorn
    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.responses import StreamingResponse

    # Long-lived inference-only worker. A no_grad context spanning await is
    # insufficient because gradient state is thread-local, not task-local.
    torch.set_grad_enabled(False)
    torch.manual_seed(cfg['seed'])
    if version == '1.5':
        from indextts.infer_vllm import IndexTTS
        model = IndexTTS(model_dir=cfg['model'], gpu_memory_utilization=.25)
    else:
        from indextts.infer_vllm_v2 import IndexTTS2
        model = IndexTTS2(model_dir=cfg['model'], is_fp16=True,
                          gpu_memory_utilization=.25, qwenemo_gpu_memory_utilization=.10)
    if hasattr(model.gpt, 'sampling_params'):
        model.gpt.sampling_params.seed = cfg['seed']
    speakers: dict[str, str] = {}
    speaker_lock = asyncio.Lock()
    ref_dir = ROOT / 'runtime/reference-cache'
    ref_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI()

    async def reference(payload: dict) -> tuple[str, str]:
        """Require bounded, user-supplied inline reference audio."""
        value = payload.get('ref_audio')
        if value is None:
            raise HTTPException(400, 'ref_audio is required; supply inline base64 reference audio')
        elif isinstance(value, str) and value.startswith('data:audio/') and ';base64,' in value:
            try:
                encoded = value.split(';base64,', 1)[1]
                if len(encoded) > 24_000_000:
                    raise ValueError('reference too large')
                data = base64.b64decode(encoded, validate=True)
                info = sf.info(io.BytesIO(data))
                if not 0 < info.duration <= 60:
                    raise ValueError('reference must be 0–60 seconds')
            except Exception as exc:
                raise HTTPException(400, f'invalid reference audio: {exc}')
            digest = hashlib.sha256(data).hexdigest()
            path = ref_dir / f'{digest}.wav'
            if not path.exists():
                path.write_bytes(data)
        else:
            raise HTTPException(400, 'ref_audio must be inline audio data; remote URLs and paths are disabled')
        async with speaker_lock:
            if version == '1.5' and digest not in speakers:
                if len(speakers) >= 32:
                    raise HTTPException(429, 'speaker cache limit reached; restart this test worker to clear')
                model.registry_speaker(digest, [str(path)])
                speakers[digest] = str(path)
        return str(path), digest

    async def infer(text: str, ref: str, speaker: str) -> tuple:
        if version == '1.5':
            return await model.infer_with_ref_audio_embed(speaker, text)
        return await model.infer(spk_audio_prompt=ref, text=text, output_path=None)

    @app.get('/health')
    async def health() -> dict:
        from collections import Counter
        activations = Counter(type(m).__module__ for m in model.bigvgan.modules()
                              if type(m).__name__ == 'Activation1d')
        return {'version': version, 'backend': cfg['backend'], 'streaming': cfg['streaming'],
                'cuda_kernel_preloaded': model.use_cuda_kernel, 'vocoder_activations': dict(activations),
                'gpt_wrapper_dtype': str(next(model.gpt.parameters()).dtype),
                'vocoder_dtype': str(next(model.bigvgan.parameters()).dtype),
                'grad_enabled': torch.is_grad_enabled(),
                'sample_rate': cfg['sample_rate']}

    @app.post('/v1/audio/speech')
    async def speech(request: Request) -> Response:
        payload = await request.json()
        text = payload.get('input', '')
        if not isinstance(text, str) or not text.strip() or len(text) > 3000:
            raise HTTPException(400, 'input must contain 1–3000 characters')
        if float(payload.get('speed', 1.0)) != 1.0:
            raise HTTPException(400, 'this 1.5/2 adapter currently supports speed=1.0 only')
        streaming = bool(payload.get('stream', False))
        fmt = payload.get('response_format', 'pcm' if streaming else 'wav')
        if fmt != ('pcm' if streaming else 'wav'):
            raise HTTPException(400, 'use pcm for streaming, wav for nonstream')
        ref, speaker = await reference(payload)
        hotwords = payload.get('hotwords', [])
        if not isinstance(hotwords, list) or not all(isinstance(x, str) for x in hotwords):
            raise HTTPException(400, 'hotwords must be a list of strings')
        if not streaming:
            sr, wav = await infer(text, ref, speaker)
            buf = io.BytesIO()
            sf.write(buf, wav, sr, format='WAV', subtype='PCM_16')
            return Response(buf.getvalue(), media_type='audio/wav')

        async def audio_chunks():
            if version == '1.5':
                from sentence_stream import stream_sentences
                async for pcm in stream_sentences(model, speaker, text, hotwords,
                                              cfg['first_sentence_limit']):
                    if await request.is_disconnected():
                        return
                    yield pcm
            else:
                async for chunk in model.stream_infer(
                    spk_audio_prompt=ref, text=text, request_id=hashlib.sha256(str(id(request)).encode()).hexdigest(),
                    stream_chunk_tokens=cfg['stream_chunk_tokens'],
                    first_chunk_diffusion_steps=cfg['first_chunk_diffusion_steps'],
                    diffusion_steps=cfg['diffusion_steps'], incremental_decode=cfg['incremental_decode'],
                ):
                    yield chunk.pcm
        return StreamingResponse(audio_chunks(), media_type='application/octet-stream',
                                 headers={'X-Sample-Rate': str(cfg['sample_rate']), 'X-Streaming-Strategy': cfg['streaming']})

    print(json.dumps({'ready': version, 'config': cfg}, ensure_ascii=False), flush=True)
    await uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=cfg['port'])).serve()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', required=True, choices=['1.5', '2'])
    parser.add_argument('--check-spawn-registration', action='store_true')
    args = parser.parse_args()
    if args.check_spawn_registration:
        import multiprocessing
        ctx = multiprocessing.get_context('spawn')
        queue = ctx.Queue()
        worker = ctx.Process(target=check_worker_registry, args=(queue,))
        worker.start()
        worker.join(60)
        if worker.is_alive():
            worker.terminate()
            raise RuntimeError('spawn registration test timed out')
        assert worker.exitcode == 0 and queue.get(timeout=5), 'custom model missing in spawned worker'
        print('spawn registration: OK', flush=True)
    else:
        asyncio.run(main(args.version))
