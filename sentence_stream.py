"""IndexTTS 1.5 sentence streaming adapted to the vLLM 0.16 model return type."""
from __future__ import annotations
from collections.abc import AsyncIterator
from sentence_frontend import (hotwords_replace, replace_pinyin_annotations,
                               replace_greek_letters, space_license_plates_in_text,
                               split_phrases)


def prepare_sentences(tokenizer, text: str, hotwords: list[str] | None = None,
                      first_sentence_limit: int = 5) -> list[list[str]]:
    """Prepare phrases, then use the model tokenizer's native token splitter.

    first_sentence_limit is retained for profile compatibility; punctuation
    determines phrase boundaries. No organization-specific pronunciation rules
    or legacy tokenizer replacements are installed.
    """
    text = hotwords_replace(text, hotwords) if hotwords else replace_pinyin_annotations(text)
    text = replace_greek_letters(text.replace('-', ' '))
    sentences = []
    for phrase in split_phrases(text):
        tokens = tokenizer.tokenize(space_license_plates_in_text(phrase))
        sentences.extend(tokenizer.split_sentences(tokens))
    return [sentence for sentence in sentences if len(sentence) >= 2]


async def stream_sentences(model, speaker: str, text: str, hotwords: list[str] | None = None,
                      first_sentence_limit: int = 5) -> AsyncIterator[bytes]:
    """One complete vocoder decode per upstream sentence; no silence padding."""
    import numpy as np
    import torch
    sentences = prepare_sentences(model.tokenizer, text, hotwords, first_sentence_limit)
    conditioning = model.speaker_dict[speaker]['auto_conditioning']
    speaker_latent = model.speaker_dict[speaker]['speech_conditioning_latent']
    try:
        for sentence in sentences:
            ids = model.tokenizer.convert_tokens_to_ids(sentence)
            tokens = torch.tensor(ids, dtype=torch.int32, device=model.device).unsqueeze(0)
            codes = await model.gpt.inference_speech(speaker_latent, tokens)
            codes = torch.tensor(codes, dtype=torch.long, device=model.device).unsqueeze(0)
            lengths = torch.tensor([codes.shape[-1]], device=codes.device, dtype=codes.dtype)
            latent = model.gpt(speaker_latent, tokens,
                               torch.tensor([tokens.shape[-1]], device=model.device), codes,
                               lengths * model.gpt.mel_length_compression,
                               cond_mel_lengths=torch.tensor([speaker_latent.shape[-1]], device=model.device),
                               return_latent=True, clip_inputs=False)
            waveform, _ = model.bigvgan(latent, [x.transpose(1,2) for x in conditioning])
            waveform = torch.clamp(32767 * waveform.squeeze(1), -32767.0, 32767.0)
            pcm = waveform.cpu().to(torch.int16).numpy().T.astype(np.int16).tobytes()
            # Sentence streaming does not add silence padding between chunks.
            yield pcm
    finally:
        torch.cuda.empty_cache()
