"""Small generic text helpers for the public sentence streaming adapter.

The model's own tokenizer performs token-length splitting. This frontend has no
organization vocabulary, pronunciation dictionary, or private-source dependency.
"""
from __future__ import annotations
import re
import unicodedata

_ANNOTATION = re.compile(r'\[(?:[^\[\]|]+\|)?([a-zA-Z]+[1-5])\]')
_PLATE = re.compile(r'[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼港澳台][A-Z]·?[A-Z0-9]{5,6}')
_PUNCTUATION = frozenset('、，。！？；;：:,.!?…')


def replace_pinyin_annotations(text: str) -> str:
    """Turn explicit [word|pin1] or [pin1] annotations into pinyin tokens."""
    return _ANNOTATION.sub(lambda match: match[1], text)


def hotwords_replace(text: str, hotwords: list[str] | None = None) -> str:
    """Apply caller-provided annotations or quote explicitly supplied hotwords."""
    for word in hotwords or []:
        if not word:
            continue
        literal = re.sub(r'\[([^\[\]|]+)\|[a-zA-Z]+[1-5]\]', r'\1', word)
        pronunciation = replace_pinyin_annotations(word)
        text = text.replace(literal, pronunciation if pronunciation != word else f"'{word}'")
    return text


def space_license_plates_in_text(text: str) -> str:
    """Spell common mainland Chinese plate forms one character at a time."""
    return _PLATE.sub(lambda match: ' '.join(match[0].replace('·', '')), text)


def replace_greek_letters(text: str) -> str:
    """Expand Greek letters to Unicode English names without a vocabulary table."""
    result = []
    for char in text:
        name = unicodedata.name(char, '')
        if name.startswith(('GREEK SMALL LETTER ', 'GREEK CAPITAL LETTER ')):
            result.append(name.split(' LETTER ', 1)[1].replace('FINAL ', '').title())
        else:
            result.append(char)
    return ''.join(result)


def split_phrases(text: str) -> list[str]:
    """Split at punctuation, preserve decimal points, and collapse punctuation runs.

    An unpunctuated tail gets a comma for the speech normalizer. Token length
    limits are delegated to the shipped model tokenizer, not this character pass.
    """
    pieces = []
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        decimal = char == '.' and index > 0 and index + 1 < len(text) and text[index - 1].isdigit() and text[index + 1].isdigit()
        if char not in _PUNCTUATION or decimal:
            index += 1
            continue
        body = text[start:index].strip()
        if body:
            pieces.append(body + char)
        index += 1
        while index < len(text) and text[index] in _PUNCTUATION:
            index += 1
        start = index
    tail = text[start:].strip()
    if tail:
        pieces.append(tail + ',')
    return pieces
