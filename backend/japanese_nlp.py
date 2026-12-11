"""Japanese text processing: accurate kanji-only Furigana (ruby tokens) & sentence helpers."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Optional

from .schemas import RubyToken

logger = logging.getLogger("kotosub.nlp")

# CJK Unified Ideographs + Extension A + Japanese iteration mark (々)
_KANJI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf々〆ヵヶ]")
_HIRAGANA_RE = re.compile(r"[\u3040-\u309f]")
_SENTENCE_END_RE = re.compile(r"[。！？!?]\s*$")

_kakasi_instance: Optional[object] = None
_kakasi_checked = False


def _get_kakasi():
    """Lazy-initialize pykakasi if available."""
    global _kakasi_instance, _kakasi_checked
    if not _kakasi_checked:
        _kakasi_checked = True
        try:
            import pykakasi  # type: ignore

            _kakasi_instance = pykakasi.kakasi()
            logger.info("pykakasi initialized for Japanese Furigana generation.")
        except Exception as exc:
            logger.warning("pykakasi unavailable; Furigana will degrade gracefully: %s", exc)
            _kakasi_instance = None
    return _kakasi_instance


def is_furigana_available() -> bool:
    """Return True if pykakasi is installed and ready."""
    return _get_kakasi() is not None


def contains_kanji(text: str) -> bool:
    return bool(_KANJI_RE.search(text))


def is_sentence_boundary(text: str) -> bool:
    return bool(_SENTENCE_END_RE.search(text.strip()))


def _split_okurigana(surface: str, reading: str) -> list[RubyToken]:
    """Attach furigana strictly to kanji segments, trimming shared hiragana prefix/suffix.

    Example:
        surface="食べる", reading="たべる" -> [RubyToken("食", "た", True), RubyToken("べる", "べる", False)]
        surface="お金",   reading="おかね" -> [RubyToken("お", "お", False), RubyToken("金", "かね", True)]
    """
    if not surface:
        return []
    if not contains_kanji(surface) or not reading or surface == reading:
        return [RubyToken(surface=surface, reading=reading or surface, is_kanji=False)]

    # Strip matching leading hiragana prefix (e.g. お金 -> お + 金)
    prefix_len = 0
    max_prefix = min(len(surface), len(reading))
    while (
        prefix_len < max_prefix
        and surface[prefix_len] == reading[prefix_len]
        and not contains_kanji(surface[prefix_len])
    ):
        prefix_len += 1

    # Strip matching trailing hiragana suffix (e.g. 食べる -> 食 + べる)
    suffix_len = 0
    rem_s = len(surface) - prefix_len
    rem_r = len(reading) - prefix_len
    max_suffix = min(rem_s, rem_r)
    while (
        suffix_len < max_suffix
        and surface[len(surface) - 1 - suffix_len] == reading[len(reading) - 1 - suffix_len]
        and not contains_kanji(surface[len(surface) - 1 - suffix_len])
    ):
        suffix_len += 1

    tokens: list[RubyToken] = []
    if prefix_len > 0:
        pref = surface[:prefix_len]
        tokens.append(RubyToken(surface=pref, reading=pref, is_kanji=False))

    core_s = surface[prefix_len : len(surface) - suffix_len if suffix_len > 0 else len(surface)]
    core_r = reading[prefix_len : len(reading) - suffix_len if suffix_len > 0 else len(reading)]

    if core_s:
        is_k = contains_kanji(core_s) and bool(core_r) and core_s != core_r
        tokens.append(RubyToken(surface=core_s, reading=core_r if is_k else core_s, is_kanji=is_k))

    if suffix_len > 0:
        suff = surface[len(surface) - suffix_len :]
        tokens.append(RubyToken(surface=suff, reading=suff, is_kanji=False))

    return tokens


@lru_cache(maxsize=2048)
def _tokenize_cached(text: str) -> tuple[tuple[str, str, bool], ...]:
    kakasi = _get_kakasi()
    if kakasi is None or not text:
        return ((text, text, False),) if text else ()

    raw_items = kakasi.convert(text)
    result: list[tuple[str, str, bool]] = []
    for item in raw_items:
        orig = str(item.get("orig", ""))
        hira = str(item.get("hira", ""))
        if not orig:
            continue
        if contains_kanji(orig):
            for tok in _split_okurigana(orig, hira):
                result.append((tok.surface, tok.reading, tok.is_kanji))
        else:
            result.append((orig, orig, False))
    return tuple(result)


def tokenize_furigana(text: str) -> list[RubyToken]:
    """Convert Japanese text into a list of RubyTokens for clean Furigana rendering."""
    cleaned = text.strip()
    if not cleaned:
        return []
    return [
        RubyToken(surface=s, reading=r, is_kanji=k)
        for s, r, k in _tokenize_cached(cleaned)
    ]


def to_plain_reading(text: str) -> str:
    """Return full Hiragana reading string for a Japanese phrase."""
    kakasi = _get_kakasi()
    if kakasi is None or not text.strip():
        return text
    return "".join(str(item.get("hira", item.get("orig", ""))) for item in kakasi.convert(text))
