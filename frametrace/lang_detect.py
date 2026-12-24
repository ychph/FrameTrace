"""Lightweight language classifier distinguishing Chinese (zh), Japanese (ja), and English (en)."""

from __future__ import annotations

import re

_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]")  # Hiragana & Katakana
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")

LANG_LABELS = {
    "zh": "中文 (zh)",
    "ja": "日文 (ja)",
    "en": "英文 (en)",
    "mixed": "混合 (mixed)",
    "unknown": "未识别 (unknown)",
}


def detect_language(text: str) -> str:
    """
    Classify text into 'zh', 'ja', 'en', 'mixed', or 'unknown'.

    Key rule:
    - Any presence of Japanese Kana (Hiragana/Katakana) alongside CJK/text strongly identifies 'ja'.
    - Predominantly CJK Hanzi without Kana identifies 'zh'.
    - Predominantly Latin letters identifies 'en'.
    """
    if not text or not text.strip():
        return "unknown"

    kana_cnt = len(_KANA_RE.findall(text))
    cjk_cnt = len(_CJK_RE.findall(text))
    latin_cnt = len(_LATIN_RE.findall(text))
    total = kana_cnt + cjk_cnt + latin_cnt
    if total == 0:
        return "unknown"

    # Japanese: Kana is a definitive marker
    if kana_cnt >= 2 or (kana_cnt >= 1 and (kana_cnt + cjk_cnt) >= latin_cnt):
        if latin_cnt > (kana_cnt + cjk_cnt) * 2.5:
            return "mixed"
        return "ja"

    cjk_ratio = cjk_cnt / total
    latin_ratio = latin_cnt / total

    if cjk_ratio >= 0.45:
        return "zh"
    if latin_ratio >= 0.65:
        return "en"
    if cjk_cnt > 0 and latin_cnt > 0:
        return "mixed"
    return "unknown"


def detect_language_from_samples(game_name: str, texts: list[str] | None = None) -> str:
    """Combine manual game name and OCR text samples to determine primary language."""
    combined_parts = [game_name.strip()] if game_name else []
    if texts:
        combined_parts.extend(t.strip() for t in texts[:40] if t and t.strip())
    return detect_language(" ".join(combined_parts))
