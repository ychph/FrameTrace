"""Lightweight OCR text deduplication & typo-tolerant n-gram plagiarism check."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import html
import re

from .ocr_engine import OcrItem
from .panel_segment import UiPanelBox, group_ocr_by_panel

# High-frequency generic game UI labels that should NOT trigger text plagiarism alerts
GENERIC_GAME_TERMS = {
    "确认", "取消", "返回", "开始", "开始游戏", "继续", "暂停", "设置", "背包", "商店",
    "任务", "成就", "商城", "抽卡", "召唤", "强化", "升级", "突破", "装备", "技能",
    "属性", "生命", "生命值", "攻击", "攻击力", "防御", "防御力", "暴击", "暴击率",
    "冷却", "冷却时间", "等级", "经验", "金币", "钻石", "体力", "胜利", "失败", "结算",
    "确定", "关闭", "跳过", "自动", "战斗", "编队", "图鉴", "好友", "邮件", "公告",
    "ok", "cancel", "back", "start", "play", "pause", "settings", "shop", "bag",
    "inventory", "skills", "attack", "defense", "hp", "mp", "lv", "level", "gold",
    "victory", "defeat", "continue", "skip", "auto", "close", "confirm", "equip",
}

_CLEAN_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")
_PURE_NUM_RE = re.compile(r"^[0-9.%+\-/:,kKwW万千]+$")
_SYSTEM_META_RE = re.compile(r"(?:https?://|uid[:：\s]*\d+|ver(?:sion)?\.?\s*\d+\.\d+|\d{4}[-/]\d{1,2}[-/]\d{1,2})", re.I)
# Sort longest first so compound generic terms strip cleanly
_SORTED_GENERIC_TERMS = sorted(GENERIC_GAME_TERMS, key=len, reverse=True)


@dataclass
class TextBlock:
    """Merged multi-line text block (skill description, tutorial, item lore) on a frame."""

    frame_idx: int
    timestamp_sec: float
    raw_text: str
    normalized_text: str


@dataclass
class TextMatch:
    """Matched long-text pair across Video A and Video B."""

    frame_idx_a: int
    frame_idx_b: int
    timestamp_a: float
    timestamp_b: float
    text_a: str
    text_b: str
    ngram_score: float
    seq_score: float
    combined_score: float
    longest_common_run: int = 0
    highlight_html_a: str = ""
    highlight_html_b: str = ""


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation/spaces while preserving CJK & alphanumeric chars."""
    cleaned = _CLEAN_RE.sub("", text).lower()
    return cleaned


def is_meaningful_game_text(raw_text: str, min_chars: int = 10) -> bool:
    """
    Keep only descriptive sentences/mechanisms, filtering:
    - Short labels (< min_chars) and low-entropy repetitive strings
    - Pure numbers, system metadata (UID / version / URL / date)
    - Concatenated generic UI button/stat combinations (e.g. "确认 取消 返回 设置 背包 商店")
    """
    if not raw_text or _SYSTEM_META_RE.search(raw_text):
        return False

    norm = normalize_text(raw_text)
    if len(norm) < min_chars:
        return False
    if norm in GENERIC_GAME_TERMS:
        return False
    if _PURE_NUM_RE.match(norm):
        return False

    # Require enough distinct characters (rejects repetitive filler like "哈哈哈哈哈哈哈哈哈哈")
    if len(set(norm)) < 6:
        return False

    # Filter strings that are mostly numbers (e.g. "HP 1200/1200 MP 300")
    non_digit_chars = sum(1 for ch in norm if not ch.isdigit())
    if non_digit_chars < max(6, int(len(norm) * 0.5)):
        return False

    # Strip known generic UI boilerplate terms & digits; require real descriptive substance left
    residual = re.sub(r"\d+", "", norm)
    for term in _SORTED_GENERIC_TERMS:
        if len(term) >= 2 and term in residual:
            residual = residual.replace(term, "")
    if len(residual) < 6:
        return False

    return True


def _merge_lines_into_blocks(
    ocr_items: list[OcrItem],
    frame_idx: int,
    timestamp_sec: float,
    line_gap_y: float,
    align_gap_x: float,
) -> list[TextBlock]:
    if not ocr_items:
        return []

    sorted_items = sorted(ocr_items, key=lambda it: (it.y0, it.x0))
    groups: list[list[OcrItem]] = []

    for item in sorted_items:
        placed = False
        for grp in groups:
            last = grp[-1]
            same_column = abs(item.x0 - last.x0) <= align_gap_x or abs(item.cx - last.cx) <= align_gap_x
            close_vert = -0.01 <= (item.y0 - last.y1) <= line_gap_y
            same_line = abs(item.cy - last.cy) <= 0.025 and 0 <= (item.x0 - last.x1) <= 0.06
            if (same_column and close_vert) or same_line:
                grp.append(item)
                placed = True
                break
        if not placed:
            groups.append([item])

    blocks: list[TextBlock] = []
    for grp in groups:
        raw = " ".join(it.text.strip() for it in grp).strip()
        if is_meaningful_game_text(raw):
            blocks.append(
                TextBlock(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    raw_text=raw,
                    normalized_text=normalize_text(raw),
                )
            )
    return blocks


def build_text_blocks(
    ocr_items: list[OcrItem],
    frame_idx: int,
    timestamp_sec: float,
    line_gap_y: float = 0.055,
    align_gap_x: float = 0.14,
    panels: list[UiPanelBox] | None = None,
) -> list[TextBlock]:
    """
    Merge adjacent OCR lines into coherent paragraph/tooltip blocks.
    When UI panels are provided, merging is strictly scoped within each panel container
    so neighboring cards or sidebars never bleed into each other.
    """
    if not ocr_items:
        return []

    if not panels:
        return _merge_lines_into_blocks(ocr_items, frame_idx, timestamp_sec, line_gap_y, align_gap_x)

    grouped, unboxed = group_ocr_by_panel(ocr_items, panels)
    blocks: list[TextBlock] = []
    for p_items in grouped.values():
        blocks.extend(_merge_lines_into_blocks(p_items, frame_idx, timestamp_sec, line_gap_y, align_gap_x))
    if unboxed:
        blocks.extend(_merge_lines_into_blocks(unboxed, frame_idx, timestamp_sec, line_gap_y, align_gap_x))
    return blocks


def char_ngrams(text: str, n: int = 2) -> set[str]:
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def build_highlighted_diff_html(
    text_a: str,
    text_b: str,
    min_run_chars: int = 2,
) -> tuple[str, str, int]:
    """
    Highlight contiguous matching character spans (>= min_run_chars) between text_a and text_b.
    Returns (html_a, html_b, longest_common_run_length).
    """
    matcher = SequenceMatcher(None, text_a, text_b, autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size >= min_run_chars]
    longest = max((b.size for b in blocks), default=0)

    def _render(src: str, spans: list[tuple[int, int]]) -> str:
        parts: list[str] = []
        cursor = 0
        for start, length in spans:
            if start > cursor:
                parts.append(html.escape(src[cursor:start]))
            parts.append(f'<mark class="hl">{html.escape(src[start : start + length])}</mark>')
            cursor = start + length
        if cursor < len(src):
            parts.append(html.escape(src[cursor:]))
        return "".join(parts)

    html_a = _render(text_a, [(b.a, b.size) for b in blocks])
    html_b = _render(text_b, [(b.b, b.size) for b in blocks])
    return html_a, html_b, longest


def compute_text_similarity(norm_a: str, norm_b: str) -> tuple[float, float, float]:
    """
    Compute OCR-typo-tolerant similarity combining character 2-gram/3-gram Dice
    and SequenceMatcher ratio.
    """
    if not norm_a or not norm_b:
        return 0.0, 0.0, 0.0

    g2_a, g2_b = char_ngrams(norm_a, 2), char_ngrams(norm_b, 2)
    g3_a, g3_b = char_ngrams(norm_a, 3), char_ngrams(norm_b, 3)

    dice2 = (2.0 * len(g2_a & g2_b)) / (len(g2_a) + len(g2_b)) if (g2_a and g2_b) else 0.0
    dice3 = (2.0 * len(g3_a & g3_b)) / (len(g3_a) + len(g3_b)) if (g3_a and g3_b) else 0.0
    ngram_score = 0.55 * dice2 + 0.45 * dice3

    seq_score = SequenceMatcher(None, norm_a, norm_b).ratio()
    combined = 0.6 * ngram_score + 0.4 * seq_score
    return round(ngram_score, 4), round(seq_score, 4), round(combined, 4)


def match_text_blocks(
    blocks_a: list[TextBlock],
    blocks_b: list[TextBlock],
    min_score: float = 0.48,
    top_k: int = 12,
) -> list[TextMatch]:
    """Cross-compare descriptive text blocks across Video A and Video B."""
    matches: list[TextMatch] = []
    seen_texts: set[tuple[str, str]] = set()

    for ba in blocks_a:
        for bb in blocks_b:
            key = (ba.normalized_text, bb.normalized_text)
            if key in seen_texts:
                continue
            ng, seq, comb = compute_text_similarity(ba.normalized_text, bb.normalized_text)
            if comb >= min_score:
                seen_texts.add(key)
                hl_a, hl_b, lcs_run = build_highlighted_diff_html(ba.raw_text, bb.raw_text)
                matches.append(
                    TextMatch(
                        frame_idx_a=ba.frame_idx,
                        frame_idx_b=bb.frame_idx,
                        timestamp_a=ba.timestamp_sec,
                        timestamp_b=bb.timestamp_sec,
                        text_a=ba.raw_text,
                        text_b=bb.raw_text,
                        ngram_score=ng,
                        seq_score=seq,
                        combined_score=comb,
                        longest_common_run=lcs_run,
                        highlight_html_a=hl_a,
                        highlight_html_b=hl_b,
                    )
                )

    matches.sort(key=lambda m: (m.combined_score, min(len(m.text_a), len(m.text_b))), reverse=True)
    return matches[:top_k]


def match_text_blocks_fast(
    blocks_a: list[TextBlock],
    blocks_b: list[TextBlock],
    min_score: float = 0.50,
    top_k: int = 50,
    min_shared_trigrams: int = 2,
    max_candidates_per_query: int = 12,
) -> list[TextMatch]:
    """
    Inverted 3-gram index accelerated text matcher for large plaintext game corpora
    (thousands of localization strings).

    1. Indexes rare 3-grams of blocks_b (pruning high-frequency boilerplate trigrams >20% DF).
    2. For each block in blocks_a, scores only top candidate blocks sharing >= min_shared_trigrams.
    3. Falls back to exact match_text_blocks when corpus sizes are small (<150).
    """
    if not blocks_a or not blocks_b:
        return []
    if len(blocks_a) * len(blocks_b) <= 22_500:
        return match_text_blocks(blocks_a, blocks_b, min_score=min_score, top_k=top_k)

    # Build inverted trigram index on blocks_b
    inv_index: dict[str, list[int]] = defaultdict(list)
    for idx_b, bb in enumerate(blocks_b):
        for tg in char_ngrams(bb.normalized_text, 3):
            inv_index[tg].append(idx_b)

    # Prune overly common trigrams (automatic boilerplate TF-IDF filter)
    max_df = max(25, int(len(blocks_b) * 0.20))
    inv_index = {tg: postings for tg, postings in inv_index.items() if len(postings) <= max_df}

    matches: list[TextMatch] = []
    seen_texts: set[tuple[str, str]] = set()

    for ba in blocks_a:
        hits: Counter[int] = Counter()
        for tg in char_ngrams(ba.normalized_text, 3):
            postings = inv_index.get(tg)
            if postings:
                for idx_b in postings:
                    hits[idx_b] += 1

        if not hits:
            continue

        for idx_b, overlap_cnt in hits.most_common(max_candidates_per_query):
            if overlap_cnt < min_shared_trigrams:
                break
            bb = blocks_b[idx_b]
            key = (ba.normalized_text, bb.normalized_text)
            if key in seen_texts:
                continue
            ng, seq, comb = compute_text_similarity(ba.normalized_text, bb.normalized_text)
            if comb >= min_score:
                seen_texts.add(key)
                hl_a, hl_b, lcs_run = build_highlighted_diff_html(ba.raw_text, bb.raw_text)
                matches.append(
                    TextMatch(
                        frame_idx_a=ba.frame_idx,
                        frame_idx_b=bb.frame_idx,
                        timestamp_a=ba.timestamp_sec,
                        timestamp_b=bb.timestamp_sec,
                        text_a=ba.raw_text,
                        text_b=bb.raw_text,
                        ngram_score=ng,
                        seq_score=seq,
                        combined_score=comb,
                        longest_common_run=lcs_run,
                        highlight_html_a=hl_a,
                        highlight_html_b=hl_b,
                    )
                )

    matches.sort(key=lambda m: (m.combined_score, min(len(m.text_a), len(m.text_b))), reverse=True)
    return matches[:top_k]
