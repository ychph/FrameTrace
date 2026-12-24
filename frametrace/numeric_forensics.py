"""Numerical data forensics: stat-set clustering & linear-transformation invariance."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np

from .ocr_engine import OcrItem
from .panel_segment import UiPanelBox, group_ocr_by_panel


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Pearson correlation coefficient (avoids SciPy/NumPy ABI issues)."""
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.dot(xc, yc) / denom, -1.0, 1.0))


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    """Compute average ranks for 1D array (equivalent to scipy.stats.rankdata)."""
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    n = len(a)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation coefficient."""
    return _pearson_r(_rankdata_avg(x), _rankdata_avg(y))

# Matches numbers including decimals, percentages, and k/w suffixes
_NUM_PATTERN = re.compile(r"(?<![A-Za-z0-9])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*([%kKwW万千])?")
# Patterns to strip before extracting stat numbers: level/progress caps (1/99, 0/100) & timers (01:30)
_CAP_RATIO_RE = re.compile(r"(?<![0-9])\d{1,3}\s*/\s*(?:10|20|30|50|60|99|100|999)(?![0-9])")
_CLOCK_RE = re.compile(r"(?<![0-9])\d{1,2}:\d{2}(?::\d{2})?(?![0-9])")
# Common ubiquitous game cap/placeholder values that carry no unique balance signature
_COMMON_CAP_NUMBERS = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 50.0, 60.0, 99.0, 100.0, 999.0}


@dataclass
class NumericSet:
    """A spatially grouped set of numerical values extracted from a single frame."""

    frame_idx: int
    timestamp_sec: float
    values: list[float]
    raw_tokens: list[str]
    region_box: tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass
class NumericForensicMatch:
    """Detected mathematical relationship between two numeric sets across Video A and B."""

    frame_idx_a: int
    frame_idx_b: int
    timestamp_a: float
    timestamp_b: float
    values_a: list[float]
    values_b: list[float]
    pearson_r: float
    spearman_rho: float
    scale_m: float
    offset_b: float
    relation_label: str  # e.g. "线性缩放 (B ≈ 10.00×A + 50.0)" or "等比增长曲线"
    score: float


def parse_numbers_from_text(text: str) -> list[tuple[float, str]]:
    """Extract numeric values from OCR text, stripping level-cap ratios (1/99) and clock timers."""
    cleaned = _CLOCK_RE.sub(" ", text)
    cleaned = _CAP_RATIO_RE.sub(" ", cleaned)
    results: list[tuple[float, str]] = []
    for match in _NUM_PATTERN.finditer(cleaned):
        num_str = match.group(1).replace(",", "")
        suffix = match.group(2) or ""
        try:
            val = float(num_str)
        except ValueError:
            continue
        if suffix in {"k", "K", "千"}:
            val *= 1_000.0
        elif suffix in {"w", "W", "万"}:
            val *= 10_000.0
        results.append((val, match.group(0).strip()))
    return results


def is_trivial_sequence(values: list[float]) -> bool:
    """
    Filter out overly simple or ubiquitous numeric sets that cause false positives:
    - Fewer than 4 numbers (3-number sets correlate linearly far too easily by coincidence)
    - Fewer than 3 distinct values or zero variance ([0, 0, 0, 0])
    - Pure arithmetic progressions ([1, 2, 3, 4], [10, 20, 30, 40]) which have r=1.0 with every ladder
    - Sets composed exclusively of ubiquitous cap/placeholder numbers ({0, 1, 2, 5, 10, 50, 99, 100})
    """
    if len(values) < 4:
        return True
    arr = np.asarray(values, dtype=np.float64)
    if float(np.std(arr)) < 1e-6:
        return True

    distinct = {round(float(v), 4) for v in values}
    if len(distinct) < 3:
        return True

    # Reject pure equal-step arithmetic progressions like [10, 20, 30, 40] or [1, 2, 3, 4, 5]
    sorted_arr = np.sort(arr)
    diffs = np.diff(sorted_arr)
    if float(np.std(diffs)) < 1e-5 * max(1.0, float(np.mean(np.abs(diffs)))):
        return True

    # Reject sets where every single number is a generic UI cap/index placeholder
    if all(round(float(v), 4) in _COMMON_CAP_NUMBERS for v in values):
        return True

    return False


def _cluster_numeric_nodes_by_distance(
    num_nodes: list[tuple[OcrItem, list[tuple[float, str]]]],
    frame_idx: int,
    timestamp_sec: float,
    cluster_radius: float,
) -> list[NumericSet]:
    """Fallback spatial distance clustering for unboxed HUD numbers."""
    n = len(num_nodes)
    visited = [False] * n
    sets: list[NumericSet] = []

    for i in range(n):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        comp: list[int] = []
        while queue:
            cur = queue.pop()
            comp.append(cur)
            ci = num_nodes[cur][0]
            for j in range(n):
                if visited[j]:
                    continue
                cj = num_nodes[j][0]
                dist = math.hypot(ci.cx - cj.cx, ci.cy - cj.cy)
                if dist <= cluster_radius:
                    visited[j] = True
                    queue.append(j)

        comp.sort(key=lambda idx: (round(num_nodes[idx][0].cy, 2), round(num_nodes[idx][0].cx, 2)))
        vals: list[float] = []
        raws: list[str] = []
        x0, y0, x1, y1 = 1.0, 1.0, 0.0, 0.0
        for idx in comp:
            item, parsed = num_nodes[idx]
            x0 = min(x0, item.x0)
            y0 = min(y0, item.y0)
            x1 = max(x1, item.x1)
            y1 = max(y1, item.y1)
            for v, tok in parsed:
                vals.append(v)
                raws.append(tok)

        if 4 <= len(vals) <= 20 and not is_trivial_sequence(vals):
            sets.append(
                NumericSet(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    values=vals,
                    raw_tokens=raws,
                    region_box=(round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)),
                )
            )
    return sets


def extract_numeric_sets(
    ocr_items: list[OcrItem],
    frame_idx: int,
    timestamp_sec: float,
    cluster_radius: float = 0.28,
    panels: list[UiPanelBox] | None = None,
) -> list[NumericSet]:
    """
    Group numeric OCR items into clean NumericSets.

    Strategy:
    1. Panel-first grouping: if UI panel containers are detected, numbers inside the same
       panel/modal/card form a clean panel-scoped set (preventing cross-panel contamination
       from nearby currency bars and keeping wide two-column stat tables intact).
    2. Distance fallback: any unboxed HUD numbers are grouped by spatial proximity.
    """
    if not ocr_items:
        return []

    sets: list[NumericSet] = []
    if panels:
        panel_map = {p.panel_id: p for p in panels}
        grouped, unboxed = group_ocr_by_panel(ocr_items, panels)
        for pid, p_items in grouped.items():
            p_sorted = sorted(p_items, key=lambda it: (round(it.cy, 2), round(it.cx, 2)))
            vals: list[float] = []
            raws: list[str] = []
            for item in p_sorted:
                for v, tok in parse_numbers_from_text(item.text):
                    vals.append(v)
                    raws.append(tok)
            if 4 <= len(vals) <= 24 and not is_trivial_sequence(vals):
                box = panel_map[pid]
                sets.append(
                    NumericSet(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp_sec,
                        values=vals,
                        raw_tokens=raws,
                        region_box=(round(box.x0, 3), round(box.y0, 3), round(box.x1, 3), round(box.y1, 3)),
                    )
                )
        fallback_items = unboxed
    else:
        fallback_items = ocr_items

    num_nodes: list[tuple[OcrItem, list[tuple[float, str]]]] = []
    for item in fallback_items:
        parsed = parse_numbers_from_text(item.text)
        if parsed:
            num_nodes.append((item, parsed))

    if num_nodes:
        sets.extend(_cluster_numeric_nodes_by_distance(num_nodes, frame_idx, timestamp_sec, cluster_radius))

    return sets


def compare_numeric_pair(
    values_a: list[float],
    values_b: list[float],
) -> tuple[float, float, float, float, str, float] | None:
    """
    Compare two numeric lists for linear-transformation invariance (y = m*x + b)
    and rank-order similarity.

    Returns (pearson_r, spearman_rho, scale_m, offset_b, label, score) or None.
    """
    if is_trivial_sequence(values_a) or is_trivial_sequence(values_b):
        return None

    # Sort both sets to achieve permutation invariance (UI layouts may reorder stat rows)
    a = np.sort(np.asarray(values_a, dtype=np.float64))
    b = np.sort(np.asarray(values_b, dtype=np.float64))

    # If lengths differ slightly (e.g. one OCR missed 1 number), align to common length via interpolation
    # only if lengths are close; otherwise require exact length for high-precision forensics
    if len(a) != len(b):
        if abs(len(a) - len(b)) > 1 or min(len(a), len(b)) < 4:
            return None
        target_len = min(len(a), len(b))
        a = np.interp(np.linspace(0, 1, target_len), np.linspace(0, 1, len(a)), a)
        b = np.interp(np.linspace(0, 1, target_len), np.linspace(0, 1, len(b)), b)

    if float(np.std(a)) < 1e-6 or float(np.std(b)) < 1e-6:
        return None

    r_val = _pearson_r(a, b)
    rho_val = _spearman_rho(a, b)
    if np.isnan(r_val) or np.isnan(rho_val):
        return None

    r_val = float(r_val)
    rho_val = float(rho_val)

    # Fit linear transformation b ≈ m * a + c
    m, c = np.polyfit(a, b, 1)
    m = float(m)
    c = float(c)
    if m <= 0:
        return None

    # Also check exact-value match vs scaled linear match vs rank-curve match
    rel_err = float(np.mean(np.abs(b - (m * a + c)) / (np.abs(b) + 1e-6)))
    exact_err = float(np.mean(np.abs(b - a) / (np.abs(a) + 1e-6)))

    if exact_err < 0.02 and r_val >= 0.98:
        label = "数值组几乎完全一致"
        score = min(1.0, 0.96 + 0.04 * r_val)
    elif r_val >= 0.985 and rel_err < 0.06:
        if abs(c) < max(1.0, 0.03 * float(np.mean(np.abs(b)))):
            label = f"等比缩放关系 (B ≈ {m:.2f} × A)"
        else:
            sign = "+" if c >= 0 else "-"
            label = f"线性平移缩放 (B ≈ {m:.2f} × A {sign} {abs(c):.1f})"
        score = min(0.98, 0.72 * r_val + 0.26 * (1.0 - min(1.0, rel_err * 5.0)))
    elif r_val >= 0.95 and rho_val >= 0.95:
        label = f"高相关数值梯度 (r={r_val:.3f}, B ≈ {m:.2f} × A)"
        score = 0.6 * r_val + 0.3 * rho_val
    else:
        return None

    return (
        round(r_val, 4),
        round(rho_val, 4),
        round(m, 3),
        round(c, 2),
        label,
        round(float(score), 4),
    )


def match_numeric_sets(
    sets_a: list[NumericSet],
    sets_b: list[NumericSet],
    min_score: float = 0.85,
    top_k: int = 12,
) -> list[NumericForensicMatch]:
    """Cross-compare all extracted NumericSets between Video A and Video B."""
    matches: list[NumericForensicMatch] = []
    seen_pairs: set[tuple[tuple[float, ...], tuple[float, ...]]] = set()

    for sa in sets_a:
        for sb in sets_b:
            res = compare_numeric_pair(sa.values, sb.values)
            if res is None:
                continue
            r_val, rho_val, m, c, label, score = res
            if score < min_score:
                continue

            sig_a = tuple(round(v, 2) for v in sorted(sa.values))
            sig_b = tuple(round(v, 2) for v in sorted(sb.values))
            if (sig_a, sig_b) in seen_pairs:
                continue
            seen_pairs.add((sig_a, sig_b))

            matches.append(
                NumericForensicMatch(
                    frame_idx_a=sa.frame_idx,
                    frame_idx_b=sb.frame_idx,
                    timestamp_a=sa.timestamp_sec,
                    timestamp_b=sb.timestamp_sec,
                    values_a=[round(v, 2) for v in sorted(sa.values)],
                    values_b=[round(v, 2) for v in sorted(sb.values)],
                    pearson_r=r_val,
                    spearman_rho=rho_val,
                    scale_m=m,
                    offset_b=c,
                    relation_label=label,
                    score=score,
                )
            )

    matches.sort(key=lambda item: (item.score, len(item.values_a)), reverse=True)
    return matches[:top_k]
