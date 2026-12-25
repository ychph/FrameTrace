"""Aspect-ratio-invariant UI layout comparison via Sweep-Line Discretization & 5-Zone Anchors."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

import cv2
import numpy as np

from .panel_segment import UiPanelBox, detect_ui_panels


@dataclass(frozen=True)
class LayoutTopology:
    """Discrete, coordinate-free representation of a screen's UI layout."""

    h_sequence: tuple[str, ...]       # Horizontal sweep-line band sequence (left -> right)
    v_sequence: tuple[str, ...]       # Vertical sweep-line band sequence (top -> bottom)
    relation_vec: np.ndarray          # Spatial adjacency + quadrant distribution vector
    panel_count: int


def _cluster_coords(coords: list[float], tol: float = 0.025) -> list[float]:
    """Merge nearly identical boundary coordinates to absorb minor alignment jitter."""
    if not coords:
        return []
    ordered = sorted(coords)
    merged: list[float] = [ordered[0]]
    for c in ordered[1:]:
        if c - merged[-1] <= tol:
            merged[-1] = 0.5 * (merged[-1] + c)
        else:
            merged.append(c)
    return merged


def _shape_code(box: UiPanelBox, img_aspect: float = 1.0) -> str:
    """Classify widget REAL pixel aspect shape into Wide (W), Tall (V), or Square-ish (S)."""
    w = max(1e-4, (box.x1 - box.x0) * img_aspect)
    h = max(1e-4, box.y1 - box.y0)
    ratio = w / h
    if ratio >= 1.65:
        return "W"
    if ratio <= 0.62:
        return "V"
    return "S"


def _band_code(center: float, labels: tuple[str, str, str]) -> str:
    if center < 0.34:
        return labels[0]
    if center > 0.66:
        return labels[2]
    return labels[1]


def _detect_layout_boxes(frame_bgr: np.ndarray) -> list[UiPanelBox]:
    """
    Detect panels & HUD widgets with area thresholds scaled to `short_edge^2` so the
    exact same physical widget (e.g. a 46x46 skill slot) is detected consistently
    whether the screen is 4:3, 16:9, or 21:9 ultrawide.
    """
    h, w = frame_bgr.shape[:2]
    short_sq = float(min(h, w) ** 2)
    frame_area = max(1.0, float(h * w))
    # Equivalent to 1.0% of a square viewport regardless of how wide the screen gets
    min_ratio = max(0.004, (0.012 * short_sq) / frame_area)

    panels = detect_ui_panels(
        frame_bgr,
        min_area_ratio=min_ratio,
        max_area_ratio=0.82,
        min_rectangularity=0.55,
    )
    panels_by_area = sorted(panels, key=lambda p: p.area, reverse=True)[:24]
    return sorted(panels_by_area, key=lambda p: (round(p.y0, 2), round(p.x0, 2)))


def extract_sweep_topology(
    frame_bgr: np.ndarray,
    boxes: list[UiPanelBox] | None = None,
) -> LayoutTopology:
    """
    Discretize UI boxes into coordinate-free horizontal & vertical sweep-line sequences
    plus a pairwise spatial-relation histogram (left-of, above, contains, aligned, quadrant).

    Because only boundary ordering and relative relationships are recorded (and consecutive
    identical bands are run-length collapsed), stretching the screen aspect ratio (e.g.
    4:3 -> 16:9 -> 21:9) preserves the topology sequences.
    """
    h, w = frame_bgr.shape[:2]
    img_aspect = float(w) / max(1.0, float(h))

    if boxes is None:
        boxes = _detect_layout_boxes(frame_bgr)

    if not boxes:
        return LayoutTopology(
            h_sequence=(),
            v_sequence=(),
            relation_vec=np.zeros(14, dtype=np.float32),
            panel_count=0,
        )

    # 1. Horizontal Sweep (left -> right across X boundaries)
    x_bounds = _cluster_coords([0.0, 1.0] + [b.x0 for b in boxes] + [b.x1 for b in boxes])
    h_tokens: list[str] = []
    for i in range(len(x_bounds) - 1):
        mid_x = 0.5 * (x_bounds[i] + x_bounds[i + 1])
        if (x_bounds[i + 1] - x_bounds[i]) < 0.012:
            continue
        crossed = [b for b in boxes if b.x0 <= mid_x <= b.x1]
        if not crossed:
            tok = "0"
        else:
            crossed.sort(key=lambda b: 0.5 * (b.y0 + b.y1))
            sigs = [
                f"{_band_code(0.5 * (b.y0 + b.y1), ('T', 'M', 'B'))}{_shape_code(b, img_aspect)}"
                for b in crossed[:5]
            ]
            tok = f"{min(len(crossed), 5)}:{','.join(sigs)}"
        if not h_tokens or h_tokens[-1] != tok:
            h_tokens.append(tok)

    # 2. Vertical Sweep (top -> bottom across Y boundaries)
    y_bounds = _cluster_coords([0.0, 1.0] + [b.y0 for b in boxes] + [b.y1 for b in boxes])
    v_tokens: list[str] = []
    for i in range(len(y_bounds) - 1):
        mid_y = 0.5 * (y_bounds[i] + y_bounds[i + 1])
        if (y_bounds[i + 1] - y_bounds[i]) < 0.012:
            continue
        crossed = [b for b in boxes if b.y0 <= mid_y <= b.y1]
        if not crossed:
            tok = "0"
        else:
            crossed.sort(key=lambda b: 0.5 * (b.x0 + b.x1))
            sigs = [
                f"{_band_code(0.5 * (b.x0 + b.x1), ('L', 'C', 'R'))}{_shape_code(b, img_aspect)}"
                for b in crossed[:5]
            ]
            tok = f"{min(len(crossed), 5)}:{','.join(sigs)}"
        if not v_tokens or v_tokens[-1] != tok:
            v_tokens.append(tok)

    # 3. Pairwise Spatial Relation & 5-Anchor Quadrant Distribution Vector (14 dims)
    rel = np.zeros(14, dtype=np.float32)
    for b in boxes:
        cx, cy = 0.5 * (b.x0 + b.x1), 0.5 * (b.y0 + b.y1)
        if 0.30 <= cx <= 0.70 and 0.28 <= cy <= 0.72:
            rel[4] += 1.0
        elif cx < 0.5 and cy < 0.5:
            rel[0] += 1.0
        elif cx >= 0.5 and cy < 0.5:
            rel[1] += 1.0
        elif cx < 0.5 and cy >= 0.5:
            rel[2] += 1.0
        else:
            rel[3] += 1.0

        sc = _shape_code(b, img_aspect)
        rel[5 if sc == "W" else (6 if sc == "S" else 7)] += 1.0

    n = len(boxes)
    for i in range(n):
        a = boxes[i]
        acx, acy = 0.5 * (a.x0 + a.x1), 0.5 * (a.y0 + a.y1)
        for j in range(i + 1, n):
            b = boxes[j]
            bcx, bcy = 0.5 * (b.x0 + b.x1), 0.5 * (b.y0 + b.y1)
            if a.x1 <= b.x0 + 0.02 or b.x1 <= a.x0 + 0.02:
                rel[8] += 1.0  # strictly left/right separated
            if a.y1 <= b.y0 + 0.02 or b.y1 <= a.y0 + 0.02:
                rel[9] += 1.0  # strictly above/below separated
            a_in_b = b.x0 <= a.x0 and a.x1 <= b.x1 and b.y0 <= a.y0 and a.y1 <= b.y1
            b_in_a = a.x0 <= b.x0 and b.x1 <= a.x1 and a.y0 <= b.y0 and b.y1 <= a.y1
            if a_in_b or b_in_a:
                rel[10] += 1.0  # containment / nested modal
            if abs(acy - bcy) <= 0.08:
                rel[11] += 1.0  # horizontally aligned row (e.g. skill bar slots)
            if abs(acx - bcx) <= 0.08:
                rel[12] += 1.0  # vertically aligned column
            ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
            iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
            if ix * iy > 0 and not (a_in_b or b_in_a):
                rel[13] += 1.0

    # Normalize the 3 sub-blocks separately so pairwise counts don't drown out quadrant counts
    for sl in (slice(0, 5), slice(5, 8), slice(8, 14)):
        norm = float(np.linalg.norm(rel[sl]))
        if norm > 1e-6:
            rel[sl] /= norm

    total_norm = float(np.linalg.norm(rel))
    if total_norm > 1e-6:
        rel /= total_norm

    return LayoutTopology(
        h_sequence=tuple(h_tokens),
        v_sequence=tuple(v_tokens),
        relation_vec=rel,
        panel_count=len(boxes),
    )


def compute_topology_similarity(topo_a: LayoutTopology, topo_b: LayoutTopology) -> float:
    """Compare two discrete Sweep-Line LayoutTopologies (0..1, aspect-ratio invariant)."""
    if topo_a.panel_count == 0 or topo_b.panel_count == 0:
        return 0.0

    h_sim = SequenceMatcher(None, topo_a.h_sequence, topo_b.h_sequence, autojunk=False).ratio()
    v_sim = SequenceMatcher(None, topo_a.v_sequence, topo_b.v_sequence, autojunk=False).ratio()
    rel_sim = float(np.clip(np.dot(topo_a.relation_vec, topo_b.relation_vec), 0.0, 1.0))

    # Mild penalty only if box counts are wildly incompatible (e.g. 2 vs 20)
    cnt_ratio = min(topo_a.panel_count, topo_b.panel_count) / max(topo_a.panel_count, topo_b.panel_count)
    score = (0.34 * h_sim + 0.34 * v_sim + 0.32 * rel_sim) * (0.70 + 0.30 * cnt_ratio)
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def _zone_hog_descriptor(patch_bgr: np.ndarray, grid: int = 4, orient_bins: int = 8) -> np.ndarray:
    """Compact 4x4 vectorized HOG descriptor for a single anchor zone."""
    resized = cv2.resize(patch_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = (gray - float(gray.mean())) / (float(gray.std()) + 1e-6)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = cv2.phase(gx, gy, angleInDegrees=True) % 180.0

    cell = 96 // grid
    num_cells = grid * grid
    mag_c = mag.reshape(grid, cell, grid, cell).transpose(0, 2, 1, 3).reshape(num_cells, -1)
    ang_c = ang.reshape(grid, cell, grid, cell).transpose(0, 2, 1, 3).reshape(num_cells, -1)

    b_idx = np.clip((ang_c / (180.0 / orient_bins)).astype(np.int32), 0, orient_bins - 1)
    offsets = (np.arange(num_cells, dtype=np.int32) * orient_bins)[:, None]
    hists = np.bincount((b_idx + offsets).ravel(), weights=mag_c.ravel(), minlength=num_cells * orient_bins)
    hists = hists.astype(np.float32).reshape(num_cells, orient_bins)
    hists /= np.linalg.norm(hists, axis=1, keepdims=True) + 1e-6

    dens = np.mean(mag_c > 0.65, axis=1, keepdims=True).astype(np.float32)
    vec = np.concatenate([hists, dens], axis=1).ravel().astype(np.float32)
    vec /= float(np.linalg.norm(vec) + 1e-8)
    return vec


def extract_anchor_zone_descriptor(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Extract a 5-zone corner-anchored visual descriptor (TL, TR, BL, BR, Center) sized
    relative to the short edge `S = min(H, W)`.

    Directly matches Unity/Unreal responsive UI anchoring: when a game scales from 4:3
    to 16:9 or 21:9, anchored corner HUDs keep constant proportions relative to screen
    height `S`, so the 5 zones stay aligned without aspect-ratio squishing.
    """
    h, w = frame_bgr.shape[:2]
    s = min(h, w)
    corner = max(32, int(round(s * 0.44)))
    cw = min(w, corner)
    ch = min(h, corner)

    center_side = max(48, int(round(s * 0.58)))
    cy0 = max(0, (h - center_side) // 2)
    cx0 = max(0, (w - center_side) // 2)

    zones = [
        frame_bgr[0:ch, 0:cw],                      # Top-Left anchor
        frame_bgr[0:ch, w - cw : w],                # Top-Right anchor
        frame_bgr[h - ch : h, 0:cw],                # Bottom-Left anchor
        frame_bgr[h - ch : h, w - cw : w],          # Bottom-Right anchor
        frame_bgr[cy0 : cy0 + center_side, cx0 : cx0 + center_side],  # Center modal/playfield
    ]
    vec = np.concatenate([_zone_hog_descriptor(z) for z in zones]).astype(np.float32)
    vec /= float(np.linalg.norm(vec) + 1e-8)
    return vec
