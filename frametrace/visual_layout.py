"""Style-agnostic spatial visual distribution & UI skeleton comparison."""

from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np

from .device import ComputeBackend, cosine_similarity_matrix


@dataclass
class VisualMatchCandidate:
    """A high-similarity frame pair between Video A and Video B."""

    idx_a: int
    idx_b: int
    timestamp_a: float
    timestamp_b: float
    layout_score: float  # spatial grid structure similarity (0..1)
    skeleton_score: float  # UI edge/skeleton overlap similarity (0..1)
    combined_visual_score: float


def extract_spatial_grid_descriptor(
    frame_bgr: np.ndarray,
    grid_rows: int = 8,
    grid_cols: int = 8,
    orient_bins: int = 8,
) -> np.ndarray:
    """
    Extract a color-invariant spatial distribution descriptor (grid HOG + contrast density).

    Divides the frame into (grid_rows x grid_cols) cells. For each cell, computes:
    - an 8-bin gradient orientation histogram (captures UI borders, icons, layout geometry)
    - normalized edge density & luminance contrast (captures where HUD panels sit)
    Because it uses luminance gradients rather than raw RGB colors, it is strongly resilient
    to palette swaps / art-style reskins while remaining sensitive to layout distribution.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Normalize illumination per frame so bright/dark themes stay comparable
    mean = float(gray.mean())
    std = float(gray.std()) + 1e-6
    gray_norm = (gray - mean) / std

    gx = cv2.Sobel(gray_norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True) % 180.0  # unsigned orientation [0, 180)

    h, w = gray.shape
    cell_h = h // grid_rows
    cell_w = w // grid_cols
    bin_width = 180.0 / orient_bins

    feats: list[np.ndarray] = []
    for r in range(grid_rows):
        y0, y1 = r * cell_h, (r + 1) * cell_h if r < grid_rows - 1 else h
        for c in range(grid_cols):
            x0, x1 = c * cell_w, (c + 1) * cell_w if c < grid_cols - 1 else w
            cell_mag = mag[y0:y1, x0:x1]
            cell_ang = angle[y0:y1, x0:x1]

            bin_idx = np.clip((cell_ang / bin_width).astype(np.int32), 0, orient_bins - 1)
            hist = np.bincount(bin_idx.ravel(), weights=cell_mag.ravel(), minlength=orient_bins).astype(np.float32)
            # Local cell L2 normalization keeps low-contrast UI regions equally represented
            hist = hist / (np.linalg.norm(hist) + 1e-6)

            edge_density = np.array([float(np.mean(cell_mag > 0.65))], dtype=np.float32)
            feats.append(np.concatenate([hist, edge_density]))

    vec = np.concatenate(feats).astype(np.float32)
    vec /= float(np.linalg.norm(vec) + 1e-8)
    return vec


def extract_ui_edge_skeleton(
    frame_bgr: np.ndarray,
    static_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract clean UI contour skeleton (uint8 0/255), optionally weighted by static HUD mask."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 55, 150)

    if static_mask is not None and static_mask.shape == edges.shape:
        # Keep edges inside static UI mask; if mask is sparse, retain frame edges lightly
        dilated_mask = cv2.dilate(static_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        masked_edges = cv2.bitwise_and(edges, dilated_mask)
        if np.count_nonzero(masked_edges) >= 120:
            edges = masked_edges

    return edges


def compute_skeleton_similarity(skel_a: np.ndarray, skel_b: np.ndarray) -> float:
    """
    Compute tolerance-aware UI skeleton overlap score (0..1).

    Dilates edges by a few pixels before computing Dice/F1 overlap so minor aspect-ratio
    or padding shifts (common in clones) still register as strong structural alignment.
    """
    if skel_a.shape != skel_b.shape:
        skel_b = cv2.resize(skel_b, (skel_a.shape[1], skel_a.shape[0]), interpolation=cv2.INTER_NEAREST)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    a_dil = cv2.dilate(skel_a, kernel) > 0
    b_dil = cv2.dilate(skel_b, kernel) > 0
    a_bin = skel_a > 0
    b_bin = skel_b > 0

    count_a = int(np.count_nonzero(a_bin))
    count_b = int(np.count_nonzero(b_bin))
    if count_a == 0 or count_b == 0:
        return 0.0

    # Symmetric Chamfer-like coverage: how much of A's edges fall near B's edges and vice versa
    cov_a = float(np.count_nonzero(a_bin & b_dil)) / count_a
    cov_b = float(np.count_nonzero(b_bin & a_dil)) / count_b
    if cov_a + cov_b == 0:
        return 0.0
    return round((2.0 * cov_a * cov_b) / (cov_a + cov_b), 4)


def compute_static_mask_overlap(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute overall static HUD spatial overlap between two videos (0..1)."""
    if mask_a.shape != mask_b.shape:
        mask_b = cv2.resize(mask_b, (mask_a.shape[1], mask_a.shape[0]), interpolation=cv2.INTER_NEAREST)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    a = cv2.dilate(mask_a, kernel) > 0
    b = cv2.dilate(mask_b, kernel) > 0
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return round(inter / union, 4)


def render_skeleton_overlay_bgr(
    frame_a_bgr: np.ndarray,
    frame_b_bgr: np.ndarray,
    skel_a: np.ndarray,
    skel_b: np.ndarray,
) -> np.ndarray:
    """
    Render the Optical Light-Table onion-skin overlay:
    - Dimmed, desaturated blend of both frames as neutral context
    - Game A UI skeleton in Cobalt Blue (#4E8DF5 -> BGR 245, 141, 78)
    - Game B UI skeleton in Amber (#E5A93C -> BGR 60, 169, 229)
    - Direct overlap pixels in crisp Light Cyan-White (#F2F6FA)
    """
    h, w = frame_a_bgr.shape[:2]
    if frame_b_bgr.shape[:2] != (h, w):
        frame_b_bgr = cv2.resize(frame_b_bgr, (w, h), interpolation=cv2.INTER_AREA)

    gray_a = cv2.cvtColor(frame_a_bgr, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b_bgr, cv2.COLOR_BGR2GRAY)
    base_gray = ((gray_a.astype(np.float32) * 0.5 + gray_b.astype(np.float32) * 0.5) * 0.38).astype(np.uint8)
    canvas = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

    # Thicken skeletons slightly for legibility
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    a_edge = cv2.dilate(skel_a, k) > 0
    b_edge = cv2.dilate(skel_b, k) > 0
    overlap = a_edge & b_edge

    # Channel A: Cobalt Blue #4E8DF5 (BGR: 245, 141, 78)
    canvas[a_edge & ~overlap] = (245, 141, 78)
    # Channel B: Amber #E5A93C (BGR: 60, 169, 229)
    canvas[b_edge & ~overlap] = (60, 169, 229)
    # Exact overlap: Bright Neutral Highlight
    canvas[overlap] = (245, 248, 252)
    return canvas


def encode_image_data_uri(image_bgr: np.ndarray, quality: int = 82) -> str:
    """Encode BGR image to compact JPEG data URI for web & standalone offline HTML reports."""
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def match_visual_frames(
    frames_a: list,
    frames_b: list,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    backend: ComputeBackend,
    top_k: int = 12,
    min_score: float = 0.45,
) -> tuple[list[VisualMatchCandidate], np.ndarray]:
    """
    Find top-K non-redundant matching frame pairs between Video A and Video B.
    Returns (candidates, full_similarity_matrix).
    """
    if not frames_a or not frames_b:
        return [], np.zeros((0, 0), dtype=np.float32)

    desc_a = np.stack([extract_spatial_grid_descriptor(f.image_bgr) for f in frames_a], axis=0)
    desc_b = np.stack([extract_spatial_grid_descriptor(f.image_bgr) for f in frames_b], axis=0)
    sim_mat = cosine_similarity_matrix(desc_a, desc_b, backend)

    # Precompute skeletons lazily for candidate pairs
    skel_cache_a: dict[int, np.ndarray] = {}
    skel_cache_b: dict[int, np.ndarray] = {}

    # Gather top raw pairs by layout similarity
    flat_indices = np.argsort(sim_mat.ravel())[::-1]
    nb = len(frames_b)
    candidates: list[VisualMatchCandidate] = []
    used_windows: list[tuple[float, float]] = []

    for flat_idx in flat_indices[: min(len(flat_indices), top_k * 12)]:
        ia = int(flat_idx // nb)
        ib = int(flat_idx % nb)
        layout_s = float(sim_mat[ia, ib])
        if layout_s < min_score * 0.75:
            break

        ta = float(frames_a[ia].timestamp_sec)
        tb = float(frames_b[ib].timestamp_sec)

        # Temporal NMS: avoid duplicating near-identical adjacent frames within 2.5s
        if any(abs(ta - ua) < 2.5 and abs(tb - ub) < 2.5 for ua, ub in used_windows):
            continue

        if ia not in skel_cache_a:
            skel_cache_a[ia] = extract_ui_edge_skeleton(frames_a[ia].image_bgr, mask_a)
        if ib not in skel_cache_b:
            skel_cache_b[ib] = extract_ui_edge_skeleton(frames_b[ib].image_bgr, mask_b)

        skel_s = compute_skeleton_similarity(skel_cache_a[ia], skel_cache_b[ib])
        combined = round(0.62 * layout_s + 0.38 * skel_s, 4)

        if combined >= min_score:
            candidates.append(
                VisualMatchCandidate(
                    idx_a=ia,
                    idx_b=ib,
                    timestamp_a=ta,
                    timestamp_b=tb,
                    layout_score=round(layout_s, 4),
                    skeleton_score=round(skel_s, 4),
                    combined_visual_score=combined,
                )
            )
            used_windows.append((ta, tb))
            if len(candidates) >= top_k:
                break

    candidates.sort(key=lambda c: c.combined_visual_score, reverse=True)
    return candidates, sim_mat
