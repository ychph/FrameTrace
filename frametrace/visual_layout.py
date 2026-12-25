"""Style-agnostic spatial visual distribution & UI skeleton comparison (vectorized & parallel)."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os

import cv2
import numpy as np

from .device import ComputeBackend, cosine_similarity_matrix
from .layout_topology import (
    LayoutTopology,
    compute_topology_similarity,
    extract_anchor_zone_descriptor,
    extract_sweep_topology,
)


@dataclass
class VisualMatchCandidate:
    """A high-similarity frame pair between Media A and Media B."""

    idx_a: int
    idx_b: int
    timestamp_a: float
    timestamp_b: float
    layout_score: float  # spatial grid structure similarity (0..1)
    skeleton_score: float  # UI edge/skeleton overlap similarity (0..1)
    combined_visual_score: float
    anchor_score: float = 0.0    # 5-zone corner-anchored similarity (aspect-resilient)
    topology_score: float = 0.0  # sweep-line discrete UI layout topology similarity


def extract_spatial_grid_descriptor(
    frame_bgr: np.ndarray,
    grid_rows: int = 8,
    grid_cols: int = 8,
    orient_bins: int = 8,
) -> np.ndarray:
    """
    Fully vectorized, color-invariant spatial distribution descriptor (grid HOG + contrast density).

    Resizes to exact multiple of (grid_cols, grid_rows) when needed and computes all 64
    cell histograms in a single NumPy bincount pass (no Python nested loops -> ~6-10x faster).
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    target_h = (h // grid_rows) * grid_rows
    target_w = (w // grid_cols) * grid_cols
    if target_h != h or target_w != w:
        gray = cv2.resize(gray, (max(grid_cols, target_w), max(grid_rows, target_h)), interpolation=cv2.INTER_AREA)
        h, w = gray.shape

    mean = float(gray.mean())
    std = float(gray.std()) + 1e-6
    gray_norm = (gray - mean) / std

    gx = cv2.Sobel(gray_norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True) % 180.0

    cell_h = h // grid_rows
    cell_w = w // grid_cols
    num_cells = grid_rows * grid_cols

    # Reshape into (num_cells, cell_h * cell_w)
    mag_cells = mag.reshape(grid_rows, cell_h, grid_cols, cell_w).transpose(0, 2, 1, 3).reshape(num_cells, -1)
    ang_cells = angle.reshape(grid_rows, cell_h, grid_cols, cell_w).transpose(0, 2, 1, 3).reshape(num_cells, -1)

    bin_width = 180.0 / orient_bins
    bin_idx = np.clip((ang_cells / bin_width).astype(np.int32), 0, orient_bins - 1)

    # Single vectorized bincount across all cells simultaneously
    cell_offsets = (np.arange(num_cells, dtype=np.int32) * orient_bins)[:, None]
    flat_bins = (bin_idx + cell_offsets).ravel()
    hists = np.bincount(flat_bins, weights=mag_cells.ravel(), minlength=num_cells * orient_bins)
    hists = hists.astype(np.float32).reshape(num_cells, orient_bins)

    # Local cell L2 normalization
    norms = np.linalg.norm(hists, axis=1, keepdims=True) + 1e-6
    hists = hists / norms

    edge_density = np.mean(mag_cells > 0.65, axis=1, keepdims=True).astype(np.float32)
    vec = np.concatenate([hists, edge_density], axis=1).ravel().astype(np.float32)
    vec /= float(np.linalg.norm(vec) + 1e-8)
    return vec


def extract_descriptors_batch(frames: list) -> np.ndarray:
    """Extract spatial grid descriptors in parallel across CPU threads (GIL-free OpenCV/NumPy)."""
    if not frames:
        return np.zeros((0, 0), dtype=np.float32)
    if len(frames) <= 4:
        return np.stack([extract_spatial_grid_descriptor(f.image_bgr) for f in frames], axis=0)

    workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        descs = list(pool.map(lambda f: extract_spatial_grid_descriptor(f.image_bgr), frames))
    return np.stack(descs, axis=0)


def extract_anchor_descriptors_batch(frames: list) -> np.ndarray:
    """Extract 5-zone corner-anchor descriptors in parallel across CPU threads."""
    if not frames:
        return np.zeros((0, 0), dtype=np.float32)
    if len(frames) <= 4:
        return np.stack([extract_anchor_zone_descriptor(f.image_bgr) for f in frames], axis=0)

    workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        descs = list(pool.map(lambda f: extract_anchor_zone_descriptor(f.image_bgr), frames))
    return np.stack(descs, axis=0)


def extract_ui_edge_skeleton(
    frame_bgr: np.ndarray,
    static_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract clean UI contour skeleton (uint8 0/255), optionally weighted by static HUD mask."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 55, 150)

    if static_mask is not None and static_mask.shape == edges.shape:
        dilated_mask = cv2.dilate(static_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        masked_edges = cv2.bitwise_and(edges, dilated_mask)
        if np.count_nonzero(masked_edges) >= 120:
            edges = masked_edges

    return edges


def compute_skeleton_similarity(skel_a: np.ndarray, skel_b: np.ndarray) -> float:
    """Compute tolerance-aware UI skeleton overlap score (0..1)."""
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

    cov_a = float(np.count_nonzero(a_bin & b_dil)) / count_a
    cov_b = float(np.count_nonzero(b_bin & a_dil)) / count_b
    if cov_a + cov_b == 0:
        return 0.0
    return round((2.0 * cov_a * cov_b) / (cov_a + cov_b), 4)


def compute_static_mask_overlap(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute overall static HUD spatial overlap between two media inputs (0..1)."""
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
    - Direct overlap pixels in crisp Light Highlight (#F5F8FC)
    """
    h, w = frame_a_bgr.shape[:2]
    if frame_b_bgr.shape[:2] != (h, w):
        frame_b_bgr = cv2.resize(frame_b_bgr, (w, h), interpolation=cv2.INTER_AREA)
    if skel_a.shape[:2] != (h, w):
        skel_a = cv2.resize(skel_a, (w, h), interpolation=cv2.INTER_NEAREST)
    if skel_b.shape[:2] != (h, w):
        skel_b = cv2.resize(skel_b, (w, h), interpolation=cv2.INTER_NEAREST)

    gray_a = cv2.cvtColor(frame_a_bgr, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b_bgr, cv2.COLOR_BGR2GRAY)
    base_gray = ((gray_a.astype(np.float32) * 0.5 + gray_b.astype(np.float32) * 0.5) * 0.38).astype(np.uint8)
    canvas = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    a_edge = cv2.dilate(skel_a, k) > 0
    b_edge = cv2.dilate(skel_b, k) > 0
    overlap = a_edge & b_edge

    canvas[a_edge & ~overlap] = (245, 141, 78)
    canvas[b_edge & ~overlap] = (60, 169, 229)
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
) -> tuple[list[VisualMatchCandidate], np.ndarray, np.ndarray, np.ndarray]:
    """
    Find top-K non-redundant matching frame pairs between Media A and Media B.
    Returns (candidates, full_similarity_matrix, desc_a, desc_b).
    """
    if not frames_a or not frames_b:
        empty = np.zeros((0, 0), dtype=np.float32)
        return [], empty, empty, empty

    desc_a = extract_descriptors_batch(frames_a)
    desc_b = extract_descriptors_batch(frames_b)
    sim_mat = cosine_similarity_matrix(desc_a, desc_b, backend)

    anchor_a = extract_anchor_descriptors_batch(frames_a)
    anchor_b = extract_anchor_descriptors_batch(frames_b)
    anchor_sim_mat = cosine_similarity_matrix(anchor_a, anchor_b, backend)

    # Aspect-ratio awareness: when A and B have notably different aspect ratios (e.g. 4:3 vs 21:9),
    # lean more strongly on the 5-zone corner-anchor + sweep-line topology cues.
    ha, wa = frames_a[0].image_bgr.shape[:2]
    hb, wb = frames_b[0].image_bgr.shape[:2]
    ar_diff = abs((wa / max(1.0, float(ha))) - (wb / max(1.0, float(hb))))
    aspect_mismatch = ar_diff > 0.18

    recall_mat = np.maximum(sim_mat, anchor_sim_mat) if aspect_mismatch else (0.65 * sim_mat + 0.35 * anchor_sim_mat)

    skel_cache_a: dict[int, np.ndarray] = {}
    skel_cache_b: dict[int, np.ndarray] = {}
    topo_cache_a: dict[int, LayoutTopology] = {}
    topo_cache_b: dict[int, LayoutTopology] = {}

    flat_indices = np.argsort(recall_mat.ravel())[::-1]
    nb = len(frames_b)
    candidates: list[VisualMatchCandidate] = []
    used_windows: list[tuple[float, float]] = []
    is_single_pair = len(frames_a) == 1 and len(frames_b) == 1

    for flat_idx in flat_indices[: min(len(flat_indices), top_k * 12)]:
        ia = int(flat_idx // nb)
        ib = int(flat_idx % nb)
        layout_s = float(sim_mat[ia, ib])
        anchor_s = float(anchor_sim_mat[ia, ib])
        recall_s = float(recall_mat[ia, ib])
        if not is_single_pair and recall_s < min_score * 0.75:
            break

        ta = float(frames_a[ia].timestamp_sec)
        tb = float(frames_b[ib].timestamp_sec)

        if not is_single_pair and any(abs(ta - ua) < 2.5 and abs(tb - ub) < 2.5 for ua, ub in used_windows):
            continue

        if ia not in skel_cache_a:
            skel_cache_a[ia] = extract_ui_edge_skeleton(frames_a[ia].image_bgr, mask_a)
        if ib not in skel_cache_b:
            skel_cache_b[ib] = extract_ui_edge_skeleton(frames_b[ib].image_bgr, mask_b)
        if ia not in topo_cache_a:
            topo_cache_a[ia] = extract_sweep_topology(frames_a[ia].image_bgr)
        if ib not in topo_cache_b:
            topo_cache_b[ib] = extract_sweep_topology(frames_b[ib].image_bgr)

        skel_s = compute_skeleton_similarity(skel_cache_a[ia], skel_cache_b[ib])
        topo_s = compute_topology_similarity(topo_cache_a[ia], topo_cache_b[ib])

        if aspect_mismatch:
            # Aspect-resilient blend: 5-zone corner anchors + sweep-line topology carry primary weight
            combined = round(0.42 * anchor_s + 0.33 * topo_s + 0.25 * max(layout_s, skel_s), 4)
        else:
            # Same-aspect blend: grid + skeleton primary, boosted when anchor/topology agree
            base = 0.48 * layout_s + 0.28 * skel_s + 0.14 * anchor_s + 0.10 * topo_s
            combined = round(max(base, 0.55 * layout_s + 0.35 * skel_s), 4)

        if is_single_pair or combined >= min_score:
            candidates.append(
                VisualMatchCandidate(
                    idx_a=ia,
                    idx_b=ib,
                    timestamp_a=ta,
                    timestamp_b=tb,
                    layout_score=round(layout_s, 4),
                    skeleton_score=round(skel_s, 4),
                    combined_visual_score=combined,
                    anchor_score=round(anchor_s, 4),
                    topology_score=round(topo_s, 4),
                )
            )
            used_windows.append((ta, tb))
            if len(candidates) >= top_k:
                break

    candidates.sort(key=lambda c: c.combined_visual_score, reverse=True)
    return candidates, sim_mat, desc_a, desc_b
