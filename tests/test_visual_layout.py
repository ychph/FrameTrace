"""Unit tests for style-agnostic spatial grid descriptor and static UI mask."""

import numpy as np

from frametrace.demo_gen import _draw_game_frame
from frametrace.device import resolve_backend
from frametrace.video_io import compute_static_ui_mask
from frametrace.visual_layout import (
    compute_skeleton_similarity,
    compute_static_mask_overlap,
    extract_spatial_grid_descriptor,
    extract_ui_edge_skeleton,
)


def test_reskin_frames_retain_high_layout_and_skeleton_similarity():
    frames_a = [_draw_game_frame(i, 24, style="A") for i in range(24)]
    frames_b = [_draw_game_frame(i, 24, style="B") for i in range(24)]

    mask_a = compute_static_ui_mask(frames_a)
    mask_b = compute_static_ui_mask(frames_b)
    hud_overlap = compute_static_mask_overlap(mask_a, mask_b)
    assert hud_overlap >= 0.60

    # Compare mid-video frames with totally different color palettes (cool sci-fi vs warm fantasy)
    desc_a = extract_spatial_grid_descriptor(frames_a[12])
    desc_b = extract_spatial_grid_descriptor(frames_b[12])
    cos_sim = float(np.dot(desc_a, desc_b))
    assert cos_sim >= 0.75

    skel_a = extract_ui_edge_skeleton(frames_a[12], mask_a)
    skel_b = extract_ui_edge_skeleton(frames_b[12], mask_b)
    skel_sim = compute_skeleton_similarity(skel_a, skel_b)
    assert skel_sim >= 0.70


def test_device_backend_resolution():
    cpu_backend = resolve_backend("cpu")
    assert cpu_backend.active == "cpu"
    auto_backend = resolve_backend("auto")
    assert auto_backend.active in {"cpu", "cuda"}
