"""Unit & E2E tests for Sweep-Line UI Layout Topology & 5-Zone Corner-Anchor aspect invariance."""

from pathlib import Path

import cv2
import numpy as np

from frametrace.layout_topology import (
    compute_topology_similarity,
    extract_anchor_zone_descriptor,
    extract_sweep_topology,
)
from frametrace.pipeline import AnalysisConfig, analyze_videos


def _render_anchored_hud(width: int, height: int, palette: str = "cool") -> np.ndarray:
    """
    Simulate responsive Unity/Unreal UI anchoring across drastically different aspect ratios
    (e.g. 4:3 iPad 480x360 vs 21:9 Ultrawide phone 840x360):
    - Top-Left minimap + status bar anchored to top-left
    - Top-Right currency panel anchored to top-right
    - Bottom-Right 3 skill slots anchored to bottom-right
    - Center modal anchored to screen center
    """
    bg = (42, 32, 24) if palette == "cool" else (26, 40, 56)
    fill = (30, 22, 16) if palette == "cool" else (18, 28, 42)
    border = (240, 180, 95) if palette == "cool" else (95, 195, 245)

    img = np.full((height, width, 3), bg, dtype=np.uint8)

    # Top-left anchored minimap & HP bar
    cv2.rectangle(img, (14, 14), (104, 98), fill, -1)
    cv2.rectangle(img, (14, 14), (104, 98), border, 2)
    cv2.rectangle(img, (114, 18), (244, 42), fill, -1)
    cv2.rectangle(img, (114, 18), (244, 42), border, 2)

    # Top-right anchored currency bar
    cv2.rectangle(img, (width - 156, 14), (width - 14, 48), fill, -1)
    cv2.rectangle(img, (width - 156, 14), (width - 14, 48), border, 2)

    # Bottom-right anchored skill slots
    for k in range(3):
        x1 = width - 16 - k * 56
        x0 = x1 - 46
        cv2.rectangle(img, (x0, height - 62), (x1, height - 16), fill, -1)
        cv2.rectangle(img, (x0, height - 62), (x1, height - 16), border, 2)

    # Center anchored modal popup
    mw, mh = 200, 130
    cx, cy = width // 2, height // 2
    cv2.rectangle(img, (cx - mw // 2, cy - mh // 2), (cx + mw // 2, cy + mh // 2), fill, -1)
    cv2.rectangle(img, (cx - mw // 2, cy - mh // 2), (cx + mw // 2, cy + mh // 2), border, 2)
    return img


def _render_totally_different_ui(width: int, height: int) -> np.ndarray:
    """A completely different layout (full left sidebar + bottom chat strip only)."""
    img = np.full((height, width, 3), (30, 30, 30), dtype=np.uint8)
    cv2.rectangle(img, (12, 12), (120, height - 12), (50, 50, 50), -1)
    cv2.rectangle(img, (12, 12), (120, height - 12), (210, 210, 210), 2)
    cv2.rectangle(img, (140, height - 90), (width - 14, height - 14), (50, 50, 50), -1)
    cv2.rectangle(img, (140, height - 90), (width - 14, height - 14), (210, 210, 210), 2)
    return img


def test_sweep_topology_and_anchors_survive_4_3_vs_21_9_reskin():
    img_4_3 = _render_anchored_hud(480, 360, palette="cool")
    img_21_9 = _render_anchored_hud(840, 360, palette="warm")
    img_diff = _render_totally_different_ui(840, 360)

    topo_4_3 = extract_sweep_topology(img_4_3)
    topo_21_9 = extract_sweep_topology(img_21_9)
    topo_diff = extract_sweep_topology(img_diff)

    assert topo_4_3.panel_count >= 4
    assert topo_21_9.panel_count >= 4

    sim_same_layout = compute_topology_similarity(topo_4_3, topo_21_9)
    sim_diff_layout = compute_topology_similarity(topo_4_3, topo_diff)
    assert sim_same_layout >= 0.65
    assert sim_same_layout > sim_diff_layout + 0.15

    # 5-Zone corner-anchor similarity must also stay very high across 4:3 vs 21:9
    anc_same = float(np.dot(extract_anchor_zone_descriptor(img_4_3), extract_anchor_zone_descriptor(img_21_9)))
    anc_diff = float(np.dot(extract_anchor_zone_descriptor(img_4_3), extract_anchor_zone_descriptor(img_diff)))
    assert anc_same >= 0.75
    assert anc_same > anc_diff + 0.20


def test_pipeline_aspect_mismatch_4_3_vs_21_9_images(tmp_path: Path):
    p_4_3 = tmp_path / "ipad_4_3.png"
    p_21_9 = tmp_path / "phone_21_9.png"
    ok1, b1 = cv2.imencode(".png", _render_anchored_hud(640, 480, palette="cool"))
    ok2, b2 = cv2.imencode(".png", _render_anchored_hud(1260, 540, palette="warm"))
    assert ok1 and ok2
    p_4_3.write_bytes(b1.tobytes())
    p_21_9.write_bytes(b2.tobytes())

    report = analyze_videos(
        p_4_3,
        p_21_9,
        config=AnalysisConfig(device="cpu", enable_ocr=False, auto_crop_window=False),
    )
    assert report["overview"]["total_findings"] == 1
    f = report["findings"][0]
    assert f["anchor_score"] >= 0.70
    assert f["topology_score"] >= 0.60
    assert f["visual_score"] >= 0.62
