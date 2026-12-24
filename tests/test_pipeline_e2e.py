"""End-to-end tests: video vs video, image vs video, image vs image, and output directory bundle."""

from pathlib import Path
import json

import cv2

import numpy as np

from frametrace.demo_gen import _draw_game_frame, generate_demo_pair
from frametrace.pipeline import AnalysisConfig, _select_dedup_ocr_indices, analyze_videos


def _save_png_unicode(path: Path, img_bgr) -> None:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    path.write_bytes(buf.tobytes())


def test_e2e_video_vs_video_and_output_bundle(tmp_path: Path):
    video_a, video_b = generate_demo_pair(tmp_path / "inputs", duration_sec=3.0, fps=10)
    out_dir = tmp_path / "导出结果_测试"

    cfg = AnalysisConfig(
        device="cpu",
        sample_interval_sec=0.6,
        max_frames=12,
        ocr_max_frames_per_video=6,
        enable_ocr=True,
    )
    report = analyze_videos(video_a, video_b, config=cfg, output_dir=out_dir)

    assert report["overview"]["total_findings"] >= 1
    assert report["overview"]["static_hud_overlap"] >= 0.55
    assert report["overview"]["numeric_matches_count"] >= 1
    assert report["overview"]["text_matches_count"] >= 1
    assert report["overview"]["multi_channel_findings"] >= 1
    assert report["meta"]["ocr_skipped_duplicates"] >= 0

    # Verify output directory deliverables
    assert (out_dir / "frametrace_report.html").exists()
    assert (out_dir / "findings_summary.json").exists()
    assert (out_dir / "evidence").is_dir()
    assert any((out_dir / "evidence").glob("*_overlay.jpg"))

    summary = json.loads((out_dir / "findings_summary.json").read_text(encoding="utf-8"))
    assert summary["overview"]["total_findings"] == report["overview"]["total_findings"]


def test_e2e_image_vs_video_and_image_vs_image(tmp_path: Path):
    img_a = tmp_path / "原图_科幻面板A.png"
    img_b = tmp_path / "换皮_奇幻面板B.png"
    _save_png_unicode(img_a, _draw_game_frame(12, 24, style="A"))
    _save_png_unicode(img_b, _draw_game_frame(12, 24, style="B"))

    # 1. Image vs Image
    rep_ii = analyze_videos(
        img_a,
        img_b,
        config=AnalysisConfig(device="cpu", enable_ocr=True),
        output_dir=tmp_path / "out_img_img",
    )
    assert rep_ii["video_a"]["media_type"] == "image"
    assert rep_ii["video_b"]["media_type"] == "image"
    assert rep_ii["overview"]["total_findings"] == 1
    assert rep_ii["overview"]["numeric_matches_count"] >= 1
    assert rep_ii["overview"]["text_matches_count"] >= 1

    # 2. Image vs Video
    _, video_b = generate_demo_pair(tmp_path / "vid_in", duration_sec=3.0, fps=10)
    rep_iv = analyze_videos(
        img_a,
        video_b,
        config=AnalysisConfig(device="cpu", sample_interval_sec=0.6, max_frames=12, enable_ocr=True),
        output_dir=tmp_path / "out_img_vid",
    )
    assert rep_iv["video_a"]["media_type"] == "image"
    assert rep_iv["video_b"]["media_type"] == "video"
    assert rep_iv["overview"]["total_findings"] >= 1
    assert rep_iv["overview"]["numeric_matches_count"] >= 1


def test_ocr_dedup_skips_near_identical_frames():
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # 4 frames of v1, 2 frames of v2 -> should keep only 2 unique frames and skip 4
    descs = np.stack([v1, v1, v1, v1, v2, v2], axis=0)
    chosen, skipped = _select_dedup_ocr_indices(descs, priority_indices=[0, 4], budget=6, dedup_thresh=0.94)
    assert chosen == [0, 4]
    assert skipped == 4
