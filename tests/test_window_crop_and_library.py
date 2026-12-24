"""Unit & integration tests for zh/ja/en detection, window auto-crop ('脱壳'), and SQLite library search."""

from pathlib import Path

import cv2
import numpy as np

from frametrace.demo_gen import _draw_game_frame, generate_demo_pair
from frametrace.lang_detect import detect_language
from frametrace.library_db import FingerprintLibrary, SearchThresholds, export_library_search_report
from frametrace.window_crop import apply_viewport_crop, detect_game_viewport_box


def test_language_detection_zh_ja_en():
    assert detect_language("星际防线：黎明") == "zh"
    assert detect_language("ブルーアーカイブ") == "ja"
    assert detect_language("前方扇形範囲にダメージを与える") == "ja"
    assert detect_language("Hollow Knight Silksong") == "en"


def test_window_auto_crop_removes_desktop_border():
    # Embed a 480x270 moving game window inside a 960x540 static desktop with taskbar
    desktop = np.full((540, 960, 3), (38, 42, 48), dtype=np.uint8)
    cv2.rectangle(desktop, (0, 500), (960, 540), (20, 22, 26), -1)  # Windows taskbar

    frames = []
    for i in range(10):
        canvas = desktop.copy()
        game = cv2.resize(_draw_game_frame(i * 2, 24, style="A"), (480, 270))
        canvas[100:370, 240:720] = game
        frames.append(canvas)

    crop_box = detect_game_viewport_box(frames)
    assert crop_box is not None
    x0, y0, x1, y1 = crop_box
    # Crop should tightly cover the embedded game window (240..720, 100..370) and drop taskbar
    assert 180 <= x0 <= 270
    assert 60 <= y0 <= 130
    assert 690 <= x1 <= 780
    assert 340 <= y1 <= 410

    cropped = apply_viewport_crop(frames[0], crop_box)
    assert cropped.shape[0] < 540 and cropped.shape[1] < 960


def test_library_ingest_search_suspect_and_same_game(tmp_path: Path):
    video_a, video_b = generate_demo_pair(tmp_path / "media", duration_sec=3.0, fps=10)
    lib = FingerprintLibrary(db_path=tmp_path / "lib" / "test.db")

    # 1. Ingest original game A
    ing = lib.ingest_media(
        video_a,
        game_name="星际防线",
        language="auto",
        sample_interval_sec=0.6,
        max_frames=10,
        enable_ocr=False,
        auto_crop_window=False,
    )
    assert ing["language"] == "zh"
    assert ing["frame_count"] >= 3
    assert len(lib.list_sources()) == 1

    # 2. Search reskin B with a DIFFERENT name -> triggers Suspect Report
    th = SearchThresholds(visual_threshold=0.65, suspect_min_hits=2, same_game_threshold=0.72)
    res_suspect = lib.search_media(
        video_b,
        query_game_name="烈焰传奇",
        thresholds=th,
        sample_interval_sec=0.6,
        max_frames=10,
        enable_ocr=False,
        auto_crop_window=False,
    )
    assert len(res_suspect["suspect_reports"]) == 1
    assert len(res_suspect["same_game_sources"]) == 0
    assert res_suspect["suspect_reports"][0]["game_name"] == "星际防线"
    assert res_suspect["suspect_reports"][0]["visual_hit_count"] >= 2

    # 3. Search reskin B with the EXACT SAME name -> recognized as Same Game, NOT suspect
    res_same = lib.search_media(
        video_b,
        query_game_name="星际防线",
        thresholds=th,
        sample_interval_sec=0.6,
        max_frames=10,
        enable_ocr=False,
        auto_crop_window=False,
    )
    assert len(res_same["same_game_sources"]) == 1
    assert len(res_same["suspect_reports"]) == 0

    # 4. Export suspect report HTML + JSON
    exports = export_library_search_report(res_suspect, tmp_path / "suspect_out")
    assert Path(exports["report_html"]).exists()
    assert Path(exports["report_json"]).exists()
    assert "星际防线" in Path(exports["report_html"]).read_text(encoding="utf-8")
