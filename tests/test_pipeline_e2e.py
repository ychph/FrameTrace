"""End-to-end test: synthetic reskin video pair -> 3-channel analysis -> standalone HTML report."""

from pathlib import Path

from frametrace.demo_gen import generate_demo_pair
from frametrace.pipeline import AnalysisConfig, analyze_videos
from frametrace.report import save_standalone_report


def test_e2e_reskin_detection_and_report_export(tmp_path: Path):
    video_a, video_b = generate_demo_pair(tmp_path, duration_sec=3.0, fps=10)
    assert video_a.exists() and video_b.exists()

    cfg = AnalysisConfig(
        device="cpu",
        sample_interval_sec=0.6,
        max_frames=12,
        ocr_max_frames_per_video=6,
        enable_ocr=True,
    )
    report = analyze_videos(video_a, video_b, config=cfg)

    assert report["overview"]["total_findings"] >= 1
    assert report["overview"]["static_hud_overlap"] >= 0.55
    assert report["overview"]["numeric_matches_count"] >= 1
    assert report["overview"]["text_matches_count"] >= 1
    assert report["overview"]["multi_channel_findings"] >= 1

    # Verify standalone offline HTML export embeds JSON cleanly
    out_html = save_standalone_report(report, tmp_path / "offline_report.html")
    content = out_html.read_text(encoding="utf-8")
    assert "window.__FRAMETRACE_REPORT__" in content
    assert "demo_ref_scifi_A.mp4" in content
    assert "demo_reskin_fantasy_B.mp4" in content
