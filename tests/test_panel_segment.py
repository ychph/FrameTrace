"""Unit tests for UI panel container segmentation and panel-scoped OCR grouping."""

from frametrace.demo_gen import _draw_game_frame
from frametrace.numeric_forensics import extract_numeric_sets
from frametrace.ocr_engine import OcrItem
from frametrace.panel_segment import UiPanelBox, detect_ui_panels
from frametrace.text_compare import build_text_blocks


def test_detect_ui_panels_finds_modal_and_hud_boxes():
    frame = _draw_game_frame(12, 24, style="A")
    panels = detect_ui_panels(frame)
    # Should detect the central skill modal (approx x:0.25..0.74, y:0.24..0.74)
    assert len(panels) >= 2
    assert any(p.contains_point(0.50, 0.50) and p.area < 0.45 for p in panels)


def test_panel_grouping_prevents_currency_bar_contamination():
    # Stat panel on center; currency bar right above it (within distance radius, but separate panel!)
    panels = [
        UiPanelBox(panel_id=0, x0=0.68, y0=0.04, x1=0.96, y1=0.14),  # top-right currency bar
        UiPanelBox(panel_id=1, x0=0.25, y0=0.22, x1=0.75, y1=0.74),  # central stat modal
    ]
    ocr_items = [
        OcrItem("GOLD 99999", 0.95, 0.72, 0.06, 0.92, 0.12),
        OcrItem("ATK 100", 0.95, 0.28, 0.30, 0.42, 0.36),
        OcrItem("DEF 250", 0.95, 0.56, 0.30, 0.70, 0.36),
        OcrItem("COST 500", 0.95, 0.28, 0.42, 0.42, 0.48),
        OcrItem("HP 1200", 0.95, 0.56, 0.42, 0.70, 0.48),
    ]

    sets = extract_numeric_sets(ocr_items, frame_idx=0, timestamp_sec=2.0, panels=panels)
    assert len(sets) == 1
    assert sorted(sets[0].values) == [100.0, 250.0, 500.0, 1200.0]
    assert 99999.0 not in sets[0].values


def test_panel_grouping_isolates_adjacent_card_texts():
    panels = [
        UiPanelBox(panel_id=0, x0=0.08, y0=0.20, x1=0.46, y1=0.75),  # left skill card
        UiPanelBox(panel_id=1, x0=0.50, y0=0.20, x1=0.88, y1=0.75),  # right skill card
    ]
    ocr_items = [
        OcrItem("对前方扇形区域造成物理伤害并击退敌人", 0.92, 0.10, 0.30, 0.44, 0.35),
        OcrItem("为周围友军提供持续护盾并提升移动速度", 0.92, 0.52, 0.30, 0.86, 0.35),
    ]
    blocks = build_text_blocks(ocr_items, frame_idx=0, timestamp_sec=2.0, panels=panels)
    assert len(blocks) == 2
