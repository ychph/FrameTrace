"""Unit tests for numerical data forensics (linear scaling, shift, trivial filtering)."""

from frametrace.numeric_forensics import (
    compare_numeric_pair,
    extract_numeric_sets,
    is_trivial_sequence,
    parse_numbers_from_text,
)
from frametrace.ocr_engine import OcrItem


def test_parse_numbers_with_suffixes():
    parsed = parse_numbers_from_text("ATK 1.5k DEF 2.5w CRIT 35% COST 1,200")
    vals = [v for v, _ in parsed]
    assert vals == [1500.0, 25000.0, 35.0, 1200.0]


def test_trivial_sequence_filter():
    assert is_trivial_sequence([1, 2, 3, 4]) is True
    assert is_trivial_sequence([10, 10, 10, 10]) is True
    assert is_trivial_sequence([100, 250]) is True
    assert is_trivial_sequence([100, 250, 500, 1200]) is False


def test_linear_scaling_and_offset_detection():
    # B = 10 * A + 50 (classic reskin stat inflation + offset)
    a = [100.0, 250.0, 500.0, 1200.0]
    b = [1050.0, 2550.0, 5050.0, 12050.0]
    res = compare_numeric_pair(a, b)
    assert res is not None
    r_val, rho_val, m, c, label, score = res
    assert r_val >= 0.999
    assert rho_val >= 0.999
    assert abs(m - 10.0) < 0.05
    assert abs(c - 50.0) < 1.0
    assert "线性" in label or "缩放" in label
    assert score >= 0.9


def test_spatial_numeric_clustering():
    items = [
        OcrItem("ATK 100", 0.95, 0.30, 0.30, 0.40, 0.35),
        OcrItem("DEF 250", 0.95, 0.42, 0.30, 0.52, 0.35),
        OcrItem("COST 500", 0.95, 0.30, 0.38, 0.40, 0.43),
        OcrItem("HP 1200", 0.95, 0.42, 0.38, 0.52, 0.43),
    ]
    sets = extract_numeric_sets(items, frame_idx=0, timestamp_sec=1.0)
    assert len(sets) == 1
    assert sorted(sets[0].values) == [100.0, 250.0, 500.0, 1200.0]
