"""Unit tests for game text filtering and typo-tolerant n-gram matching."""

from frametrace.ocr_engine import OcrItem
from frametrace.text_compare import (
    build_text_blocks,
    compute_text_similarity,
    is_meaningful_game_text,
    match_text_blocks,
)


def test_generic_terms_filtered():
    assert is_meaningful_game_text("确认") is False
    assert is_meaningful_game_text("冷却时间") is False
    assert is_meaningful_game_text("HP 1200 / 1200") is False
    # Concatenated generic UI button/stat combinations must be rejected
    assert is_meaningful_game_text("确认 取消 返回 设置 背包 商店") is False
    assert is_meaningful_game_text("攻击力 防御力 生命值 暴击率 冷却时间") is False
    assert is_meaningful_game_text("UID: 1002394827") is False
    assert is_meaningful_game_text("哈哈哈哈哈哈哈哈哈哈") is False
    assert is_meaningful_game_text("对前方扇形区域造成物理伤害并击退敌人") is True


def test_ocr_typo_tolerant_similarity():
    a = "对前方扇形区域造成物理伤害并击退敌人"
    # Simulated paraphrase + 1 OCR typo ("击退" -> "击褪")
    b = "向正前方扇形区域造成火焰伤害并击褪敌人"
    ng, seq, comb = compute_text_similarity(a, b)
    assert ng >= 0.50
    assert comb >= 0.55


def test_build_and_match_text_blocks():
    items_a = [
        OcrItem("对前方扇形区域造成物理伤害并击退敌人", 0.92, 0.28, 0.52, 0.72, 0.56),
        OcrItem("命中目标后恢复自身能量并缩短冷却时间", 0.91, 0.28, 0.58, 0.72, 0.62),
    ]
    items_b = [
        OcrItem("向正前方扇形区域造成火焰伤害并击退敌人", 0.93, 0.28, 0.52, 0.72, 0.56),
        OcrItem("命中目标后恢复自身灵力并缩短冷却时间", 0.90, 0.28, 0.58, 0.72, 0.62),
    ]
    ba = build_text_blocks(items_a, 0, 2.0)
    bb = build_text_blocks(items_b, 0, 2.5)
    assert len(ba) == 1 and len(bb) == 1

    matches = match_text_blocks(ba, bb, min_score=0.50)
    assert len(matches) == 1
    assert matches[0].combined_score >= 0.65
