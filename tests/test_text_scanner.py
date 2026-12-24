"""Unit tests for unencrypted game text scanner and fast inverted trigram index."""

import json
from pathlib import Path
import time

from frametrace.text_compare import TextBlock, build_highlighted_diff_html, match_text_blocks_fast, normalize_text
from frametrace.text_scanner import entries_to_text_blocks, export_text_scan_report, scan_game_directory


def test_scan_game_directory_multi_format(tmp_path: Path):
    dir_a = tmp_path / "game_a"
    dir_b = tmp_path / "game_b"
    dir_a.mkdir()
    dir_b.mkdir()

    # Game A: JSON localization + Lua config + uncompressed .dat binary with UTF-8 Chinese
    (dir_a / "skills.json").write_text(
        json.dumps(
            {
                "skill_101": {
                    "name": "烈焰斩",
                    "desc": "对前方扇形区域造成大量物理伤害并击退所有敌人",
                },
                "btn_ok": "确认",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (dir_a / "quest.lua").write_text(
        'local Q = { intro = "穿过迷雾森林寻找失落的古代能量核心并带回营地" }\n',
        encoding="utf-8",
    )
    (dir_a / "raw.dat").write_bytes(b"\x00\x01\xff" + "释放冰霜新星冻结周围全部目标持续三秒".encode("utf-8") + b"\x00\x02")

    # Game B: CSV localization (GB18030) + paraphrased text
    (dir_b / "loc.csv").write_bytes(
        "id,text\n1,向正前方扇形区域造成大量火焰伤害并击退所有敌人\n2,穿过幽暗森林寻找失落的古代魔法核心并带回营地\n".encode("gb18030")
    )

    entries_a, stats_a = scan_game_directory(dir_a, include_binary_strings=True)
    entries_b, stats_b = scan_game_directory(dir_b, include_binary_strings=False)

    assert len(entries_a) == 3  # "确认" filtered, JSON + Lua + binary extracted
    assert ".json" in stats_a and ".lua" in stats_a and ".dat" in stats_a
    assert len(entries_b) == 2

    matches = match_text_blocks_fast(entries_to_text_blocks(entries_a), entries_to_text_blocks(entries_b), min_score=0.55)
    assert len(matches) == 2
    assert matches[0].combined_score >= 0.70
    assert matches[0].longest_common_run >= 6
    assert '<mark class="hl">' in matches[0].highlight_html_a

    # Verify HTML + CSV + JSON export
    exports = export_text_scan_report(dir_a, dir_b, len(entries_a), len(entries_b), matches, tmp_path / "text_out")
    assert Path(exports["report_html"]).exists()
    assert Path(exports["matches_csv"]).exists()
    assert Path(exports["report_json"]).exists()
    assert '<mark class="hl">' in Path(exports["report_html"]).read_text(encoding="utf-8")


def test_build_highlighted_diff_html_marks_contiguous_overlap():
    ha, hb, longest = build_highlighted_diff_html(
        "对前方扇形区域造成物理伤害并击退敌人",
        "向正前方扇形区域造成火焰伤害并击退敌人",
    )
    assert longest >= 6
    assert '<mark class="hl">前方扇形区域造成</mark>' in ha
    assert '<mark class="hl">伤害并击退敌人</mark>' in hb


def test_fast_inverted_index_scales_smoothly():
    # 300 x 300 = 90,000 pairs -> triggers inverted 3-gram index path
    blocks_a = [
        TextBlock(i, 0.0, f"独特技能描述编号{i:04d}触发元素共鸣效果", normalize_text(f"独特技能描述编号{i:04d}触发元素共鸣效果"))
        for i in range(300)
    ]
    blocks_b = [
        TextBlock(i, 0.0, f"不同任务文案记录{i:04d}需要收集矿石材料", normalize_text(f"不同任务文案记录{i:04d}需要收集矿石材料"))
        for i in range(299)
    ]
    # Inject 1 true paraphrased clone at the end
    target = "向正前方扇形区域释放炽热剑气并击退所有敌人"
    blocks_a.append(TextBlock(300, 0.0, "对前方扇形区域释放炽热剑气并击退全部敌人", normalize_text("对前方扇形区域释放炽热剑气并击退全部敌人")))
    blocks_b.append(TextBlock(299, 0.0, target, normalize_text(target)))

    t0 = time.perf_counter()
    matches = match_text_blocks_fast(blocks_a, blocks_b, min_score=0.60, top_k=10)
    elapsed = time.perf_counter() - t0

    assert len(matches) == 1
    assert "炽热剑气" in matches[0].text_a
    assert elapsed < 2.0
