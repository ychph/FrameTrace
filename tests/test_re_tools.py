"""Tests for FrameTrace reverse-engineering converters and SQLite library integration."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from frametrace.library_db import FingerprintLibrary
from tools.c_pseudocode_converter import convert_c_pseudocode
from tools.common import (
    extract_numeric_sets_from_code,
    extract_string_literals_from_code,
    ingest_converted_document,
    search_converted_document,
)
from tools.il2cpp_converter import convert_il2cpp_or_managed
from tools.ingest_re import convert_input, detect_format, main as cli_main
from tools.radare2_converter import convert_radare2
from tools.zword_converter import convert_zword


def test_code_extraction_filters_re_noise_and_keeps_formulas_and_prose():
    code = r"""
    // Function at 0x1400018a0
    float calc_skill_damage(int64_t a1, uint32_t v12, float xmm0) {
        const char *debug_path = "C:\\Build\\Assets\\Skills\\fireball.prefab";
        const char *mangled = "_ZN5Skill12CalcDamageEv";
        const char *fmt = "%d / %d (%08x)";
        const char *desc = "对前方扇形区域内的所有敌人造成持续灼烧伤害，并降低其护甲值。";
        int ptr_offset = *(int *)(a1 + 0x14000a180);
        float base_curve[5] = { 120.0f, 185.0f, 260.0f, 390.0f, 540.0f };
        return base_curve[v12] * 1.35f;
    }
    """
    num_sets = extract_numeric_sets_from_code(code)
    assert len(num_sets) >= 1
    # Ensure the 5-value damage curve is captured and hex address / register numbers (64, 32, 12, 0) are NOT leaked
    flat_first = sorted(num_sets[0])
    assert flat_first == [120.0, 185.0, 260.0, 390.0, 540.0]

    texts = extract_string_literals_from_code(code)
    assert len(texts) == 1
    assert "持续灼烧伤害" in texts[0]


def test_zword_json_and_sweep_tsv_conversion(tmp_path: Path):
    # 1. zword decompile JSON with --evidence lines
    zword_json = tmp_path / "skill_decompile.json"
    zword_json.write_text(
        json.dumps(
            {
                "address": "0x140004200",
                "status": "ok",
                "decompilation": {
                    "name": "apply_burst_damage",
                    "prototype_basis": "symbol",
                    "lines": [
                        {"text": "void apply_burst_damage(void *ctx) {"},
                        {"text": '    show_tooltip("释放极寒风暴冻结周围目标，并在三秒后引爆造成高额冰霜伤害。");'},
                        {"text": "    float tiers[5] = { 115.0f, 178.0f, 265.0f, 410.0f, 620.0f };"},
                        {"text": "}"},
                    ],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    assert detect_format(zword_json) == "zword"
    doc_json = convert_zword(zword_json)
    assert doc_json.segments_scanned == 1
    assert len(doc_json.numeric_sets) == 1
    assert len(doc_json.text_entries) == 1
    assert "极寒风暴" in doc_json.text_entries[0][1]

    # 2. zword sweep-export 4-column headerless TSV
    pseudo = (
        "int calc_crit(int lv) {\n"
        '    const char *msg = "每次触发暴击后恢复自身最大生命值的百分比，并重置疾风步冷却时间。";\n'
        "    int vals[4] = { 145, 230, 395, 680 };\n"
        "    return vals[lv];\n"
        "}\n"
    )
    b64 = base64.b64encode(pseudo.encode("utf-8")).decode("ascii")
    tsv_path = tmp_path / "sweep.tsv"
    tsv_path.write_text(f"0x140008800\tok\t{b64}\t{{\"name\":\"calc_crit\"}}\n", encoding="utf-8")

    assert detect_format(tsv_path) == "zword"
    doc_tsv = convert_zword(tsv_path)
    assert len(doc_tsv.numeric_sets) == 1
    assert len(doc_tsv.text_entries) == 1
    assert "疾风步冷却时间" in doc_tsv.text_entries[0][1]


def test_radare2_c_code_and_il2cpp_converters(tmp_path: Path):
    # radare2 combined bundle (pdgj + izj)
    r2_path = tmp_path / "r2_bundle.json"
    r2_path.write_text(
        json.dumps(
            {
                "functions": [
                    {
                        "name": "sym.calc_armor",
                        "addr": 4198400,
                        "code": "float calc_armor() { float a[4] = { 88.5f, 142.0f, 235.5f, 410.0f }; return a[0]; }",
                    }
                ],
                "strings": [
                    {"vaddr": 4202496, "string": "护盾破裂时会对周围所有敌人造成反震冲击并击退目标。"},
                    {"vaddr": 4202600, "string": "/usr/lib/libc.so.6"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert detect_format(r2_path) == "radare2"
    r2_doc = convert_radare2(r2_path)
    assert len(r2_doc.numeric_sets) == 1
    assert len(r2_doc.text_entries) == 1

    # Ghidra / IDA .c pseudocode
    c_path = tmp_path / "combat_export.c"
    c_path.write_text(
        """
        static const int g_exp_table[5] = { 130, 290, 540, 920, 1580 };

        void cast_meteor(int rank) {
            const char *tip = "召唤炽热陨石坠落战场，对范围内的目标造成毁灭性的火焰爆发伤害。";
            float mult[4] = { 1.15f, 1.48f, 1.95f, 2.75f };
        }
        """,
        encoding="utf-8",
    )
    assert detect_format(c_path) == "c_code"
    c_doc = convert_c_pseudocode(c_path)
    assert len(c_doc.numeric_sets) == 2
    assert len(c_doc.text_entries) == 1

    # Il2CppDumper script.json + C# file in a directory
    il_dir = tmp_path / "il2cpp_out"
    il_dir.mkdir()
    (il_dir / "script.json").write_text(
        json.dumps(
            {
                "ScriptString": [
                    {"Address": 12345, "Value": "装备全套星辰秘银战甲后激活隐藏共鸣，大幅提升元素抗性。"},
                    {"Address": 12400, "Value": "UnityEngine.Transform"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (il_dir / "SkillConfig.cs").write_text(
        """
        public class SkillConfig {
            public static float[] CooldownCurve = { 4.2f, 6.8f, 11.5f, 18.9f };
        }
        """,
        encoding="utf-8",
    )
    assert detect_format(il_dir) == "il2cpp"
    il_doc = convert_il2cpp_or_managed(il_dir)
    assert len(il_doc.numeric_sets) == 1
    assert len(il_doc.text_entries) == 1


def test_sqlite_ingestion_and_cross_game_linear_numeric_and_text_matching(tmp_path: Path):
    """
    Verify that RE-converted numeric sets and continuous texts are stored in the exact same
    SQLite tables as video/OCR ingestion and match linearly-scaled formulas + near-duplicate text.
    """
    db_path = tmp_path / "test_frametrace.db"

    # Game A: zword export ingested into SQLite
    game_a_file = tmp_path / "game_a_zword.json"
    game_a_file.write_text(
        json.dumps(
            {
                "address": "0x140010000",
                "name": "calc_boss_hp",
                "pseudocode": (
                    "void calc_boss_hp() {\n"
                    '    const char *lore = "召唤炽热陨石坠落战场，对范围内的目标造成毁灭性的火焰爆发伤害。";\n'
                    "    float curve[5] = { 120.0f, 185.0f, 260.0f, 390.0f, 540.0f };\n"
                    "}\n"
                ),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    doc_a = convert_input(game_a_file, fmt="auto")
    ing_a = ingest_converted_document(doc_a, game_name="OriginalGameA", db_path=db_path)
    assert ing_a["source_id"] >= 1
    assert ing_a["numeric_sets_count"] == 1
    assert ing_a["text_entries_count"] == 1

    # Verify DB rows reflect the ingested records identically to video/text ingestion
    lib = FingerprintLibrary(db_path=db_path)
    sources = lib.list_sources()
    assert len(sources) == 1
    assert sources[0]["media_type"] == "re_zword"
    assert sources[0]["num_count"] == 1
    assert sources[0]["text_count"] == 1

    # Game B: Ghidra .c export with 10x scaled + 50 offset numeric table and slight text typo
    game_b_file = tmp_path / "game_b_ghidra.c"
    game_b_file.write_text(
        """
        void boss_phase_values() {
            const char *desc = "召唤炽热陨石坠落战场，对范围内的敌人造成毁灭性的火焰爆发伤害。";
            float scaled_curve[5] = { 1250.0f, 1900.0f, 2650.0f, 3950.0f, 5450.0f };
        }
        """,
        encoding="utf-8",
    )
    doc_b = convert_input(game_b_file, fmt="auto")
    search_res = search_converted_document(doc_b, query_game_name="CloneGameB", db_path=db_path)

    assert len(search_res["suspect_reports"]) == 1
    rep = search_res["suspect_reports"][0]
    assert rep["game_name"] == "OriginalGameA"
    assert rep["numeric_hit_count"] >= 1
    assert rep["text_hit_count"] >= 1

    # Also verify CLI end-to-end works cleanly
    report_dir = tmp_path / "cli_report"
    rc = cli_main(
        [
            "--input",
            str(game_b_file),
            "--game",
            "CloneGameB",
            "--mode",
            "search",
            "--db",
            str(db_path),
            "--report-dir",
            str(report_dir),
        ]
    )
    assert rc == 0
    assert (report_dir / "library_suspect_report.html").exists()
    assert (report_dir / "library_suspect_report.json").exists()
