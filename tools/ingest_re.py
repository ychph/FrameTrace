"""Unified CLI for converting RE tool outputs and ingesting/searching in FrameTrace SQLite DB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure project root is importable when invoked as `python tools/ingest_re.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from frametrace.library_db import export_library_search_report
from tools.c_pseudocode_converter import convert_c_pseudocode
from tools.common import (
    ConvertedDocument,
    ingest_converted_document,
    save_converted_summary,
    search_converted_document,
)
from tools.il2cpp_converter import convert_il2cpp_or_managed
from tools.radare2_converter import convert_radare2
from tools.zword_converter import convert_zword

CONVERTERS = {
    "zword": convert_zword,
    "radare2": convert_radare2,
    "c_code": convert_c_pseudocode,
    "il2cpp": convert_il2cpp_or_managed,
}


def _sniff_json_format(path: Path) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return "zword"

    if isinstance(data, dict):
        if "ScriptString" in data or "ScriptMethod" in data:
            return "il2cpp"
        if any(k in data for k in ("pseudocode", "decompilation", "analysis_status", "lines")):
            return "zword"
        if any(k in data for k in ("ops", "annotations")) or ("code" in data and "pseudocode" not in data):
            return "radare2"
        if "functions" in data and isinstance(data["functions"], list) and data["functions"]:
            first = data["functions"][0]
            if isinstance(first, dict) and ("ops" in first or "code" in first):
                return "radare2"
        if "strings" in data and isinstance(data["strings"], list) and data["strings"]:
            first = data["strings"][0]
            if isinstance(first, dict) and "vaddr" in first and "string" in first:
                return "radare2"
    elif isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            if "string" in first and ("vaddr" in first or "paddr" in first):
                return "radare2"
            if "ops" in first or "annotations" in first:
                return "radare2"
            if any(k in first for k in ("pseudocode", "decompilation", "lines")):
                return "zword"
    return "zword"


def detect_format(input_path: str | Path) -> str:
    """Auto-detect which RE converter to use for a file or directory."""
    path = Path(input_path)
    if path.is_file():
        suf = path.suffix.lower()
        if suf in {".tsv", ".jsonl"}:
            return "zword"
        if suf in {".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".hxx"}:
            return "c_code"
        if suf in {".cs", ".java", ".kt"}:
            return "il2cpp"
        if suf == ".json":
            return _sniff_json_format(path)
        return "c_code"

    # Directory detection by majority / sentinel file
    counts = {"zword": 0, "radare2": 0, "c_code": 0, "il2cpp": 0}
    for child in path.rglob("*"):
        if not child.is_file():
            continue
        suf = child.suffix.lower()
        if child.name.lower() in {"dump.cs", "script.json"} or suf in {".cs", ".java", ".kt"}:
            counts["il2cpp"] += 2
        elif suf in {".tsv", ".jsonl"}:
            counts["zword"] += 2
        elif suf in {".c", ".cpp", ".cc", ".h", ".hpp"}:
            counts["c_code"] += 1
        elif suf == ".json":
            counts[_sniff_json_format(child)] += 1
    best = max(counts.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else "zword"


def convert_input(input_path: str | Path, fmt: str = "auto") -> ConvertedDocument:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"输入路径不存在：{input_path}")
    resolved_fmt = detect_format(path) if fmt == "auto" else fmt
    if resolved_fmt not in CONVERTERS:
        raise ValueError(f"不支持的格式：{resolved_fmt}（可选：{', '.join(CONVERTERS)}）")
    return CONVERTERS[resolved_fmt](path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="将逆向工具输出（zword / radare2 / Ghidra / IDA / Il2CppDumper / ILSpy / JADX）转化为 FrameTrace 数值与连续文案指纹，并写入或检索本地 SQLite 库。"
    )
    parser.add_argument("--input", "-i", required=True, help="逆向导出的文件或目录路径")
    parser.add_argument("--game", "-g", default="", help="作品名称（入库时建议填写，默认取文件名）")
    parser.add_argument(
        "--format",
        "-f",
        default="auto",
        choices=["auto", "zword", "radare2", "c_code", "il2cpp"],
        help="输入格式（默认 auto 自动识别）",
    )
    parser.add_argument(
        "--mode",
        "-m",
        default="ingest",
        choices=["ingest", "search", "extract"],
        help="ingest=入库 | search=与现有库比对 | extract=仅提取预览",
    )
    parser.add_argument("--db", default="", help="SQLite 指纹库路径（默认使用 data/frametrace_library.db）")
    parser.add_argument("--language", default="auto", help="语种（auto/zh/en/ja/ko）")
    parser.add_argument("--dump-json", default="", help="可选：将提取出的标准化数值组与连续文案保存为 JSON")
    parser.add_argument("--report-dir", default="", help="可选：search 模式下导出 HTML/JSON 嫌疑报告目录")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    doc = convert_input(args.input, fmt=args.format)

    print(
        f"[FrameTrace RE] 工具={doc.tool_name} | 扫描分段={doc.segments_scanned} | "
        f"提取数值组={len(doc.numeric_sets)} | 提取连续文案={len(doc.text_entries)}"
    )

    if args.dump_json:
        saved = save_converted_summary(doc, args.dump_json)
        print(f"[FrameTrace RE] 已导出提取结果：{saved}")

    db_path = args.db or None
    game_name = args.game.strip() or Path(args.input).stem

    if args.mode == "extract":
        return 0

    if args.mode == "ingest":
        res = ingest_converted_document(doc, game_name=game_name, db_path=db_path, language=args.language)
        print(
            f"[FrameTrace RE] 入库完成：source_id={res['source_id']} | game={res['game_name']} | "
            f"media_type={res['media_type']} | language={res['language']} | "
            f"numeric_sets={res['numeric_sets_count']} | text_entries={res['text_entries_count']}"
        )
        return 0

    if args.mode == "search":
        result = search_converted_document(
            doc,
            query_game_name=args.game.strip(),
            db_path=db_path,
            language=args.language,
        )
        print(
            f"[FrameTrace RE] 库内比对完成：嫌疑来源={len(result['suspect_reports'])} | "
            f"同游戏={len(result['same_game_sources'])} | 用时={result['meta']['elapsed_sec']}s"
        )
        for rep in result["suspect_reports"][:10]:
            print(
                f"  - [嫌疑] {rep['game_name']} ({rep['file_name']}) | "
                f"数值命中={rep['numeric_hit_count']} | 文案命中={rep['text_hit_count']}"
            )
        if args.report_dir:
            exported = export_library_search_report(result, args.report_dir)
            print(f"[FrameTrace RE] 已导出报告：{exported['report_html']}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
