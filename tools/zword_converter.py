"""Converter for zword outputs (decompile JSON/JSONL and sweep-export 4-column TSV)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from .common import ConvertedDocument, SegmentAccumulator


def _extract_code_from_zword_obj(obj: dict[str, Any]) -> tuple[str, str, list[str]]:
    """
    Extract (label, pseudocode_text, extra_strings) from a single zword JSON object.
    Supports both default `pseudocode` string and `--evidence` structured `lines` array,
    as well as nested `decompilation` payloads or `find_string` string records.
    """
    addr = str(obj.get("address") or obj.get("entry") or obj.get("va") or "").strip()
    name = str(obj.get("name") or obj.get("function_name") or obj.get("symbol") or "").strip()
    decomp = obj.get("decompilation") if isinstance(obj.get("decompilation"), dict) else {}
    if not name and isinstance(decomp, dict):
        name = str(decomp.get("name") or decomp.get("function_name") or "").strip()
    label = f"{name}@{addr}" if (name and addr) else (name or addr or "zword_fn")

    code = ""
    if isinstance(obj.get("pseudocode"), str):
        code = obj["pseudocode"]
    elif isinstance(decomp.get("pseudocode"), str):
        code = decomp["pseudocode"]
    elif isinstance(obj.get("lines"), list):
        code = "\n".join(
            str(ln.get("text", "")) if isinstance(ln, dict) else str(ln)
            for ln in obj["lines"]
        )
    elif isinstance(decomp.get("lines"), list):
        code = "\n".join(
            str(ln.get("text", "")) if isinstance(ln, dict) else str(ln)
            for ln in decomp["lines"]
        )

    extra_strings: list[str] = []
    for key in ("strings", "string_literals", "referenced_strings"):
        val = obj.get(key) or decomp.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    extra_strings.append(item)
                elif isinstance(item, dict):
                    s = item.get("value") or item.get("text") or item.get("string") or item.get("literal")
                    if isinstance(s, str):
                        extra_strings.append(s)

    # Also support zword find_string style records
    if not code and isinstance(obj.get("text"), str):
        extra_strings.append(obj["text"])
    if not code and isinstance(obj.get("literal"), str):
        extra_strings.append(obj["literal"])

    return label, code, extra_strings


def _parse_zword_json_payload(payload: Any, acc: SegmentAccumulator, file_label: str) -> None:
    if isinstance(payload, dict):
        # Wrapper containing list of functions / results / strings
        handled_list = False
        for list_key in ("functions", "results", "decompositions", "items", "records"):
            if isinstance(payload.get(list_key), list):
                handled_list = True
                for item in payload[list_key]:
                    if isinstance(item, dict):
                        label, code, extras = _extract_code_from_zword_obj(item)
                        if code or extras:
                            acc.add_code_segment(code, label=f"{file_label}:{label}", extra_strings=extras)
        if not handled_list:
            label, code, extras = _extract_code_from_zword_obj(payload)
            if code or extras:
                acc.add_code_segment(code, label=f"{file_label}:{label}", extra_strings=extras)
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                label, code, extras = _extract_code_from_zword_obj(item)
                if code or extras:
                    acc.add_code_segment(code, label=f"{file_label}:{label}", extra_strings=extras)


def _parse_zword_tsv(path: Path, acc: SegmentAccumulator) -> None:
    """
    Parse zword `sweep-export` 4-column headerless TSV:
    hex_addr \\t status \\t base64_utf8_pseudocode \\t metadata_json
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        cols = raw_line.split("\t")
        if len(cols) < 3:
            continue
        hex_addr = cols[0].strip()
        b64_code = cols[2].strip()
        meta_str = cols[3].strip() if len(cols) >= 4 else ""

        if not b64_code:
            continue
        try:
            code = base64.b64decode(b64_code).decode("utf-8", errors="ignore")
        except Exception:
            continue

        fn_name = ""
        if meta_str:
            try:
                meta = json.loads(meta_str)
                if isinstance(meta, dict):
                    fn_name = str(meta.get("name") or meta.get("function_name") or "").strip()
            except Exception:
                pass

        label = f"{path.name}:{fn_name}@{hex_addr}" if fn_name else f"{path.name}:{hex_addr or f'row_{line_no}'}"
        acc.add_code_segment(code, label=label)


def _parse_zword_file(path: Path, acc: SegmentAccumulator) -> None:
    suffix = path.suffix.lower()
    if suffix == ".tsv":
        _parse_zword_tsv(path, acc)
        return

    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return

    if suffix == ".jsonl":
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            _parse_zword_json_payload(obj, acc, path.name)
        return

    # Standard JSON (or fallback to TSV if tab-separated)
    try:
        payload = json.loads(raw)
        _parse_zword_json_payload(payload, acc, path.name)
    except json.JSONDecodeError:
        if "\t" in raw.splitlines()[0]:
            _parse_zword_tsv(path, acc)


def convert_zword(input_path: str | Path) -> ConvertedDocument:
    """Convert a zword JSON/JSONL/TSV file or directory of zword outputs into a ConvertedDocument."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"zword 输入路径不存在：{input_path}")

    acc = SegmentAccumulator(tool_name="zword", source_path=path)
    if path.is_file():
        _parse_zword_file(path, acc)
    else:
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in {".json", ".jsonl", ".tsv"}:
                _parse_zword_file(child, acc)
    return acc.doc
