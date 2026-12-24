"""Converter for radare2 / Rizin JSON exports (pdgj, pdfj, pdcj, izj/izzj, or combined bundles)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import ConvertedDocument, SegmentAccumulator


def _extract_r2_function_code(obj: dict[str, Any]) -> tuple[str, str]:
    """Extract (label, code_or_disasm) from a pdgj / pdfj / pdcj object."""
    name = str(obj.get("name") or obj.get("fcn_name") or "").strip()
    addr = obj.get("addr") or obj.get("offset") or obj.get("vaddr")
    addr_str = hex(addr) if isinstance(addr, int) else str(addr or "").strip()
    label = f"{name}@{addr_str}" if (name and addr_str) else (name or addr_str or "r2_fn")

    # pdgj (r2ghidra / rz-ghidra) puts decompiled C in `code`
    if isinstance(obj.get("code"), str) and obj["code"].strip():
        return label, obj["code"]

    # pdfj / pdcj disassembly ops list
    ops = obj.get("ops")
    if isinstance(ops, list):
        lines: list[str] = []
        for op in ops:
            if not isinstance(op, dict):
                continue
            disasm = op.get("disasm") or op.get("opcode") or ""
            if isinstance(disasm, str) and disasm.strip():
                lines.append(disasm)
        return label, "\n".join(lines)

    return label, ""


def _parse_r2_payload(payload: Any, acc: SegmentAccumulator, file_label: str) -> None:
    if isinstance(payload, dict):
        # Combined bundle: {"functions": [...], "strings": [...]}
        has_bundle = False
        if isinstance(payload.get("functions"), list):
            has_bundle = True
            for fn in payload["functions"]:
                if isinstance(fn, dict):
                    label, code = _extract_r2_function_code(fn)
                    if code:
                        acc.add_code_segment(code, label=f"{file_label}:{label}")
        if isinstance(payload.get("strings"), list):
            has_bundle = True
            strs = [
                str(s["string"]) if isinstance(s, dict) and "string" in s else str(s)
                for s in payload["strings"]
                if (isinstance(s, dict) and isinstance(s.get("string"), str)) or isinstance(s, str)
            ]
            if strs:
                acc.add_standalone_strings(strs, label=f"{file_label}:strings")
        if has_bundle:
            return

        # Single pdgj / pdfj object
        label, code = _extract_r2_function_code(payload)
        if code:
            acc.add_code_segment(code, label=f"{file_label}:{label}")
        return

    if isinstance(payload, list):
        # izj / izzj string table: list of {"string": "...", "vaddr": ...}
        if payload and all(isinstance(x, dict) and "string" in x for x in payload[:10]):
            strs = [str(x["string"]) for x in payload if isinstance(x, dict) and isinstance(x.get("string"), str)]
            if strs:
                acc.add_standalone_strings(strs, label=f"{file_label}:izj")
            return

        # List of pdgj / pdfj function objects
        for item in payload:
            if isinstance(item, dict):
                label, code = _extract_r2_function_code(item)
                if code:
                    acc.add_code_segment(code, label=f"{file_label}:{label}")


def _parse_r2_file(path: Path, acc: SegmentAccumulator) -> None:
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return
    _parse_r2_payload(payload, acc, path.name)


def convert_radare2(input_path: str | Path) -> ConvertedDocument:
    """Convert radare2 / Rizin JSON file(s) (pdgj/pdfj/izj) into a ConvertedDocument."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"radare2 输入路径不存在：{input_path}")

    acc = SegmentAccumulator(tool_name="radare2", source_path=path)
    if path.is_file():
        _parse_r2_file(path, acc)
    else:
        for child in sorted(path.rglob("*.json")):
            if child.is_file():
                _parse_r2_file(child, acc)
    return acc.doc
