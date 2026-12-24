"""Converter for Il2CppDumper (dump.cs / script.json) and ILSpy / dnSpy / JADX (.cs / .java) outputs."""

from __future__ import annotations

import json
from pathlib import Path
import re

from .c_pseudocode_converter import split_c_top_level_segments
from .common import ConvertedDocument, SegmentAccumulator

_MANAGED_EXTENSIONS = {".cs", ".java", ".kt"}
_TYPE_HEADER_RE = re.compile(
    r"^\s*(?:public|private|protected|internal|static|sealed|abstract|partial|final|\s)*\b(?:class|struct|enum|interface|record)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.M,
)


def _split_managed_code_segments(source: str) -> list[tuple[str, str]]:
    """
    Split C# / Java source (or Il2CppDumper dump.cs) into class/method-level segments.
    For nested classes/methods inside a namespace or outer class, unwrap one level so
    individual methods or inner types become their own numeric-combination segments.
    """
    top_segs = split_c_top_level_segments(source)
    refined: list[tuple[str, str]] = []
    for label, chunk in top_segs:
        # If this is a large namespace/class wrapper, also extract inner brace blocks
        open_idx = chunk.find("{")
        close_idx = chunk.rfind("}")
        if open_idx != -1 and close_idx > open_idx:
            header = chunk[:open_idx]
            m_type = _TYPE_HEADER_RE.search(header)
            type_label = m_type.group(1) if m_type else label
            inner = chunk[open_idx + 1 : close_idx].strip()

            # Check if inner contains nested method/class bodies
            if "{" in inner and len(inner) > 200:
                inner_segs = split_c_top_level_segments(inner)
                if len(inner_segs) >= 2:
                    for sub_label, sub_code in inner_segs:
                        refined.append((f"{type_label}.{sub_label}", sub_code))
                    # Also keep field initializers outside nested methods
                    continue
            refined.append((type_label, chunk))
        else:
            refined.append((label, chunk))
    return refined


def _parse_il2cpp_script_json(path: Path, acc: SegmentAccumulator) -> None:
    """Parse Il2CppDumper `script.json` (`ScriptString` list and metadata)."""
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return
    if not isinstance(data, dict):
        return

    script_strings = data.get("ScriptString")
    if isinstance(script_strings, list):
        strs = [
            str(item["Value"])
            for item in script_strings
            if isinstance(item, dict) and isinstance(item.get("Value"), str)
        ]
        if strs:
            acc.add_standalone_strings(strs, label=f"{path.name}:ScriptString")


def _parse_managed_file(path: Path, acc: SegmentAccumulator) -> None:
    if path.suffix.lower() == ".json":
        _parse_il2cpp_script_json(path, acc)
        return

    text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return
    for seg_label, seg_code in _split_managed_code_segments(text):
        acc.add_code_segment(seg_code, label=f"{path.name}:{seg_label}")


def convert_il2cpp_or_managed(input_path: str | Path) -> ConvertedDocument:
    """
    Convert Il2CppDumper (`dump.cs`, `script.json`) or ILSpy / dnSpy / JADX (`.cs`, `.java`, `.kt`)
    file or directory into a ConvertedDocument.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Il2Cpp/托管代码输入路径不存在：{input_path}")

    acc = SegmentAccumulator(tool_name="il2cpp", source_path=path)
    if path.is_file():
        _parse_managed_file(path, acc)
    else:
        for child in sorted(path.rglob("*")):
            if not child.is_file():
                continue
            suf = child.suffix.lower()
            if suf in _MANAGED_EXTENSIONS or child.name.lower() == "script.json":
                _parse_managed_file(child, acc)
    return acc.doc
