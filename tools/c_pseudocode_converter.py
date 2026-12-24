"""Converter for Ghidra / IDA Pro (Hex-Rays) exported C/C++ pseudocode files."""

from __future__ import annotations

from pathlib import Path
import re

from .common import ConvertedDocument, SegmentAccumulator

_C_EXTENSIONS = {".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".hxx"}
_FUNC_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_:~]*)\s*\([^()]*\)\s*$")
_GLOBAL_TABLE_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*=\s*$")


def split_c_top_level_segments(source: str) -> list[tuple[str, str]]:
    """
    Split a C/C++ pseudocode file into top-level function bodies and global array/struct
    initializers using brace-depth tracking (ignoring braces inside strings and comments).
    Returns list of (segment_label, segment_code).
    """
    segments: list[tuple[str, str]] = []
    n = len(source)
    i = 0
    depth = 0
    seg_start = 0
    header_end = 0
    in_line_comment = False
    in_block_comment = False
    in_str: str | None = None

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue

        if ch == "{":
            if depth == 0:
                header_end = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0:
                    # Include trailing semicolon if this is a global initializer / struct
                    end_pos = i + 1
                    while end_pos < n and source[end_pos] in " \t\r\n;":
                        if source[end_pos] == ";":
                            end_pos += 1
                            break
                        end_pos += 1

                    chunk = source[seg_start:end_pos].strip()
                    header = source[seg_start:header_end].strip()
                    header_tail = " ".join(header.splitlines()[-3:]).strip()
                    m_fn = _FUNC_NAME_RE.search(header_tail)
                    m_tbl = _GLOBAL_TABLE_NAME_RE.search(header_tail)
                    label = (
                        m_fn.group(1)
                        if m_fn
                        else (m_tbl.group(1) if m_tbl else f"block_{len(segments)}")
                    )
                    if chunk:
                        segments.append((label, chunk))
                    seg_start = end_pos
                    i = end_pos
                    continue
        elif ch == ";" and depth == 0:
            # Top-level declaration without braces (skip prototypes, keep string/macro defs if long)
            stmt = source[seg_start : i + 1].strip()
            if '"' in stmt and len(stmt) >= 18:
                segments.append((f"global_{len(segments)}", stmt))
            seg_start = i + 1

        i += 1

    # Fallback: if no braced blocks were found, treat the entire file as one segment
    if not segments and source.strip():
        segments.append(("file_body", source))
    return segments


def _parse_c_file(path: Path, acc: SegmentAccumulator) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return
    for seg_label, seg_code in split_c_top_level_segments(text):
        acc.add_code_segment(seg_code, label=f"{path.name}:{seg_label}")


def convert_c_pseudocode(input_path: str | Path) -> ConvertedDocument:
    """Convert Ghidra / IDA exported C/C++ pseudocode file or directory into a ConvertedDocument."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"C 伪代码输入路径不存在：{input_path}")

    acc = SegmentAccumulator(tool_name="c_code", source_path=path)
    if path.is_file():
        _parse_c_file(path, acc)
    else:
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in _C_EXTENSIONS:
                _parse_c_file(child, acc)
    return acc.doc
