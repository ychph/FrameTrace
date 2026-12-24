"""Shared extraction and FrameTrace SQLite ingestion utilities for RE tool outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from frametrace.library_db import FingerprintLibrary, SearchThresholds
from frametrace.numeric_forensics import is_trivial_sequence
from frametrace.text_compare import is_meaningful_game_text, normalize_text

# Regexes for stripping non-numeric noise from decompiled code / disassembly
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_VERBATIM_STR_RE = re.compile(r'@"(?:""|[^"])*"')
_DOUBLE_STR_RE = re.compile(r'"(?:\\.|[^"\\\r\n])*"')
_SINGLE_CHAR_RE = re.compile(r"'(?:\\.|[^'\\\r\n]){1,6}'")
_HEX_LITERAL_RE = re.compile(r"\b0[xX][0-9a-fA-F]+[uUlL]*\b")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_FLOAT_OR_INT_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?(?=[fFdDuUlLmM]{0,3}(?![A-Za-z0-9_.]))")
_BRACE_TABLE_RE = re.compile(r"\{([^{}]{6,4000})\}")

# Regexes for filtering technical / code strings out of continuous game text
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_CODE_PATH_RE = re.compile(
    r"(?:^[A-Za-z]:\\|^/(?:usr|etc|var|opt|home|tmp|dev|proc|lib)/|\.(?:dll|exe|so|dylib|pdb|cpp|hpp|c|h|cs|java|py|lua|shader|prefab|asset|mat|fbx|png|jpg|wav|ogg|mp3|json|xml|yaml)\b)",
    re.I,
)
_MANGLED_OR_NAMESPACE_RE = re.compile(
    r"(?:^_Z[A-Z0-9_]+|^\?\?_[0-9A-Za-z_]+|^(?:UnityEngine|System|Microsoft|Android|Java|Il2Cpp|std::)[.:])"
)
_FORMAT_PLACEHOLDER_RE = re.compile(r"(?:%[0-9.\-+*hlLz]*[diuoxXfFeEgGaAcspn%]|\{\d*(?::[^}]+)?\})")
_UNICODE_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")


@dataclass
class ConvertedDocument:
    """Normalized output from any RE tool converter, ready for FrameTrace SQLite ingestion."""

    tool_name: str
    source_path: str
    segments_scanned: int = 0
    numeric_sets: list[tuple[float, list[float]]] = field(default_factory=list)
    text_entries: list[tuple[float, str, str]] = field(default_factory=list)
    segment_labels: dict[int, str] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "source_path": self.source_path,
            "segments_scanned": self.segments_scanned,
            "numeric_sets_count": len(self.numeric_sets),
            "text_entries_count": len(self.text_entries),
            "numeric_sets": [
                {
                    "segment_idx": int(seg_ref),
                    "label": self.segment_labels.get(int(seg_ref), ""),
                    "values": vals,
                }
                for seg_ref, vals in self.numeric_sets
            ],
            "text_entries": [
                {
                    "segment_idx": int(seg_ref),
                    "label": self.segment_labels.get(int(seg_ref), ""),
                    "raw_text": raw,
                    "norm_text": norm,
                }
                for seg_ref, raw, norm in self.text_entries
            ],
        }


def _unescape_code_string(raw: str) -> str:
    """Decode common C/C#/Java/JSON string escapes into plain text."""
    s = (
        raw.replace(r"\"", '"')
        .replace(r"\'", "'")
        .replace(r"\n", " ")
        .replace(r"\r", " ")
        .replace(r"\t", " ")
        .replace(r"\\", "\\")
    )
    s = _UNICODE_ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), s)
    return re.sub(r"\s+", " ", s).strip()


def is_meaningful_re_text(text: str, min_chars: int = 10) -> bool:
    """
    Filter continuous text extracted from RE outputs:
    - Reject file paths, compiler/RTTI mangled names, pure format strings, and single-token code identifiers
    - Reuse FrameTrace's exact `is_meaningful_game_text` check so DB entries match video/text scanning
    """
    if not text:
        return False
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < min_chars:
        return False
    if _CODE_PATH_RE.search(cleaned) or _MANGLED_OR_NAMESPACE_RE.search(cleaned):
        return False

    # Strip printf / C# format placeholders before checking meaningful substance
    without_fmt = _FORMAT_PLACEHOLDER_RE.sub(" ", cleaned).strip()
    if len(without_fmt) < min_chars:
        return False

    # Require either CJK/Kana/Hangul characters OR multi-word natural prose (rejects singleCamelCaseIdent)
    has_cjk = bool(_CJK_RE.search(without_fmt))
    if not has_cjk:
        words = [w for w in re.split(r"\s+", without_fmt) if re.search(r"[A-Za-z]{2,}", w)]
        if len(words) < 3:
            return False

    return is_meaningful_game_text(without_fmt, min_chars=min_chars)


def extract_string_literals_from_code(code: str, min_chars: int = 10) -> list[str]:
    """Extract continuous meaningful string literals from C/C++/C#/Java/pseudocode text."""
    if not code:
        return []

    raw_literals: list[str] = []
    # 1. C# verbatim strings @"..."
    for m in _VERBATIM_STR_RE.finditer(code):
        inner = m.group(0)[2:-1].replace('""', '"')
        raw_literals.append(re.sub(r"\s+", " ", inner).strip())

    # 2. Standard double-quoted strings "..." (merging adjacent C-style literals `"a" "b"`)
    code_no_verbatim = _VERBATIM_STR_RE.sub(" ", code)
    adjacent_re = re.compile(r'"(?:\\.|[^"\\\r\n])*"(?:\s+"(?:\\.|[^"\\\r\n])*")*')
    for m in adjacent_re.finditer(code_no_verbatim):
        parts = _DOUBLE_STR_RE.findall(m.group(0))
        joined = "".join(_unescape_code_string(p[1:-1]) for p in parts)
        joined = re.sub(r"\s+", " ", joined).strip()
        if joined:
            raw_literals.append(joined)

    seen: set[str] = set()
    kept: list[str] = []
    for lit in raw_literals:
        if not is_meaningful_re_text(lit, min_chars=min_chars):
            continue
        norm = normalize_text(lit)
        if norm and norm not in seen:
            seen.add(norm)
            kept.append(lit)
    return kept


def _clean_code_for_numbers(code: str) -> str:
    """Strip strings, comments, hex addresses, and identifiers (var_1, xmm0, uint32_t) before number extraction."""
    s = _VERBATIM_STR_RE.sub(" ", code)
    s = _DOUBLE_STR_RE.sub(" ", s)
    s = _SINGLE_CHAR_RE.sub(" ", s)
    s = _BLOCK_COMMENT_RE.sub(" ", s)
    s = _LINE_COMMENT_RE.sub(" ", s)
    s = _HEX_LITERAL_RE.sub(" ", s)
    s = _IDENT_RE.sub(" ", s)
    return s


def _extract_floats_from_cleaned(cleaned: str) -> list[float]:
    values: list[float] = []
    for tok in _FLOAT_OR_INT_RE.findall(cleaned):
        try:
            val = float(tok)
        except ValueError:
            continue
        # Reject huge pointer-like integers or NaN/Inf
        if abs(val) > 1e9 or val != val:
            continue
        values.append(val)
    return values


def extract_numeric_sets_from_code(
    code: str,
    min_numbers: int = 4,
    max_numbers_per_set: int = 32,
) -> list[list[float]]:
    """
    Extract non-trivial multi-number combinations from a single code segment (function/block/table).
    Uses FrameTrace's `is_trivial_sequence` filter so results match `numeric_forensics.compare_numeric_pair`.
    """
    if not code:
        return []

    cleaned = _clean_code_for_numbers(code)
    candidates: list[list[float]] = []

    # 1. Explicit brace-enclosed numeric arrays/tables: `{ 120, 185, 260, 390, 540 }`
    extracted_spans: list[tuple[int, int]] = []
    for m in _BRACE_TABLE_RE.finditer(cleaned):
        inner = m.group(1)
        # Skip code blocks with control-flow semicolons; keep data initializers with commas
        if ";" in inner:
            continue
        vals = _extract_floats_from_cleaned(inner)
        if min_numbers <= len(vals) <= max_numbers_per_set:
            candidates.append(vals)
            extracted_spans.append((m.start(), m.end()))

    # Blank out already-captured table initializers so array dimensions (e.g. `arr[5]`) do not create duplicates
    remainder = cleaned
    for start_i, end_i in reversed(extracted_spans):
        remainder = remainder[:start_i] + " " + remainder[end_i:]

    # 2. Segment-level numbers from remaining code body
    all_vals = _extract_floats_from_cleaned(remainder)
    if min_numbers <= len(all_vals) <= max_numbers_per_set:
        candidates.append(all_vals)
    elif len(all_vals) > max_numbers_per_set:
        # Long function: split into line-based sub-blocks so localized formulas stay grouped
        lines = remainder.splitlines()
        block_size = 12
        stride = 8
        for start in range(0, len(lines), stride):
            chunk = "\n".join(lines[start : start + block_size])
            cvals = _extract_floats_from_cleaned(chunk)
            if min_numbers <= len(cvals) <= max_numbers_per_set:
                candidates.append(cvals)

    # Filter with FrameTrace's exact trivial-sequence rule and deduplicate
    seen: set[tuple[float, ...]] = set()
    kept: list[list[float]] = []
    for vals in candidates:
        if len(vals) < min_numbers or is_trivial_sequence(vals):
            continue
        sig = tuple(round(v, 4) for v in sorted(vals))
        if sig in seen:
            continue
        seen.add(sig)
        kept.append(vals)
    return kept


class SegmentAccumulator:
    """Collects deduplicated numeric sets and continuous texts across segments of an RE export."""

    def __init__(self, tool_name: str, source_path: str | Path) -> None:
        self.doc = ConvertedDocument(tool_name=tool_name, source_path=str(source_path))
        self._seen_nums: set[tuple[float, ...]] = set()
        self._seen_texts: set[str] = set()
        self._next_seg_idx = 0

    def add_code_segment(
        self,
        code: str,
        label: str = "",
        extra_strings: list[str] | None = None,
        min_numbers: int = 4,
        min_text_chars: int = 10,
    ) -> int:
        seg_idx = self._next_seg_idx
        self._next_seg_idx += 1
        self.doc.segments_scanned += 1
        if label:
            self.doc.segment_labels[seg_idx] = label

        for vals in extract_numeric_sets_from_code(code, min_numbers=min_numbers):
            sig = tuple(round(v, 4) for v in sorted(vals))
            if sig not in self._seen_nums:
                self._seen_nums.add(sig)
                self.doc.numeric_sets.append((float(seg_idx), vals))

        for lit in extract_string_literals_from_code(code, min_chars=min_text_chars):
            self.add_text_candidate(seg_idx, lit, min_chars=min_text_chars)

        for raw in (extra_strings or []):
            self.add_text_candidate(seg_idx, raw, min_chars=min_text_chars)

        return seg_idx

    def add_text_candidate(self, seg_idx: int, raw_text: str, min_chars: int = 10) -> bool:
        cleaned = re.sub(r"\s+", " ", (raw_text or "")).strip()
        if not is_meaningful_re_text(cleaned, min_chars=min_chars):
            return False
        norm = normalize_text(cleaned)
        if not norm or norm in self._seen_texts:
            return False
        self._seen_texts.add(norm)
        self.doc.text_entries.append((float(seg_idx), cleaned, norm))
        return True

    def add_standalone_strings(self, strings: list[str], label: str = "strings", min_chars: int = 10) -> int:
        seg_idx = self._next_seg_idx
        self._next_seg_idx += 1
        self.doc.segments_scanned += 1
        if label:
            self.doc.segment_labels[seg_idx] = label
        for s in strings:
            self.add_text_candidate(seg_idx, s, min_chars=min_chars)
        return seg_idx


def ingest_converted_document(
    doc: ConvertedDocument,
    game_name: str,
    db_path: str | Path | None = None,
    language: str = "auto",
) -> dict[str, Any]:
    """Write a ConvertedDocument directly into FrameTrace's local SQLite fingerprint library."""
    lib = FingerprintLibrary(db_path=db_path)
    return lib.ingest_structured_fingerprints(
        game_name=game_name,
        source_path=doc.source_path,
        numeric_sets=doc.numeric_sets,
        text_entries=doc.text_entries,
        media_type=f"re_{doc.tool_name}",
        language=language,
    )


def search_converted_document(
    doc: ConvertedDocument,
    query_game_name: str = "",
    db_path: str | Path | None = None,
    language: str = "auto",
    thresholds: SearchThresholds | None = None,
) -> dict[str, Any]:
    """Match a ConvertedDocument against all sources in FrameTrace's local SQLite library."""
    lib = FingerprintLibrary(db_path=db_path)
    return lib.search_structured_fingerprints(
        query_name=Path(doc.source_path).name,
        numeric_sets=doc.numeric_sets,
        text_entries=doc.text_entries,
        query_game_name=query_game_name,
        query_language=language,
        media_type=f"re_{doc.tool_name}",
        thresholds=thresholds,
    )


def save_converted_summary(doc: ConvertedDocument, out_path: str | Path) -> Path:
    """Save a normalized JSON summary of extracted numeric sets and continuous texts."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc.to_summary_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return dest
