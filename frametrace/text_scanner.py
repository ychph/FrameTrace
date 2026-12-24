"""Read-only scanner for unencrypted / plaintext game text & localization files."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import html as html_lib
import io
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from .text_compare import TextBlock, TextMatch, is_meaningful_game_text, normalize_text

TEXT_EXTENSIONS = {
    ".json", ".csv", ".tsv", ".xml", ".yaml", ".yml", ".txt",
    ".ini", ".cfg", ".po", ".lua", ".properties", ".srt", ".md",
}

BINARY_SCAN_EXTENSIONS = {".dat", ".bytes", ".bin", ".uasset", ".assets", ".resource"}

# Quoted string literal extraction for Lua / YAML / config files
_QUOTED_STR_RE = re.compile(r'"((?:[^"\\]|\\.){8,500})"|\'((?:[^\'\\]|\\.){8,500})\'')
# Readable UTF-8 CJK / English sentence runs inside uncompressed binary blobs
_BIN_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff][\u4e00-\u9fff0-9A-Za-z，。！？、；：（）%+\- ]{7,200}")
_BIN_ASCII_RUN_RE = re.compile(rb"[A-Za-z][A-Za-z0-9 ,.!?;:'\"%+\-]{15,240}")


@dataclass
class ScannedTextEntry:
    """A single unencrypted text string discovered inside a game directory."""

    source_file: str  # relative path inside scanned directory
    location: str     # JSON path, CSV row, line number, or byte offset
    raw_text: str
    normalized_text: str


def _decode_bytes_safely(raw: bytes) -> str | None:
    """Decode plaintext bytes trying UTF-16 (only with BOM/NULs), UTF-8, and GB18030."""
    encodings: list[str] = []
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or (b"\x00" in raw[:64]):
        encodings.extend(["utf-16", "utf-16-le", "utf-16-be"])
    encodings.extend(["utf-8-sig", "utf-8", "gb18030"])

    for enc in encodings:
        try:
            text = raw.decode(enc)
            sample = text[:512]
            if not sample:
                return ""
            bad = sum(1 for ch in sample if ord(ch) < 32 and ch not in "\r\n\t")
            if bad / max(1, len(sample)) > 0.08:
                continue
            return text
        except UnicodeDecodeError:
            continue
    return None


def _extract_from_json(obj: object, prefix: str, out: list[tuple[str, str]]) -> None:
    if isinstance(obj, str):
        if is_meaningful_game_text(obj):
            out.append((prefix or "$", obj.strip()))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            _extract_from_json(v, sub, out)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _extract_from_json(item, f"{prefix}[{idx}]", out)


def _extract_from_csv(text: str, delimiter: str, out: list[tuple[str, str]]) -> None:
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    for row_idx, row in enumerate(reader, start=1):
        for col_idx, cell in enumerate(row, start=1):
            val = cell.strip()
            if is_meaningful_game_text(val):
                out.append((f"R{row_idx}C{col_idx}", val))


def _extract_from_xml(text: str, out: list[tuple[str, str]]) -> None:
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return
    for idx, elem in enumerate(root.iter(), start=1):
        if elem.text and is_meaningful_game_text(elem.text.strip()):
            out.append((f"<{elem.tag}>#{idx}", elem.text.strip()))
        for attr_k, attr_v in elem.attrib.items():
            if is_meaningful_game_text(attr_v.strip()):
                out.append((f"<{elem.tag}@{attr_k}>", attr_v.strip()))


def _extract_from_plain_or_script(text: str, is_script: bool, out: list[tuple[str, str]]) -> None:
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if is_script:
            for m in _QUOTED_STR_RE.finditer(stripped):
                val = (m.group(1) or m.group(2) or "").strip()
                if is_meaningful_game_text(val):
                    out.append((f"L{line_no}", val))
        else:
            # Handle key=value or key: value formats cleanly
            if "=" in stripped and not stripped.startswith("#"):
                val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
            elif ":" in stripped and not stripped.startswith("#"):
                val = stripped.split(":", 1)[1].strip().strip('"').strip("'")
            else:
                val = stripped
            if is_meaningful_game_text(val):
                out.append((f"L{line_no}", val))


def _extract_readable_strings_from_binary(raw: bytes, out: list[tuple[str, str]]) -> None:
    """
    Scan uncompressed binary files for plaintext UTF-8 CJK sentences or ASCII sentences.
    Strictly read-only; never attempts decryption or DRM bypass.
    """
    # UTF-8 CJK scan (lossy decode ignoring invalid binary bytes)
    decoded = raw.decode("utf-8", errors="ignore")
    for m in _BIN_CJK_RUN_RE.finditer(decoded):
        val = m.group(0).strip()
        if is_meaningful_game_text(val, min_chars=8):
            out.append((f"utf8@{m.start()}", val))

    # Plain ASCII English sentence scan (require at least 2 spaces to avoid symbol names)
    for m in _BIN_ASCII_RUN_RE.finditer(raw):
        val = m.group(0).decode("ascii", errors="ignore").strip()
        if val.count(" ") >= 2 and is_meaningful_game_text(val, min_chars=16):
            out.append((f"ascii@{m.start()}", val))


def scan_plaintext_file(
    file_path: str | Path,
    base_dir: Path | None = None,
    max_file_bytes: int = 8 * 1024 * 1024,
    include_binary_strings: bool = False,
) -> list[ScannedTextEntry]:
    """Extract unencrypted meaningful game texts from a single file."""
    path = Path(file_path)
    if not path.is_file():
        return []
    if path.stat().st_size > max_file_bytes:
        return []

    ext = path.suffix.lower()
    rel = str(path.relative_to(base_dir)) if (base_dir and path.is_relative_to(base_dir)) else path.name
    raw = path.read_bytes()
    extracted: list[tuple[str, str]] = []

    if ext in TEXT_EXTENSIONS:
        text = _decode_bytes_safely(raw)
        if text is None:
            return []
        if ext == ".json":
            try:
                _extract_from_json(json.loads(text), "", extracted)
            except json.JSONDecodeError:
                _extract_from_plain_or_script(text, is_script=True, out=extracted)
        elif ext in {".csv", ".tsv"}:
            _extract_from_csv(text, "\t" if ext == ".tsv" else ",", extracted)
        elif ext == ".xml":
            _extract_from_xml(text, extracted)
        elif ext in {".lua", ".po"}:
            _extract_from_plain_or_script(text, is_script=True, out=extracted)
        else:
            _extract_from_plain_or_script(text, is_script=False, out=extracted)
    elif include_binary_strings and ext in BINARY_SCAN_EXTENSIONS:
        _extract_readable_strings_from_binary(raw, extracted)
    else:
        return []

    entries: list[ScannedTextEntry] = []
    seen_norm: set[str] = set()
    for loc, val in extracted:
        norm = normalize_text(val)
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        entries.append(
            ScannedTextEntry(
                source_file=rel,
                location=loc,
                raw_text=val,
                normalized_text=norm,
            )
        )
    return entries


def scan_game_directory(
    root_path: str | Path,
    include_binary_strings: bool = False,
    max_files: int = 500,
    max_entries: int = 5000,
) -> tuple[list[ScannedTextEntry], dict[str, int]]:
    """
    Recursively scan a game folder (or single file) for unencrypted text entries.
    Returns (entries, stats_by_extension).
    """
    root = Path(root_path)
    if root.is_file():
        entries = scan_plaintext_file(root, base_dir=root.parent, include_binary_strings=include_binary_strings)
        return entries[:max_entries], {root.suffix.lower(): len(entries)}

    if not root.is_dir():
        raise FileNotFoundError(f"路径不存在：{root_path}")

    entries: list[ScannedTextEntry] = []
    ext_counts: Counter[str] = Counter()
    scanned_files = 0
    allowed = set(TEXT_EXTENSIONS) | (BINARY_SCAN_EXTENSIONS if include_binary_strings else set())

    for path in sorted(root.rglob("*")):
        if scanned_files >= max_files or len(entries) >= max_entries:
            break
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in allowed:
            continue
        # Skip common engine/git noise directories
        if any(part in {".git", "__pycache__", "node_modules"} for part in path.parts):
            continue

        file_entries = scan_plaintext_file(path, base_dir=root, include_binary_strings=include_binary_strings)
        scanned_files += 1
        if file_entries:
            ext_counts[ext] += len(file_entries)
            entries.extend(file_entries)

    return entries[:max_entries], dict(ext_counts)


def entries_to_text_blocks(entries: list[ScannedTextEntry]) -> list[TextBlock]:
    """Adapt ScannedTextEntry list into TextBlock objects for unified similarity matching."""
    return [
        TextBlock(
            frame_idx=idx,
            timestamp_sec=0.0,
            raw_text=f"[{e.source_file}:{e.location}] {e.raw_text}",
            normalized_text=e.normalized_text,
        )
        for idx, e in enumerate(entries)
    ]


def export_text_scan_report(
    dir_a: str | Path,
    dir_b: str | Path,
    count_a: int,
    count_b: int,
    matches: list[TextMatch],
    output_dir: str | Path,
    ext_stats_a: dict[str, int] | None = None,
    ext_stats_b: dict[str, int] | None = None,
) -> dict[str, str]:
    """
    Export plaintext comparison results in 3 formats inside output_dir:
    - text_scan_report.html (standalone Light-Table styled HTML with inline highlighted overlaps)
    - text_scan_matches.csv (UTF-8-SIG for Excel)
    - text_scan_report.json (structured data)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. JSON
    json_path = out / "text_scan_report.json"
    json_path.write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "dir_a": str(Path(dir_a).resolve()) if Path(dir_a).exists() else str(dir_a),
                "dir_b": str(Path(dir_b).resolve()) if Path(dir_b).exists() else str(dir_b),
                "count_a": count_a,
                "count_b": count_b,
                "ext_stats_a": ext_stats_a or {},
                "ext_stats_b": ext_stats_b or {},
                "match_count": len(matches),
                "matches": [asdict(m) for m in matches],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. CSV (UTF-8-SIG so Excel displays Chinese cleanly)
    csv_path = out / "text_scan_matches.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["序号", "综合相似度", "n-gram重合", "序列匹配", "最长连续重合字数", "来源与文本 A", "来源与文本 B"])
        for idx, m in enumerate(matches, start=1):
            writer.writerow(
                [
                    idx,
                    f"{round(m.combined_score * 100, 1)}%",
                    f"{round(m.ngram_score * 100, 1)}%",
                    f"{round(m.seq_score * 100, 1)}%",
                    m.longest_common_run,
                    m.text_a,
                    m.text_b,
                ]
            )

    # 3. Standalone HTML with inline contiguous-overlap highlights
    rows_html: list[str] = []
    for idx, m in enumerate(matches, start=1):
        hl_a = m.highlight_html_a or html_lib.escape(m.text_a)
        hl_b = m.highlight_html_b or html_lib.escape(m.text_b)
        rows_html.append(
            f"""
            <article class="pair-row">
              <div class="pair-meta">
                <span class="idx">#{idx:02d}</span>
                <span>综合相似 <strong>{round(m.combined_score * 100, 1)}%</strong></span>
                <span>n-gram {round(m.ngram_score * 100, 1)}%</span>
                <span>最长连续重合 <strong>{m.longest_common_run} 字</strong></span>
              </div>
              <div class="quote quote-a"><span class="tag tag-a">A</span>{hl_a}</div>
              <div class="quote quote-b"><span class="tag tag-b">B</span>{hl_b}</div>
            </article>
            """
        )

    body_html = "\n".join(rows_html) if rows_html else '<p class="empty">未发现超过阈值的相似非加密文本。</p>'
    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>FrameTrace 明文文本查重报告</title>
  <style>
    body {{ margin:0; padding:24px; background:#1E2024; color:#E6E8EC; font-family:"Segoe UI","Microsoft YaHei",sans-serif; font-size:14px; line-height:1.6; }}
    .wrap {{ max-width:980px; margin:0 auto; }}
    header {{ border-bottom:1px solid #383C45; padding-bottom:14px; margin-bottom:20px; }}
    h1 {{ margin:0 0 6px 0; font-size:20px; }}
    .meta {{ color:#9BA1AE; font-size:12px; font-family:Consolas,monospace; }}
    .pair-row {{ background:#26292F; border:1px solid #383C45; padding:12px 14px; margin-bottom:12px; }}
    .pair-meta {{ display:flex; flex-wrap:wrap; gap:14px; font-size:12px; color:#9BA1AE; margin-bottom:8px; font-family:Consolas,monospace; }}
    .pair-meta strong {{ color:#E6E8EC; }}
    .quote {{ padding:8px 10px; background:#191B1F; margin:6px 0; border-left:3px solid #4E8DF5; word-break:break-word; }}
    .quote-b {{ border-left-color:#E5A93C; }}
    .tag {{ display:inline-block; font-family:Consolas,monospace; font-size:11px; padding:0 6px; margin-right:8px; }}
    .tag-a {{ background:rgba(78,141,245,0.22); color:#9EC0FA; }}
    .tag-b {{ background:rgba(229,169,60,0.22); color:#F2CE85; }}
    mark.hl {{ background:rgba(229,169,60,0.34); color:#FFF7E6; padding:0 2px; border-bottom:1px solid #E5A93C; }}
    .empty {{ color:#9BA1AE; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>FrameTrace · 非加密明文文本查重报告</h1>
      <div class="meta">生成时间: {generated_at} | A 提取 {count_a} 条 | B 提取 {count_b} 条 | 命中 {len(matches)} 对</div>
      <div class="meta">A: {html_lib.escape(str(dir_a))}</div>
      <div class="meta">B: {html_lib.escape(str(dir_b))}</div>
    </header>
    {body_html}
  </div>
</body>
</html>"""
    html_path = out / "text_scan_report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "output_dir": str(out.resolve()),
        "report_html": str(html_path.resolve()),
        "matches_csv": str(csv_path.resolve()),
        "report_json": str(json_path.resolve()),
    }
