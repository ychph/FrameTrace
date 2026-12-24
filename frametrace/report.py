"""Standalone single-file offline HTML report exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "web" / "index.html"


def render_standalone_html(report_data: dict[str, Any]) -> str:
    """Embed analysis JSON into the Optical Light-Table HTML for offline viewing."""
    html = _TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = json.dumps(report_data, ensure_ascii=False).replace("</", "<\\/")
    injection = f"<script>window.__FRAMETRACE_REPORT__ = {payload};</script>"
    marker = "<!-- FRAMETRACE_REPORT_INJECTION -->"
    if marker in html:
        return html.replace(marker, injection, 1)
    return html.replace("</head>", f"{injection}\n</head>", 1)


def save_standalone_report(report_data: dict[str, Any], output_path: str | Path) -> Path:
    """Write standalone offline HTML report to disk."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_standalone_html(report_data), encoding="utf-8")
    return dest
