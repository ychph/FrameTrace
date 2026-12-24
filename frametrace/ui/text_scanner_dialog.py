"""Dialog tool for scanning unencrypted game directories & exporting highlighted text matches."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import webbrowser

from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..text_compare import TextMatch, match_text_blocks_fast
from ..text_scanner import entries_to_text_blocks, export_text_scan_report, scan_game_directory
from .i18n import tr
from .widgets import DropPathEdit, LIGHT_TABLE_QSS, render_qt_highlight_html


class TextScannerDialog(QDialog):
    """Lightweight modal tool for scanning unencrypted game directories & exporting highlighted matches."""

    def __init__(self, default_out_dir: str, parent: QWidget | None = None, lang: str = "zh") -> None:
        super().__init__(parent)
        self._lang = lang
        self.setWindowTitle(tr("ts_title", lang))
        self.resize(900, 620)
        self.setStyleSheet(LIGHT_TABLE_QSS)
        self._default_out_dir = default_out_dir
        self._last_scan: dict[str, Any] | None = None
        self._last_exports: dict[str, str] | None = None

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        intro = QLabel(tr("ts_intro", lang))
        intro.setStyleSheet("color: #9BA1AE;")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.edit_dir_a = DropPathEdit(tr("ts_ph_a", lang))
        btn_a = QPushButton(tr("ts_pick_a", lang))
        btn_a.clicked.connect(lambda: self._pick_dir(self.edit_dir_a))
        row_a = QHBoxLayout()
        row_a.addWidget(QLabel(tr("ts_dir_a", lang)))
        row_a.addWidget(self.edit_dir_a, 1)
        row_a.addWidget(btn_a)
        layout.addLayout(row_a)

        self.edit_dir_b = DropPathEdit(tr("ts_ph_b", lang))
        btn_b = QPushButton(tr("ts_pick_b", lang))
        btn_b.clicked.connect(lambda: self._pick_dir(self.edit_dir_b))
        row_b = QHBoxLayout()
        row_b.addWidget(QLabel(tr("ts_dir_b", lang)))
        row_b.addWidget(self.edit_dir_b, 1)
        row_b.addWidget(btn_b)
        layout.addLayout(row_b)

        ctrl = QHBoxLayout()
        self.chk_bin = QCheckBox(tr("ts_chk_bin", lang))
        ctrl.addWidget(self.chk_bin)
        ctrl.addStretch(1)
        self.btn_export = QPushButton(tr("ts_btn_export", lang))
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_results)
        self.btn_open_html = QPushButton(tr("ts_btn_open_html", lang))
        self.btn_open_html.setEnabled(False)
        self.btn_open_html.clicked.connect(self._open_exported_html)
        self.btn_scan = QPushButton(tr("ts_btn_scan", lang))
        self.btn_scan.setObjectName("PrimaryBtn")
        self.btn_scan.clicked.connect(self._run_scan)
        ctrl.addWidget(self.btn_export)
        ctrl.addWidget(self.btn_open_html)
        ctrl.addWidget(self.btn_scan)
        layout.addLayout(ctrl)

        self.lbl_info = QLabel(tr("ts_ready", lang))
        self.lbl_info.setStyleSheet("color: #9BA1AE; font-size: 12px;")
        layout.addWidget(self.lbl_info)

        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)
        self.output_box.setStyleSheet("font-family: Consolas, 'Microsoft YaHei', monospace; font-size: 12px;")
        layout.addWidget(self.output_box, 1)

    def _pick_dir(self, target: QLineEdit) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("ts_dir_a", self._lang), target.text())
        if folder:
            target.setText(folder)

    def _run_scan(self) -> None:
        pa = self.edit_dir_a.text().strip()
        pb = self.edit_dir_b.text().strip()
        if not pa or not pb:
            QMessageBox.information(self, tr("msg_tip", self._lang), tr("ts_pick_both", self._lang))
            return
        try:
            entries_a, stats_a = scan_game_directory(pa, include_binary_strings=self.chk_bin.isChecked())
            entries_b, stats_b = scan_game_directory(pb, include_binary_strings=self.chk_bin.isChecked())
            matches: list[TextMatch] = match_text_blocks_fast(
                entries_to_text_blocks(entries_a),
                entries_to_text_blocks(entries_b),
                min_score=0.50,
                top_k=80,
            )
            self._last_scan = {
                "dir_a": pa,
                "dir_b": pb,
                "count_a": len(entries_a),
                "count_b": len(entries_b),
                "ext_stats_a": stats_a,
                "ext_stats_b": stats_b,
                "matches": matches,
            }
            self.btn_export.setEnabled(True)
            if self._lang == "en":
                self.lbl_info.setText(
                    f"Done: A={len(entries_a)} | B={len(entries_b)} | Matches={len(matches)} (click 'Export Results...' to save HTML/CSV/JSON)"
                )
            else:
                self.lbl_info.setText(
                    f"完成：A 提取 {len(entries_a)} 条 | B 提取 {len(entries_b)} 条 | 命中 {len(matches)} 对（点击「导出比较结果...」保存 HTML/CSV/JSON）"
                )

            html_parts: list[str] = []
            for idx, m in enumerate(matches, start=1):
                ha = render_qt_highlight_html(m.highlight_html_a, m.text_a)
                hb = render_qt_highlight_html(m.highlight_html_b, m.text_b)
                meta_line = (
                    f"#{idx:02d} Combined <b>{int(round(m.combined_score * 100))}%</b> | n-gram {int(round(m.ngram_score * 100))}% | Longest match <b>{m.longest_common_run} chars</b>"
                    if self._lang == "en"
                    else f"#{idx:02d} 综合相似 <b>{int(round(m.combined_score * 100))}%</b> | n-gram {int(round(m.ngram_score * 100))}% | 最长连续重合 <b>{m.longest_common_run} 字</b>"
                )
                html_parts.append(
                    f"<div style='margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #383C45;'>"
                    f"<div style='color:#9BA1AE;'>{meta_line}</div>"
                    f"<div><span style='color:#4E8DF5;'>A:</span> {ha}</div>"
                    f"<div><span style='color:#E5A93C;'>B:</span> {hb}</div></div>"
                )
            self.output_box.setHtml(
                "".join(html_parts) if html_parts else f"<p style='color:#9BA1AE;'>{tr('ts_no_match', self._lang)}</p>"
            )
        except Exception as exc:
            QMessageBox.critical(self, tr("msg_failed_title", self._lang), str(exc))

    def _export_results(self) -> None:
        if not self._last_scan:
            return
        folder = QFileDialog.getExistingDirectory(self, tr("lbl_out_dir", self._lang), self._default_out_dir)
        if not folder:
            return
        out_dir = Path(folder) / f"text_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        exports = export_text_scan_report(
            dir_a=self._last_scan["dir_a"],
            dir_b=self._last_scan["dir_b"],
            count_a=self._last_scan["count_a"],
            count_b=self._last_scan["count_b"],
            matches=self._last_scan["matches"],
            output_dir=out_dir,
            ext_stats_a=self._last_scan["ext_stats_a"],
            ext_stats_b=self._last_scan["ext_stats_b"],
        )
        self._last_exports = exports
        self.btn_open_html.setEnabled(True)
        self.lbl_info.setText(f"Exported -> {exports['output_dir']}" if self._lang == "en" else f"已导出至：{exports['output_dir']}")

    def _open_exported_html(self) -> None:
        if self._last_exports and self._last_exports.get("report_html"):
            webbrowser.open(Path(self._last_exports["report_html"]).as_uri())
