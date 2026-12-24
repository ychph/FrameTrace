"""PyQt5 Tab for Local Fingerprint Library ingestion, 1-to-N search, and Suspect Reports."""

from __future__ import annotations

from datetime import datetime
import html as html_lib
from pathlib import Path
from typing import Any
import webbrowser

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPainter, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..lang_detect import LANG_LABELS, detect_language
from ..library_db import FingerprintLibrary, SearchThresholds, export_library_search_report
from .i18n import tr
from .widgets import DropPathEdit, MEDIA_FILTER, data_uri_to_pixmap, render_qt_highlight_html


class _LibraryWorker(QThread):
    progress = pyqtSignal(float, str)
    done = pyqtSignal(str, dict)
    failed = pyqtSignal(str)

    def __init__(self, mode: str, library: FingerprintLibrary, kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.mode = mode
        self.library = library
        self.kwargs = kwargs

    def run(self) -> None:
        try:
            cb = lambda p, m: self.progress.emit(p, m)
            if self.mode == "ingest":
                res = self.library.ingest_media(progress_cb=cb, **self.kwargs)
            else:
                res = self.library.search_media(progress_cb=cb, **self.kwargs)
            self.done.emit(self.mode, res)
        except Exception as exc:
            self.failed.emit(str(exc))


class _ManageLibraryDialog(QDialog):
    """Simple manager to inspect or delete indexed sources in the local SQLite library."""

    def __init__(self, library: FingerprintLibrary, parent: QWidget | None = None, lang: str = "zh") -> None:
        super().__init__(parent)
        self.library = library
        self._lang = lang
        self.setWindowTitle(tr("lib_manage_title", lang))
        self.resize(700, 420)
        layout = QVBoxLayout(self)

        self.list_widget = QListWidget()
        layout.addWidget(self.list_widget, 1)

        btn_row = QHBoxLayout()
        btn_del = QPushButton(tr("lib_manage_del", lang))
        btn_del.clicked.connect(self._delete_selected)
        btn_close = QPushButton(tr("lib_manage_close", lang))
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_del)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        self._reload()

    def _reload(self) -> None:
        self.list_widget.clear()
        for src in self.library.list_sources():
            if self._lang == "en":
                label = (
                    f"#{src['id']} [{src['language']}] {src['game_name']} — "
                    f"{src['file_name']} ({src['frame_count']} frames / {src['num_count']} num sets / {src['text_count']} texts)"
                )
            else:
                label = (
                    f"#{src['id']} [{src['language']}] {src['game_name']} — "
                    f"{src['file_name']} ({src['frame_count']} 帧 / {src['num_count']} 数值组 / {src['text_count']} 文案)"
                )
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, src["id"])
            self.list_widget.addItem(item)

    def _delete_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        self.library.delete_source(int(item.data(Qt.UserRole)))
        self._reload()


class LibrarySearchTab(QWidget):
    """Tab 2: Ingest media into local SQLite library & run 1-to-N suspect matching."""

    def __init__(self, default_out_dir: Path, parent: QWidget | None = None, lang: str = "zh") -> None:
        super().__init__(parent)
        self._lang = lang
        self.library = FingerprintLibrary()
        self._default_out_dir = default_out_dir
        self._worker: _LibraryWorker | None = None
        self._last_result: dict[str, Any] | None = None
        self._flat_entries: list[dict[str, Any]] = []
        self._build_ui()
        self.apply_language(lang)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(10)

        panel = QFrame()
        panel.setObjectName("PanelSurface")
        p_lay = QVBoxLayout(panel)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(8)

        r1 = QHBoxLayout()
        self.lbl_media = QLabel()
        self.edit_media = DropPathEdit()
        self.btn_pick = QPushButton()
        self.btn_pick.clicked.connect(self._pick_media)
        r1.addWidget(self.lbl_media)
        r1.addWidget(self.edit_media, 1)
        r1.addWidget(self.btn_pick)
        p_lay.addLayout(r1)

        r2 = QHBoxLayout()
        self.lbl_game_name = QLabel()
        self.edit_game_name = QLineEdit()
        self.edit_game_name.textChanged.connect(self._on_name_changed)
        r2.addWidget(self.lbl_game_name)
        r2.addWidget(self.edit_game_name, 1)

        self.lbl_lang = QLabel()
        self.combo_lang = QComboBox()
        for label, code in [
            ("Auto (auto)", "auto"),
            ("中文 (zh)", "zh"),
            ("日本語 (ja)", "ja"),
            ("English (en)", "en"),
            ("Mixed (mixed)", "mixed"),
        ]:
            self.combo_lang.addItem(label, code)
        r2.addWidget(self.lbl_lang)
        r2.addWidget(self.combo_lang)

        self.lbl_lang_hint = QLabel()
        self.lbl_lang_hint.setStyleSheet("color: #9BA1AE; font-family: Consolas, monospace; font-size: 12px;")
        r2.addWidget(self.lbl_lang_hint)
        p_lay.addLayout(r2)

        r3 = QHBoxLayout()
        self.lbl_sim_th = QLabel()
        self.spin_sim = QDoubleSpinBox()
        self.spin_sim.setRange(0.35, 0.95)
        self.spin_sim.setSingleStep(0.02)
        self.spin_sim.setValue(0.62)
        r3.addWidget(self.lbl_sim_th)
        r3.addWidget(self.spin_sim)

        self.lbl_hits_th = QLabel()
        self.spin_hits = QSpinBox()
        self.spin_hits.setRange(1, 50)
        self.spin_hits.setValue(2)
        r3.addWidget(self.lbl_hits_th)
        r3.addWidget(self.spin_hits)

        self.lbl_same_th = QLabel()
        self.spin_same = QDoubleSpinBox()
        self.spin_same.setRange(0.45, 0.98)
        self.spin_same.setSingleStep(0.02)
        self.spin_same.setValue(0.72)
        r3.addWidget(self.lbl_same_th)
        r3.addWidget(self.spin_same)

        self.chk_crop = QCheckBox()
        self.chk_crop.setChecked(True)
        r3.addWidget(self.chk_crop)

        self.chk_ocr = QCheckBox()
        self.chk_ocr.setChecked(True)
        r3.addWidget(self.chk_ocr)
        r3.addStretch(1)
        p_lay.addLayout(r3)

        r4 = QHBoxLayout()
        self.lbl_lib_stat = QLabel()
        self.lbl_lib_stat.setStyleSheet("color: #9BA1AE; font-family: Consolas, monospace; font-size: 12px;")
        r4.addWidget(self.lbl_lib_stat)

        self.btn_manage = QPushButton()
        self.btn_manage.clicked.connect(self._open_manager)
        r4.addWidget(self.btn_manage)
        r4.addStretch(1)

        self.btn_export = QPushButton()
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_report)
        self.btn_ingest = QPushButton()
        self.btn_ingest.clicked.connect(self._start_ingest)
        self.btn_search = QPushButton()
        self.btn_search.setObjectName("PrimaryBtn")
        self.btn_search.clicked.connect(self._start_search)
        r4.addWidget(self.btn_export)
        r4.addWidget(self.btn_ingest)
        r4.addWidget(self.btn_search)
        p_lay.addLayout(r4)

        r5 = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.lbl_status = QLabel()
        self.lbl_status.setStyleSheet("color: #9BA1AE; font-size: 12px;")
        r5.addWidget(self.progress_bar, 1)
        r5.addWidget(self.lbl_status)
        p_lay.addLayout(r5)

        layout.addWidget(panel)

        splitter = QSplitter(Qt.Horizontal)

        left_w = QWidget()
        left_l = QVBoxLayout(left_w)
        left_l.setContentsMargins(0, 0, 6, 0)
        self.lbl_res_title = QLabel()
        self.lbl_res_title.setStyleSheet("font-weight: 600;")
        left_l.addWidget(self.lbl_res_title)
        self.list_sources = QListWidget()
        self.list_sources.currentRowChanged.connect(self._on_select_source)
        left_l.addWidget(self.list_sources, 1)

        right_w = QWidget()
        right_l = QVBoxLayout(right_w)
        right_l.setContentsMargins(6, 0, 0, 0)
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(210)
        self.preview_label.setStyleSheet("background-color: #14161A; border: 1px solid #383C45;")
        right_l.addWidget(self.preview_label)

        self.detail_box = QTextEdit()
        self.detail_box.setReadOnly(True)
        self.detail_box.setStyleSheet("font-family: Consolas, 'Microsoft YaHei', monospace; font-size: 12px;")
        right_l.addWidget(self.detail_box, 1)

        splitter.addWidget(left_w)
        splitter.addWidget(right_w)
        splitter.setSizes([440, 740])
        layout.addWidget(splitter, 1)

    def apply_language(self, lang: str) -> None:
        self._lang = lang
        self.lbl_media.setText(tr("lib_media", lang))
        self.edit_media.setPlaceholderText(tr("lib_ph_media", lang))
        self.btn_pick.setText(tr("btn_pick_file", lang))
        self.lbl_game_name.setText(tr("lib_game_name", lang))
        self.edit_game_name.setPlaceholderText(tr("lib_ph_game_name", lang))
        self.lbl_lang.setText(tr("lib_lang", lang))
        self._on_name_changed(self.edit_game_name.text())
        self.lbl_sim_th.setText(tr("lib_sim_th", lang))
        self.lbl_hits_th.setText(tr("lib_hits_th", lang))
        self.lbl_same_th.setText(tr("lib_same_th", lang))
        self.chk_crop.setText(tr("chk_crop", lang))
        self.chk_ocr.setText(tr("chk_ocr_short", lang))
        self.btn_manage.setText(tr("lib_btn_manage", lang))
        self.btn_export.setText(tr("lib_btn_export", lang))
        self.btn_ingest.setText(tr("lib_btn_ingest", lang))
        self.btn_search.setText(tr("lib_btn_search", lang))
        if not self._last_result:
            self.lbl_status.setText(tr("lib_status_ready", lang))
            self.lbl_res_title.setText(tr("lib_res_init", lang))
            self.preview_label.setText(tr("lib_preview_init", lang))
        self._refresh_lib_badge()

    def _pick_media(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_pick_file", self._lang), "", MEDIA_FILTER)
        if path:
            self.edit_media.setText(path)

    def _on_name_changed(self, text: str) -> None:
        if not text.strip():
            self.lbl_lang_hint.setText(tr("lib_lang_empty", self._lang))
            return
        lang_code = detect_language(text)
        label = lang_code if self._lang == "en" else LANG_LABELS.get(lang_code, lang_code)
        self.lbl_lang_hint.setText(tr("lib_lang_detected", self._lang, lang=label))

    def _refresh_lib_badge(self) -> None:
        srcs = self.library.list_sources()
        total_frames = sum(int(s["frame_count"]) for s in srcs)
        self.lbl_lib_stat.setText(tr("lib_stat", self._lang, sources=len(srcs), frames=total_frames))

    def _open_manager(self) -> None:
        dlg = _ManageLibraryDialog(self.library, self, lang=self._lang)
        dlg.exec_()
        self._refresh_lib_badge()

    def _set_busy(self, busy: bool) -> None:
        self.btn_ingest.setEnabled(not busy)
        self.btn_search.setEnabled(not busy)

    def _start_ingest(self) -> None:
        path = self.edit_media.text().strip()
        name = self.edit_game_name.text().strip()
        if not path:
            QMessageBox.information(self, tr("msg_tip", self._lang), tr("lib_pick_ingest_media", self._lang))
            return
        if not name:
            QMessageBox.information(self, tr("msg_tip", self._lang), tr("lib_pick_ingest_name", self._lang))
            return

        self._set_busy(True)
        self.progress_bar.setValue(3)
        self._worker = _LibraryWorker(
            "ingest",
            self.library,
            {
                "media_path": path,
                "game_name": name,
                "language": self.combo_lang.currentData(),
                "enable_ocr": self.chk_ocr.isChecked(),
                "auto_crop_window": self.chk_crop.isChecked(),
            },
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _start_search(self) -> None:
        path = self.edit_media.text().strip()
        if not path:
            QMessageBox.information(self, tr("msg_tip", self._lang), tr("lib_pick_search_media", self._lang))
            return

        self._set_busy(True)
        self.progress_bar.setValue(3)
        th = SearchThresholds(
            visual_threshold=float(self.spin_sim.value()),
            suspect_min_hits=int(self.spin_hits.value()),
            same_game_threshold=float(self.spin_same.value()),
        )
        self._worker = _LibraryWorker(
            "search",
            self.library,
            {
                "media_path": path,
                "query_game_name": self.edit_game_name.text().strip(),
                "query_language": self.combo_lang.currentData(),
                "thresholds": th,
                "enable_ocr": self.chk_ocr.isChecked(),
                "auto_crop_window": self.chk_crop.isChecked(),
            },
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(int(round(pct * 100)))
        self.lbl_status.setText(msg)

    def _on_failed(self, err: str) -> None:
        self._set_busy(False)
        self.lbl_status.setText(f"Error: {err}" if self._lang == "en" else f"失败：{err}")
        QMessageBox.critical(self, tr("msg_failed_title", self._lang), err)

    def _on_done(self, mode: str, res: dict[str, Any]) -> None:
        self._set_busy(False)
        if mode == "ingest":
            self._refresh_lib_badge()
            if self._lang == "en":
                body = (
                    f"Indexed: {res['game_name']} (lang: {res['language']})\n"
                    f"Frames: {res['frame_count']} | Numeric sets: {res['numeric_sets_count']} | Texts: {res['text_entries_count']}"
                )
            else:
                crop_note = f"已自动脱壳裁切 {res['cropped_viewport']}" if res.get("cropped_viewport") else "全屏画面未裁切"
                body = (
                    f"已录入：{res['game_name']}（语言：{res['language']}）\n"
                    f"提取帧数：{res['frame_count']} | 数值组：{res['numeric_sets_count']} | 文案：{res['text_entries_count']}\n"
                    f"窗口处理：{crop_note}"
                )
            QMessageBox.information(self, tr("lib_ingest_done_title", self._lang), body)
            return

        self._last_result = res
        self.btn_export.setEnabled(True)
        self._flat_entries = res["suspect_reports"] + res["same_game_sources"] + res["other_matches"]
        self.lbl_res_title.setText(
            tr(
                "lib_res_done",
                self._lang,
                suspect=len(res["suspect_reports"]),
                same=len(res["same_game_sources"]),
                other=len(res["other_matches"]),
                lang=res["query"]["language"],
            )
        )

        self.list_sources.clear()
        badge_map = {
            "suspect": tr("badge_suspect", self._lang),
            "same_game": tr("badge_same", self._lang),
            "weak_hit": tr("badge_weak", self._lang),
        }
        for it in self._flat_entries:
            if self._lang == "en":
                txt = (
                    f"{badge_map.get(it['relation'], '')} {it['game_name']} ({it['language']})\n"
                    f"Hits: {it['visual_hit_count']} | Max sim: {int(round(it['max_visual_sim']*100))}% "
                    f"| Num: {it['numeric_hit_count']} | Text: {it['text_hit_count']}"
                )
            else:
                txt = (
                    f"{badge_map.get(it['relation'], '')} {it['game_name']} ({it['language']})\n"
                    f"命中 {it['visual_hit_count']} 帧 | 最高相似 {int(round(it['max_visual_sim']*100))}% "
                    f"| 数值 {it['numeric_hit_count']} | 文案 {it['text_hit_count']}"
                )
            self.list_sources.addItem(QListWidgetItem(txt))

        if self._flat_entries:
            self.list_sources.setCurrentRow(0)
        else:
            self.preview_label.setText(tr("lib_no_hits", self._lang))
            self.detail_box.setPlainText(tr("lib_no_hits_hint", self._lang))

    def _on_select_source(self, row: int) -> None:
        if row < 0 or row >= len(self._flat_entries):
            return
        it = self._flat_entries[row]

        pairs = it.get("preview_pairs", [])
        if pairs and pairs[0].get("query_image_uri") and pairs[0].get("lib_image_uri"):
            pa = data_uri_to_pixmap(pairs[0]["query_image_uri"]).scaled(340, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pb = data_uri_to_pixmap(pairs[0]["lib_image_uri"]).scaled(340, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            canvas = QPixmap(pa.width() + pb.width() + 10, max(pa.height(), pb.height()))
            canvas.fill(Qt.transparent)
            painter = QPainter(canvas)
            painter.drawPixmap(0, 0, pa)
            painter.drawPixmap(pa.width() + 10, 0, pb)
            painter.end()
            self.preview_label.setPixmap(canvas)
        else:
            self.preview_label.setText(tr("lib_preview_none", self._lang))

        blocks = [
            f"<div><b>Source</b>: {html_lib.escape(it['game_name'])} ({it['language']}) | {html_lib.escape(it['file_name'])}</div>",
            f"<div><b>Status</b>: {it['relation']} | Hits: {it['visual_hit_count']} ({int(round(it['visual_hit_ratio']*100))}%) "
            f"| Max: {int(round(it['max_visual_sim']*100))}% | Avg: {int(round(it['avg_visual_sim']*100))}%</div>",
        ]
        if it.get("numeric_hits"):
            blocks.append(f"<div style='margin-top:8px;'><b>{tr('detail_numeric', self._lang)}</b></div>")
            for nh in it["numeric_hits"]:
                blocks.append(
                    f"<div style='margin:3px 0 5px 8px;'><span style='color:#E5A93C;'>{html_lib.escape(nh['relation_label'])}</span>"
                    f" | Q: {nh['values_query']} vs Lib: {nh['values_lib']}</div>"
                )
        if it.get("text_hits"):
            blocks.append(f"<div style='margin-top:8px;'><b>{tr('detail_text', self._lang)}</b></div>")
            for thit in it["text_hits"]:
                ha = render_qt_highlight_html(thit.get("highlight_html_a"), thit["text_a"])
                hb = render_qt_highlight_html(thit.get("highlight_html_b"), thit["text_b"])
                blocks.append(
                    f"<div style='margin:4px 0 8px 8px;'>{int(round(thit['combined_score']*100))}% | LCS {thit.get('longest_common_run', 0)}<br/>"
                    f"<span style='color:#4E8DF5;'>Q:</span> {ha}<br/><span style='color:#E5A93C;'>Lib:</span> {hb}</div>"
                )
        self.detail_box.setHtml("".join(blocks))

    def _export_report(self) -> None:
        if not self._last_result:
            return
        folder = QFileDialog.getExistingDirectory(self, tr("lbl_out_dir", self._lang), str(self._default_out_dir))
        if not folder:
            return
        out_dir = Path(folder) / f"library_suspect_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        exports = export_library_search_report(self._last_result, out_dir)
        self.lbl_status.setText(f"Exported -> {exports['output_dir']}" if self._lang == "en" else f"嫌疑报告已导出：{exports['output_dir']}")
        webbrowser.open(Path(exports["report_html"]).as_uri())
