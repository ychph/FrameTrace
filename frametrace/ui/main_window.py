"""Main native PyQt5 window for FrameTrace Optical Light-Table (bilingual CN / EN)."""

from __future__ import annotations

from datetime import datetime
import html as html_lib
import os
from pathlib import Path
import sys
from typing import Any
import webbrowser

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..demo_gen import generate_demo_pair
from ..device import resolve_backend
from ..pipeline import AnalysisConfig, analyze_videos
from .i18n import load_ui_lang, save_ui_lang, tr
from .library_tab import LibrarySearchTab
from .text_scanner_dialog import TextScannerDialog
from .widgets import (
    ComparatorCanvas,
    DropPathEdit,
    LIGHT_TABLE_QSS,
    MEDIA_FILTER,
    render_qt_highlight_html,
)


class _AnalysisWorker(QThread):
    progress = pyqtSignal(float, str)
    finished_report = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        path_a: str,
        path_b: str,
        output_dir: str,
        cfg: AnalysisConfig,
        is_demo: bool = False,
    ) -> None:
        super().__init__()
        self.path_a = path_a
        self.path_b = path_b
        self.output_dir = output_dir
        self.cfg = cfg
        self.is_demo = is_demo

    def run(self) -> None:
        try:
            out_dir = Path(self.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            a_path: str | Path = self.path_a
            b_path: str | Path = self.path_b

            if self.is_demo:
                self.progress.emit(0.02, "Generating synthetic reskin demo pair...")
                a_path, b_path = generate_demo_pair(out_dir / "demo_inputs")

            report = analyze_videos(
                a_path,
                b_path,
                config=self.cfg,
                progress_cb=lambda p, m: self.progress.emit(p, m),
                output_dir=out_dir,
            )
            self.finished_report.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))


class FrameTraceWindow(QMainWindow):
    """Main desktop window hosting Tab 1 (1-to-1 Light-Table) & Tab 2 (1-to-N Library Search)."""

    def __init__(self, lang: str | None = None) -> None:
        super().__init__()
        self._lang = lang if lang in {"zh", "en"} else load_ui_lang("zh")
        self.resize(1240, 820)
        self.setStyleSheet(LIGHT_TABLE_QSS)

        self._report: dict[str, Any] | None = None
        self._worker: _AnalysisWorker | None = None
        self._backend_name = resolve_backend("auto").device_name
        self._default_out_root = Path(__file__).resolve().parent.parent.parent / "output"

        self._build_menu_bar()
        self._build_ui()
        self.apply_language(self._lang)

    def _build_menu_bar(self) -> None:
        menu_bar = self.menuBar()
        menu_bar.setStyleSheet(
            "QMenuBar { background: #26292F; color: #E6E8EC; border-bottom: 1px solid #383C45; }"
            "QMenuBar::item:selected { background: #343944; }"
            "QMenu { background: #26292F; color: #E6E8EC; border: 1px solid #383C45; }"
            "QMenu::item:selected { background: #4E8DF5; color: #FFFFFF; }"
        )

        self.file_menu = menu_bar.addMenu("")
        self.act_a = QAction(self)
        self.act_a.triggered.connect(lambda: self._pick_media(self.edit_a))
        self.act_b = QAction(self)
        self.act_b.triggered.connect(lambda: self._pick_media(self.edit_b))
        self.act_out = QAction(self)
        self.act_out.triggered.connect(self._pick_output_dir)
        self.act_quit = QAction(self)
        self.act_quit.triggered.connect(self.close)
        self.file_menu.addAction(self.act_a)
        self.file_menu.addAction(self.act_b)
        self.file_menu.addAction(self.act_out)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.act_quit)

        self.tools_menu = menu_bar.addMenu("")
        self.act_text_finder = QAction(self)
        self.act_text_finder.setShortcut("Ctrl+T")
        self.act_text_finder.triggered.connect(self._open_text_finder)
        self.tools_menu.addAction(self.act_text_finder)

        self.lang_menu = menu_bar.addMenu("")
        act_zh = QAction("中文 (Chinese)", self)
        act_zh.triggered.connect(lambda: self._switch_language("zh"))
        act_en = QAction("English", self)
        act_en.triggered.connect(lambda: self._switch_language("en"))
        self.lang_menu.addAction(act_zh)
        self.lang_menu.addAction(act_en)

        self.help_menu = menu_bar.addMenu("")
        self.act_about = QAction(self)
        self.act_about.triggered.connect(
            lambda: QMessageBox.information(self, tr("about_title", self._lang), tr("about_body", self._lang))
        )
        self.help_menu.addAction(self.act_about)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(14, 12, 14, 12)
        main_layout.setSpacing(10)

        header = QHBoxLayout()
        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.lbl_backend = QLabel()
        self.lbl_backend.setStyleSheet(
            "color: #9BA1AE; font-family: Consolas, monospace; font-size: 12px; "
            "padding: 3px 8px; background: #191B1F; border: 1px solid #383C45;"
        )
        header.addWidget(self.lbl_title)
        header.addStretch(1)
        header.addWidget(self.lbl_backend)
        main_layout.addLayout(header)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 1)

        tab_pair = self._build_pair_tab()
        self.library_tab = LibrarySearchTab(self._default_out_root, parent=self, lang=self._lang)
        self.tabs.addTab(tab_pair, "")
        self.tabs.addTab(self.library_tab, "")
        self._set_mode("overlay")

    def _build_pair_tab(self) -> QWidget:
        tab_pair = QWidget()
        pair_layout = QVBoxLayout(tab_pair)
        pair_layout.setContentsMargins(8, 8, 8, 8)
        pair_layout.setSpacing(10)

        panel = QFrame()
        panel.setObjectName("PanelSurface")
        p_layout = QVBoxLayout(panel)
        p_layout.setContentsMargins(12, 10, 12, 10)
        p_layout.setSpacing(8)

        row_a = QHBoxLayout()
        self.lbl_a = QLabel()
        self.lbl_a.setFixedWidth(132)
        self.lbl_a.setStyleSheet("color: #4E8DF5; font-weight: 600;")
        self.edit_a = DropPathEdit()
        self.btn_a = QPushButton()
        self.btn_a.clicked.connect(lambda: self._pick_media(self.edit_a))
        row_a.addWidget(self.lbl_a)
        row_a.addWidget(self.edit_a, 1)
        row_a.addWidget(self.btn_a)
        p_layout.addLayout(row_a)

        row_b = QHBoxLayout()
        self.lbl_b = QLabel()
        self.lbl_b.setFixedWidth(132)
        self.lbl_b.setStyleSheet("color: #E5A93C; font-weight: 600;")
        self.edit_b = DropPathEdit()
        self.btn_b = QPushButton()
        self.btn_b.clicked.connect(lambda: self._pick_media(self.edit_b))
        row_b.addWidget(self.lbl_b)
        row_b.addWidget(self.edit_b, 1)
        row_b.addWidget(self.btn_b)
        p_layout.addLayout(row_b)

        row_out = QHBoxLayout()
        self.lbl_out = QLabel()
        self.lbl_out.setFixedWidth(132)
        self.lbl_out.setStyleSheet("color: #9BA1AE;")
        self.edit_out = QLineEdit(str(self._default_out_root))
        self.btn_out = QPushButton()
        self.btn_out.clicked.connect(self._pick_output_dir)
        row_out.addWidget(self.lbl_out)
        row_out.addWidget(self.edit_out, 1)
        row_out.addWidget(self.btn_out)
        p_layout.addLayout(row_out)

        row_opts = QHBoxLayout()
        self.lbl_device = QLabel()
        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "cpu", "cuda"])
        row_opts.addWidget(self.lbl_device)
        row_opts.addWidget(self.combo_device)

        self.lbl_interval = QLabel()
        self.combo_interval = QComboBox()
        self.combo_interval.addItems(["1.0", "1.5", "2.5"])
        self.combo_interval.setCurrentIndex(1)
        row_opts.addWidget(self.lbl_interval)
        row_opts.addWidget(self.combo_interval)

        self.chk_crop = QCheckBox()
        self.chk_crop.setChecked(True)
        row_opts.addWidget(self.chk_crop)

        self.chk_ocr = QCheckBox()
        self.chk_ocr.setChecked(True)
        row_opts.addWidget(self.chk_ocr)

        row_opts.addStretch(1)
        self.btn_demo = QPushButton()
        self.btn_demo.clicked.connect(self._start_demo)
        self.btn_run = QPushButton()
        self.btn_run.setObjectName("PrimaryBtn")
        self.btn_run.clicked.connect(self._start_analysis)
        row_opts.addWidget(self.btn_demo)
        row_opts.addWidget(self.btn_run)
        p_layout.addLayout(row_opts)

        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.lbl_status = QLabel()
        self.lbl_status.setStyleSheet("color: #9BA1AE; font-size: 12px;")
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.lbl_status)
        p_layout.addLayout(prog_row)
        pair_layout.addWidget(panel)

        splitter = QSplitter(Qt.Horizontal)

        left_box = QWidget()
        left_layout = QVBoxLayout(left_box)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(6)

        mode_bar = QHBoxLayout()
        self.btn_mode_overlay = QPushButton()
        self.btn_mode_wipe = QPushButton()
        self.btn_mode_side = QPushButton()
        for b, mode in [
            (self.btn_mode_overlay, "overlay"),
            (self.btn_mode_wipe, "wipe"),
            (self.btn_mode_side, "side"),
        ]:
            b.setObjectName("ModeBtn")
            b.clicked.connect(lambda _checked=False, m=mode: self._set_mode(m))
            mode_bar.addWidget(b)

        self.wipe_slider = QSlider(Qt.Horizontal)
        self.wipe_slider.setRange(0, 100)
        self.wipe_slider.setValue(50)
        self.wipe_slider.setFixedWidth(160)
        self.wipe_slider.setVisible(False)
        self.wipe_slider.valueChanged.connect(lambda v: self.canvas.set_wipe_ratio(v / 100.0))
        mode_bar.addWidget(self.wipe_slider)

        mode_bar.addStretch(1)
        self.btn_open_dir = QPushButton()
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_output_dir)
        self.btn_open_html = QPushButton()
        self.btn_open_html.setEnabled(False)
        self.btn_open_html.clicked.connect(self._open_html_report)
        mode_bar.addWidget(self.btn_open_dir)
        mode_bar.addWidget(self.btn_open_html)
        left_layout.addLayout(mode_bar)

        self.canvas = ComparatorCanvas()
        left_layout.addWidget(self.canvas, 1)

        self.lbl_legend = QLabel()
        self.lbl_legend.setStyleSheet("color: #9BA1AE; font-size: 12px;")
        left_layout.addWidget(self.lbl_legend)

        right_box = QWidget()
        right_layout = QVBoxLayout(right_box)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(6)

        self.lbl_summary = QLabel()
        self.lbl_summary.setStyleSheet("font-weight: 600;")
        right_layout.addWidget(self.lbl_summary)

        self.list_findings = QListWidget()
        self.list_findings.currentRowChanged.connect(self._on_select_finding)
        right_layout.addWidget(self.list_findings, 3)

        self.detail_view = QTextEdit()
        self.detail_view.setReadOnly(True)
        self.detail_view.setStyleSheet("font-family: Consolas, 'Microsoft YaHei', monospace; font-size: 12px;")
        right_layout.addWidget(self.detail_view, 2)

        splitter.addWidget(left_box)
        splitter.addWidget(right_box)
        splitter.setSizes([820, 400])
        pair_layout.addWidget(splitter, 1)
        return tab_pair

    def _switch_language(self, lang: str) -> None:
        save_ui_lang(lang)
        self.apply_language(lang)

    def apply_language(self, lang: str) -> None:
        self._lang = lang
        self.setWindowTitle(tr("app_title", lang))
        self.lbl_title.setText(tr("header_title", lang))
        self.lbl_backend.setText(tr("backend_prefix", lang, name=self._backend_name))

        self.file_menu.setTitle(tr("menu_file", lang))
        self.act_a.setText(tr("menu_pick_a", lang))
        self.act_b.setText(tr("menu_pick_b", lang))
        self.act_out.setText(tr("menu_pick_out", lang))
        self.act_quit.setText(tr("menu_quit", lang))
        self.tools_menu.setTitle(tr("menu_tools", lang))
        self.act_text_finder.setText(tr("menu_text_finder", lang))
        self.lang_menu.setTitle(tr("menu_lang", lang))
        self.help_menu.setTitle(tr("menu_help", lang))
        self.act_about.setText(tr("menu_about", lang))

        self.tabs.setTabText(0, tr("tab_pair", lang))
        self.tabs.setTabText(1, tr("tab_library", lang))

        self.lbl_a.setText(tr("lbl_media_a", lang))
        self.edit_a.setPlaceholderText(tr("ph_media_a", lang))
        self.btn_a.setText(tr("btn_pick_file", lang))
        self.lbl_b.setText(tr("lbl_media_b", lang))
        self.edit_b.setPlaceholderText(tr("ph_media_b", lang))
        self.btn_b.setText(tr("btn_pick_file", lang))
        self.lbl_out.setText(tr("lbl_out_dir", lang))
        self.btn_out.setText(tr("btn_pick_dir", lang))

        self.lbl_device.setText(tr("lbl_device", lang))
        self.lbl_interval.setText(tr("lbl_interval", lang))
        self.combo_interval.setItemText(0, tr("interval_fine", lang))
        self.combo_interval.setItemText(1, tr("interval_bal", lang))
        self.combo_interval.setItemText(2, tr("interval_fast", lang))
        self.chk_crop.setText(tr("chk_crop", lang))
        self.chk_ocr.setText(tr("chk_ocr_full", lang))
        self.btn_demo.setText(tr("btn_demo", lang))
        self.btn_run.setText(tr("btn_run", lang))

        self.btn_mode_overlay.setText(tr("mode_overlay", lang))
        self.btn_mode_wipe.setText(tr("mode_wipe", lang))
        self.btn_mode_side.setText(tr("mode_side", lang))
        self.btn_open_dir.setText(tr("btn_open_dir", lang))
        self.btn_open_html.setText(tr("btn_open_html", lang))
        self.lbl_legend.setText(tr("legend_text", lang))

        if not self._report:
            self.lbl_status.setText(tr("status_pair_ready", lang))
            self.lbl_summary.setText(tr("lbl_findings_init", lang))
            self.canvas.setText(tr("canvas_empty", lang))

        self.library_tab.apply_language(lang)

    def _pick_media(self, target: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_pick_file", self._lang), "", MEDIA_FILTER)
        if path:
            target.setText(path)

    def _pick_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("lbl_out_dir", self._lang), self.edit_out.text())
        if folder:
            self.edit_out.setText(folder)

    def _set_mode(self, mode: str) -> None:
        self.canvas.set_mode(mode)
        self.wipe_slider.setVisible(mode == "wipe")
        for b, m in [
            (self.btn_mode_overlay, "overlay"),
            (self.btn_mode_wipe, "wipe"),
            (self.btn_mode_side, "side"),
        ]:
            b.setProperty("active", m == mode)
            b.style().unpolish(b)
            b.style().polish(b)

    def _build_config(self) -> AnalysisConfig:
        intervals = [1.0, 1.5, 2.5]
        return AnalysisConfig(
            device=self.combo_device.currentText(),
            sample_interval_sec=intervals[self.combo_interval.currentIndex()],
            enable_ocr=self.chk_ocr.isChecked(),
            auto_crop_window=self.chk_crop.isChecked(),
        )

    def _resolve_run_output_dir(self) -> Path:
        base = Path(self.edit_out.text().strip() or str(self._default_out_root))
        return base / datetime.now().strftime("run_%Y%m%d_%H%M%S")

    def _start_analysis(self) -> None:
        pa = self.edit_a.text().strip()
        pb = self.edit_b.text().strip()
        if not pa or not pb:
            QMessageBox.information(self, tr("msg_tip", self._lang), tr("msg_pick_both", self._lang))
            return
        self._launch_worker(pa, pb, is_demo=False)

    def _start_demo(self) -> None:
        self._launch_worker("", "", is_demo=True)

    def _launch_worker(self, pa: str, pb: str, is_demo: bool) -> None:
        self.btn_run.setEnabled(False)
        self.btn_demo.setEnabled(False)
        self.progress_bar.setValue(2)
        out_dir = self._resolve_run_output_dir()
        cfg = self._build_config()
        if is_demo:
            cfg.sample_interval_sec = 0.8
            cfg.max_frames = 40
            cfg.ocr_max_frames_per_video = 8

        self._worker = _AnalysisWorker(pa, pb, str(out_dir), cfg, is_demo=is_demo)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_report.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(int(round(pct * 100)))
        self.lbl_status.setText(msg)

    def _on_failed(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_demo.setEnabled(True)
        self.lbl_status.setText(f"Error: {err}" if self._lang == "en" else f"失败：{err}")
        QMessageBox.critical(self, tr("msg_failed_title", self._lang), err)

    def _on_finished(self, report: dict[str, Any]) -> None:
        self.btn_run.setEnabled(True)
        self.btn_demo.setEnabled(True)
        self._report = report

        ov = report["overview"]
        meta = report["meta"]
        self.lbl_summary.setText(
            tr(
                "lbl_findings_done",
                self._lang,
                total=ov["total_findings"],
                multi=ov["multi_channel_findings"],
                hud=int(round(ov["static_hud_overlap"] * 100)),
                sec=meta["elapsed_sec"],
            )
        )
        self.lbl_backend.setText(
            tr(
                "backend_done",
                self._lang,
                name=meta["backend"]["device_name"],
                skipped=meta.get("ocr_skipped_duplicates", 0),
            )
        )

        self.list_findings.clear()
        tag_map = {
            "visual": tr("tag_visual", self._lang),
            "numeric": tr("tag_numeric", self._lang),
            "text": tr("tag_text", self._lang),
        }
        for f in report["findings"]:
            tags = " / ".join(tag_map.get(c, c) for c in f.get("channels", []))
            text = (
                f"A {f['time_label_a']} vs B {f['time_label_b']}  "
                f"[{int(round(f['resonance_score'] * 100))}%]  {tags}\n{f['summary']}"
            )
            self.list_findings.addItem(QListWidgetItem(text))

        exports = report.get("exports", {})
        self.btn_open_dir.setEnabled(bool(exports.get("output_dir")))
        self.btn_open_html.setEnabled(bool(exports.get("report_html")))

        if report["findings"]:
            self.list_findings.setCurrentRow(0)
        else:
            self.detail_view.setPlainText(tr("msg_no_findings", self._lang))

    def _on_select_finding(self, row: int) -> None:
        if not self._report or row < 0 or row >= len(self._report["findings"]):
            return
        f = self._report["findings"][row]
        self.canvas.set_finding_images(f["image_a"], f["image_b"], f["image_overlay"])

        blocks = [
            f"<div><b>{tr('detail_time', self._lang)}</b>: "
            f"<span style='color:#4E8DF5;'>A {html_lib.escape(f['time_label_a'])}</span> vs "
            f"<span style='color:#E5A93C;'>B {html_lib.escape(f['time_label_b'])}</span></div>",
            f"<div><b>{tr('detail_visual', self._lang)}</b>: "
            f"{tr('detail_visual_vals', self._lang, layout=int(round(f['layout_score'] * 100)), skel=int(round(f['skeleton_score'] * 100)), topo=int(round(f.get('topology_score', 0) * 100)), anchor=int(round(f.get('anchor_score', 0) * 100)))}</div>",
        ]
        if f.get("numeric_clues"):
            blocks.append(f"<div style='margin-top:8px;'><b>{tr('detail_numeric', self._lang)}</b></div>")
            for nc in f["numeric_clues"]:
                blocks.append(
                    f"<div style='margin:4px 0 6px 8px;'>"
                    f"<span style='color:#E5A93C;'>{html_lib.escape(nc['relation_label'])}</span><br/>"
                    f"<span style='color:#9EC0FA;'>A: {nc['values_a']}</span><br/>"
                    f"<span style='color:#F2CE85;'>B: {nc['values_b']}</span><br/>"
                    f"<span style='color:#9BA1AE;'>Pearson r = {nc['pearson_r']} | Spearman ρ = {nc['spearman_rho']}</span></div>"
                )
        if f.get("text_clues"):
            blocks.append(f"<div style='margin-top:8px;'><b>{tr('detail_text', self._lang)}</b></div>")
            for tc in f["text_clues"]:
                ha = render_qt_highlight_html(tc.get("highlight_html_a"), tc["text_a"])
                hb = render_qt_highlight_html(tc.get("highlight_html_b"), tc["text_b"])
                meta_str = tr(
                    "detail_text_meta",
                    self._lang,
                    comb=int(round(tc["combined_score"] * 100)),
                    lcs=tc.get("longest_common_run", 0),
                )
                blocks.append(
                    f"<div style='margin:4px 0 8px 8px;'>"
                    f"<span style='color:#9BA1AE;'>{meta_str}</span><br/>"
                    f"<span style='color:#4E8DF5;'>A:</span> {ha}<br/>"
                    f"<span style='color:#E5A93C;'>B:</span> {hb}</div>"
                )

        self.detail_view.setHtml("".join(blocks))

    def _open_output_dir(self) -> None:
        if self._report and self._report.get("exports", {}).get("output_dir"):
            os.startfile(self._report["exports"]["output_dir"])

    def _open_html_report(self) -> None:
        if self._report and self._report.get("exports", {}).get("report_html"):
            webbrowser.open(Path(self._report["exports"]["report_html"]).as_uri())

    def _open_text_finder(self) -> None:
        dlg = TextScannerDialog(self.edit_out.text().strip() or str(self._default_out_root), parent=self, lang=self._lang)
        dlg.exec_()


def launch_desktop_app(lang: str | None = None) -> int:
    """Start the native PyQt5 desktop application."""
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    win = FrameTraceWindow(lang=lang)
    win.show()
    return app.exec_()
