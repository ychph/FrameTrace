"""Native PyQt5 desktop application for FrameTrace Optical Light-Table."""

from __future__ import annotations

import base64
from datetime import datetime
import html as html_lib
import os
from pathlib import Path
import sys
import webbrowser
from typing import Any

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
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

from .demo_gen import generate_demo_pair
from .device import resolve_backend
from .library_tab import LibrarySearchTab
from .pipeline import AnalysisConfig, analyze_videos
from .text_compare import TextMatch, match_text_blocks_fast
from .text_scanner import entries_to_text_blocks, export_text_scan_report, scan_game_directory

MEDIA_FILTER = "视频或图片 (*.mp4 *.mov *.mkv *.avi *.webm *.png *.jpg *.jpeg *.webp *.bmp);;所有文件 (*.*)"

LIGHT_TABLE_QSS = """
QMainWindow, QWidget {
    background-color: #1E2024;
    color: #E6E8EC;
    font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
    font-size: 13px;
}
QFrame#PanelSurface {
    background-color: #26292F;
    border: 1px solid #383C45;
}
QLineEdit, QComboBox, QTextEdit, QListWidget {
    background-color: #191B1F;
    color: #E6E8EC;
    border: 1px solid #383C45;
    padding: 5px 8px;
}
QListWidget::item {
    padding: 8px;
    border-bottom: 1px solid #2E323A;
}
QListWidget::item:selected {
    background-color: #2A3140;
    border-left: 3px solid #4E8DF5;
}
QPushButton {
    background-color: #26292F;
    color: #E6E8EC;
    border: 1px solid #383C45;
    padding: 6px 14px;
}
QPushButton:hover:enabled {
    background-color: #30353E;
    border-color: #6E7480;
}
QPushButton:disabled {
    color: #6E7480;
    background-color: #1E2024;
}
QPushButton#PrimaryBtn {
    background-color: #4E8DF5;
    border-color: #4E8DF5;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover:enabled {
    background-color: #3D7CE2;
}
QPushButton#ModeBtn[active="true"] {
    background-color: #343944;
    border-color: #4E8DF5;
    color: #FFFFFF;
    font-weight: 600;
}
QProgressBar {
    background-color: #191B1F;
    border: 1px solid #383C45;
    height: 16px;
    text-align: center;
    color: #E6E8EC;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #4E8DF5;
}
QTabWidget::pane {
    border: 1px solid #383C45;
    background-color: #1E2024;
}
QTabBar::tab {
    background-color: #26292F;
    color: #9BA1AE;
    border: 1px solid #383C45;
    border-bottom: none;
    padding: 7px 16px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #1E2024;
    color: #E6E8EC;
    border-top: 2px solid #4E8DF5;
    font-weight: 600;
}
"""


def _data_uri_to_pixmap(data_uri: str) -> QPixmap:
    if not data_uri or "," not in data_uri:
        return QPixmap()
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    img = QImage.fromData(raw)
    return QPixmap.fromImage(img)


class DropPathEdit(QLineEdit):
    """Line edit supporting drag-and-drop for video/image files."""

    def __init__(self, placeholder: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setPlaceholderText(placeholder)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            local = urls[0].toLocalFile()
            if local:
                self.setText(local)
        event.acceptProposedAction()


class ComparatorCanvas(QLabel):
    """Native Optical Comparator supporting Overlay, Wipe Curtain, and Side-by-Side modes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(340)
        self.setStyleSheet("background-color: #14161A; border: 1px solid #383C45;")
        self.setText("选择或拖入两份素材（视频或图片），点击「开始分析」查看可疑点对照")

        self._pix_a = QPixmap()
        self._pix_b = QPixmap()
        self._pix_overlay = QPixmap()
        self._mode = "overlay"  # overlay | wipe | side
        self._wipe_ratio = 0.5

    def set_finding_images(self, uri_a: str, uri_b: str, uri_overlay: str) -> None:
        self._pix_a = _data_uri_to_pixmap(uri_a)
        self._pix_b = _data_uri_to_pixmap(uri_b)
        self._pix_overlay = _data_uri_to_pixmap(uri_overlay)
        self._render()

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._render()

    def set_wipe_ratio(self, ratio: float) -> None:
        self._wipe_ratio = max(0.0, min(1.0, ratio))
        if self._mode == "wipe":
            self._render()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._render()

    def _render(self) -> None:
        if self._pix_overlay.isNull() and self._pix_a.isNull():
            return

        w = max(240, self.width() - 12)
        h = max(180, self.height() - 12)

        if self._mode == "overlay":
            scaled = self._pix_overlay.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(scaled)
            return

        if self._mode == "side":
            half_w = max(100, (w - 8) // 2)
            pa = self._pix_a.scaled(half_w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pb = self._pix_b.scaled(half_w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            canvas = QPixmap(pa.width() + pb.width() + 8, max(pa.height(), pb.height()))
            canvas.fill(Qt.transparent)
            painter = QPainter(canvas)
            painter.drawPixmap(0, 0, pa)
            painter.drawPixmap(pa.width() + 8, 0, pb)
            painter.end()
            self.setPixmap(canvas)
            return

        # Wipe curtain mode
        pa = self._pix_a.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        pb = self._pix_b.scaled(pa.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        split_x = int(round(pa.width() * self._wipe_ratio))
        canvas = QPixmap(pa.size())
        painter = QPainter(canvas)
        painter.drawPixmap(0, 0, pb)
        if split_x > 0:
            painter.drawPixmap(0, 0, pa, 0, 0, split_x, pa.height())
        painter.setPen(Qt.white)
        painter.drawLine(split_x, 0, split_x, pa.height())
        painter.end()
        self.setPixmap(canvas)


class AnalysisWorker(QThread):
    """Background worker thread running the 3-channel forensics pipeline."""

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
                self.progress.emit(0.02, "正在生成两段换皮演示视频...")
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
    """Main desktop window for FrameTrace."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FrameTrace 光学检片台")
        self.resize(1240, 820)
        self.setStyleSheet(LIGHT_TABLE_QSS)

        self._report: dict[str, Any] | None = None
        self._worker: AnalysisWorker | None = None
        self._default_out_root = Path(__file__).resolve().parent.parent / "output"

        self._build_menu_bar()
        self._build_ui()

    def _build_menu_bar(self) -> None:
        menu_bar = self.menuBar()
        menu_bar.setStyleSheet(
            "QMenuBar { background: #26292F; color: #E6E8EC; border-bottom: 1px solid #383C45; }"
            "QMenuBar::item:selected { background: #343944; }"
            "QMenu { background: #26292F; color: #E6E8EC; border: 1px solid #383C45; }"
            "QMenu::item:selected { background: #4E8DF5; color: #FFFFFF; }"
        )

        file_menu = menu_bar.addMenu("文件(&F)")
        act_a = QAction("选择参考素材 A...", self)
        act_a.triggered.connect(lambda: self._pick_media(self.edit_a))
        act_b = QAction("选择对照素材 B...", self)
        act_b.triggered.connect(lambda: self._pick_media(self.edit_b))
        act_out = QAction("选择输出目录...", self)
        act_out.triggered.connect(self._pick_output_dir)
        act_quit = QAction("退出", self)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_a)
        file_menu.addAction(act_b)
        file_menu.addAction(act_out)
        file_menu.addSeparator()
        file_menu.addAction(act_quit)

        tools_menu = menu_bar.addMenu("工具(&T)")
        act_text_finder = QAction("非加密明文文本寻找器...", self)
        act_text_finder.setShortcut("Ctrl+T")
        act_text_finder.triggered.connect(self._open_text_finder)
        tools_menu.addAction(act_text_finder)

        help_menu = menu_bar.addMenu("帮助(&H)")
        act_about = QAction("关于 FrameTrace", self)
        act_about.triggered.connect(
            lambda: QMessageBox.information(
                self,
                "关于 FrameTrace",
                "FrameTrace 光学检片台\n"
                "面向游戏创作者的轻量级视频/图片对照与明文文本查重工具。\n"
                "仅提供客观结构与行文重合参考，不替代人工判断。",
            )
        )
        help_menu.addAction(act_about)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(14, 12, 14, 12)
        main_layout.setSpacing(10)

        # Header bar
        header = QHBoxLayout()
        title = QLabel("FrameTrace · 光学检片台")
        title.setStyleSheet("font-size: 16px; font-weight: 600;")
        backend = resolve_backend("auto")
        self.lbl_backend = QLabel(f"后端：{backend.device_name}")
        self.lbl_backend.setStyleSheet(
            "color: #9BA1AE; font-family: Consolas, monospace; font-size: 12px; "
            "padding: 3px 8px; background: #191B1F; border: 1px solid #383C45;"
        )
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.lbl_backend)
        main_layout.addLayout(header)

        # Two-tab workspace: Tab 1 (1-to-1 Light-Table) + Tab 2 (1-to-N Local Library Search)
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 1)

        tab_pair = QWidget()
        pair_layout = QVBoxLayout(tab_pair)
        pair_layout.setContentsMargins(8, 8, 8, 8)
        pair_layout.setSpacing(10)

        # Intake & Output control panel
        panel = QFrame()
        panel.setObjectName("PanelSurface")
        p_layout = QVBoxLayout(panel)
        p_layout.setContentsMargins(12, 10, 12, 10)
        p_layout.setSpacing(8)

        # Row A
        row_a = QHBoxLayout()
        lbl_a = QLabel("参考素材 A（蓝）")
        lbl_a.setFixedWidth(118)
        lbl_a.setStyleSheet("color: #4E8DF5; font-weight: 600;")
        self.edit_a = DropPathEdit("拖入或选择视频 / 图片（原作品基准）")
        btn_a = QPushButton("选择文件...")
        btn_a.clicked.connect(lambda: self._pick_media(self.edit_a))
        row_a.addWidget(lbl_a)
        row_a.addWidget(self.edit_a, 1)
        row_a.addWidget(btn_a)
        p_layout.addLayout(row_a)

        # Row B
        row_b = QHBoxLayout()
        lbl_b = QLabel("对照素材 B（黄）")
        lbl_b.setFixedWidth(118)
        lbl_b.setStyleSheet("color: #E5A93C; font-weight: 600;")
        self.edit_b = DropPathEdit("拖入或选择视频 / 图片（待比对目标）")
        btn_b = QPushButton("选择文件...")
        btn_b.clicked.connect(lambda: self._pick_media(self.edit_b))
        row_b.addWidget(lbl_b)
        row_b.addWidget(self.edit_b, 1)
        row_b.addWidget(btn_b)
        p_layout.addLayout(row_b)

        # Row Output Directory
        row_out = QHBoxLayout()
        lbl_out = QLabel("输出目录")
        lbl_out.setFixedWidth(118)
        lbl_out.setStyleSheet("color: #9BA1AE;")
        self.edit_out = QLineEdit(str(self._default_out_root))
        btn_out = QPushButton("选择目录...")
        btn_out.clicked.connect(self._pick_output_dir)
        row_out.addWidget(lbl_out)
        row_out.addWidget(self.edit_out, 1)
        row_out.addWidget(btn_out)
        p_layout.addLayout(row_out)

        # Options & Action buttons
        row_opts = QHBoxLayout()
        row_opts.addWidget(QLabel("计算路径"))
        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "cpu", "cuda"])
        row_opts.addWidget(self.combo_device)

        row_opts.addWidget(QLabel("抽帧间隔"))
        self.combo_interval = QComboBox()
        self.combo_interval.addItems(["1.0 秒 (精细)", "1.5 秒 (均衡)", "2.5 秒 (快速)"])
        self.combo_interval.setCurrentIndex(1)
        row_opts.addWidget(self.combo_interval)

        self.chk_crop = QCheckBox("自动脱壳（裁切游戏窗口）")
        self.chk_crop.setChecked(True)
        row_opts.addWidget(self.chk_crop)

        self.chk_ocr = QCheckBox("启用数值法证与文案查重 (OCR)")
        self.chk_ocr.setChecked(True)
        row_opts.addWidget(self.chk_ocr)

        row_opts.addStretch(1)
        self.btn_demo = QPushButton("运行内置换皮样例")
        self.btn_demo.clicked.connect(self._start_demo)
        self.btn_run = QPushButton("开始分析")
        self.btn_run.setObjectName("PrimaryBtn")
        self.btn_run.clicked.connect(self._start_analysis)
        row_opts.addWidget(self.btn_demo)
        row_opts.addWidget(self.btn_run)
        p_layout.addLayout(row_opts)

        # Progress bar
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_status = QLabel("就绪（支持 视频vs视频 / 图片vs视频 / 图片vs图片）")
        self.lbl_status.setStyleSheet("color: #9BA1AE; font-size: 12px;")
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.lbl_status)
        p_layout.addLayout(prog_row)

        pair_layout.addWidget(panel)

        # Workspace Splitter: Optical Comparator (left) + Findings & Forensics (right)
        splitter = QSplitter(Qt.Horizontal)

        left_box = QWidget()
        left_layout = QVBoxLayout(left_box)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(6)

        mode_bar = QHBoxLayout()
        self.btn_mode_overlay = QPushButton("半透明骨架叠印")
        self.btn_mode_wipe = QPushButton("卷帘拉杆")
        self.btn_mode_side = QPushButton("并排对照")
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
        self.btn_open_dir = QPushButton("打开输出目录")
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_output_dir)
        self.btn_open_html = QPushButton("打开完整 HTML 报告")
        self.btn_open_html.setEnabled(False)
        self.btn_open_html.clicked.connect(self._open_html_report)
        mode_bar.addWidget(self.btn_open_dir)
        mode_bar.addWidget(self.btn_open_html)
        left_layout.addLayout(mode_bar)

        self.canvas = ComparatorCanvas()
        left_layout.addWidget(self.canvas, 1)

        legend = QLabel("图例：蓝色线条 = 素材 A 轮廓 | 琥珀黄 = 素材 B 轮廓 | 亮白 = 直接重合边缘")
        legend.setStyleSheet("color: #9BA1AE; font-size: 12px;")
        left_layout.addWidget(legend)

        right_box = QWidget()
        right_layout = QVBoxLayout(right_box)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(6)

        self.lbl_summary = QLabel("可疑点合集（运行后显示）")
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

        self.library_tab = LibrarySearchTab(self._default_out_root, parent=self)
        self.tabs.addTab(tab_pair, "双素材精比检片台 (1 对 1)")
        self.tabs.addTab(self.library_tab, "本地库入库与匹配搜索 (1 对 N)")

        self._set_mode("overlay")

    def _pick_media(self, target: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择视频或图片", "", MEDIA_FILTER)
        if path:
            target.setText(path)

    def _pick_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择输出目录", self.edit_out.text())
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
        stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        return base / stamp

    def _start_analysis(self) -> None:
        pa = self.edit_a.text().strip()
        pb = self.edit_b.text().strip()
        if not pa or not pb:
            QMessageBox.information(self, "提示", "请先选择参考素材 A 和对照素材 B（支持视频或图片）。")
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

        self._worker = AnalysisWorker(pa, pb, str(out_dir), cfg, is_demo=is_demo)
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
        self.lbl_status.setText(f"失败：{err}")
        QMessageBox.critical(self, "分析失败", err)

    def _on_finished(self, report: dict[str, Any]) -> None:
        self.btn_run.setEnabled(True)
        self.btn_demo.setEnabled(True)
        self._report = report

        ov = report["overview"]
        meta = report["meta"]
        self.lbl_summary.setText(
            f"可疑点 {ov['total_findings']} 处 | 多维共振 {ov['multi_channel_findings']} | "
            f"静态 HUD 重合 {int(round(ov['static_hud_overlap'] * 100))}% | {meta['elapsed_sec']}s"
        )
        self.lbl_backend.setText(f"后端：{meta['backend']['device_name']} | 跳过重复 OCR {meta.get('ocr_skipped_duplicates', 0)} 帧")

        self.list_findings.clear()
        for f in report["findings"]:
            tags = " / ".join(
                {"visual": "视觉", "numeric": "数值", "text": "文案"}.get(c, c)
                for c in f.get("channels", [])
            )
            text = f"A {f['time_label_a']} vs B {f['time_label_b']}  [{int(round(f['resonance_score'] * 100))}%]  {tags}\n{f['summary']}"
            self.list_findings.addItem(QListWidgetItem(text))

        exports = report.get("exports", {})
        self.btn_open_dir.setEnabled(bool(exports.get("output_dir")))
        self.btn_open_html.setEnabled(bool(exports.get("report_html")))

        if report["findings"]:
            self.list_findings.setCurrentRow(0)
        else:
            self.detail_view.setPlainText("未检测到超过阈值的明显重合线索。")

    def _on_select_finding(self, row: int) -> None:
        if not self._report or row < 0 or row >= len(self._report["findings"]):
            return
        f = self._report["findings"][row]
        self.canvas.set_finding_images(f["image_a"], f["image_b"], f["image_overlay"])

        hl_style = 'style="background-color:#5E4B23; color:#FFF7E6; font-weight:600;"'
        blocks = [
            f"<div><b>时间位置</b>：<span style='color:#4E8DF5;'>A {html_lib.escape(f['time_label_a'])}</span> vs "
            f"<span style='color:#E5A93C;'>B {html_lib.escape(f['time_label_b'])}</span></div>",
            f"<div><b>视觉结构</b>：空间网格分布 {int(round(f['layout_score'] * 100))}% | UI 骨架 {int(round(f['skeleton_score'] * 100))}%</div>",
        ]
        if f.get("numeric_clues"):
            blocks.append("<div style='margin-top:8px;'><b>数值线性关系法证</b></div>")
            for nc in f["numeric_clues"]:
                blocks.append(
                    f"<div style='margin:4px 0 6px 8px;'>"
                    f"<span style='color:#E5A93C;'>{html_lib.escape(nc['relation_label'])}</span><br/>"
                    f"<span style='color:#9EC0FA;'>A: {nc['values_a']}</span><br/>"
                    f"<span style='color:#F2CE85;'>B: {nc['values_b']}</span><br/>"
                    f"<span style='color:#9BA1AE;'>Pearson r = {nc['pearson_r']} | Spearman ρ = {nc['spearman_rho']}</span></div>"
                )
        if f.get("text_clues"):
            blocks.append("<div style='margin-top:8px;'><b>长句文案行文重合高亮</b></div>")
            for tc in f["text_clues"]:
                ha = (tc.get("highlight_html_a") or html_lib.escape(tc["text_a"])).replace('<mark class="hl">', f"<span {hl_style}>").replace("</mark>", "</span>")
                hb = (tc.get("highlight_html_b") or html_lib.escape(tc["text_b"])).replace('<mark class="hl">', f"<span {hl_style}>").replace("</mark>", "</span>")
                lcs_run = tc.get("longest_common_run", 0)
                blocks.append(
                    f"<div style='margin:4px 0 8px 8px;'>"
                    f"<span style='color:#9BA1AE;'>综合相似 {int(round(tc['combined_score'] * 100))}% | 最长连续重合 {lcs_run} 字</span><br/>"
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
        dlg = TextScannerDialog(self.edit_out.text().strip() or str(self._default_out_root), parent=self)
        dlg.exec_()


class TextScannerDialog(QDialog):
    """Lightweight modal tool for scanning unencrypted game directories & exporting highlighted matches."""

    def __init__(self, default_out_dir: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("FrameTrace · 非加密明文文本寻找器")
        self.resize(900, 620)
        self.setStyleSheet(LIGHT_TABLE_QSS)
        self._default_out_dir = default_out_dir
        self._last_scan: dict[str, Any] | None = None
        self._last_exports: dict[str, str] | None = None

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        intro = QLabel("仅只读扫描 JSON / CSV / XML / Lua / INI / TXT 等非加密明文（不涉及解密或破解），按连续行文重合高亮展示并支持导出 HTML / CSV / JSON。")
        intro.setStyleSheet("color: #9BA1AE;")
        layout.addWidget(intro)

        self.edit_dir_a = DropPathEdit("选择或拖入游戏 A 的目录或文本文件")
        btn_a = QPushButton("选目录 A")
        btn_a.clicked.connect(lambda: self._pick_dir(self.edit_dir_a))
        row_a = QHBoxLayout()
        row_a.addWidget(QLabel("目录 A"))
        row_a.addWidget(self.edit_dir_a, 1)
        row_a.addWidget(btn_a)
        layout.addLayout(row_a)

        self.edit_dir_b = DropPathEdit("选择或拖入游戏 B 的目录或文本文件")
        btn_b = QPushButton("选目录 B")
        btn_b.clicked.connect(lambda: self._pick_dir(self.edit_dir_b))
        row_b = QHBoxLayout()
        row_b.addWidget(QLabel("目录 B"))
        row_b.addWidget(self.edit_dir_b, 1)
        row_b.addWidget(btn_b)
        layout.addLayout(row_b)

        ctrl = QHBoxLayout()
        self.chk_bin = QCheckBox("同时扫描未压缩二进制文件 (.dat/.bytes) 中的可读明文")
        ctrl.addWidget(self.chk_bin)
        ctrl.addStretch(1)
        self.btn_export = QPushButton("导出比较结果...")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_results)
        self.btn_open_html = QPushButton("打开 HTML 报告")
        self.btn_open_html.setEnabled(False)
        self.btn_open_html.clicked.connect(self._open_exported_html)
        self.btn_scan = QPushButton("扫描并查重")
        self.btn_scan.setObjectName("PrimaryBtn")
        self.btn_scan.clicked.connect(self._run_scan)
        ctrl.addWidget(self.btn_export)
        ctrl.addWidget(self.btn_open_html)
        ctrl.addWidget(self.btn_scan)
        layout.addLayout(ctrl)

        self.lbl_info = QLabel("就绪")
        self.lbl_info.setStyleSheet("color: #9BA1AE; font-size: 12px;")
        layout.addWidget(self.lbl_info)

        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)
        self.output_box.setStyleSheet("font-family: Consolas, 'Microsoft YaHei', monospace; font-size: 12px;")
        layout.addWidget(self.output_box, 1)

    def _pick_dir(self, target: QLineEdit) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择游戏文本目录", target.text())
        if folder:
            target.setText(folder)

    def _run_scan(self) -> None:
        pa = self.edit_dir_a.text().strip()
        pb = self.edit_dir_b.text().strip()
        if not pa or not pb:
            QMessageBox.information(self, "提示", "请先选择目录 A 和目录 B。")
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
            self.lbl_info.setText(
                f"完成：A 提取 {len(entries_a)} 条 | B 提取 {len(entries_b)} 条 | 命中 {len(matches)} 对（点击「导出比较结果...」保存 HTML/CSV/JSON）"
            )

            hl_style = 'style="background-color:#5E4B23; color:#FFF7E6; font-weight:600;"'
            html_parts: list[str] = []
            for idx, m in enumerate(matches, start=1):
                ha = (m.highlight_html_a or html_lib.escape(m.text_a)).replace('<mark class="hl">', f"<span {hl_style}>").replace("</mark>", "</span>")
                hb = (m.highlight_html_b or html_lib.escape(m.text_b)).replace('<mark class="hl">', f"<span {hl_style}>").replace("</mark>", "</span>")
                html_parts.append(
                    f"<div style='margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #383C45;'>"
                    f"<div style='color:#9BA1AE;'>#{idx:02d} 综合相似 <b>{int(round(m.combined_score * 100))}%</b> "
                    f"| n-gram {int(round(m.ngram_score * 100))}% | 最长连续重合 <b>{m.longest_common_run} 字</b></div>"
                    f"<div><span style='color:#4E8DF5;'>A:</span> {ha}</div>"
                    f"<div><span style='color:#E5A93C;'>B:</span> {hb}</div></div>"
                )
            self.output_box.setHtml("".join(html_parts) if html_parts else "<p style='color:#9BA1AE;'>未发现高相似度的非加密文本。</p>")
        except Exception as exc:
            QMessageBox.critical(self, "扫描失败", str(exc))

    def _export_results(self) -> None:
        if not self._last_scan:
            return
        folder = QFileDialog.getExistingDirectory(self, "选择导出目录", self._default_out_dir)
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
        self.lbl_info.setText(f"已导出 HTML / CSV / JSON 至：{exports['output_dir']}")
        QMessageBox.information(
            self,
            "导出完成",
            f"比较结果已导出至：\n{exports['output_dir']}\n\n包含：\n- text_scan_report.html（高亮报告）\n- text_scan_matches.csv（Excel 表格）\n- text_scan_report.json",
        )

    def _open_exported_html(self) -> None:
        if self._last_exports and self._last_exports.get("report_html"):
            webbrowser.open(Path(self._last_exports["report_html"]).as_uri())


def launch_desktop_app() -> int:
    """Start the native PyQt5 desktop application."""
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    win = FrameTraceWindow()
    win.show()
    return app.exec_()
