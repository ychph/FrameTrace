"""PyQt5 Tab for Local Fingerprint Library ingestion, 1-to-N search, and Suspect Reports."""

from __future__ import annotations

import base64
from datetime import datetime
import html as html_lib
from pathlib import Path
from typing import Any
import webbrowser

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPainter, QPixmap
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

from .lang_detect import LANG_LABELS, detect_language
from .library_db import FingerprintLibrary, SearchThresholds, export_library_search_report

MEDIA_FILTER = "视频或图片 (*.mp4 *.mov *.mkv *.avi *.webm *.png *.jpg *.jpeg *.webp *.bmp);;所有文件 (*.*)"


def _uri_to_pixmap(data_uri: str) -> QPixmap:
    if not data_uri or "," not in data_uri:
        return QPixmap()
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    return QPixmap.fromImage(QImage.fromData(raw))


class _DropEdit(QLineEdit):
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
        if urls and urls[0].toLocalFile():
            self.setText(urls[0].toLocalFile())
        event.acceptProposedAction()


class _LibraryWorker(QThread):
    progress = pyqtSignal(float, str)
    done = pyqtSignal(str, dict)
    failed = pyqtSignal(str)

    def __init__(self, mode: str, library: FingerprintLibrary, kwargs: dict[str, Any]) -> None:
        super().__init__()
        self.mode = mode  # "ingest" or "search"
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

    def __init__(self, library: FingerprintLibrary, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.library = library
        self.setWindowTitle("本地指纹库管理")
        self.resize(700, 420)
        layout = QVBoxLayout(self)

        self.list_widget = QListWidget()
        layout.addWidget(self.list_widget, 1)

        btn_row = QHBoxLayout()
        btn_del = QPushButton("删除选中作品")
        btn_del.clicked.connect(self._delete_selected)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_del)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        self._reload()

    def _reload(self) -> None:
        self.list_widget.clear()
        for src in self.library.list_sources():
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
        sid = int(item.data(Qt.UserRole))
        self.library.delete_source(sid)
        self._reload()


class LibrarySearchTab(QWidget):
    """Tab 2: Ingest media into local SQLite library & run 1-to-N suspect matching."""

    def __init__(self, default_out_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.library = FingerprintLibrary()
        self._default_out_dir = default_out_dir
        self._worker: _LibraryWorker | None = None
        self._last_result: dict[str, Any] | None = None
        self._flat_entries: list[dict[str, Any]] = []
        self._build_ui()
        self._refresh_lib_badge()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(10)

        # Control panel
        panel = QFrame()
        panel.setObjectName("PanelSurface")
        p_lay = QVBoxLayout(panel)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(8)

        # Media path row
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("视频或图片"))
        self.edit_media = _DropEdit("拖入或选择要入库 / 要检索的视频或图片")
        btn_pick = QPushButton("选择文件...")
        btn_pick.clicked.connect(self._pick_media)
        r1.addWidget(self.edit_media, 1)
        r1.addWidget(btn_pick)
        p_lay.addLayout(r1)

        # Manual game name + live zh/ja/en language detection row
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("游戏名称（手动输入）"))
        self.edit_game_name = QLineEdit()
        self.edit_game_name.setPlaceholderText("输入游戏名（如：原神 / ブルアカ / Hollow Knight），同名+高相似将判定为同一游戏")
        self.edit_game_name.textChanged.connect(self._on_name_changed)
        r2.addWidget(self.edit_game_name, 1)

        r2.addWidget(QLabel("语言区分"))
        self.combo_lang = QComboBox()
        self.combo_lang.addItem("自动识别 (auto)", "auto")
        self.combo_lang.addItem("中文 (zh)", "zh")
        self.combo_lang.addItem("日文 (ja)", "ja")
        self.combo_lang.addItem("英文 (en)", "en")
        self.combo_lang.addItem("混合 (mixed)", "mixed")
        r2.addWidget(self.combo_lang)

        self.lbl_lang_hint = QLabel("名称语言：未输入")
        self.lbl_lang_hint.setStyleSheet("color: #9BA1AE; font-family: Consolas, monospace; font-size: 12px;")
        r2.addWidget(self.lbl_lang_hint)
        p_lay.addLayout(r2)

        # Tunable threshold row
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("单帧相似度阈值"))
        self.spin_sim = QDoubleSpinBox()
        self.spin_sim.setRange(0.40, 0.95)
        self.spin_sim.setSingleStep(0.02)
        self.spin_sim.setValue(0.72)
        r3.addWidget(self.spin_sim)

        r3.addWidget(QLabel("嫌疑聚合命中数 ≥"))
        self.spin_hits = QSpinBox()
        self.spin_hits.setRange(1, 50)
        self.spin_hits.setValue(3)
        r3.addWidget(self.spin_hits)

        r3.addWidget(QLabel("同游戏判定阈值"))
        self.spin_same = QDoubleSpinBox()
        self.spin_same.setRange(0.50, 0.98)
        self.spin_same.setSingleStep(0.02)
        self.spin_same.setValue(0.78)
        r3.addWidget(self.spin_same)

        self.chk_crop = QCheckBox("自动脱壳（裁切游戏窗口）")
        self.chk_crop.setChecked(True)
        r3.addWidget(self.chk_crop)

        self.chk_ocr = QCheckBox("启用 OCR")
        self.chk_ocr.setChecked(True)
        r3.addWidget(self.chk_ocr)
        r3.addStretch(1)
        p_lay.addLayout(r3)

        # Action buttons row
        r4 = QHBoxLayout()
        self.lbl_lib_stat = QLabel("本地库：0 个来源")
        self.lbl_lib_stat.setStyleSheet("color: #9BA1AE; font-family: Consolas, monospace; font-size: 12px;")
        r4.addWidget(self.lbl_lib_stat)

        btn_manage = QPushButton("管理本地库...")
        btn_manage.clicked.connect(self._open_manager)
        r4.addWidget(btn_manage)
        r4.addStretch(1)

        self.btn_export = QPushButton("导出嫌疑报告...")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_report)
        self.btn_ingest = QPushButton("录入本地库")
        self.btn_ingest.clicked.connect(self._start_ingest)
        self.btn_search = QPushButton("在本地库中匹配搜索")
        self.btn_search.setObjectName("PrimaryBtn")
        self.btn_search.clicked.connect(self._start_search)
        r4.addWidget(self.btn_export)
        r4.addWidget(self.btn_ingest)
        r4.addWidget(self.btn_search)
        p_lay.addLayout(r4)

        # Progress bar
        r5 = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.lbl_status = QLabel("就绪：先将已知游戏录入本地库，再用新素材匹配搜索并生成嫌疑报告")
        self.lbl_status.setStyleSheet("color: #9BA1AE; font-size: 12px;")
        r5.addWidget(self.progress_bar, 1)
        r5.addWidget(self.lbl_status)
        p_lay.addLayout(r5)

        layout.addWidget(panel)

        # Results splitter: left aggregated sources/suspect reports, right visual preview & clues
        splitter = QSplitter(Qt.Horizontal)

        left_w = QWidget()
        left_l = QVBoxLayout(left_w)
        left_l.setContentsMargins(0, 0, 6, 0)
        self.lbl_res_title = QLabel("匹配来源与嫌疑报告（运行搜索后显示）")
        self.lbl_res_title.setStyleSheet("font-weight: 600;")
        left_l.addWidget(self.lbl_res_title)
        self.list_sources = QListWidget()
        self.list_sources.currentRowChanged.connect(self._on_select_source)
        left_l.addWidget(self.list_sources, 1)

        right_w = QWidget()
        right_l = QVBoxLayout(right_w)
        right_l.setContentsMargins(6, 0, 0, 0)
        self.preview_label = QLabel("选中左侧来源后显示最高相似帧并排预览")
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

    def _pick_media(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择视频或图片", "", MEDIA_FILTER)
        if path:
            self.edit_media.setText(path)

    def _on_name_changed(self, text: str) -> None:
        lang = detect_language(text)
        self.lbl_lang_hint.setText(f"名称识别：{LANG_LABELS.get(lang, lang)}")

    def _refresh_lib_badge(self) -> None:
        srcs = self.library.list_sources()
        total_frames = sum(int(s["frame_count"]) for s in srcs)
        self.lbl_lib_stat.setText(f"本地库：{len(srcs)} 个来源 / {total_frames} 帧")

    def _open_manager(self) -> None:
        dlg = _ManageLibraryDialog(self.library, self)
        dlg.exec_()
        self._refresh_lib_badge()

    def _set_busy(self, busy: bool) -> None:
        self.btn_ingest.setEnabled(not busy)
        self.btn_search.setEnabled(not busy)

    def _start_ingest(self) -> None:
        path = self.edit_media.text().strip()
        name = self.edit_game_name.text().strip()
        if not path:
            QMessageBox.information(self, "提示", "请先选择要录入的视频或图片。")
            return
        if not name:
            QMessageBox.information(self, "提示", "请手动输入该素材对应的游戏名称，便于后续同名去重与归档。")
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
            QMessageBox.information(self, "提示", "请先选择要检索的视频或图片。")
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
        self.lbl_status.setText(f"失败：{err}")
        QMessageBox.critical(self, "操作失败", err)

    def _on_done(self, mode: str, res: dict[str, Any]) -> None:
        self._set_busy(False)
        if mode == "ingest":
            self._refresh_lib_badge()
            crop_note = f"已自动脱壳裁切 {res['cropped_viewport']}" if res.get("cropped_viewport") else "全屏画面未裁切"
            QMessageBox.information(
                self,
                "入库完成",
                f"已录入：{res['game_name']}（语言：{res['language']}）\n"
                f"提取帧数：{res['frame_count']} | 数值组：{res['numeric_sets_count']} | 文案：{res['text_entries_count']}\n"
                f"窗口处理：{crop_note}",
            )
            return

        # Search finished
        self._last_result = res
        self.btn_export.setEnabled(True)
        self._flat_entries = (
            res["suspect_reports"] + res["same_game_sources"] + res["other_matches"]
        )
        self.lbl_res_title.setText(
            f"嫌疑报告 {len(res['suspect_reports'])} 份 | 同游戏 {len(res['same_game_sources'])} | "
            f"低频命中 {len(res['other_matches'])}（识别语言：{res['query']['language']}）"
        )

        self.list_sources.clear()
        badge_map = {"suspect": "【嫌疑报告】", "same_game": "【同一游戏】", "weak_hit": "【低频命中】"}
        for it in self._flat_entries:
            badge = badge_map.get(it["relation"], "")
            txt = (
                f"{badge} {it['game_name']} ({it['language']})\n"
                f"命中 {it['visual_hit_count']} 帧 | 最高相似 {int(round(it['max_visual_sim']*100))}% "
                f"| 数值 {it['numeric_hit_count']} | 文案 {it['text_hit_count']}"
            )
            self.list_sources.addItem(QListWidgetItem(txt))

        if self._flat_entries:
            self.list_sources.setCurrentRow(0)
        else:
            self.preview_label.setText("本地库中未找到超过阈值的匹配来源")
            self.detail_box.setPlainText("可以适当调低「单帧相似度阈值」或先录入更多参考作品。")

    def _on_select_source(self, row: int) -> None:
        if row < 0 or row >= len(self._flat_entries):
            return
        it = self._flat_entries[row]

        # Render side-by-side preview of top matched pair
        pairs = it.get("preview_pairs", [])
        if pairs and pairs[0].get("query_image_uri") and pairs[0].get("lib_image_uri"):
            pa = _uri_to_pixmap(pairs[0]["query_image_uri"]).scaled(340, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pb = _uri_to_pixmap(pairs[0]["lib_image_uri"]).scaled(340, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            canvas = QPixmap(pa.width() + pb.width() + 10, max(pa.height(), pb.height()))
            canvas.fill(Qt.transparent)
            painter = QPainter(canvas)
            painter.drawPixmap(0, 0, pa)
            painter.drawPixmap(pa.width() + 10, 0, pb)
            painter.end()
            self.preview_label.setPixmap(canvas)
        else:
            self.preview_label.setText("无视觉缩略图预览")

        hl_style = 'style="background-color:#5E4B23; color:#FFF7E6; font-weight:600;"'
        blocks = [
            f"<div><b>来源作品</b>：{html_lib.escape(it['game_name'])}（{it['language']}） | 文件：{html_lib.escape(it['file_name'])}</div>",
            f"<div><b>判定状态</b>：{it['relation']} | 命中 {it['visual_hit_count']} 帧（占比 {int(round(it['visual_hit_ratio']*100))}%）"
            f" | 最高相似 {int(round(it['max_visual_sim']*100))}% | 平均 {int(round(it['avg_visual_sim']*100))}%</div>",
        ]
        if it.get("numeric_hits"):
            blocks.append("<div style='margin-top:8px;'><b>数值线性关系命中</b></div>")
            for nh in it["numeric_hits"]:
                blocks.append(
                    f"<div style='margin:3px 0 5px 8px;'><span style='color:#E5A93C;'>{html_lib.escape(nh['relation_label'])}</span>"
                    f" | 查询: {nh['values_query']} vs 库内: {nh['values_lib']}</div>"
                )
        if it.get("text_hits"):
            blocks.append("<div style='margin-top:8px;'><b>行文重合高亮命中</b></div>")
            for thit in it["text_hits"]:
                ha = (thit.get("highlight_html_a") or html_lib.escape(thit["text_a"])).replace('<mark class="hl">', f"<span {hl_style}>").replace("</mark>", "</span>")
                hb = (thit.get("highlight_html_b") or html_lib.escape(thit["text_b"])).replace('<mark class="hl">', f"<span {hl_style}>").replace("</mark>", "</span>")
                blocks.append(
                    f"<div style='margin:4px 0 8px 8px;'>相似 {int(round(thit['combined_score']*100))}% | 最长连续重合 {thit.get('longest_common_run', 0)} 字<br/>"
                    f"<span style='color:#4E8DF5;'>查:</span> {ha}<br/><span style='color:#E5A93C;'>库:</span> {hb}</div>"
                )
        self.detail_box.setHtml("".join(blocks))

    def _export_report(self) -> None:
        if not self._last_result:
            return
        folder = QFileDialog.getExistingDirectory(self, "选择嫌疑报告导出目录", str(self._default_out_dir))
        if not folder:
            return
        out_dir = Path(folder) / f"library_suspect_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        exports = export_library_search_report(self._last_result, out_dir)
        self.lbl_status.setText(f"嫌疑报告已导出：{exports['output_dir']}")
        webbrowser.open(Path(exports["report_html"]).as_uri())
