"""Shared PyQt5 widgets, Optical Light-Table stylesheet, and HTML/Pixmap helpers."""

from __future__ import annotations

import base64
import html as html_lib

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPainter, QPixmap
from PyQt5.QtWidgets import QLabel, QLineEdit, QWidget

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
QLineEdit, QComboBox, QTextEdit, QListWidget, QSpinBox, QDoubleSpinBox {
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

_QT_HL_SPAN = '<span style="background-color:#5E4B23; color:#FFF7E6; font-weight:600;">'


def data_uri_to_pixmap(data_uri: str) -> QPixmap:
    """Decode a base64 image data URI into a QPixmap."""
    if not data_uri or "," not in data_uri:
        return QPixmap()
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    return QPixmap.fromImage(QImage.fromData(raw))


def render_qt_highlight_html(highlight_html: str | None, fallback_raw: str) -> str:
    """Convert <mark class='hl'> spans into Qt QTextEdit-compatible inline highlight spans."""
    if not highlight_html:
        return html_lib.escape(fallback_raw)
    return highlight_html.replace('<mark class="hl">', _QT_HL_SPAN).replace("</mark>", "</span>")


class DropPathEdit(QLineEdit):
    """Line edit supporting native drag-and-drop for video/image/folder paths."""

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
        self._mode = "overlay"
        self._wipe_ratio = 0.5

    def set_finding_images(self, uri_a: str, uri_b: str, uri_overlay: str) -> None:
        self._pix_a = data_uri_to_pixmap(uri_a)
        self._pix_b = data_uri_to_pixmap(uri_b)
        self._pix_overlay = data_uri_to_pixmap(uri_overlay)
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
            self.setPixmap(self._pix_overlay.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation))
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
