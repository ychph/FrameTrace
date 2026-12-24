"""Backward-compatible re-export shim for frametrace.ui desktop components."""

from .ui.main_window import FrameTraceWindow, launch_desktop_app
from .ui.text_scanner_dialog import TextScannerDialog

__all__ = ["FrameTraceWindow", "TextScannerDialog", "launch_desktop_app"]
