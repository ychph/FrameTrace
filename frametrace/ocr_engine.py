"""Unified lightweight OCR engine wrapper (RapidOCR ONNX Runtime)."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:  # pragma: no cover
    RapidOCR = None  # type: ignore[assignment]


@dataclass
class OcrItem:
    """Single OCR detection with normalized screen bounding box."""

    text: str
    confidence: float
    x0: float  # normalized 0..1
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


_ENGINE_LOCK = Lock()
_ENGINE_INSTANCE: Any = None


def is_ocr_available() -> bool:
    return RapidOCR is not None


def _get_engine() -> Any:
    global _ENGINE_INSTANCE
    if RapidOCR is None:
        return None
    with _ENGINE_LOCK:
        if _ENGINE_INSTANCE is None:
            _ENGINE_INSTANCE = RapidOCR()
        return _ENGINE_INSTANCE


def run_ocr(frame_bgr: np.ndarray, min_confidence: float = 0.45) -> list[OcrItem]:
    """Run RapidOCR on a single BGR frame and return normalized text items."""
    engine = _get_engine()
    if engine is None or frame_bgr is None or frame_bgr.size == 0:
        return []

    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return []

    result, _ = engine(frame_bgr)
    if not result:
        return []

    items: list[OcrItem] = []
    for entry in result:
        if len(entry) < 3:
            continue
        box, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
        if not text or conf < min_confidence:
            continue
        xs = [float(pt[0]) / w for pt in box]
        ys = [float(pt[1]) / h for pt in box]
        items.append(
            OcrItem(
                text=text,
                confidence=round(conf, 3),
                x0=max(0.0, min(1.0, min(xs))),
                y0=max(0.0, min(1.0, min(ys))),
                x1=max(0.0, min(1.0, max(xs))),
                y1=max(0.0, min(1.0, max(ys))),
            )
        )
    return items
