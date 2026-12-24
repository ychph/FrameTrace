"""Lightweight OpenCV UI panel / card / modal container detection for clean OCR grouping."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ocr_engine import OcrItem


@dataclass(frozen=True)
class UiPanelBox:
    """Detected rectangular UI container in normalized [0, 1] screen coordinates."""

    panel_id: int
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def contains_point(self, cx: float, cy: float, pad: float = 0.008) -> bool:
        return (self.x0 - pad) <= cx <= (self.x1 + pad) and (self.y0 - pad) <= cy <= (self.y1 + pad)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def detect_ui_panels(
    frame_bgr: np.ndarray,
    min_area_ratio: float = 0.018,
    max_area_ratio: float = 0.85,
    min_rectangularity: float = 0.68,
) -> list[UiPanelBox]:
    """
    Detect rectangular UI containers (modals, stat cards, tooltips, HUD bars) via fast
    OpenCV edge/contour geometry.

    Returns boxes sorted from smallest to largest area so OCR items can be assigned to
    their tightest enclosing container.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    h, w = frame_bgr.shape[:2]
    frame_area = float(h * w)
    if frame_area <= 0:
        return []

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 45, 135)

    # Gently close small gaps in panel borders without fusing separate panels
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: list[tuple[float, float, float, float]] = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        rect_area = float(bw * bh)
        ratio = rect_area / frame_area
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        if bw < 36 or bh < 20:
            continue

        # Rectangularity check rejects irregular 3D scenery blobs
        cnt_area = float(cv2.contourArea(cnt))
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        is_quad_like = 4 <= len(approx) <= 8
        rectangularity = cnt_area / (rect_area + 1e-6)
        if rectangularity < min_rectangularity and not is_quad_like:
            continue

        raw_boxes.append((x / w, y / h, (x + bw) / w, (y + bh) / h))

    # Sort smallest -> largest and deduplicate near-identical double borders (outer/inner stroke)
    raw_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    deduped: list[tuple[float, float, float, float]] = []
    for box in raw_boxes:
        if any(_box_iou(box, kept) >= 0.85 for kept in deduped):
            continue
        deduped.append(box)

    return [
        UiPanelBox(
            panel_id=idx,
            x0=round(b[0], 4),
            y0=round(b[1], 4),
            x1=round(b[2], 4),
            y1=round(b[3], 4),
        )
        for idx, b in enumerate(deduped)
    ]


def group_ocr_by_panel(
    ocr_items: list[OcrItem],
    panels: list[UiPanelBox],
) -> tuple[dict[int, list[OcrItem]], list[OcrItem]]:
    """
    Assign each OCR item to its tightest enclosing UI panel.
    Returns (panel_id -> items, unboxed_items).
    """
    if not panels:
        return {}, list(ocr_items)

    # Ensure smallest panels are checked first
    ordered_panels = sorted(panels, key=lambda p: p.area)
    grouped: dict[int, list[OcrItem]] = {}
    unboxed: list[OcrItem] = []

    for item in ocr_items:
        assigned = False
        for panel in ordered_panels:
            if panel.contains_point(item.cx, item.cy):
                grouped.setdefault(panel.panel_id, []).append(item)
                assigned = True
                break
        if not assigned:
            unboxed.append(item)

    return grouped, unboxed
