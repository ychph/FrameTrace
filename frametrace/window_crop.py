"""Game window viewport auto-cropping ('脱壳') to remove surrounding desktop / taskbar / window chrome."""

from __future__ import annotations

import cv2
import numpy as np


def detect_game_viewport_box(
    frames_bgr: list[np.ndarray],
    motion_thresh: float = 5.5,
    min_area_ratio: float = 0.12,
    max_area_ratio: float = 0.96,
) -> tuple[int, int, int, int] | None:
    """
    Detect an embedded game window inside a desktop screen recording or screenshot.

    Returns (x0, y0, x1, y1) in original pixel coordinates if a smaller embedded game
    window is clearly detected; otherwise returns None (meaning the video is already
    full-screen and should NOT be cropped).

    Two complementary cues:
    1. Video (len >= 4): temporal motion bounding box — the desktop & taskbar stay frozen
       while the game window renders moving content.
    2. Single image / static menu: strongest rectangular inner window frame whose area is
       between 20% and 93% of the screen.
    """
    if not frames_bgr:
        return None

    h, w = frames_bgr[0].shape[:2]
    frame_area = float(h * w)
    if frame_area <= 0:
        return None

    # Cue 1: Temporal motion bounding box for multi-frame videos
    if len(frames_bgr) >= 4:
        step = max(1, len(frames_bgr) // 16)
        subset = frames_bgr[::step][:16]
        # Downscale for fast motion analysis
        scale = min(1.0, 480.0 / max(1, w))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        grays = np.stack(
            [cv2.cvtColor(cv2.resize(f, (sw, sh)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in subset],
            axis=0,
        )
        t_std = np.std(grays, axis=0)
        moving = (t_std >= motion_thresh).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        moving = cv2.morphologyEx(moving, cv2.MORPH_CLOSE, k)
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

        ys, xs = np.where(moving > 0)
        if len(xs) >= 80:
            x0 = int(np.percentile(xs, 1))
            x1 = int(np.percentile(xs, 99))
            y0 = int(np.percentile(ys, 1))
            y1 = int(np.percentile(ys, 99))

            # Expand so static HUD bars along the top/bottom/sides of the game window are preserved
            pad_x = max(4, int(round((x1 - x0) * 0.06)))
            pad_y = max(4, int(round((y1 - y0) * 0.18)))
            x0 = max(0, x0 - pad_x)
            y0 = max(0, y0 - pad_y)
            x1 = min(sw, x1 + pad_x)
            y1 = min(sh, y1 + pad_y)

            ratio = ((x1 - x0) * (y1 - y0)) / float(sw * sh)
            if min_area_ratio <= ratio <= 0.90:
                return (
                    int(round(x0 / scale)),
                    int(round(y0 / scale)),
                    int(round(x1 / scale)),
                    int(round(y1 / scale)),
                )

    # Cue 2: Single-image or static-menu rectangular window frame detection
    sample = frames_bgr[len(frames_bgr) // 2]
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 140)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box: tuple[int, int, int, int] | None = None
    best_area = 0.0
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        rect_area = float(bw * bh)
        ratio = rect_area / frame_area
        if ratio < min_area_ratio or ratio > 0.92:
            continue
        # Must look like a genuine window frame (reasonable aspect ratio & rectangularity)
        aspect = bw / max(1.0, float(bh))
        if aspect < 0.55 or aspect > 2.8:
            continue
        cnt_area = float(cv2.contourArea(cnt))
        if (cnt_area / (rect_area + 1e-6)) < 0.72:
            continue
        # Exclude boxes that touch all 4 edges (already full-screen)
        if x <= 2 and y <= 2 and (x + bw) >= (w - 2) and (y + bh) >= (h - 2):
            continue
        if rect_area > best_area:
            best_area = rect_area
            best_box = (x, y, x + bw, y + bh)

    return best_box


def apply_viewport_crop(frame_bgr: np.ndarray, crop_box: tuple[int, int, int, int] | None) -> np.ndarray:
    """Safely crop frame to (x0, y0, x1, y1) if valid."""
    if crop_box is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    x0 = max(0, min(w - 1, crop_box[0]))
    y0 = max(0, min(h - 1, crop_box[1]))
    x1 = max(x0 + 1, min(w, crop_box[2]))
    y1 = max(y0 + 1, min(h, crop_box[3]))
    if (x1 - x0) < 64 or (y1 - y0) < 64:
        return frame_bgr
    return frame_bgr[y0:y1, x0:x1]
