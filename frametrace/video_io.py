"""Video decoding, scene-aware frame sampling, and static HUD/UI mask extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


@dataclass
class SampledFrame:
    """A representative frame sampled from a gameplay video."""

    index: int
    timestamp_sec: float
    image_bgr: np.ndarray  # normalized resolution for analysis
    scene_id: int
    is_scene_cut: bool = False


@dataclass
class VideoSampleResult:
    """Result of sampling a video and extracting its static UI mask."""

    path: str
    fps: float
    duration_sec: float
    width: int
    height: int
    frames: list[SampledFrame]
    static_ui_mask: np.ndarray  # uint8 (H, W), 0 or 255


def _resize_preserve_analysis(frame_bgr: np.ndarray, target_width: int = 640, target_height: int = 360) -> np.ndarray:
    """Resize frame to canonical 16:9 analysis resolution for layout alignment."""
    return cv2.resize(frame_bgr, (target_width, target_height), interpolation=cv2.INTER_AREA)


def _frame_hist_signature(frame_bgr: np.ndarray) -> np.ndarray:
    """Lightweight grayscale + edge histogram for fast scene-cut detection."""
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)
    return hist.astype(np.float32)


def compute_static_ui_mask(
    frames_bgr: list[np.ndarray],
    variance_thresh: float = 16.0,
    edge_thresh: float = 28.0,
) -> np.ndarray:
    """
    Estimate static HUD/UI regions using temporal standard deviation + edge presence.

    Background gameplay moves constantly (high temporal std), while static UI overlays
    (health bars, minimaps, skill wheels, currency panels) remain stable (low std) AND
    contain crisp visual edges (distinguishing them from flat black letterboxes).
    """
    if not frames_bgr:
        return np.zeros((360, 640), dtype=np.uint8)

    h, w = frames_bgr[0].shape[:2]
    if len(frames_bgr) < 3:
        # Fallback for very short clips: use Canny edges directly
        gray = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        return cv2.dilate(edges, kernel, iterations=1)

    # Subsample up to 40 evenly spaced frames to keep memory & time bounded
    step = max(1, len(frames_bgr) // 40)
    subset = frames_bgr[::step][:40]
    gray_stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in subset], axis=0)

    temporal_std = np.std(gray_stack, axis=0)
    median_img = np.median(gray_stack, axis=0).astype(np.uint8)

    # Edge magnitude on the temporal median cleanly captures persistent UI borders/icons
    gx = cv2.Sobel(median_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(median_img, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    low_motion = temporal_std <= variance_thresh
    has_structure = grad_mag >= edge_thresh
    raw_mask = np.where(low_motion & has_structure, 255, 0).astype(np.uint8)

    # Clean tiny noise dots and gently connect nearby UI border fragments
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, open_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)

    # If temporal mask is nearly empty (e.g., rapidly cutting menus), fall back to median edges
    if int(np.count_nonzero(mask)) < int(0.003 * h * w):
        edges = cv2.Canny(median_img, 50, 140)
        mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_k)

    return mask


def sample_video(
    video_path: str | Path,
    sample_interval_sec: float = 1.5,
    max_frames: int = 120,
    scene_cut_threshold: float = 0.28,
    analysis_size: tuple[int, int] = (640, 360),
    progress_cb: Callable[[float, str], None] | None = None,
) -> VideoSampleResult:
    """
    Decode a video and sample representative frames using hybrid interval + scene-cut detection.
    """
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {path_str}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or analysis_size[0])
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or analysis_size[1])
        duration_sec = (total_frames / fps) if total_frames > 0 else 0.0

        # Auto-adapt sampling interval for longer videos so we stay within max_frames
        effective_interval = max(0.5, float(sample_interval_sec))
        if duration_sec > 0 and (duration_sec / effective_interval) > max_frames:
            effective_interval = duration_sec / float(max_frames)

        stride = max(1, int(round(fps * effective_interval)))
        # For scene detection, peek every ~0.5s or stride/2
        probe_stride = max(1, min(stride, int(round(fps * 0.5))))

        sampled: list[SampledFrame] = []
        prev_sig: np.ndarray | None = None
        last_kept_idx = -stride
        scene_id = 0
        frame_idx = 0

        while True:
            ok = cap.grab()
            if not ok:
                break

            should_probe = (frame_idx % probe_stride == 0)
            if should_probe:
                ret, frame = cap.retrieve()
                if not ret or frame is None:
                    frame_idx += 1
                    continue

                sig = _frame_hist_signature(frame)
                is_cut = False
                if prev_sig is not None:
                    hist_diff = float(np.sum(np.abs(sig - prev_sig)) * 0.5)
                    if hist_diff >= scene_cut_threshold:
                        is_cut = True
                        scene_id += 1
                prev_sig = sig

                due_by_interval = (frame_idx - last_kept_idx) >= stride
                if (due_by_interval or is_cut) and len(sampled) < max_frames:
                    resized = _resize_preserve_analysis(frame, analysis_size[0], analysis_size[1])
                    sampled.append(
                        SampledFrame(
                            index=frame_idx,
                            timestamp_sec=round(frame_idx / fps, 2),
                            image_bgr=resized,
                            scene_id=scene_id,
                            is_scene_cut=is_cut,
                        )
                    )
                    last_kept_idx = frame_idx

                if progress_cb and total_frames > 0 and (frame_idx % max(1, probe_stride * 4) == 0):
                    progress_cb(min(1.0, frame_idx / total_frames), f"抽帧中 ({len(sampled)} 帧)")

            frame_idx += 1

        if duration_sec <= 0 and frame_idx > 0:
            duration_sec = round(frame_idx / fps, 2)

        static_mask = compute_static_ui_mask([f.image_bgr for f in sampled])
        return VideoSampleResult(
            path=path_str,
            fps=round(fps, 2),
            duration_sec=round(duration_sec, 2),
            width=width,
            height=height,
            frames=sampled,
            static_ui_mask=static_mask,
        )
    finally:
        cap.release()
