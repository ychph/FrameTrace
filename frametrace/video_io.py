"""Unified media decoding (videos & single images), scene-aware sampling, and static HUD mask."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .window_crop import apply_viewport_crop, detect_game_viewport_box

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".m4v", ".wmv"}


@dataclass
class SampledFrame:
    """A representative frame sampled from a gameplay video or single image."""

    index: int
    timestamp_sec: float
    image_bgr: np.ndarray  # normalized resolution for analysis
    scene_id: int
    is_scene_cut: bool = False


@dataclass
class VideoSampleResult:
    """Result of sampling a video or image and extracting its static UI mask."""

    path: str
    fps: float
    duration_sec: float
    width: int
    height: int
    frames: list[SampledFrame]
    static_ui_mask: np.ndarray  # uint8 (H, W), 0 or 255
    media_type: str = "video"  # "video" or "image"
    cropped_viewport: tuple[int, int, int, int] | None = None


def is_image_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def _read_image_unicode_safe(path: str | Path) -> np.ndarray | None:
    """Read image supporting Chinese/Unicode paths on Windows."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _resize_preserve_analysis(frame_bgr: np.ndarray, target_width: int = 640, target_height: int = 360) -> np.ndarray:
    """
    Resize frame preserving its native aspect ratio (targeting short edge = 360px).
    - 16:9 stays 640x360 (fully backward compatible)
    - 4:3 becomes 480x360 (no horizontal stretching)
    - 21:9 becomes 840x360 (no horizontal squishing, capped at 896px wide)
    """
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return cv2.resize(frame_bgr, (target_width, target_height), interpolation=cv2.INTER_AREA)

    short_target = min(target_width, target_height)
    if w >= h:
        new_h = short_target
        new_w = int(round(short_target * (w / float(h))))
        new_w = max(240, min(896, new_w))
    else:
        new_w = short_target
        new_h = int(round(short_target * (h / float(w))))
        new_h = max(240, min(896, new_h))

    # Snap to multiples of 8 for clean 8x8 spatial grid alignment
    new_w = max(64, (new_w // 8) * 8)
    new_h = max(64, (new_h // 8) * 8)
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _frame_hist_signature(frame_bgr: np.ndarray) -> np.ndarray:
    """Lightweight grayscale histogram for fast scene-cut detection."""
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
    For single images or clips with <3 frames, gracefully falls back to Canny edge structure.
    """
    if not frames_bgr:
        return np.zeros((360, 640), dtype=np.uint8)

    h, w = frames_bgr[0].shape[:2]
    if len(frames_bgr) < 3:
        gray = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        return cv2.dilate(edges, kernel, iterations=1)

    step = max(1, len(frames_bgr) // 40)
    subset = frames_bgr[::step][:40]
    gray_stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in subset], axis=0)

    temporal_std = np.std(gray_stack, axis=0)
    median_img = np.median(gray_stack, axis=0).astype(np.uint8)

    gx = cv2.Sobel(median_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(median_img, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    low_motion = temporal_std <= variance_thresh
    has_structure = grad_mag >= edge_thresh
    raw_mask = np.where(low_motion & has_structure, 255, 0).astype(np.uint8)

    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, open_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)

    if int(np.count_nonzero(mask)) < int(0.003 * h * w):
        edges = cv2.Canny(median_img, 50, 140)
        mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_k)

    return mask


def sample_image(
    image_path: str | Path,
    analysis_size: tuple[int, int] = (640, 360),
    auto_crop_window: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
) -> VideoSampleResult:
    """Load a single image as a 1-frame VideoSampleResult for unified comparison."""
    path_str = str(image_path)
    img = _read_image_unicode_safe(image_path)
    if img is None:
        raise RuntimeError(f"无法读取图片文件: {path_str}")

    h, w = img.shape[:2]
    crop_box = detect_game_viewport_box([img]) if auto_crop_window else None
    cropped = apply_viewport_crop(img, crop_box)
    resized = _resize_preserve_analysis(cropped, analysis_size[0], analysis_size[1])
    frame = SampledFrame(index=0, timestamp_sec=0.0, image_bgr=resized, scene_id=0, is_scene_cut=True)
    mask = compute_static_ui_mask([resized])
    if progress_cb:
        progress_cb(1.0, "单图加载完成")
    return VideoSampleResult(
        path=path_str,
        fps=0.0,
        duration_sec=0.0,
        width=w,
        height=h,
        frames=[frame],
        static_ui_mask=mask,
        media_type="image",
        cropped_viewport=crop_box,
    )


def _probe_video_crop_box(
    video_path: str,
    total_frames: int,
    probe_count: int = 12,
) -> tuple[int, int, int, int] | None:
    """
    Fast low-memory pre-pass: seek ~12 evenly spaced frames to detect an embedded
    game window crop box WITHOUT holding full-resolution sampled frames in RAM.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        probes: list[np.ndarray] = []
        if total_frames > probe_count:
            indices = np.linspace(0, max(0, total_frames - 1), probe_count, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if ret and frame is not None:
                    probes.append(frame)
        else:
            # Fallback for short videos or streams with unknown frame count
            step = max(1, total_frames // max(1, probe_count)) if total_frames > 0 else 15
            i = 0
            while len(probes) < probe_count:
                ok = cap.grab()
                if not ok:
                    break
                if i % step == 0:
                    ret, frame = cap.retrieve()
                    if ret and frame is not None:
                        probes.append(frame)
                i += 1
        return detect_game_viewport_box(probes) if probes else None
    finally:
        cap.release()


def sample_video(
    video_path: str | Path,
    sample_interval_sec: float = 1.5,
    max_frames: int = 120,
    scene_cut_threshold: float = 0.28,
    analysis_size: tuple[int, int] = (640, 360),
    auto_crop_window: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
) -> VideoSampleResult:
    """Decode a video and sample representative frames using hybrid interval + scene-cut detection."""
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

        # Pre-compute crop box on ~12 probe frames so main loop crops & resizes on the fly (<60MB RAM even for 4K)
        crop_box: tuple[int, int, int, int] | None = None
        if auto_crop_window:
            crop_box = _probe_video_crop_box(path_str, total_frames, probe_count=12)

        effective_interval = max(0.5, float(sample_interval_sec))
        if duration_sec > 0 and (duration_sec / effective_interval) > max_frames:
            effective_interval = duration_sec / float(max_frames)

        stride = max(1, int(round(fps * effective_interval)))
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

            if frame_idx % probe_stride == 0:
                ret, frame = cap.retrieve()
                if not ret or frame is None:
                    frame_idx += 1
                    continue

                if crop_box is not None:
                    frame = apply_viewport_crop(frame, crop_box)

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
            media_type="video",
            cropped_viewport=crop_box,
        )
    finally:
        cap.release()


def sample_media(
    media_path: str | Path,
    sample_interval_sec: float = 1.5,
    max_frames: int = 120,
    scene_cut_threshold: float = 0.28,
    analysis_size: tuple[int, int] = (640, 360),
    auto_crop_window: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
) -> VideoSampleResult:
    """Unified entry point accepting either a single image or a video file."""
    if is_image_path(media_path):
        return sample_image(
            media_path,
            analysis_size=analysis_size,
            auto_crop_window=auto_crop_window,
            progress_cb=progress_cb,
        )
    return sample_video(
        media_path,
        sample_interval_sec=sample_interval_sec,
        max_frames=max_frames,
        scene_cut_threshold=scene_cut_threshold,
        analysis_size=analysis_size,
        auto_crop_window=auto_crop_window,
        progress_cb=progress_cb,
    )
