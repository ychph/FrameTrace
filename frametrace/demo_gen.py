"""Synthetic reskin-game demo video generator for one-click trial and E2E testing."""

from __future__ import annotations

from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_game_frame(
    frame_idx: int,
    total_frames: int,
    style: str,
    width: int = 640,
    height: int = 360,
) -> np.ndarray:
    """
    Render a synthetic gameplay frame with moving 3D-like background, static HUD layout,
    and a mid-video stat/skill tooltip overlay.

    style == 'A': cool slate/blue sci-fi palette, original stats [100, 250, 500, 1200]
    style == 'B': warm amber/terracotta fantasy reskin, same UI geometry, scaled stats
                  (10 * A + 50 => [1050, 2550, 5050, 12050]) and slightly paraphrased tooltip.
    """
    is_a = style == "A"
    bg_color = (26, 36, 52) if is_a else (58, 38, 28)
    accent = (95, 165, 240) if is_a else (225, 155, 72)
    panel_fill = (18, 24, 34) if is_a else (42, 26, 20)
    panel_border = (110, 185, 255) if is_a else (240, 180, 95)

    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    # Moving background shapes (simulates dynamic gameplay camera motion)
    t = frame_idx / max(1, total_frames)
    for k in range(6):
        cx = int((width * ((k * 0.19 + t * (1.2 + 0.15 * k)) % 1.0)))
        cy = int(height * (0.28 + 0.45 * (0.5 + 0.5 * math.sin(t * 6.28 + k))))
        r = 22 + (k % 3) * 14
        col = (44 + k * 8, 62 + k * 7, 86 + k * 6) if is_a else (92 + k * 8, 64 + k * 6, 44 + k * 5)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)

    # Static HUD: top-left minimap + health/energy bars (identical coordinates in A & B)
    draw.rectangle((16, 16, 126, 112), fill=panel_fill, outline=panel_border, width=2)
    draw.rectangle((140, 20, 310, 38), fill=panel_fill, outline=panel_border, width=2)
    draw.rectangle((144, 24, 268, 34), fill=accent)
    draw.rectangle((140, 46, 275, 60), fill=panel_fill, outline=panel_border, width=2)

    # Static HUD: bottom-right skill bar (4 identical slots)
    for slot in range(4):
        x0 = 384 + slot * 60
        draw.rectangle((x0, 290, x0 + 50, 340), fill=panel_fill, outline=panel_border, width=2)

    # Static HUD: top-right currency bar
    draw.rectangle((450, 16, 624, 48), fill=panel_fill, outline=panel_border, width=2)

    # Mid-section: show skill & upgrade stat panel (frames 35%..85%)
    if 0.30 <= t <= 0.88:
        draw.rectangle((165, 86, 475, 268), fill=panel_fill, outline=panel_border, width=2)
        font_title = _load_font(18)
        font_body = _load_font(15)

        if is_a:
            draw.text((182, 98), "SKILL MODULE // LV.4", fill=(235, 242, 250), font=font_title)
            draw.text((182, 130), "ATK: 100   DEF: 250", fill=(220, 232, 248), font=font_body)
            draw.text((182, 156), "COST: 500  HP: 1200", fill=(220, 232, 248), font=font_body)
            draw.text(
                (182, 192),
                "对前方扇形区域造成物理伤害并击退敌人",
                fill=(210, 224, 240),
                font=font_body,
            )
            draw.text(
                (182, 218),
                "命中目标后恢复自身能量并缩短冷却时间",
                fill=(210, 224, 240),
                font=font_body,
            )
        else:
            # Reskinned wording & 10x+50 linearly transformed stats
            draw.text((182, 98), "FLAME ART // LV.4", fill=(252, 240, 220), font=font_title)
            draw.text((182, 130), "ATK: 1050  DEF: 2550", fill=(250, 230, 198), font=font_body)
            draw.text((182, 156), "COST: 5050 HP: 12050", fill=(250, 230, 198), font=font_body)
            draw.text(
                (182, 192),
                "向正前方扇形区域造成火焰伤害并击退敌人",
                fill=(245, 222, 188),
                font=font_body,
            )
            draw.text(
                (182, 218),
                "命中目标后恢复自身灵力并缩短冷却时间",
                fill=(245, 222, 188),
                font=font_body,
            )

    rgb = np.asarray(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def generate_demo_pair(output_dir: str | Path, duration_sec: float = 5.0, fps: int = 12) -> tuple[Path, Path]:
    """Create a pair of synthetic MP4 gameplay clips (Reference A vs Reskin B)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path_a = out / "demo_ref_scifi_A.mp4"
    path_b = out / "demo_reskin_fantasy_B.mp4"

    total_frames = max(12, int(round(duration_sec * fps)))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for path, style in [(path_a, "A"), (path_b, "B")]:
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), (640, 360))
        if not writer.isOpened():
            raise RuntimeError(f"无法创建演示视频: {path}")
        try:
            for i in range(total_frames):
                writer.write(_draw_game_frame(i, total_frames, style=style))
        finally:
            writer.release()

    return path_a, path_b
