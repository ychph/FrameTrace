"""End-to-end 3-channel game video comparison pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import time
from typing import Any, Callable

from .device import ComputeBackend, resolve_backend
from .numeric_forensics import NumericForensicMatch, NumericSet, extract_numeric_sets, match_numeric_sets
from .ocr_engine import OcrItem, is_ocr_available, run_ocr
from .panel_segment import detect_ui_panels
from .text_compare import TextBlock, TextMatch, build_text_blocks, match_text_blocks
from .video_io import SampledFrame, sample_video
from .visual_layout import (
    compute_skeleton_similarity,
    compute_static_mask_overlap,
    encode_image_data_uri,
    extract_ui_edge_skeleton,
    match_visual_frames,
    render_skeleton_overlay_bgr,
)


@dataclass
class AnalysisConfig:
    """Configuration knobs for speed vs thoroughness."""

    device: str = "auto"
    sample_interval_sec: float = 1.5
    max_frames: int = 90
    top_k_visual: int = 10
    ocr_max_frames_per_video: int = 18
    enable_ocr: bool = True


def _select_ocr_indices(
    total_frames: int,
    priority_indices: list[int],
    budget: int,
) -> list[int]:
    """Prioritize frames that already matched visually, then fill remaining budget evenly."""
    chosen: list[int] = []
    seen: set[int] = set()
    for idx in priority_indices:
        if 0 <= idx < total_frames and idx not in seen:
            chosen.append(idx)
            seen.add(idx)
            if len(chosen) >= budget:
                return sorted(chosen)

    if total_frames > 0 and len(chosen) < budget:
        step = max(1, total_frames // max(1, budget - len(chosen)))
        for idx in range(0, total_frames, step):
            if idx not in seen:
                chosen.append(idx)
                seen.add(idx)
                if len(chosen) >= budget:
                    break
    return sorted(chosen)


def _format_ts(sec: float) -> str:
    total = max(0, int(round(sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def analyze_videos(
    video_a_path: str | Path,
    video_b_path: str | Path,
    config: AnalysisConfig | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """
    Run the complete 3-channel lightweight comparison pipeline on two videos.

    Returns a JSON-serializable dictionary powering both the live web Optical Light-Table
    and standalone offline HTML reports.
    """
    t0 = time.perf_counter()
    cfg = config or AnalysisConfig()
    backend: ComputeBackend = resolve_backend(cfg.device)

    def notify(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(round(min(1.0, max(0.0, pct)), 3), msg)

    notify(0.04, f"初始化计算后端：{backend.device_name}")

    # 1. Sample both videos & extract static UI masks
    notify(0.08, "解析参考视频 A 并提取静态 UI 掩膜...")
    res_a = sample_video(
        video_a_path,
        sample_interval_sec=cfg.sample_interval_sec,
        max_frames=cfg.max_frames,
        progress_cb=lambda p, m: notify(0.08 + p * 0.20, f"视频 A：{m}"),
    )

    notify(0.30, "解析对照视频 B 并提取静态 UI 掩膜...")
    res_b = sample_video(
        video_b_path,
        sample_interval_sec=cfg.sample_interval_sec,
        max_frames=cfg.max_frames,
        progress_cb=lambda p, m: notify(0.30 + p * 0.20, f"视频 B：{m}"),
    )

    if not res_a.frames or not res_b.frames:
        raise RuntimeError("至少有一个视频未能提取到有效帧，请检查视频编码是否完整。")

    # 2. Visual spatial distribution & UI skeleton matching
    notify(0.54, "比对空间视觉分布与静态 UI 骨架...")
    static_hud_overlap = compute_static_mask_overlap(res_a.static_ui_mask, res_b.static_ui_mask)
    visual_candidates, sim_mat = match_visual_frames(
        res_a.frames,
        res_b.frames,
        res_a.static_ui_mask,
        res_b.static_ui_mask,
        backend=backend,
        top_k=cfg.top_k_visual,
        min_score=0.42,
    )

    # 3. Unified OCR pass for Numeric Forensics + Text Plagiarism
    ocr_enabled = cfg.enable_ocr and is_ocr_available()
    ocr_a: dict[int, list[OcrItem]] = {}
    ocr_b: dict[int, list[OcrItem]] = {}
    num_sets_a: list[NumericSet] = []
    num_sets_b: list[NumericSet] = []
    text_blocks_a: list[TextBlock] = []
    text_blocks_b: list[TextBlock] = []
    numeric_matches: list[NumericForensicMatch] = []
    text_matches: list[TextMatch] = []

    if ocr_enabled:
        idx_a_list = _select_ocr_indices(
            len(res_a.frames),
            [c.idx_a for c in visual_candidates],
            cfg.ocr_max_frames_per_video,
        )
        idx_b_list = _select_ocr_indices(
            len(res_b.frames),
            [c.idx_b for c in visual_candidates],
            cfg.ocr_max_frames_per_video,
        )
        total_ocr = max(1, len(idx_a_list) + len(idx_b_list))
        done_ocr = 0

        for ia in idx_a_list:
            f = res_a.frames[ia]
            items = run_ocr(f.image_bgr)
            panels = detect_ui_panels(f.image_bgr)
            ocr_a[ia] = items
            num_sets_a.extend(extract_numeric_sets(items, ia, f.timestamp_sec, panels=panels))
            text_blocks_a.extend(build_text_blocks(items, ia, f.timestamp_sec, panels=panels))
            done_ocr += 1
            notify(0.60 + 0.25 * (done_ocr / total_ocr), f"OCR 提取数值与文案 ({done_ocr}/{total_ocr})")

        for ib in idx_b_list:
            f = res_b.frames[ib]
            items = run_ocr(f.image_bgr)
            panels = detect_ui_panels(f.image_bgr)
            ocr_b[ib] = items
            num_sets_b.extend(extract_numeric_sets(items, ib, f.timestamp_sec, panels=panels))
            text_blocks_b.extend(build_text_blocks(items, ib, f.timestamp_sec, panels=panels))
            done_ocr += 1
            notify(0.60 + 0.25 * (done_ocr / total_ocr), f"OCR 提取数值与文案 ({done_ocr}/{total_ocr})")

        notify(0.87, "执行数值线性关系法证与长句容错查重...")
        numeric_matches = match_numeric_sets(num_sets_a, num_sets_b, min_score=0.85, top_k=12)
        text_matches = match_text_blocks(text_blocks_a, text_blocks_b, min_score=0.45, top_k=12)

    # 4. Fuse all 3 channels into unified "可疑点合集 (Findings)"
    notify(0.92, "合成双片叠印图与可疑点合集...")
    pair_bucket: dict[tuple[int, int], dict[str, Any]] = {}

    def ensure_bucket(ia: int, ib: int) -> dict[str, Any]:
        key = (ia, ib)
        if key not in pair_bucket:
            fa: SampledFrame = res_a.frames[ia]
            fb: SampledFrame = res_b.frames[ib]
            layout_s = float(sim_mat[ia, ib]) if sim_mat.size else 0.0
            skel_a = extract_ui_edge_skeleton(fa.image_bgr, res_a.static_ui_mask)
            skel_b = extract_ui_edge_skeleton(fb.image_bgr, res_b.static_ui_mask)
            skel_s = compute_skeleton_similarity(skel_a, skel_b)
            pair_bucket[key] = {
                "idx_a": ia,
                "idx_b": ib,
                "timestamp_a": fa.timestamp_sec,
                "timestamp_b": fb.timestamp_sec,
                "time_label_a": _format_ts(fa.timestamp_sec),
                "time_label_b": _format_ts(fb.timestamp_sec),
                "layout_score": round(layout_s, 4),
                "skeleton_score": round(skel_s, 4),
                "visual_score": round(0.62 * layout_s + 0.38 * skel_s, 4),
                "numeric_clues": [],
                "text_clues": [],
                "_skel_a": skel_a,
                "_skel_b": skel_b,
            }
        return pair_bucket[key]

    for vc in visual_candidates:
        b = ensure_bucket(vc.idx_a, vc.idx_b)
        b["layout_score"] = vc.layout_score
        b["skeleton_score"] = vc.skeleton_score
        b["visual_score"] = vc.combined_visual_score

    for nm in numeric_matches:
        b = ensure_bucket(nm.frame_idx_a, nm.frame_idx_b)
        b["numeric_clues"].append(asdict(nm))

    for tm in text_matches:
        b = ensure_bucket(tm.frame_idx_a, tm.frame_idx_b)
        b["text_clues"].append(asdict(tm))

    findings: list[dict[str, Any]] = []
    for idx_num, b in enumerate(pair_bucket.values(), start=1):
        channels: list[str] = []
        if b["visual_score"] >= 0.45:
            channels.append("visual")
        if b["numeric_clues"]:
            channels.append("numeric")
        if b["text_clues"]:
            channels.append("text")

        max_num_score = max((c["score"] for c in b["numeric_clues"]), default=0.0)
        max_txt_score = max((c["combined_score"] for c in b["text_clues"]), default=0.0)

        # Resonance score rewards multi-channel co-occurrence cleanly
        resonance = (
            0.50 * b["visual_score"]
            + 0.30 * max_num_score
            + 0.20 * max_txt_score
            + 0.08 * max(0, len(channels) - 1)
        )
        resonance = round(min(0.99, resonance), 4)

        fa = res_a.frames[b["idx_a"]]
        fb = res_b.frames[b["idx_b"]]
        overlay_bgr = render_skeleton_overlay_bgr(fa.image_bgr, fb.image_bgr, b["_skel_a"], b["_skel_b"])

        # Concise neutral summary for the analyst
        reasons: list[str] = []
        if b["visual_score"] >= 0.45:
            reasons.append(f"空间布局重合 {int(round(b['layout_score'] * 100))}% / UI 骨架 {int(round(b['skeleton_score'] * 100))}%")
        if b["numeric_clues"]:
            reasons.append(b["numeric_clues"][0]["relation_label"])
        if b["text_clues"]:
            reasons.append(f"长句文案容错相似 {int(round(max_txt_score * 100))}%")

        findings.append(
            {
                "id": f"finding-{idx_num}",
                "idx_a": b["idx_a"],
                "idx_b": b["idx_b"],
                "timestamp_a": b["timestamp_a"],
                "timestamp_b": b["timestamp_b"],
                "time_label_a": b["time_label_a"],
                "time_label_b": b["time_label_b"],
                "channels": channels,
                "resonance_score": resonance,
                "layout_score": b["layout_score"],
                "skeleton_score": b["skeleton_score"],
                "visual_score": b["visual_score"],
                "numeric_score": round(max_num_score, 4),
                "text_score": round(max_txt_score, 4),
                "summary": "；".join(reasons) if reasons else "结构线索候选",
                "numeric_clues": b["numeric_clues"],
                "text_clues": b["text_clues"],
                "image_a": encode_image_data_uri(fa.image_bgr),
                "image_b": encode_image_data_uri(fb.image_bgr),
                "image_overlay": encode_image_data_uri(overlay_bgr),
            }
        )

    findings.sort(key=lambda f: (len(f["channels"]), f["resonance_score"]), reverse=True)
    findings = findings[:18]

    elapsed = round(time.perf_counter() - t0, 2)
    notify(1.0, f"分析完成，共提取 {len(findings)} 处可疑点（耗时 {elapsed}s）")

    return {
        "meta": {
            "tool": "FrameTrace",
            "version": "0.1.0",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": elapsed,
            "backend": asdict(backend),
            "ocr_enabled": ocr_enabled,
        },
        "video_a": {
            "name": Path(video_a_path).name,
            "duration_sec": res_a.duration_sec,
            "fps": res_a.fps,
            "resolution": f"{res_a.width}x{res_a.height}",
            "sampled_frames": len(res_a.frames),
        },
        "video_b": {
            "name": Path(video_b_path).name,
            "duration_sec": res_b.duration_sec,
            "fps": res_b.fps,
            "resolution": f"{res_b.width}x{res_b.height}",
            "sampled_frames": len(res_b.frames),
        },
        "overview": {
            "total_findings": len(findings),
            "multi_channel_findings": sum(1 for f in findings if len(f["channels"]) >= 2),
            "static_hud_overlap": static_hud_overlap,
            "numeric_matches_count": len(numeric_matches),
            "text_matches_count": len(text_matches),
            "top_resonance_score": findings[0]["resonance_score"] if findings else 0.0,
        },
        "findings": findings,
    }
