"""End-to-end 3-channel media comparison pipeline (Video/Image x Video/Image) with output export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Callable

import cv2
import numpy as np

from .device import ComputeBackend, resolve_backend
from .layout_topology import compute_topology_similarity, extract_anchor_zone_descriptor, extract_sweep_topology
from .numeric_forensics import NumericForensicMatch, NumericSet, extract_numeric_sets, match_numeric_sets
from .ocr_engine import OcrItem, is_ocr_available, run_ocr
from .panel_segment import detect_ui_panels
from .report import save_standalone_report
from .text_compare import TextBlock, TextMatch, build_text_blocks, match_text_blocks
from .video_io import SampledFrame, sample_media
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
    ocr_max_frames_per_video: int = 16
    ocr_dedup_threshold: float = 0.94  # skip redundant OCR on near-identical frames
    enable_ocr: bool = True
    auto_crop_window: bool = False  # '脱壳': crop embedded game window out of desktop recording


def _select_dedup_ocr_indices(
    descs: np.ndarray,
    priority_indices: list[int],
    budget: int,
    dedup_thresh: float = 0.94,
) -> tuple[list[int], int]:
    """
    Prioritize visually matched frames, then fill remaining budget evenly,
    skipping frames that are visually near-identical (cosine >= dedup_thresh)
    to an already-selected OCR frame.

    Returns (selected_indices, skipped_duplicate_count).
    """
    total = len(descs)
    if total == 0:
        return [], 0

    candidates: list[int] = []
    seen_raw: set[int] = set()
    for idx in priority_indices:
        if 0 <= idx < total and idx not in seen_raw:
            candidates.append(idx)
            seen_raw.add(idx)

    step = max(1, total // max(1, budget))
    for idx in range(0, total, step):
        if idx not in seen_raw:
            candidates.append(idx)
            seen_raw.add(idx)

    chosen: list[int] = []
    chosen_vecs: list[np.ndarray] = []
    skipped = 0

    for idx in candidates:
        vec = descs[idx]
        if chosen_vecs:
            sims = np.dot(np.stack(chosen_vecs, axis=0), vec)
            if float(np.max(sims)) >= dedup_thresh:
                skipped += 1
                continue
        chosen.append(idx)
        chosen_vecs.append(vec)
        if len(chosen) >= budget:
            break

    return sorted(chosen), skipped


def _format_ts(sec: float, is_image: bool = False) -> str:
    if is_image:
        return "单图"
    total = max(0, int(round(sec)))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def _write_image_unicode_safe(path: Path, image_bgr: np.ndarray, quality: int = 88) -> None:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        path.write_bytes(buf.tobytes())


def export_analysis_bundle(
    report: dict[str, Any],
    output_dir: str | Path,
    evidence_images: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, str]:
    """
    Save all deliverables into the user-specified output directory:
    - frametrace_report.html (standalone offline Optical Light-Table)
    - findings_summary.json  (structured metadata & clues without base64 blobs)
    - evidence/*.jpg         (side-by-side & overlay evidence stills for direct sharing)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    html_path = save_standalone_report(report, out / "frametrace_report.html")

    # Strip base64 images for clean, readable JSON summary
    lite_report = {
        "meta": report["meta"],
        "video_a": report["video_a"],
        "video_b": report["video_b"],
        "overview": report["overview"],
        "findings": [
            {k: v for k, v in f.items() if k not in {"image_a", "image_b", "image_overlay"}}
            for f in report["findings"]
        ],
    }
    json_path = out / "findings_summary.json"
    json_path.write_text(json.dumps(lite_report, ensure_ascii=False, indent=2), encoding="utf-8")

    ev_dir = out / "evidence"
    if evidence_images:
        ev_dir.mkdir(parents=True, exist_ok=True)
        for fid, img_a, img_b, img_ov in evidence_images:
            _write_image_unicode_safe(ev_dir / f"{fid}_overlay.jpg", img_ov)
            _write_image_unicode_safe(ev_dir / f"{fid}_A.jpg", img_a)
            _write_image_unicode_safe(ev_dir / f"{fid}_B.jpg", img_b)

    return {
        "output_dir": str(out.resolve()),
        "report_html": str(html_path.resolve()),
        "summary_json": str(json_path.resolve()),
        "evidence_dir": str(ev_dir.resolve()),
    }


def analyze_videos(
    video_a_path: str | Path,
    video_b_path: str | Path,
    config: AnalysisConfig | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run the complete 3-channel lightweight comparison pipeline on two media inputs
    (video vs video, image vs video, or image vs image).
    """
    t0 = time.perf_counter()
    cfg = config or AnalysisConfig()
    backend: ComputeBackend = resolve_backend(cfg.device)

    def notify(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(round(min(1.0, max(0.0, pct)), 3), msg)

    notify(0.04, f"初始化计算后端：{backend.device_name}")

    # 1. Sample both inputs (video or single image) & extract static UI masks
    notify(0.08, "解析参考素材 A...")
    res_a = sample_media(
        video_a_path,
        sample_interval_sec=cfg.sample_interval_sec,
        max_frames=cfg.max_frames,
        auto_crop_window=cfg.auto_crop_window,
        progress_cb=lambda p, m: notify(0.08 + p * 0.18, f"素材 A：{m}"),
    )

    notify(0.28, "解析对照素材 B...")
    res_b = sample_media(
        video_b_path,
        sample_interval_sec=cfg.sample_interval_sec,
        max_frames=cfg.max_frames,
        auto_crop_window=cfg.auto_crop_window,
        progress_cb=lambda p, m: notify(0.28 + p * 0.18, f"素材 B：{m}"),
    )

    if not res_a.frames or not res_b.frames:
        raise RuntimeError("至少有一个素材未能提取到有效帧，请检查文件是否完整。")

    # 2. Vectorized parallel visual spatial distribution & UI skeleton matching
    notify(0.50, "并行提取空间视觉分布并比对 UI 骨架...")
    static_hud_overlap = compute_static_mask_overlap(res_a.static_ui_mask, res_b.static_ui_mask)
    visual_candidates, sim_mat, desc_a, desc_b = match_visual_frames(
        res_a.frames,
        res_b.frames,
        res_a.static_ui_mask,
        res_b.static_ui_mask,
        backend=backend,
        top_k=cfg.top_k_visual,
        min_score=0.35,
    )

    # 3. Unified OCR pass with visual-descriptor deduplication
    ocr_enabled = cfg.enable_ocr and is_ocr_available()
    num_sets_a: list[NumericSet] = []
    num_sets_b: list[NumericSet] = []
    text_blocks_a: list[TextBlock] = []
    text_blocks_b: list[TextBlock] = []
    numeric_matches: list[NumericForensicMatch] = []
    text_matches: list[TextMatch] = []
    ocr_skipped_dups = 0

    if ocr_enabled:
        idx_a_list, skip_a = _select_dedup_ocr_indices(
            desc_a,
            [c.idx_a for c in visual_candidates],
            cfg.ocr_max_frames_per_video,
            dedup_thresh=cfg.ocr_dedup_threshold,
        )
        idx_b_list, skip_b = _select_dedup_ocr_indices(
            desc_b,
            [c.idx_b for c in visual_candidates],
            cfg.ocr_max_frames_per_video,
            dedup_thresh=cfg.ocr_dedup_threshold,
        )
        ocr_skipped_dups = skip_a + skip_b
        total_ocr = max(1, len(idx_a_list) + len(idx_b_list))
        done_ocr = 0

        for ia in idx_a_list:
            f = res_a.frames[ia]
            items = run_ocr(f.image_bgr)
            panels = detect_ui_panels(f.image_bgr)
            num_sets_a.extend(extract_numeric_sets(items, ia, f.timestamp_sec, panels=panels))
            text_blocks_a.extend(build_text_blocks(items, ia, f.timestamp_sec, panels=panels))
            done_ocr += 1
            notify(0.58 + 0.27 * (done_ocr / total_ocr), f"OCR 提取数值与文案 ({done_ocr}/{total_ocr})")

        for ib in idx_b_list:
            f = res_b.frames[ib]
            items = run_ocr(f.image_bgr)
            panels = detect_ui_panels(f.image_bgr)
            num_sets_b.extend(extract_numeric_sets(items, ib, f.timestamp_sec, panels=panels))
            text_blocks_b.extend(build_text_blocks(items, ib, f.timestamp_sec, panels=panels))
            done_ocr += 1
            notify(0.58 + 0.27 * (done_ocr / total_ocr), f"OCR 提取数值与文案 ({done_ocr}/{total_ocr})")

        notify(0.87, "执行数值线性关系法证与长句容错查重...")
        numeric_matches = match_numeric_sets(num_sets_a, num_sets_b, min_score=0.80, top_k=12)
        text_matches = match_text_blocks(text_blocks_a, text_blocks_b, min_score=0.40, top_k=12)

    # 4. Fuse all 3 channels into unified Findings
    notify(0.92, "合成双片叠印图与可疑点合集...")
    is_img_a = res_a.media_type == "image"
    is_img_b = res_b.media_type == "image"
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
            anchor_s = float(np.clip(np.dot(extract_anchor_zone_descriptor(fa.image_bgr), extract_anchor_zone_descriptor(fb.image_bgr)), 0.0, 1.0))
            topo_s = compute_topology_similarity(extract_sweep_topology(fa.image_bgr), extract_sweep_topology(fb.image_bgr))
            pair_bucket[key] = {
                "idx_a": ia,
                "idx_b": ib,
                "timestamp_a": fa.timestamp_sec,
                "timestamp_b": fb.timestamp_sec,
                "time_label_a": _format_ts(fa.timestamp_sec, is_img_a),
                "time_label_b": _format_ts(fb.timestamp_sec, is_img_b),
                "layout_score": round(layout_s, 4),
                "skeleton_score": round(skel_s, 4),
                "anchor_score": round(anchor_s, 4),
                "topology_score": round(topo_s, 4),
                "visual_score": round(max(0.62 * layout_s + 0.38 * skel_s, 0.50 * anchor_s + 0.50 * topo_s), 4),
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
        b["anchor_score"] = vc.anchor_score
        b["topology_score"] = vc.topology_score
        b["visual_score"] = vc.combined_visual_score

    for nm in numeric_matches:
        b = ensure_bucket(nm.frame_idx_a, nm.frame_idx_b)
        b["numeric_clues"].append(asdict(nm))

    for tm in text_matches:
        b = ensure_bucket(tm.frame_idx_a, tm.frame_idx_b)
        b["text_clues"].append(asdict(tm))

    findings: list[dict[str, Any]] = []
    raw_evidence: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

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

        reasons: list[str] = []
        if b["visual_score"] >= 0.38 or (is_img_a and is_img_b):
            reasons.append(
                f"空间分布 {int(round(b['layout_score'] * 100))}% / UI 骨架 {int(round(b['skeleton_score'] * 100))}% / "
                f"拓扑扫描 {int(round(b['topology_score'] * 100))}% / 五区锚点 {int(round(b['anchor_score'] * 100))}%"
            )
        if b["numeric_clues"]:
            reasons.append(b["numeric_clues"][0]["relation_label"])
        if b["text_clues"]:
            reasons.append(f"长句文案容错相似 {int(round(max_txt_score * 100))}%")

        fid = f"finding-{idx_num:02d}"
        findings.append(
            {
                "id": fid,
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
                "anchor_score": b["anchor_score"],
                "topology_score": b["topology_score"],
                "visual_score": b["visual_score"],
                "numeric_score": round(max_num_score, 4),
                "text_score": round(max_txt_score, 4),
                "summary": "；".join(reasons) if reasons else "结构线索候选",
                "numeric_clues": b["numeric_clues"],
                "text_clues": b["text_clues"],
                "image_a": encode_image_data_uri(fa.image_bgr),
                "image_b": encode_image_data_uri(fb.image_bgr),
                "image_overlay": encode_image_data_uri(overlay_bgr),
                "_raw_imgs": (fa.image_bgr, fb.image_bgr, overlay_bgr),
            }
        )

    findings.sort(key=lambda f: (len(f["channels"]), f["resonance_score"]), reverse=True)
    findings = findings[:18]

    for f in findings:
        img_a, img_b, img_ov = f.pop("_raw_imgs")
        raw_evidence.append((f["id"], img_a, img_b, img_ov))

    elapsed = round(time.perf_counter() - t0, 2)

    report: dict[str, Any] = {
        "meta": {
            "tool": "FrameTrace",
            "version": "0.2.0",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": elapsed,
            "backend": asdict(backend),
            "ocr_enabled": ocr_enabled,
            "ocr_skipped_duplicates": ocr_skipped_dups,
        },
        "video_a": {
            "name": Path(video_a_path).name,
            "media_type": res_a.media_type,
            "duration_sec": res_a.duration_sec,
            "fps": res_a.fps,
            "resolution": f"{res_a.width}x{res_a.height}",
            "sampled_frames": len(res_a.frames),
        },
        "video_b": {
            "name": Path(video_b_path).name,
            "media_type": res_b.media_type,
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

    if output_dir is not None:
        notify(0.97, "导出报告与证据图片到指定目录...")
        report["exports"] = export_analysis_bundle(report, output_dir, evidence_images=raw_evidence)

    notify(1.0, f"分析完成，共提取 {len(findings)} 处可疑点（耗时 {elapsed}s）")
    return report
