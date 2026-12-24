"""Local SQLite fingerprint library for 1-to-N matching and source-aggregated suspect reports."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
import html as html_lib
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable

import cv2
import numpy as np

from .device import cosine_similarity_matrix, resolve_backend
from .lang_detect import LANG_LABELS, detect_language, detect_language_from_samples
from .numeric_forensics import NumericSet, compare_numeric_pair, extract_numeric_sets, is_trivial_sequence
from .ocr_engine import is_ocr_available, run_ocr
from .panel_segment import detect_ui_panels
from .pipeline import _select_dedup_ocr_indices
from .text_compare import (
    TextBlock,
    build_text_blocks,
    is_meaningful_game_text,
    match_text_blocks_fast,
    normalize_text,
)
from .video_io import sample_media
from .visual_layout import encode_image_data_uri, extract_descriptors_batch

_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "frametrace_library.db"


def normalize_game_name(name: str) -> str:
    """Normalize game title for same-game comparison (case-insensitive, stripped punctuation/spaces)."""
    return re.sub(r"[\s\-_·:：/\\()（）\[\]【】]+", "", (name or "").strip()).lower()


@dataclass
class SearchThresholds:
    """User-tunable thresholds for local library matching and suspect report generation."""

    visual_threshold: float = 0.62       # single-frame cosine similarity cutoff (0.40..0.95)
    suspect_min_hits: int = 2            # minimum matched frames from same source to raise a suspect report
    same_game_threshold: float = 0.72    # if game_name matches AND max_sim >= this -> treat as same game
    text_min_score: float = 0.45
    numeric_min_score: float = 0.82


class FingerprintLibrary:
    """Local SQLite store for game visual layout vectors, numeric sets, and texts."""

    def __init__(self, db_path: str | Path | None = _DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path) if db_path is not None else _DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir = self.db_path.parent / "thumbs"
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    game_name TEXT NOT NULL,
                    game_name_norm TEXT NOT NULL,
                    language TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    frame_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                    frame_idx INTEGER NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    grid_vec BLOB NOT NULL,
                    thumb_path TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS numeric_sets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                    timestamp_sec REAL NOT NULL,
                    values_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS text_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                    timestamp_sec REAL NOT NULL,
                    language TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    norm_text TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_frames_source ON frames(source_id);
                CREATE INDEX IF NOT EXISTS idx_num_source ON numeric_sets(source_id);
                CREATE INDEX IF NOT EXISTS idx_text_source ON text_entries(source_id);
                """
            )

    def list_sources(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM numeric_sets n WHERE n.source_id = s.id) AS num_count,
                       (SELECT COUNT(*) FROM text_entries t WHERE t.source_id = s.id) AS text_count
                FROM sources s
                ORDER BY s.id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_source(self, source_id: int) -> None:
        with self._connect() as conn:
            thumbs = conn.execute("SELECT thumb_path FROM frames WHERE source_id = ?", (source_id,)).fetchall()
            conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
        for row in thumbs:
            p = Path(row["thumb_path"])
            if p.exists():
                p.unlink(missing_ok=True)

    def _save_thumb(self, source_id: int, frame_idx: int, image_bgr: np.ndarray) -> str:
        small = cv2.resize(image_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        out = self.thumbs_dir / f"s{source_id}_f{frame_idx:04d}.jpg"
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            out.write_bytes(buf.tobytes())
        return str(out)

    def ingest_media(
        self,
        media_path: str | Path,
        game_name: str,
        language: str = "auto",
        sample_interval_sec: float = 1.5,
        max_frames: int = 80,
        enable_ocr: bool = True,
        auto_crop_window: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> dict[str, Any]:
        """Process a video or image and store its fingerprints in the local SQLite library."""
        path = Path(media_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在：{media_path}")
        clean_name = (game_name or path.stem).strip()

        def notify(p: float, msg: str) -> None:
            if progress_cb:
                progress_cb(round(min(1.0, max(0.0, p)), 3), msg)

        notify(0.08, "解析素材并执行窗口脱壳检测...")
        sampled = sample_media(
            path,
            sample_interval_sec=sample_interval_sec,
            max_frames=max_frames,
            auto_crop_window=auto_crop_window,
            progress_cb=lambda p, m: notify(0.08 + p * 0.30, m),
        )
        if not sampled.frames:
            raise RuntimeError("未能从素材中提取有效帧。")

        notify(0.45, "提取 8×8 空间视觉分布向量...")
        descs = extract_descriptors_batch(sampled.frames)

        num_sets: list[NumericSet] = []
        text_blocks: list[TextBlock] = []
        if enable_ocr and is_ocr_available():
            ocr_indices, _ = _select_dedup_ocr_indices(descs, [], budget=14, dedup_thresh=0.94)
            total_ocr = max(1, len(ocr_indices))
            for k, idx in enumerate(ocr_indices, start=1):
                f = sampled.frames[idx]
                items = run_ocr(f.image_bgr)
                panels = detect_ui_panels(f.image_bgr)
                num_sets.extend(extract_numeric_sets(items, idx, f.timestamp_sec, panels=panels))
                text_blocks.extend(build_text_blocks(items, idx, f.timestamp_sec, panels=panels))
                notify(0.50 + 0.35 * (k / total_ocr), f"OCR 提取数值与文案 ({k}/{total_ocr})")

        resolved_lang = language
        if not resolved_lang or resolved_lang == "auto":
            resolved_lang = detect_language_from_samples(clean_name, [tb.raw_text for tb in text_blocks])

        notify(0.90, "写入本地 SQLite 指纹库...")
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sources (game_name, game_name_norm, language, media_type, file_name, file_path, duration_sec, frame_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name,
                    normalize_game_name(clean_name),
                    resolved_lang,
                    sampled.media_type,
                    path.name,
                    str(path.resolve()),
                    sampled.duration_sec,
                    len(sampled.frames),
                    created_at,
                ),
            )
            source_id = int(cur.lastrowid)

            frame_rows = []
            for idx, f in enumerate(sampled.frames):
                thumb = self._save_thumb(source_id, idx, f.image_bgr)
                vec_bytes = descs[idx].astype(np.float16).tobytes()
                frame_rows.append((source_id, idx, f.timestamp_sec, vec_bytes, thumb))
            conn.executemany(
                "INSERT INTO frames (source_id, frame_idx, timestamp_sec, grid_vec, thumb_path) VALUES (?, ?, ?, ?, ?)",
                frame_rows,
            )

            if num_sets:
                conn.executemany(
                    "INSERT INTO numeric_sets (source_id, timestamp_sec, values_json) VALUES (?, ?, ?)",
                    [(source_id, ns.timestamp_sec, json.dumps(ns.values)) for ns in num_sets],
                )

            if text_blocks:
                conn.executemany(
                    "INSERT INTO text_entries (source_id, timestamp_sec, language, raw_text, norm_text) VALUES (?, ?, ?, ?, ?)",
                    [
                        (source_id, tb.timestamp_sec, detect_language(tb.raw_text), tb.raw_text, tb.normalized_text)
                        for tb in text_blocks
                    ],
                )

        notify(1.0, f"入库完成：{clean_name}（{len(sampled.frames)} 帧，语言：{LANG_LABELS.get(resolved_lang, resolved_lang)}）")
        return {
            "source_id": source_id,
            "game_name": clean_name,
            "language": resolved_lang,
            "media_type": sampled.media_type,
            "frame_count": len(sampled.frames),
            "numeric_sets_count": len(num_sets),
            "text_entries_count": len(text_blocks),
            "cropped_viewport": sampled.cropped_viewport,
        }

    def ingest_structured_fingerprints(
        self,
        game_name: str,
        source_path: str | Path,
        numeric_sets: list[tuple[float, list[float]]] | None = None,
        text_entries: list[tuple[float, str]] | list[tuple[float, str, str]] | None = None,
        media_type: str = "re_import",
        language: str = "auto",
        file_name: str | None = None,
    ) -> dict[str, Any]:
        """
        Ingest pre-extracted numeric sets and continuous text entries (e.g. from reverse-engineering
        tool converters or text scanners) into the same SQLite tables used by video/image ingestion.
        """
        path = Path(source_path)
        clean_name = (game_name or path.stem).strip()
        display_file_name = (file_name or path.name).strip() or clean_name

        clean_nums: list[tuple[float, list[float]]] = []
        seen_num_sigs: set[tuple[float, ...]] = set()
        for seg_ref, vals in (numeric_sets or []):
            floats = [float(v) for v in vals]
            if is_trivial_sequence(floats):
                continue
            sig = tuple(round(v, 4) for v in sorted(floats))
            if sig in seen_num_sigs:
                continue
            seen_num_sigs.add(sig)
            clean_nums.append((float(seg_ref), floats))

        clean_texts: list[tuple[float, str, str]] = []
        seen_norms: set[str] = set()
        for item in (text_entries or []):
            if len(item) >= 3:
                seg_ref, raw_text, norm_text = float(item[0]), str(item[1]).strip(), str(item[2]).strip()
            else:
                seg_ref, raw_text = float(item[0]), str(item[1]).strip()
                norm_text = normalize_text(raw_text)
            if not raw_text or not is_meaningful_game_text(raw_text):
                continue
            if not norm_text:
                norm_text = normalize_text(raw_text)
            if norm_text in seen_norms:
                continue
            seen_norms.add(norm_text)
            clean_texts.append((seg_ref, raw_text, norm_text))

        resolved_lang = language
        if not resolved_lang or resolved_lang == "auto":
            resolved_lang = detect_language_from_samples(clean_name, [t[1] for t in clean_texts])

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sources (game_name, game_name_norm, language, media_type, file_name, file_path, duration_sec, frame_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name,
                    normalize_game_name(clean_name),
                    resolved_lang,
                    media_type,
                    display_file_name,
                    str(path.resolve()) if path.exists() else str(path),
                    0.0,
                    0,
                    created_at,
                ),
            )
            source_id = int(cur.lastrowid)

            if clean_nums:
                conn.executemany(
                    "INSERT INTO numeric_sets (source_id, timestamp_sec, values_json) VALUES (?, ?, ?)",
                    [(source_id, seg_ref, json.dumps(vals)) for seg_ref, vals in clean_nums],
                )
            if clean_texts:
                conn.executemany(
                    "INSERT INTO text_entries (source_id, timestamp_sec, language, raw_text, norm_text) VALUES (?, ?, ?, ?, ?)",
                    [
                        (source_id, seg_ref, detect_language(raw_text), raw_text, norm_text)
                        for seg_ref, raw_text, norm_text in clean_texts
                    ],
                )
            conn.commit()

        return {
            "source_id": source_id,
            "game_name": clean_name,
            "language": resolved_lang,
            "media_type": media_type,
            "frame_count": 0,
            "numeric_sets_count": len(clean_nums),
            "text_entries_count": len(clean_texts),
            "cropped_viewport": False,
        }

    def search_structured_fingerprints(
        self,
        query_name: str,
        numeric_sets: list[tuple[float, list[float]]] | None = None,
        text_entries: list[tuple[float, str]] | list[tuple[float, str, str]] | None = None,
        query_game_name: str = "",
        query_language: str = "auto",
        media_type: str = "re_import",
        thresholds: SearchThresholds | None = None,
    ) -> dict[str, Any]:
        """
        Match pre-extracted numeric sets and continuous text entries against ALL sources in the
        local SQLite library (both video-analyzed sources and RE/text-imported sources).
        """
        t0 = time.perf_counter()
        th = thresholds or SearchThresholds()

        query_num_sets: list[NumericSet] = []
        for idx, (seg_ref, vals) in enumerate(numeric_sets or []):
            floats = [float(v) for v in vals]
            if not is_trivial_sequence(floats):
                query_num_sets.append(
                    NumericSet(
                        frame_idx=idx,
                        timestamp_sec=float(seg_ref),
                        values=floats,
                        raw_tokens=[str(v) for v in floats],
                        region_box=(0.0, 0.0, 1.0, 1.0),
                    )
                )

        query_text_blocks: list[TextBlock] = []
        for idx, item in enumerate(text_entries or []):
            if len(item) >= 3:
                seg_ref, raw_text, norm_text = float(item[0]), str(item[1]).strip(), str(item[2]).strip()
            else:
                seg_ref, raw_text = float(item[0]), str(item[1]).strip()
                norm_text = normalize_text(raw_text)
            if raw_text and is_meaningful_game_text(raw_text):
                query_text_blocks.append(
                    TextBlock(
                        frame_idx=idx,
                        timestamp_sec=seg_ref,
                        raw_text=raw_text,
                        normalized_text=norm_text or normalize_text(raw_text),
                    )
                )

        resolved_lang = query_language
        if not resolved_lang or resolved_lang == "auto":
            resolved_lang = detect_language_from_samples(query_game_name or query_name, [tb.raw_text for tb in query_text_blocks])

        with self._connect() as conn:
            sources_map = {
                int(r["id"]): dict(r)
                for r in conn.execute("SELECT * FROM sources").fetchall()
            }
            lib_frame_count = int(conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0])
            lib_num_rows = conn.execute("SELECT source_id, timestamp_sec, values_json FROM numeric_sets").fetchall()
            lib_text_rows = conn.execute(
                "SELECT id, source_id, timestamp_sec, language, raw_text, norm_text FROM text_entries"
            ).fetchall()

        num_hits_by_source: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if query_num_sets and lib_num_rows:
            for qns in query_num_sets:
                for lnr in lib_num_rows:
                    lvals = json.loads(lnr["values_json"])
                    res = compare_numeric_pair(qns.values, lvals)
                    if res is None:
                        continue
                    _r, _rho, _m, _c, label, score = res
                    if score >= th.numeric_min_score:
                        sid = int(lnr["source_id"])
                        num_hits_by_source[sid].append(
                            {
                                "query_ts": qns.timestamp_sec,
                                "lib_ts": float(lnr["timestamp_sec"]),
                                "relation_label": label,
                                "values_query": [round(v, 2) for v in sorted(qns.values)],
                                "values_lib": [round(v, 2) for v in sorted(lvals)],
                                "score": score,
                            }
                        )

        text_hits_by_source: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if query_text_blocks and lib_text_rows:
            lib_blocks = [
                TextBlock(
                    frame_idx=int(r["source_id"]),
                    timestamp_sec=float(r["timestamp_sec"]),
                    raw_text=str(r["raw_text"]),
                    normalized_text=str(r["norm_text"]),
                )
                for r in lib_text_rows
                if resolved_lang in {"unknown", "mixed"}
                or str(r["language"]) in {resolved_lang, "unknown", "mixed"}
            ]
            t_matches = match_text_blocks_fast(query_text_blocks, lib_blocks, min_score=th.text_min_score, top_k=60)
            for tm in t_matches:
                sid = tm.frame_idx_b
                text_hits_by_source[sid].append(asdict(tm))

        query_norm_name = normalize_game_name(query_game_name)
        all_touched_sids = set(num_hits_by_source.keys()) | set(text_hits_by_source.keys())

        suspect_reports: list[dict[str, Any]] = []
        same_game_sources: list[dict[str, Any]] = []
        other_matches: list[dict[str, Any]] = []

        for sid in all_touched_sids:
            src = sources_map.get(sid)
            if not src:
                continue
            nhits = sorted(num_hits_by_source.get(sid, []), key=lambda x: x["score"], reverse=True)[:12]
            thits = sorted(text_hits_by_source.get(sid, []), key=lambda x: x["combined_score"], reverse=True)[:12]

            is_same_game = bool(query_norm_name and query_norm_name == src["game_name_norm"])
            is_suspect = (not is_same_game) and (len(nhits) >= 1 or len(thits) >= 1)

            entry = {
                "source_id": sid,
                "game_name": src["game_name"],
                "language": src["language"],
                "file_name": src["file_name"],
                "file_path": src["file_path"],
                "relation": "same_game" if is_same_game else ("suspect" if is_suspect else "weak_hit"),
                "visual_hit_count": 0,
                "visual_hit_ratio": 0.0,
                "max_visual_sim": 0.0,
                "avg_visual_sim": 0.0,
                "numeric_hit_count": len(nhits),
                "text_hit_count": len(thits),
                "preview_pairs": [],
                "numeric_hits": nhits,
                "text_hits": thits,
            }

            if is_same_game:
                same_game_sources.append(entry)
            elif is_suspect:
                suspect_reports.append(entry)
            else:
                other_matches.append(entry)

        suspect_reports.sort(key=lambda s: (s["numeric_hit_count"] + s["text_hit_count"], s["numeric_hit_count"]), reverse=True)
        same_game_sources.sort(key=lambda s: (s["numeric_hit_count"] + s["text_hit_count"]), reverse=True)

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "meta": {
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": elapsed,
                "backend": "CPU (structured)",
                "library_sources_total": len(sources_map),
                "library_frames_total": lib_frame_count,
            },
            "query": {
                "file_name": query_name,
                "game_name": query_game_name,
                "language": resolved_lang,
                "media_type": media_type,
                "sampled_frames": 0,
                "cropped_viewport": False,
            },
            "thresholds": asdict(th),
            "suspect_reports": suspect_reports,
            "same_game_sources": same_game_sources,
            "other_matches": other_matches,
        }

    def search_media(
        self,
        media_path: str | Path,
        query_game_name: str = "",
        query_language: str = "auto",
        thresholds: SearchThresholds | None = None,
        device: str = "auto",
        sample_interval_sec: float = 1.5,
        max_frames: int = 80,
        enable_ocr: bool = True,
        auto_crop_window: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> dict[str, Any]:
        """
        Process a query video/image and match against the local SQLite library.
        Aggregates high-similarity hits by source and raises Suspect Reports when a source
        exceeds `thresholds.suspect_min_hits` (excluding same-game matches).
        """
        t0 = time.perf_counter()
        th = thresholds or SearchThresholds()
        backend = resolve_backend(device)
        path = Path(media_path)

        def notify(p: float, msg: str) -> None:
            if progress_cb:
                progress_cb(round(min(1.0, max(0.0, p)), 3), msg)

        notify(0.06, "解析查询素材并执行窗口脱壳检测...")
        sampled = sample_media(
            path,
            sample_interval_sec=sample_interval_sec,
            max_frames=max_frames,
            auto_crop_window=auto_crop_window,
            progress_cb=lambda p, m: notify(0.06 + p * 0.24, m),
        )
        if not sampled.frames:
            raise RuntimeError("未能从查询素材中提取有效帧。")

        notify(0.35, "提取查询素材视觉分布特征...")
        query_descs = extract_descriptors_batch(sampled.frames)

        # Load library frame matrix
        notify(0.45, "加载本地指纹库并执行矩阵检索...")
        with self._connect() as conn:
            sources_map = {
                int(r["id"]): dict(r)
                for r in conn.execute("SELECT * FROM sources").fetchall()
            }
            lib_frame_rows = conn.execute(
                "SELECT id, source_id, frame_idx, timestamp_sec, grid_vec, thumb_path FROM frames"
            ).fetchall()
            lib_num_rows = conn.execute("SELECT source_id, timestamp_sec, values_json FROM numeric_sets").fetchall()
            lib_text_rows = conn.execute(
                "SELECT id, source_id, timestamp_sec, language, raw_text, norm_text FROM text_entries"
            ).fetchall()

        query_num_sets: list[NumericSet] = []
        query_text_blocks: list[TextBlock] = []
        if enable_ocr and is_ocr_available():
            ocr_indices, _ = _select_dedup_ocr_indices(query_descs, [], budget=12, dedup_thresh=0.94)
            total_ocr = max(1, len(ocr_indices))
            for k, idx in enumerate(ocr_indices, start=1):
                f = sampled.frames[idx]
                items = run_ocr(f.image_bgr)
                panels = detect_ui_panels(f.image_bgr)
                query_num_sets.extend(extract_numeric_sets(items, idx, f.timestamp_sec, panels=panels))
                query_text_blocks.extend(build_text_blocks(items, idx, f.timestamp_sec, panels=panels))
                notify(0.50 + 0.25 * (k / total_ocr), f"查询素材 OCR 提取 ({k}/{total_ocr})")

        resolved_lang = query_language
        if not resolved_lang or resolved_lang == "auto":
            resolved_lang = detect_language_from_samples(query_game_name, [tb.raw_text for tb in query_text_blocks])

        # Visual 1-to-N matching
        notify(0.80, "执行 1 对 N 视觉分布、数值与文案聚合比对...")
        hits_by_source: dict[int, list[dict[str, Any]]] = defaultdict(list)

        if lib_frame_rows:
            lib_vecs = np.stack(
                [np.frombuffer(r["grid_vec"], dtype=np.float16).astype(np.float32) for r in lib_frame_rows],
                axis=0,
            )
            sim_mat = cosine_similarity_matrix(query_descs, lib_vecs, backend)  # (Nq, Nlib)

            # For each query frame, find best hit per source exceeding visual_threshold
            for qi in range(len(sampled.frames)):
                row_sims = sim_mat[qi]
                best_per_src: dict[int, tuple[float, int]] = {}
                above = np.where(row_sims >= th.visual_threshold)[0]
                for li in above:
                    sim_val = float(row_sims[li])
                    sid = int(lib_frame_rows[li]["source_id"])
                    if sid not in best_per_src or sim_val > best_per_src[sid][0]:
                        best_per_src[sid] = (sim_val, int(li))

                for sid, (sim_val, li) in best_per_src.items():
                    lr = lib_frame_rows[li]
                    hits_by_source[sid].append(
                        {
                            "query_frame_idx": qi,
                            "query_ts": sampled.frames[qi].timestamp_sec,
                            "lib_frame_idx": int(lr["frame_idx"]),
                            "lib_ts": float(lr["timestamp_sec"]),
                            "similarity": round(sim_val, 4),
                            "lib_thumb_path": str(lr["thumb_path"]),
                        }
                    )

        # Numeric 1-to-N matching
        num_hits_by_source: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if query_num_sets and lib_num_rows:
            for qns in query_num_sets:
                for lnr in lib_num_rows:
                    lvals = json.loads(lnr["values_json"])
                    res = compare_numeric_pair(qns.values, lvals)
                    if res is None:
                        continue
                    r_val, rho_val, m, c, label, score = res
                    if score >= th.numeric_min_score:
                        sid = int(lnr["source_id"])
                        num_hits_by_source[sid].append(
                            {
                                "query_ts": qns.timestamp_sec,
                                "lib_ts": float(lnr["timestamp_sec"]),
                                "relation_label": label,
                                "values_query": [round(v, 2) for v in sorted(qns.values)],
                                "values_lib": [round(v, 2) for v in sorted(lvals)],
                                "score": score,
                            }
                        )

        # Text 1-to-N matching (language-aware: compare same language or mixed)
        text_hits_by_source: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if query_text_blocks and lib_text_rows:
            lib_blocks = [
                TextBlock(
                    frame_idx=int(r["source_id"]),  # carry source_id in frame_idx for grouping
                    timestamp_sec=float(r["timestamp_sec"]),
                    raw_text=str(r["raw_text"]),
                    normalized_text=str(r["norm_text"]),
                )
                for r in lib_text_rows
                if resolved_lang in {"unknown", "mixed"}
                or str(r["language"]) in {resolved_lang, "unknown", "mixed"}
            ]
            t_matches = match_text_blocks_fast(query_text_blocks, lib_blocks, min_score=th.text_min_score, top_k=60)
            for tm in t_matches:
                sid = tm.frame_idx_b
                text_hits_by_source[sid].append(asdict(tm))

        # Aggregate per source and classify: same_game vs suspect vs low_hit
        query_norm_name = normalize_game_name(query_game_name)
        all_touched_sids = set(hits_by_source.keys()) | set(num_hits_by_source.keys()) | set(text_hits_by_source.keys())

        suspect_reports: list[dict[str, Any]] = []
        same_game_sources: list[dict[str, Any]] = []
        other_matches: list[dict[str, Any]] = []

        for sid in all_touched_sids:
            src = sources_map.get(sid)
            if not src:
                continue
            vhits = sorted(hits_by_source.get(sid, []), key=lambda x: x["similarity"], reverse=True)
            nhits = num_hits_by_source.get(sid, [])[:8]
            thits = text_hits_by_source.get(sid, [])[:8]

            max_sim = vhits[0]["similarity"] if vhits else 0.0
            avg_sim = round(float(np.mean([h["similarity"] for h in vhits])), 4) if vhits else 0.0
            hit_ratio = round(len(vhits) / max(1, len(sampled.frames)), 4)

            is_non_visual_source = int(src["frame_count"]) == 0

            # Same-game rule: exact same normalized game name AND high visual similarity
            # (or numeric/text corroboration when the library source has no visual frames)
            is_same_game = bool(
                query_norm_name
                and query_norm_name == src["game_name_norm"]
                and (
                    max_sim >= th.same_game_threshold
                    or (is_non_visual_source and (len(nhits) >= 1 or len(thits) >= 1))
                )
            )

            # Suspect rule: enough frames hit the same source (or visual + numeric/text corroboration,
            # or direct numeric/text hit against a non-visual RE/text source in the library)
            effective_min_hits = 1 if sampled.media_type == "image" else th.suspect_min_hits
            is_suspect = (not is_same_game) and (
                len(vhits) >= effective_min_hits
                or (len(vhits) >= 1 and (len(nhits) >= 1 or len(thits) >= 1))
                or (is_non_visual_source and (len(nhits) >= 1 or len(thits) >= 1))
            )

            # Attach inline preview images for top 5 visual hits
            preview_pairs: list[dict[str, Any]] = []
            for h in vhits[:5]:
                q_img = sampled.frames[h["query_frame_idx"]].image_bgr
                lib_thumb = Path(h["lib_thumb_path"])
                lib_uri = ""
                if lib_thumb.exists():
                    raw_t = np.fromfile(str(lib_thumb), dtype=np.uint8)
                    dec = cv2.imdecode(raw_t, cv2.IMREAD_COLOR)
                    if dec is not None:
                        lib_uri = encode_image_data_uri(dec, quality=78)
                preview_pairs.append(
                    {
                        **h,
                        "query_image_uri": encode_image_data_uri(q_img, quality=75),
                        "lib_image_uri": lib_uri,
                    }
                )

            entry = {
                "source_id": sid,
                "game_name": src["game_name"],
                "language": src["language"],
                "file_name": src["file_name"],
                "file_path": src["file_path"],
                "relation": "same_game" if is_same_game else ("suspect" if is_suspect else "weak_hit"),
                "visual_hit_count": len(vhits),
                "visual_hit_ratio": hit_ratio,
                "max_visual_sim": max_sim,
                "avg_visual_sim": avg_sim,
                "numeric_hit_count": len(nhits),
                "text_hit_count": len(thits),
                "preview_pairs": preview_pairs,
                "numeric_hits": nhits,
                "text_hits": thits,
            }

            if is_same_game:
                same_game_sources.append(entry)
            elif is_suspect:
                suspect_reports.append(entry)
            else:
                other_matches.append(entry)

        suspect_reports.sort(
            key=lambda s: (s["visual_hit_count"], s["numeric_hit_count"] + s["text_hit_count"], s["max_visual_sim"]),
            reverse=True,
        )
        same_game_sources.sort(key=lambda s: s["max_visual_sim"], reverse=True)
        other_matches.sort(key=lambda s: s["max_visual_sim"], reverse=True)

        elapsed = round(time.perf_counter() - t0, 2)
        notify(1.0, f"库内检索完成：生成 {len(suspect_reports)} 份嫌疑报告，识别 {len(same_game_sources)} 处同游戏（{elapsed}s）")

        return {
            "meta": {
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_sec": elapsed,
                "backend": backend.device_name,
                "library_sources_total": len(sources_map),
                "library_frames_total": len(lib_frame_rows),
            },
            "query": {
                "file_name": path.name,
                "game_name": query_game_name,
                "language": resolved_lang,
                "media_type": sampled.media_type,
                "sampled_frames": len(sampled.frames),
                "cropped_viewport": sampled.cropped_viewport,
            },
            "thresholds": asdict(th),
            "suspect_reports": suspect_reports,
            "same_game_sources": same_game_sources,
            "other_matches": other_matches,
        }


def export_library_search_report(search_result: dict[str, Any], output_dir: str | Path) -> dict[str, str]:
    """Export 1-to-N library search & suspect reports as standalone HTML + JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # JSON without base64 blobs
    lite = json.loads(json.dumps(search_result, ensure_ascii=False))
    for bucket in ("suspect_reports", "same_game_sources", "other_matches"):
        for item in lite.get(bucket, []):
            for pp in item.get("preview_pairs", []):
                pp.pop("query_image_uri", None)
                pp.pop("lib_image_uri", None)
    json_path = out / "library_suspect_report.json"
    json_path.write_text(json.dumps(lite, ensure_ascii=False, indent=2), encoding="utf-8")

    # Standalone HTML report
    q = search_result["query"]
    th = search_result["thresholds"]
    cards: list[str] = []

    def _render_section(title: str, items: list[dict[str, Any]], badge_color: str, badge_label: str) -> str:
        if not items:
            return ""
        parts = [f"<h2>{title} ({len(items)})</h2>"]
        for it in items:
            imgs_html = "".join(
                f"""
                <div class="pair-grid">
                  <div><img src="{pp['query_image_uri']}" /><div class="cap">查询帧 {pp['query_ts']}s</div></div>
                  <div><img src="{pp['lib_image_uri']}" /><div class="cap">库内帧 {pp['lib_ts']}s | 相似 {round(pp['similarity']*100,1)}%</div></div>
                </div>
                """
                for pp in it.get("preview_pairs", [])[:3]
                if pp.get("query_image_uri") and pp.get("lib_image_uri")
            )
            num_html = "".join(
                f"<div class='clue'>数值：{html_lib.escape(nh['relation_label'])} | A:{nh['values_query']} vs B:{nh['values_lib']}</div>"
                for nh in it.get("numeric_hits", [])[:4]
            )
            txt_html = "".join(
                f"<div class='clue'>文案 ({round(thit['combined_score']*100,1)}%): {thit.get('highlight_html_a') or html_lib.escape(thit['text_a'])}</div>"
                for thit in it.get("text_hits", [])[:4]
            )
            parts.append(
                f"""
                <article class="card">
                  <div class="card-head">
                    <span class="badge" style="border-color:{badge_color};color:{badge_color};">{badge_label}</span>
                    <strong>{html_lib.escape(it['game_name'])}</strong>
                    <span class="muted">({html_lib.escape(it['file_name'])} | {it['language']})</span>
                  </div>
                  <div class="stats">命中帧数：{it['visual_hit_count']} | 最高相似：{round(it['max_visual_sim']*100,1)}% | 平均相似：{round(it['avg_visual_sim']*100,1)}% | 数值命中：{it['numeric_hit_count']} | 文案命中：{it['text_hit_count']}</div>
                  {imgs_html}
                  {num_html}
                  {txt_html}
                </article>
                """
            )
        return "\n".join(parts)

    cards.append(_render_section("嫌疑报告（跨作品高频命中）", search_result["suspect_reports"], "#E5A93C", "嫌疑报告"))
    cards.append(_render_section("已识别为同一游戏（同名 + 高视觉相似）", search_result["same_game_sources"], "#4E8DF5", "同一游戏"))
    cards.append(_render_section("零散低频命中（未达嫌疑阈值）", search_result["other_matches"], "#9BA1AE", "低频命中"))

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>FrameTrace 本地库匹配嫌疑报告</title>
  <style>
    body {{ margin:0; padding:24px; background:#1E2024; color:#E6E8EC; font-family:"Segoe UI","Microsoft YaHei",sans-serif; font-size:14px; line-height:1.5; }}
    .wrap {{ max-width:1020px; margin:0 auto; }}
    header {{ border-bottom:1px solid #383C45; padding-bottom:12px; margin-bottom:18px; }}
    h1 {{ margin:0 0 6px 0; font-size:20px; }}
    h2 {{ font-size:16px; margin:20px 0 10px 0; }}
    .muted {{ color:#9BA1AE; font-size:12px; font-family:Consolas,monospace; }}
    .card {{ background:#26292F; border:1px solid #383C45; padding:14px; margin-bottom:14px; }}
    .card-head {{ display:flex; gap:10px; align-items:center; margin-bottom:6px; }}
    .badge {{ border:1px solid; padding:1px 6px; font-size:11px; font-family:Consolas,monospace; }}
    .stats {{ font-family:Consolas,monospace; font-size:12px; color:#9BA1AE; margin-bottom:10px; }}
    .pair-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px; }}
    .pair-grid img {{ width:100%; display:block; border:1px solid #383C45; }}
    .cap {{ font-size:11px; color:#9BA1AE; font-family:Consolas,monospace; margin-top:3px; }}
    .clue {{ background:#191B1F; border-left:2px solid #E5A93C; padding:6px 8px; margin:5px 0; font-size:12px; }}
    mark.hl {{ background:rgba(229,169,60,0.34); color:#FFF7E6; padding:0 2px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>FrameTrace · 本地指纹库匹配与嫌疑报告</h1>
      <div class="muted">查询素材: {html_lib.escape(q['file_name'])} | 输入游戏名: {html_lib.escape(q['game_name'] or '未填写')} | 识别语言: {q['language']} | 阈值: 相似度 ≥ {th['visual_threshold']} / 嫌疑命中 ≥ {th['suspect_min_hits']} 帧</div>
    </header>
    {''.join(cards) or '<p class="muted">本地库中未发现超过阈值的相似来源。</p>'}
  </div>
</body>
</html>"""
    html_path = out / "library_suspect_report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "output_dir": str(out.resolve()),
        "report_html": str(html_path.resolve()),
        "report_json": str(json_path.resolve()),
    }
