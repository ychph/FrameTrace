"""Zero-dependency local HTTP server for the FrameTrace Optical Light-Table."""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import tempfile
import threading
import traceback
from typing import Any
from urllib.parse import parse_qs, urlparse
import uuid

from .demo_gen import generate_demo_pair
from .device import resolve_backend
from .pipeline import AnalysisConfig, analyze_videos
from .report import render_standalone_html

_WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"
_RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


@dataclass
class AnalysisJob:
    job_id: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    message: str = "等待开始"
    result: dict[str, Any] | None = None
    error: str | None = None
    work_dir: Path = field(default_factory=lambda: _RUNS_DIR)


_JOBS: dict[str, AnalysisJob] = {}
_JOBS_LOCK = threading.Lock()


def _parse_multipart_files(content_type: str, body: bytes, target_dir: Path) -> tuple[dict[str, Path], dict[str, str]]:
    """Minimal stdlib multipart/form-data parser (Python 3.11+ safe, no deprecated cgi module)."""
    boundary_token = "boundary="
    if boundary_token not in content_type:
        raise ValueError("Missing multipart boundary in Content-Type")
    boundary_str = content_type.split(boundary_token, 1)[1].strip().strip('"')
    boundary = ("--" + boundary_str).encode("latin-1")

    files: dict[str, Path] = {}
    fields: dict[str, str] = {}

    parts = body.split(boundary)
    for part in parts[1:]:
        if part.startswith(b"--") or not part.strip():
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]

        header_end = part.find(b"\r\n\r\n")
        if header_end < 0:
            continue
        raw_headers = part[:header_end].decode("utf-8", errors="replace")
        payload = part[header_end + 4 :]

        disp_line = ""
        for line in raw_headers.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp_line = line
                break
        if not disp_line:
            continue

        name = ""
        filename = ""
        for segment in disp_line.split(";"):
            seg = segment.strip()
            if seg.startswith("name="):
                name = seg.split("=", 1)[1].strip('"')
            elif seg.startswith("filename="):
                filename = seg.split("=", 1)[1].strip('"')

        if not name:
            continue

        if filename:
            safe_name = Path(filename).name or f"{name}.mp4"
            out_path = target_dir / f"{name}_{safe_name}"
            out_path.write_bytes(payload)
            files[name] = out_path
        else:
            fields[name] = payload.decode("utf-8", errors="replace").strip()

    return files, fields


def _run_job_thread(job: AnalysisJob, path_a: Path, path_b: Path, cfg: AnalysisConfig) -> None:
    try:
        with _JOBS_LOCK:
            job.status = "running"
            job.progress = 0.02
            job.message = "正在启动三通道分析..."

        def on_progress(pct: float, msg: str) -> None:
            with _JOBS_LOCK:
                job.progress = pct
                job.message = msg

        report = analyze_videos(path_a, path_b, config=cfg, progress_cb=on_progress)
        with _JOBS_LOCK:
            job.result = report
            job.status = "done"
            job.progress = 1.0
            job.message = f"完成，共提取 {report['overview']['total_findings']} 处可疑点"
    except Exception as exc:  # pragma: no cover
        with _JOBS_LOCK:
            job.status = "error"
            job.error = f"{exc}\n{traceback.format_exc()}"
            job.message = f"分析失败：{exc}"


class FrameTraceHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the Light-Table SPA and analysis API."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        # Keep console output clean
        return

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str, status: int = HTTPStatus.OK, download_name: str | None = None) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        if route in {"/", "/index.html"}:
            self._send_html(_WEB_INDEX.read_text(encoding="utf-8"))
            return

        if route == "/api/health":
            backend = resolve_backend("auto")
            self._send_json(
                {
                    "ok": True,
                    "backend": {
                        "active": backend.active,
                        "device_name": backend.device_name,
                        "cuda_available": backend.cuda_available,
                        "note": backend.note,
                    },
                }
            )
            return

        if route.startswith("/api/jobs/"):
            parts = [p for p in route.split("/") if p]
            if len(parts) == 3:
                job_id = parts[2]
                with _JOBS_LOCK:
                    job = _JOBS.get(job_id)
                    if not job:
                        self._send_json({"error": "未找到任务"}, status=HTTPStatus.NOT_FOUND)
                        return
                    payload: dict[str, Any] = {
                        "job_id": job.job_id,
                        "status": job.status,
                        "progress": job.progress,
                        "message": job.message,
                        "error": job.error,
                    }
                    if job.status == "done" and job.result is not None:
                        payload["result"] = job.result
                self._send_json(payload)
                return

            if len(parts) == 4 and parts[3] == "export":
                job_id = parts[2]
                with _JOBS_LOCK:
                    job = _JOBS.get(job_id)
                    result = job.result if (job and job.status == "done") else None
                if result is None:
                    self._send_json({"error": "报告尚未生成"}, status=HTTPStatus.NOT_FOUND)
                    return
                html = render_standalone_html(result)
                self._send_html(html, download_name=f"frametrace-report-{job_id[:8]}.html")
                return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/demo":
            query = parse_qs(parsed.query)
            device = (query.get("device", ["auto"])[0] or "auto").strip()
            job_id = uuid.uuid4().hex
            work_dir = _RUNS_DIR / job_id
            work_dir.mkdir(parents=True, exist_ok=True)
            path_a, path_b = generate_demo_pair(work_dir)
            cfg = AnalysisConfig(device=device, sample_interval_sec=0.8, max_frames=40, ocr_max_frames_per_video=8)
            job = AnalysisJob(job_id=job_id, work_dir=work_dir)
            with _JOBS_LOCK:
                _JOBS[job_id] = job
            threading.Thread(target=_run_job_thread, args=(job, path_a, path_b, cfg), daemon=True).start()
            self._send_json({"job_id": job_id, "status": "queued"})
            return

        if route == "/api/analyze":
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                self._send_json({"error": "请求体为空"}, status=HTTPStatus.BAD_REQUEST)
                return
            content_type = self.headers.get("Content-Type", "")
            body = self.rfile.read(length)

            job_id = uuid.uuid4().hex
            work_dir = _RUNS_DIR / job_id
            work_dir.mkdir(parents=True, exist_ok=True)
            try:
                files, fields = _parse_multipart_files(content_type, body, work_dir)
            except Exception as exc:
                shutil.rmtree(work_dir, ignore_errors=True)
                self._send_json({"error": f"上传解析失败：{exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if "video_a" not in files or "video_b" not in files:
                shutil.rmtree(work_dir, ignore_errors=True)
                self._send_json({"error": "请同时上传参考视频 A 和待比对视频 B"}, status=HTTPStatus.BAD_REQUEST)
                return

            device = fields.get("device", "auto") or "auto"
            enable_ocr = fields.get("enable_ocr", "true").lower() != "false"
            try:
                interval = max(0.5, min(5.0, float(fields.get("sample_interval", "1.5"))))
            except ValueError:
                interval = 1.5

            cfg = AnalysisConfig(
                device=device,
                sample_interval_sec=interval,
                enable_ocr=enable_ocr,
            )
            job = AnalysisJob(job_id=job_id, work_dir=work_dir)
            with _JOBS_LOCK:
                _JOBS[job_id] = job
            threading.Thread(
                target=_run_job_thread,
                args=(job, files["video_a"], files["video_b"], cfg),
                daemon=True,
            ).start()
            self._send_json({"job_id": job_id, "status": "queued"})
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def run_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create and return the local FrameTrace HTTP server."""
    _RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer((host, port), FrameTraceHandler)
