"""FrameTrace launcher — local Optical Light-Table web UI & CLI mode."""

from __future__ import annotations

import argparse
from pathlib import Path
import threading
import time
import webbrowser

from frametrace.pipeline import AnalysisConfig, analyze_videos
from frametrace.report import save_standalone_report
from frametrace.server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="FrameTrace 游戏视频对照检片台")
    parser.add_argument("--cli", nargs=2, metavar=("VIDEO_A", "VIDEO_B"), help="命令行模式：直接比对两个视频并导出离线 HTML 报告")
    parser.add_argument("--out", default="frametrace_report.html", help="CLI 模式输出的离线 HTML 报告路径")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="计算设备路径（auto / cuda / cpu）")
    parser.add_argument("--interval", type=float, default=1.5, help="抽帧间隔（秒，默认 1.5）")
    parser.add_argument("--no-ocr", action="store_true", help="关闭 OCR（仅跑视觉分布与 UI 骨架通道）")
    parser.add_argument("--host", default="127.0.0.1", help="本地服务监听地址")
    parser.add_argument("--port", type=int, default=8765, help="本地服务端口")
    parser.add_argument("--no-browser", action="store_true", help="启动服务时不自动弹出浏览器")
    args = parser.parse_args()

    if args.cli:
        video_a, video_b = Path(args.cli[0]), Path(args.cli[1])
        cfg = AnalysisConfig(
            device=args.device,
            sample_interval_sec=args.interval,
            enable_ocr=not args.no_ocr,
        )
        print(f"[FrameTrace] 开始分析：{video_a.name} vs {video_b.name} (device={args.device})")
        report = analyze_videos(
            video_a,
            video_b,
            config=cfg,
            progress_cb=lambda p, m: print(f"  [{int(p * 100):3d}%] {m}"),
        )
        out_path = save_standalone_report(report, args.out)
        print(f"[FrameTrace] 完成！共提取 {report['overview']['total_findings']} 处可疑点。")
        print(f"[FrameTrace] 离线检片报告已保存至：{out_path.resolve()}")
        return

    server = run_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"[FrameTrace] 光学检片台已启动：{url}")
    print("[FrameTrace] 按 Ctrl+C 停止服务。")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[FrameTrace] 正在关闭服务...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
