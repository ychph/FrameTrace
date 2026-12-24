"""FrameTrace launcher — defaults to native desktop app, with --cli and --web modes."""

from __future__ import annotations

import argparse
from pathlib import Path
import threading
import webbrowser

from frametrace.pipeline import AnalysisConfig, analyze_videos
from frametrace.server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="FrameTrace 游戏视频/图片对照检片台")
    parser.add_argument("--cli", nargs=2, metavar=("MEDIA_A", "MEDIA_B"), help="命令行模式：直接比对两个视频或图片并输出到目录")
    parser.add_argument("--out-dir", default="output/cli_run", help="输出目录（保存离线 HTML 报告、JSON 摘要与证据截图）")
    parser.add_argument("--web", action="store_true", help="启动本地浏览器版光学检片台")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="计算设备路径（auto / cuda / cpu）")
    parser.add_argument("--interval", type=float, default=1.5, help="抽帧间隔（秒，默认 1.5）")
    parser.add_argument("--no-ocr", action="store_true", help="关闭 OCR（仅跑视觉分布与 UI 骨架通道）")
    parser.add_argument("--host", default="127.0.0.1", help="Web 模式监听地址")
    parser.add_argument("--port", type=int, default=8765, help="Web 模式端口")
    parser.add_argument("--no-browser", action="store_true", help="Web 模式下不自动弹出浏览器")
    args = parser.parse_args()

    if args.cli:
        media_a, media_b = Path(args.cli[0]), Path(args.cli[1])
        cfg = AnalysisConfig(
            device=args.device,
            sample_interval_sec=args.interval,
            enable_ocr=not args.no_ocr,
        )
        print(f"[FrameTrace] 开始分析：{media_a.name} vs {media_b.name} (device={args.device})")
        report = analyze_videos(
            media_a,
            media_b,
            config=cfg,
            progress_cb=lambda p, m: print(f"  [{int(p * 100):3d}%] {m}"),
            output_dir=args.out_dir,
        )
        exports = report.get("exports", {})
        print(f"[FrameTrace] 完成！共提取 {report['overview']['total_findings']} 处可疑点。")
        print(f"[FrameTrace] 输出目录：{exports.get('output_dir', args.out_dir)}")
        print(f"[FrameTrace] 离线检片报告：{exports.get('report_html', '')}")
        return

    if args.web:
        server = run_server(host=args.host, port=args.port)
        url = f"http://{args.host}:{args.port}"
        print(f"[FrameTrace] Web 光学检片台已启动：{url}")
        if not args.no_browser:
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[FrameTrace] 正在关闭服务...")
        finally:
            server.server_close()
        return

    # Default: launch native PyQt5 desktop software
    from frametrace.desktop_app import launch_desktop_app

    raise SystemExit(launch_desktop_app())


if __name__ == "__main__":
    main()
