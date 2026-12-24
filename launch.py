"""FrameTrace launcher — defaults to native desktop app, with --cli and --web modes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import threading
import webbrowser

from frametrace.pipeline import AnalysisConfig, analyze_videos
from frametrace.server import run_server
from frametrace.text_compare import match_text_blocks_fast
from frametrace.text_scanner import entries_to_text_blocks, export_text_scan_report, scan_game_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="FrameTrace 游戏视频/图片对照检片台")
    parser.add_argument("--cli", nargs=2, metavar=("MEDIA_A", "MEDIA_B"), help="命令行模式：直接比对两个视频或图片并输出到目录")
    parser.add_argument("--scan-text", nargs=2, metavar=("DIR_A", "DIR_B"), help="明文文本寻找器：扫描两个游戏目录/文件中的非加密文本并查重")
    parser.add_argument("--include-binary", action="store_true", help="明文扫描时额外提取未压缩二进制文件中的可读文本")
    parser.add_argument("--out-dir", default="output/cli_run", help="输出目录（保存离线 HTML 报告、JSON 摘要与证据截图）")
    parser.add_argument("--web", action="store_true", help="启动本地浏览器版光学检片台")
    parser.add_argument("--lang", choices=["zh", "en"], default=None, help="桌面界面语言（zh / en，默认记住上次选择）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="计算设备路径（auto / cuda / cpu）")
    parser.add_argument("--interval", type=float, default=1.5, help="抽帧间隔（秒，默认 1.5）")
    parser.add_argument("--no-ocr", action="store_true", help="关闭 OCR（仅跑视觉分布与 UI 骨架通道）")
    parser.add_argument("--host", default="127.0.0.1", help="Web 模式监听地址")
    parser.add_argument("--port", type=int, default=8765, help="Web 模式端口")
    parser.add_argument("--no-browser", action="store_true", help="Web 模式下不自动弹出浏览器")
    args = parser.parse_args()

    if args.scan_text:
        dir_a, dir_b = Path(args.scan_text[0]), Path(args.scan_text[1])
        entries_a, stats_a = scan_game_directory(dir_a, include_binary_strings=args.include_binary)
        entries_b, stats_b = scan_game_directory(dir_b, include_binary_strings=args.include_binary)
        matches = match_text_blocks_fast(
            entries_to_text_blocks(entries_a),
            entries_to_text_blocks(entries_b),
            min_score=0.50,
            top_k=80,
        )
        exports = export_text_scan_report(
            dir_a=dir_a,
            dir_b=dir_b,
            count_a=len(entries_a),
            count_b=len(entries_b),
            matches=matches,
            output_dir=args.out_dir,
            ext_stats_a=stats_a,
            ext_stats_b=stats_b,
        )
        print(f"[FrameTrace] 扫描完成：A 提取 {len(entries_a)} 条，B 提取 {len(entries_b)} 条，命中相似文本 {len(matches)} 对。")
        for m in matches[:10]:
            print(f"  [{int(m.combined_score * 100)}% | 最长重合 {m.longest_common_run} 字] {m.text_a[:50]}  <->  {m.text_b[:50]}")
        print(f"[FrameTrace] 高亮 HTML 报告：{exports['report_html']}")
        print(f"[FrameTrace] Excel CSV 表格：{exports['matches_csv']}")
        print(f"[FrameTrace] JSON 数据：{exports['report_json']}")
        return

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

    raise SystemExit(launch_desktop_app(lang=args.lang))


if __name__ == "__main__":
    main()
