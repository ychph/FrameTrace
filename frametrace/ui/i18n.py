"""Lightweight Chinese / English UI translation registry for FrameTrace."""

from __future__ import annotations

import json
from pathlib import Path

_PREFS_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "ui_prefs.json"

STRINGS: dict[str, dict[str, str]] = {
    "zh": {
        "app_title": "FrameTrace 光学检片台",
        "header_title": "FrameTrace · 光学检片台",
        "backend_prefix": "后端：{name}",
        "backend_done": "后端：{name} | 跳过重复 OCR {skipped} 帧",
        "menu_file": "文件(&F)",
        "menu_pick_a": "选择参考素材 A...",
        "menu_pick_b": "选择对照素材 B...",
        "menu_pick_out": "选择输出目录...",
        "menu_quit": "退出",
        "menu_tools": "工具(&T)",
        "menu_text_finder": "非加密明文文本寻找器...",
        "menu_lang": "语言 / Language(&L)",
        "menu_help": "帮助(&H)",
        "menu_about": "关于 FrameTrace",
        "about_title": "关于 FrameTrace",
        "about_body": (
            "FrameTrace 光学检片台\n"
            "面向游戏创作者的轻量级视频/图片对照、本地库检索与明文查重工具。\n"
            "本软件仍处于早期实验阶段，不具备法律效力，仅提供客观线索供人工参考。"
        ),
        "tab_pair": "双素材精比检片台 (1 对 1)",
        "tab_library": "本地库入库与匹配搜索 (1 对 N)",
        "lbl_media_a": "参考素材 A（蓝）",
        "ph_media_a": "拖入或选择视频 / 图片（原作品基准）",
        "lbl_media_b": "对照素材 B（黄）",
        "ph_media_b": "拖入或选择视频 / 图片（待比对目标）",
        "lbl_out_dir": "输出目录",
        "btn_pick_file": "选择文件...",
        "btn_pick_dir": "选择目录...",
        "lbl_device": "计算路径",
        "lbl_interval": "抽帧间隔",
        "interval_fine": "1.0 秒 (精细)",
        "interval_bal": "1.5 秒 (均衡)",
        "interval_fast": "2.5 秒 (快速)",
        "chk_crop": "自动脱壳（裁切游戏窗口）",
        "chk_ocr_full": "启用数值法证与文案查重 (OCR)",
        "chk_ocr_short": "启用 OCR",
        "btn_demo": "运行内置换皮样例",
        "btn_run": "开始分析",
        "status_pair_ready": "就绪（支持 视频vs视频 / 图片vs视频 / 图片vs图片）",
        "mode_overlay": "半透明骨架叠印",
        "mode_wipe": "卷帘拉杆",
        "mode_side": "并排对照",
        "btn_open_dir": "打开输出目录",
        "btn_open_html": "打开完整 HTML 报告",
        "canvas_empty": "选择或拖入两份素材（视频或图片），点击「开始分析」查看可疑点对照",
        "legend_text": "图例：蓝色线条 = 素材 A 轮廓 | 琥珀黄 = 素材 B 轮廓 | 亮白 = 直接重合边缘",
        "lbl_findings_init": "可疑点合集（运行后显示）",
        "lbl_findings_done": "可疑点 {total} 处 | 多维共振 {multi} | 静态 HUD 重合 {hud}% | {sec}s",
        "msg_tip": "提示",
        "msg_pick_both": "请先选择参考素材 A 和对照素材 B（支持视频或图片）。",
        "msg_failed_title": "分析失败",
        "msg_no_findings": "未检测到超过阈值的明显重合线索。",
        "tag_visual": "视觉",
        "tag_numeric": "数值",
        "tag_text": "文案",
        "detail_time": "时间位置",
        "detail_visual": "视觉结构",
        "detail_visual_vals": "空间网格 {layout}% | UI 骨架 {skel}% | 拓扑扫描 {topo}% | 五区锚点 {anchor}%",
        "detail_numeric": "数值线性关系法证",
        "detail_text": "长句文案行文重合高亮",
        "detail_text_meta": "综合相似 {comb}% | 最长连续重合 {lcs} 字",
        # Library Tab
        "lib_media": "视频或图片",
        "lib_ph_media": "拖入或选择要入库 / 要检索的视频或图片",
        "lib_game_name": "游戏名称（手动输入）",
        "lib_ph_game_name": "输入游戏名（如：原神 / ブルアカ / Hollow Knight），同名+高相似将判定为同一游戏",
        "lib_lang": "语言区分",
        "lib_lang_empty": "名称识别：未输入",
        "lib_lang_detected": "名称识别：{lang}",
        "lib_sim_th": "单帧相似度阈值",
        "lib_hits_th": "嫌疑聚合命中数 ≥",
        "lib_same_th": "同游戏判定阈值",
        "lib_stat": "本地库：{sources} 个来源 / {frames} 帧",
        "lib_btn_manage": "管理本地库...",
        "lib_btn_export": "导出嫌疑报告...",
        "lib_btn_ingest": "录入本地库",
        "lib_btn_search": "在本地库中匹配搜索",
        "lib_status_ready": "就绪：先将已知游戏录入本地库，再用新素材匹配搜索并生成嫌疑报告",
        "lib_res_init": "匹配来源与嫌疑报告（运行搜索后显示）",
        "lib_res_done": "嫌疑报告 {suspect} 份 | 同游戏 {same} | 低频命中 {other}（识别语言：{lang}）",
        "lib_preview_init": "选中左侧来源后显示最高相似帧并排预览",
        "lib_preview_none": "无视觉缩略图预览",
        "lib_no_hits": "本地库中未找到超过阈值的匹配来源",
        "lib_no_hits_hint": "可以适当调低「单帧相似度阈值」或先录入更多参考作品。",
        "lib_pick_ingest_media": "请先选择要录入的视频或图片。",
        "lib_pick_ingest_name": "请手动输入该素材对应的游戏名称，便于后续同名去重与归档。",
        "lib_pick_search_media": "请先选择要检索的视频或图片。",
        "lib_ingest_done_title": "入库完成",
        "lib_manage_title": "本地指纹库管理",
        "lib_manage_del": "删除选中作品",
        "lib_manage_close": "关闭",
        "badge_suspect": "【嫌疑报告】",
        "badge_same": "【同一游戏】",
        "badge_weak": "【低频命中】",
        # Text Scanner Dialog
        "ts_title": "FrameTrace · 非加密明文文本寻找器",
        "ts_intro": "仅只读扫描 JSON / CSV / XML / Lua / INI / TXT 等非加密明文（不涉及解密或破解），按连续行文重合高亮展示并支持导出 HTML / CSV / JSON。",
        "ts_dir_a": "目录 A",
        "ts_dir_b": "目录 B",
        "ts_ph_a": "选择或拖入游戏 A 的目录或文本文件",
        "ts_ph_b": "选择或拖入游戏 B 的目录或文本文件",
        "ts_pick_a": "选目录 A",
        "ts_pick_b": "选目录 B",
        "ts_chk_bin": "同时扫描未压缩二进制文件 (.dat/.bytes) 中的可读明文",
        "ts_btn_export": "导出比较结果...",
        "ts_btn_open_html": "打开 HTML 报告",
        "ts_btn_scan": "扫描并查重",
        "ts_ready": "就绪",
        "ts_pick_both": "请先选择目录 A 和目录 B。",
        "ts_no_match": "未发现高相似度的非加密文本。",
    },
    "en": {
        "app_title": "FrameTrace Optical Light-Table",
        "header_title": "FrameTrace · Optical Light-Table",
        "backend_prefix": "Backend: {name}",
        "backend_done": "Backend: {name} | Skipped dup OCR: {skipped}",
        "menu_file": "&File",
        "menu_pick_a": "Select Reference Media A...",
        "menu_pick_b": "Select Target Media B...",
        "menu_pick_out": "Select Output Directory...",
        "menu_quit": "Exit",
        "menu_tools": "&Tools",
        "menu_text_finder": "Unencrypted Plaintext Text Finder...",
        "menu_lang": "&Language / 语言",
        "menu_help": "&Help",
        "menu_about": "About FrameTrace",
        "about_title": "About FrameTrace",
        "about_body": (
            "FrameTrace Optical Light-Table\n"
            "A lightweight local workbench for comparing gameplay videos, screenshots, and plaintext assets.\n"
            "Early experimental prototype with no legal validity — intended purely as an informal reference."
        ),
        "tab_pair": "1-to-1 Light-Table Comparator",
        "tab_library": "1-to-N Local Library Search",
        "lbl_media_a": "Reference A (Blue)",
        "ph_media_a": "Drop or select video / image (baseline work)",
        "lbl_media_b": "Target B (Amber)",
        "ph_media_b": "Drop or select video / image (comparison target)",
        "lbl_out_dir": "Output Folder",
        "btn_pick_file": "Browse...",
        "btn_pick_dir": "Browse...",
        "lbl_device": "Device",
        "lbl_interval": "Sample Step",
        "interval_fine": "1.0s (Fine)",
        "interval_bal": "1.5s (Balanced)",
        "interval_fast": "2.5s (Fast)",
        "chk_crop": "Auto Window Crop",
        "chk_ocr_full": "Enable Numeric & Text Forensics (OCR)",
        "chk_ocr_short": "Enable OCR",
        "btn_demo": "Run Built-in Reskin Demo",
        "btn_run": "Start Analysis",
        "status_pair_ready": "Ready (supports Video vs Video / Image vs Video / Image vs Image)",
        "mode_overlay": "Skeleton Overlay",
        "mode_wipe": "Wipe Curtain",
        "mode_side": "Side by Side",
        "btn_open_dir": "Open Output Folder",
        "btn_open_html": "Open Offline HTML Report",
        "canvas_empty": "Drop or select two media files (video or image), then click 'Start Analysis' to inspect overlaps.",
        "legend_text": "Legend: Blue = Media A edges | Amber = Media B edges | White = Direct overlap",
        "lbl_findings_init": "Suspicious Findings (run analysis to populate)",
        "lbl_findings_done": "Findings: {total} | Multi-channel: {multi} | Static HUD: {hud}% | {sec}s",
        "msg_tip": "Notice",
        "msg_pick_both": "Please select both Reference Media A and Target Media B first.",
        "msg_failed_title": "Analysis Failed",
        "msg_no_findings": "No significant overlap clues exceeded the current thresholds.",
        "tag_visual": "Visual",
        "tag_numeric": "Numeric",
        "tag_text": "Text",
        "detail_time": "Timestamps",
        "detail_visual": "Visual Structure",
        "detail_visual_vals": "Grid: {layout}% | Skeleton: {skel}% | Sweep Topology: {topo}% | 5-Zone Anchors: {anchor}%",
        "detail_numeric": "Numeric Linear Forensics",
        "detail_text": "Contiguous Text Overlap Highlights",
        "detail_text_meta": "Combined: {comb}% | Longest contiguous match: {lcs} chars",
        # Library Tab
        "lib_media": "Video / Image",
        "lib_ph_media": "Drop or select video or image to index or search",
        "lib_game_name": "Game Title (Manual)",
        "lib_ph_game_name": "Enter game title (e.g. Hollow Knight / ブルアカ); same title + high sim = Same Game",
        "lib_lang": "Language",
        "lib_lang_empty": "Detected: none",
        "lib_lang_detected": "Detected: {lang}",
        "lib_sim_th": "Frame Sim Threshold",
        "lib_hits_th": "Suspect Min Hits >=",
        "lib_same_th": "Same-Game Threshold",
        "lib_stat": "Library: {sources} sources / {frames} frames",
        "lib_btn_manage": "Manage Library...",
        "lib_btn_export": "Export Suspect Report...",
        "lib_btn_ingest": "Index to Library",
        "lib_btn_search": "Search Library",
        "lib_status_ready": "Ready: index reference games first, then search new footage to aggregate suspect reports.",
        "lib_res_init": "Matched Sources & Suspect Reports",
        "lib_res_done": "Suspects: {suspect} | Same Game: {same} | Weak Hits: {other} (Lang: {lang})",
        "lib_preview_init": "Select a source on the left to preview the top matched frame pair",
        "lib_preview_none": "No visual thumbnail available",
        "lib_no_hits": "No library sources exceeded the similarity threshold",
        "lib_no_hits_hint": "Try lowering 'Frame Sim Threshold' or indexing more reference games.",
        "lib_pick_ingest_media": "Please select a video or image to index.",
        "lib_pick_ingest_name": "Please enter the game title so future searches can recognize the same game.",
        "lib_pick_search_media": "Please select a video or image to search.",
        "lib_ingest_done_title": "Indexed",
        "lib_manage_title": "Local Fingerprint Library Manager",
        "lib_manage_del": "Delete Selected",
        "lib_manage_close": "Close",
        "badge_suspect": "[SUSPECT]",
        "badge_same": "[SAME GAME]",
        "badge_weak": "[WEAK HIT]",
        # Text Scanner Dialog
        "ts_title": "FrameTrace · Unencrypted Plaintext Text Finder",
        "ts_intro": "Read-only scanner for unencrypted JSON / CSV / XML / Lua / INI / TXT files. Highlights contiguous overlaps and exports HTML / CSV / JSON.",
        "ts_dir_a": "Folder A",
        "ts_dir_b": "Folder B",
        "ts_ph_a": "Select or drop Game A folder or text file",
        "ts_ph_b": "Select or drop Game B folder or text file",
        "ts_pick_a": "Browse A",
        "ts_pick_b": "Browse B",
        "ts_chk_bin": "Also scan readable plaintext inside uncompressed binary files (.dat/.bytes)",
        "ts_btn_export": "Export Results...",
        "ts_btn_open_html": "Open HTML Report",
        "ts_btn_scan": "Scan & Compare",
        "ts_ready": "Ready",
        "ts_pick_both": "Please select both Folder A and Folder B first.",
        "ts_no_match": "No high-similarity plaintext matches found.",
    },
}


def tr(key: str, lang: str = "zh", **kwargs: object) -> str:
    table = STRINGS.get(lang, STRINGS["zh"])
    template = table.get(key, STRINGS["zh"].get(key, key))
    return template.format(**kwargs) if kwargs else template


def load_ui_lang(default: str = "zh") -> str:
    try:
        if _PREFS_PATH.exists():
            data = json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
            lang = str(data.get("lang", default)).lower()
            if lang in STRINGS:
                return lang
    except Exception:
        pass
    return default


def save_ui_lang(lang: str) -> None:
    if lang not in STRINGS:
        return
    try:
        _PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _PREFS_PATH.write_text(json.dumps({"lang": lang}, indent=2), encoding="utf-8")
    except Exception:
        pass
