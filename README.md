# FrameTrace

[中文说明](#中文说明) | [English](#english)

---

## 中文说明

> **免责声明与项目现状**  
> 本工具目前仍处于**早期实验原型阶段**，各项算法与交互都还在持续打磨中。它**不构成任何商业鉴定标准，更不具备任何法律效力**——只是想做一个轻量的尝试，帮创作者和研究者从公开视频、截图或明文素材里，找出那些“过于相似”的作品线索，作为人工复核的客观参考。

### 软件是做什么的？

**FrameTrace** 是一个不依赖大模型的本地轻量对照检片台，面向游戏实机录屏、界面截图与非加密文本，提供以下几块功能：

1. **双素材精比检片台（1 对 1）**：拖入两份视频或图片（支持视频 vs 视频、图片 vs 视频、图片 vs 图片），从 **8×8 空间视觉分布**、**静态 UI 骨架**、**数值线性变换关系（如整体 ×10 或平移缩放）** 和 **长句行文重合高亮** 四个维度提取可疑点，支持并排、卷帘拉杆和半透明骨架叠印查看，并导出单文件离线 HTML 报告与截图。
2. **本地指纹库匹配搜索（1 对 N）**：将已知作品的视觉向量、数值组与文案存入本地 SQLite，新素材进来时快速检索全库；若多个高相似片段指向同一个库内来源，自动聚合生成**嫌疑报告**（手动输入同名且画面高相似则自动识别为同一游戏，不计入嫌疑）。
3. **非加密明文文本寻找器（菜单栏 → 工具）**：只读扫描目录中的 JSON / CSV / XML / Lua / TXT 等非加密文本，通过 3-gram 倒排索引查找行文高度一致的片段并支持导出 HTML / CSV / JSON。
4. **实验性逆向文本/数值转换脚本（`tools/`）**：支持将部分外部工具导出的伪代码或脚本（zword / radare2 / C 伪代码 / Il2Cpp 等）提取为数值组与连续文案并入本地库。

### 主要参数说明

所有核心阈值都可以在界面或配置中按需微调（当前默认参数已调得偏宽松，方便优先捞出候选线索；如误报偏多可适当调高）：

| 参数 | 默认值 | 作用说明 |
| :--- | :--- | :--- |
| **抽帧间隔** (`sample_interval_sec`) | `1.5 秒` | 视频采样步长。越小越精细但耗时增加；长视频建议调大到 `2.5 秒`。 |
| **自动脱壳** (`auto_crop_window`) | `开启` | 针对“游戏窗口 + 背后桌面/任务栏”的录屏，自动检测并裁切出游戏画面区域（不处理频繁切窗场景）。 |
| **单帧相似度阈值** (`visual_threshold`) | `0.62` | 本地库 1 对 N 检索时，单帧 8×8 空间结构余弦相似度达到该值才计为一次有效命中。调低更敏感，调高更严格。 |
| **嫌疑聚合命中数** (`suspect_min_hits`) | `2 帧` | 当查询素材有 ≥ 该数量的帧命中同一个库内视频源时，自动为其生成一份「嫌疑报告」。 |
| **同游戏判定阈值** (`same_game_threshold`) | `0.72` | 若手动输入的游戏名与库内来源完全一致，且最高视觉相似度达到该阈值，则判定为「同一游戏」而非抄袭嫌疑。 |
| **数值关系阈值** (`numeric_min_score`) | `0.82` | 数值组线性缩放 / 相关性的最低判定分，已自动过滤 `1/99` 类等级上限、等差阶梯与过少数字。 |
| **文本重合阈值** (`text_min_score`) | `0.45` | 长句文案 n-gram + 序列匹配综合相似度门槛，已自动过滤通用按钮词与系统元信息。 |
| **计算路径** (`device`) | `auto` | `auto` 优先使用 CUDA，无 CUDA 运行时自动回退至纯 CPU 路径；也可手动指定 `cpu` 或 `cuda`。 |

### 快速启动

```powershell
# 安装依赖
pip install -r requirements.txt

# 启动原生桌面软件（Windows 也可直接双击 FrameTrace.cmd）
python launch.py

# 命令行模式直接比对并输出到指定目录
python launch.py --cli media_a.mp4 media_b.mp4 --out-dir ./output/demo --device auto
```

---

## English

> **Disclaimer & Project Status**  
> FrameTrace is an **early-stage experimental prototype** that still needs considerable refinement. It has **no guaranteed practical utility and carries zero legal validity or evidentiary weight**—it is simply an exploratory attempt to surface overly similar works from gameplay footage, screenshots, or plaintext assets as an informal reference for human review.

### What It Does

**FrameTrace** is a lightweight, local-first comparison workbench (no LLMs required) for gameplay videos, screenshots, and unencrypted game text:

1. **1-to-1 Optical Light-Table Comparator**: Drop in any pair of videos or images (video vs. video, image vs. video, image vs. image). Extracts objective overlap clues across **8×8 spatial visual distribution**, **static UI edge skeletons**, **linear-transformation-invariant numeric sets** (catching uniform scaling/offset like `y = 10x + 50`), and **contiguous-overlap text highlighting**. Supports Side-by-Side, Wipe Curtain, and Onion-Skin Skeleton Overlay views plus standalone offline HTML report export.
2. **1-to-N Local SQLite Fingerprint Library**: Index reference games locally and search new footage against the library. When multiple high-similarity hits cluster on the same indexed source, FrameTrace aggregates them into a **Suspect Report** (sources with the exact same manually entered game name and high visual similarity are recognized as the same game).
3. **Unencrypted Plaintext Text Finder (`Tools` Menu)**: Read-only scanner for plaintext JSON / CSV / XML / Lua / TXT files using a fast 3-gram inverted index, with inline overlap highlighting and HTML / CSV / JSON export.
4. **Experimental Converters (`tools/`)**: Optional CLI helpers to extract numeric sets and continuous prose from external decompiler/disassembler exports into the same local SQLite library.

### Key Parameters

Default thresholds are intentionally set slightly permissive to make surfacing candidates easier; raise them if you see too many false positives:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| **Sample Interval** (`sample_interval_sec`) | `1.5s` | Video sampling stride. Lower is finer but slower; use `2.5s` for longer recordings. |
| **Auto Window Crop** (`auto_crop_window`) | `Enabled` | Detects and crops an embedded game window out of a desktop/taskbar recording (assumes a steady window, not rapid window switching). |
| **Frame Similarity Threshold** (`visual_threshold`) | `0.62` | Minimum 8×8 spatial layout cosine similarity for a frame to count as a hit in 1-to-N library search. |
| **Suspect Min Hits** (`suspect_min_hits`) | `2` | Minimum matched frames pointing to the same indexed source before aggregating a Suspect Report. |
| **Same-Game Threshold** (`same_game_threshold`) | `0.72` | If the manually entered game title matches an indexed source AND peak visual similarity meets this cutoff, it is classified as the same game. |
| **Numeric Match Threshold** (`numeric_min_score`) | `0.82` | Minimum linear/rank correlation score for stat sets (trivial ladders, `<4` numbers, and `1/99` caps are filtered out). |
| **Text Match Threshold** (`text_min_score`) | `0.45` | Minimum combined n-gram + sequence similarity for descriptive text blocks (generic UI buttons & metadata are filtered out). |
| **Compute Device** (`device`) | `auto` | Uses CUDA when available, otherwise falls back seamlessly to CPU (`cpu` / `cuda` can also be forced). |

### Quick Start

```powershell
pip install -r requirements.txt

# Launch native PyQt5 desktop app (or double-click FrameTrace.cmd / FrameTrace-EN.cmd on Windows)
python launch.py --lang en

# Headless CLI mode
python launch.py --cli media_a.mp4 media_b.mp4 --out-dir ./output/demo --device auto
```

### Tests

```powershell
python -m pytest -v
```
