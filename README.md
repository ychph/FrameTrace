# FrameTrace

面向游戏创作者与分析人员的**轻量级视频对照检片台**：输入两段游戏实机录屏，不依赖大模型、不做武断定罪，通过三条轻量通道提取可核查的客观线索，生成**可疑点合集**与可离线分享的 HTML 检片报告。

## 核心能力（V1 原型）

1. **视觉分布与静态 UI 骨架（抗换画风）**
   - 通过帧间时间方差分离“动态背景”与“静态 HUD/UI 掩膜”，避免 3D 场景特效干扰。
   - 提取 8×8 空间网格结构分布特征（边缘方向 + 结构梯度），即使整体换色调或换美术风格，仍能捕捉高重合的界面布局与控件位置。
2. **数值集合（Stat Set）线性关系法证**
   - 先通过轻量 OpenCV 轮廓矩形检测切分 UI 面板/卡片容器，按面板归组 OCR 数字（防止顶部货币栏与属性弹窗串台，未框选的散落 HUD 回退距离聚类）。
   - 借鉴数据法证中的**线性变换不变性**（Z-Score 标准化 + Pearson 相关系数 + 差分比例 + Spearman 秩相关），即使数值整体乘以常数、平移加减（`y = m·x + b`）或小幅微调，仍能识别同屏数值组的结构重合。
3. **长句文案容错查重（无拆包）**
   - 复用同一次 OCR 与面板分块结果，同一面板内独立合并多行长句（避免相邻卡片文字串行），自动过滤短按钮词与高频通用词，对技能说明、引导文案做字符 n-gram 容错比对。
4. **光学检片台界面**
   - 中性校色深灰底色（`#1E2024`），钴蓝（作品 A）与琥珀黄（作品 B）双通道标示，刻意避开红绿灯式主观审判色。
   - 支持**并排对照 / 卷帘拉杆 / 半透明 UI 骨架叠印**三种检查模式，以及双轨对齐时间轴与单文件离线 HTML 导出。

## 快速开始

### 1. 双击打开原生桌面软件（推荐）

直接双击根目录下的 **`FrameTrace.cmd`**，或在终端运行：

```powershell
python launch.py
```

* 支持 **视频 vs 视频**、**图片 vs 视频**、**图片 vs 图片**（支持中文路径拖放）。
* 支持自由指定**输出目录**，分析完成后自动导出 `frametrace_report.html`（离线交互检片报告）、`findings_summary.json` 以及 `evidence/*.jpg` 叠印证据图。
* 也支持点击界面中的「运行内置换皮样例」一键体验。

### 2. 命令行模式 / Web 模式

```powershell
# 命令行直接比对并输出到指定目录
python launch.py --cli media_a.png media_b.mp4 --out-dir ./my_report --device auto

# 如需浏览器版本地检片台
python launch.py --web
```

## GPU / CPU 双路径说明

- `--device auto`（默认）：自动检测 `torch.cuda.is_available()` 与 `onnxruntime` GPU 提供程序；有 CUDA 环境时自动走 GPU 矩阵加速，否则无缝回退到 CPU 路径。
- `--device cpu`：强制走纯 CPU 路径（OpenCV + NumPy + RapidOCR ONNX），适合无独显环境或后续打包为绿色桌面软件。
- `--device cuda`：强制要求 CUDA 加速（若当前 PyTorch 为 CPU 版会明确提示）。

如需在有 NVIDIA 独显的机器上启用完整 CUDA 加速：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install onnxruntime-gpu
```

## 运行测试

```powershell
python -m pytest -v
```
