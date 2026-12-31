# PanoQuality V2.0（全景画质 0–5 多因子评分与分流工具）

面向施工现场 5760 × 2880（2:1 等距柱状）全景照片，完全对齐 **0–5 分制评分标准** 与现有平台 `threshold` 阈值习惯。纯 CPU 运行（不依赖 GPU/显卡驱动/图形库），支持 **Ubuntu 22.04 LTS** 与 **Windows**。保留原图，不上传数据，不修改输入影像。

## 评分标准（0–5 分制，5 大物理因子）

每张全景图输出 **综合总分（0.00–5.00，无空分）** 与 **5 个独立分项得分（均 0.00–5.00）**：

| 评分因子 | 默认权重 | 检测内容 |
|---|---:|---|
| 曝光与动态范围 (`score_exposure`) | 28% | 高度 25%–72% 主体带欠曝、大面积过曝与动态范围；自动弱化顶部天空、底部安全帽及单一洞口局部过亮 |
| 清晰度与运动模糊 (`score_sharpness`) | 30% | 原分辨率多尺度锐度、横纵方向运动拖影、扣除噪点虚假锐度干扰；暗图启用内存内暗部探测 |
| 拉花与拼接完好度 (`score_artifact`) | 18% | 局部方向性拖影撕裂（拉花）、全高全景拼接缝错位断裂、相位无关 8×8 块效应 |
| 噪点控制 (`score_noise`) | 14% | 原分辨率平滑区亮度颗粒噪点（Immerkaer）+ Lab 彩色噪点 |
| 色彩自然度 (`score_color`) | 10% | Lab 白平衡色偏、极端色度溢色、过亮发灰雾化 |

总分采用 **加权基础分 + 木桶短板惩罚**：任一核心维度严重崩坏（如极暗全黑、重度拉花、严重模糊、强噪点）都会将总分压低至 2 分以下。权重与阈值均可在 `config.py` 或通过 `--config custom.json` 调整。

### 0–5 分档位与平台分流映射（默认 `threshold=2.0`）

| 总分区间 | 等级 | 含义 | 默认平台动作 (`platform_action`) |
|---|---|---|---|
| **4.00 ~ 5.00** | 优秀 | 曝光均衡、锐利、低噪点、色彩自然、无拉花 | `skip`（保留原图） |
| **3.00 ~ 4.00** | 良好 | 允许天空/单一洞口过亮或轻微偏暗，主体清晰可辨 | `skip`（保留原图） |
| **2.00 ~ 3.00** | 一般 | 存在较明显过亮/偏暗或局部瑕疵，临界可用 | `skip` 或 `skip_or_light`（可选轻量提亮） |
| **1.00 ~ 2.00** | 较差 | 欠曝、模糊/拖影、噪点偏高、过亮发灰或明显拉花 | 暗部主导 → `cidnet_light`（轻量提亮/CIDNet）；其余 → `ai_restore`（AI 深度修复） |
| **0.00 ~ 1.00** | 极差 | 极暗无有效信号（P90<25）或严重毁损 | 极暗无信号 → `reject_unrecoverable`（极暗拦截，防 AI 幻觉）；其余 → `ai_restore` |

## Ubuntu 22.04 LTS 部署与运行

Ubuntu 22.04 自带 Python 3.10，仅依赖 `numpy` 与 `opencv-python-headless`（无 X11/OpenGL 依赖）。

```bash
# 1. 初始化环境并自检（国内服务器可加 --mirror 加速；内网可加 --wheel-dir ./wheels）
sudo apt-get update && sudo apt-get install -y python3-venv
bash install_ubuntu22.sh --mirror https://mirrors.aliyun.com/pypi/simple/

# 2. 完整运行（生成 index.html 可视化报告 + quality.csv + 候选名单）
bash run_ubuntu.sh /data/images /data/output

# 3. 服务器批处理高速模式（跳过缩略图/HTML，输出 quality.csv + results.json + 名单）
bash run_ubuntu.sh /data/images /data/output --no-html --json --flat --workers 8 --threshold 2.0

# 4. Docker 部署（可选）
docker build -t pano-quality:2.0 .
docker run --rm -v /data/images:/in:ro -v /data/output:/out pano-quality:2.0 /in /out --no-html --json --flat
```

### 平台 Python 代码直接接入

```python
import cv2
from config import load_config
from quality import features
from decision import assess

cfg = load_config()  # 可传入自定义 JSON 路径，或修改 cfg["threshold"] = 2.0
bgr = cv2.imread("/path/to/pano.jpg")
result = assess(features(bgr), cfg)
# result 包含:
#   score (0.00-5.00), grade, route, platform_action, main_issue, reason,
#   score_exposure, score_sharpness, score_noise, score_artifact, score_color
```

## Windows 使用

1. 运行 `python -m pip install -r requirements.txt`（已装依赖可跳过）。
2. 双击 `start.cmd` 选择照片目录与输出目录，或命令行运行：
   ```
   python run.py "D:\photos" "D:\output" --log "D:\logs\task.log" --json
   python verify.py "D:\photos" "D:\output\validation.csv"
   ```
