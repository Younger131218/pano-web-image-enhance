# Pano Enhance Python SDK · 5 分钟快速集成指南

本目录提供与 Web 端已认可基线 **`47e5387`（自然模式）** **1:1 数学对齐** 的纯 Python 推理与分流 SDK：

- **零 PyTorch 依赖**：仅需 `onnxruntime` + `numpy` + `opencv-python-headless`，直接加载仓库内 `demo/models/hvi_cidnet_lolv2_web.onnx`（4.03 MB）。
- **完整包含**：`HVI-CIDNet` 推理 + 面积积分降采样 + 暗部 4:2:0 色度预清洗 + 360° 水平环绕引导上采样 + 自然微提亮自适应曲线 + 有限边缘补偿 + 360° 物理画质诊断与四档分流（`reject` / `ai_blur_artifact` / `enhance_strong` / `skip`）+ JPEG EXIF/GPS/GPano 无损回写。
- **详细模型来源、ONNX 规格、GPU/CPU 加载与并发最佳实践**请务必阅读：[MODEL_GUIDE.md](./MODEL_GUIDE.md)。

---

## 1. 安装依赖

```bash
# CPU 环境（推荐快速验证，无需安装 PyTorch）
pip install -r python/requirements.txt

# NVIDIA GPU 环境（先卸载 CPU 版 onnxruntime）
pip uninstall -y onnxruntime
pip install onnxruntime-gpu numpy opencv-python-headless
```

---

## 2. Python 代码集成示例

### 2.1 单图调用（精确复现 47e5387 自然模式）

```python
import sys
sys.path.insert(0, "python")  # 或将 python/ 加入 PYTHONPATH

from pano_enhance import PanoEnhancer

# 1. 服务启动时全局初始化一次（单例复用，切勿每张图重复加载！）
enhancer = PanoEnhancer(
    model_path="demo/models/hvi_cidnet_lolv2_web.onnx",  # 可省略，默认自动定位
    device="auto",  # 'auto'(优先CUDA/DirectML, 回退CPU) | 'cuda' | 'cpu'
)

# 2. 文件级端到端处理（自动识别 360° 2:1 全景，默认无损保留 EXIF/GPS/GPano）
res = enhancer.enhance_file(
    "input_5760x2880.jpg",
    "output_natural.jpg",
    dark_mode="natural",  # 'natural'(默认·自然微提亮) | 'bright'(暗部细节强复原)
    infer_width=640,
)
print(f"后端={res.provider} 强度={res.applied_strength} 推理={res.infer_ms}ms 总耗时={res.total_ms}ms")
```

### 2.2 结合上游 IQA 评分的四档智能分流（服务端完整业务链路）

```python
import cv2
from pano_enhance import PanoEnhancer, analyze_image, route

enhancer = PanoEnhancer(device="auto")

def process_site_frame(bgr_img, iqa_score: float | None = None):
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    metrics = analyze_image(rgb)  # 毫秒级，自动排除底部 28% 安全帽/发光平板
    decision = route(metrics, iqa_score=iqa_score)

    action = decision["action"]
    if action == "reject":
        # 极暗死黑 / 全白过曝：严禁送生成式 AI 防幻觉；可跳过或按业务需求走自然微提亮
        return {"route": "reject", "image": bgr_img, "reason": decision["reason"]}

    if action == "ai_blur_artifact":
        # 非极暗但存在明显运动拖影拉花 / 失焦模糊：路由至服务端生成式 AI 去模糊/修拉花
        return {"route": "send_to_server_ai", "image": bgr_img, "reason": decision["reason"]}

    if action == "skip":
        # 优良清晰帧：直通不改，防止越修越差
        return {"route": "skip", "image": bgr_img, "reason": decision["reason"]}

    # action == "enhance_strong"（常规偏暗 / 大光比 / IQA 高分漏判暗帧）→ 自然模式零幻觉复原
    res = enhancer.enhance_rgb(rgb, dark_mode="natural", infer_width=640)
    out_bgr = cv2.cvtColor(res.image_rgb, cv2.COLOR_RGB2BGR)
    return {"route": "enhanced_natural", "image": out_bgr, "strength": res.applied_strength}
```

---

## 3. 命令行工具（批量目录 + 分流）

```bash
# 单张图像优化
python python/cli.py --input test.jpg --output test_natural.jpg

# 批量目录 + IQA 评分 JSON 智能分流（仅优化 enhance_strong，并输出 manifest.json）
python python/cli.py \
  --input /data/site_images \
  --output /data/site_enhanced \
  --scores /data/score_dict.json \
  --route \
  --mode natural \
  --device auto
```

---

## 4. 运行自动化回归测试

```bash
python python/test_python_sdk.py
```

测试内容覆盖：
1. 模型加载与 `PanoEnhancer` 推理输出形状/数值范围验证；
2. 四档分流决策断言（死黑拦截、高分漏判兜底、优良跳过、水平运动拖影路由 AI）；
3. 竖条纹平移 0~3px 诊断与强度稳定性测试（对齐 `demo/test/test-sampling.js`）；
4. JPEG `APP1`（EXIF / GPano XMP）无损回写验证；
5. 双档模式（`natural` vs `bright`）与 360° 水平经度接缝连续性断言。
