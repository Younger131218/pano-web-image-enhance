# 模型说明与加载部署指南（HVI-CIDNet ONNX）

本文档面向后端/算法集成开发，完整说明本方案所使用的底层开源模型、选型依据、ONNX 转换细节、Python/Web 通用加载规范，以及如需基于 PyTorch 二次微调时的重导出要点。

---

## 一、原始开源模型与权重来源

| 项目 | 详情 |
| :--- | :--- |
| **模型名称** | **HVI-CIDNet**（CVPR 2025 · *HVI: A New Color Space for Low-light Image Enhancement*） |
| **原始 PyTorch 仓库** | [https://github.com/Fediory/HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet) |
| **开源协议** | **MIT License**（允许免费商用、修改、闭源私有集成，无 GPL 传染风险） |
| **实测胜出权重** | **`LOLv2-real / best_PSNR.pth`**（HuggingFace：[Fediory/HVI-CIDNet-LOLv2-real-bestPSNR](https://huggingface.co/Fediory/HVI-CIDNet-LOLv2-real-bestPSNR)） |
| **仓库内离线 ONNX 文件** | `demo/models/hvi_cidnet_lolv2_web.onnx`（**4,230,137 bytes ≈ 4.03 MB**） |
| **网络参数量** | `1.98M` 参数（轻量判别式复原网络，无扩散采样、无提示词，**零生成式幻觉**） |

### 为什么选 `LOLv2-real` 而淘汰其他候选权重？

我们在实拍 243 帧 5.7K Insta360 工地暗光视频帧上对比了 4 组主流开源权重：

- **`HVI-CIDNet-LOLv2-real (best_PSNR)`（✅ 胜出）**：对 8-bit 压缩视频暗部的色噪抑制最稳健，提亮后墙面/围挡/设备色彩忠实、结构清晰。
- `HVI-CIDNet-Generalization` / `HVI-CIDNet-LOL-Blur`（❌ 淘汰）：在工地 8-bit H.264 4:2:0 极暗块上更容易产生紫/绿彩虹色斑。
- `DarkIR_384`（[cidautai/DarkIR](https://github.com/cidautai/DarkIR)，❌ 淘汰）：体积更大且在极暗视频抽帧上同样容易放大暗部色度块。

> **重要提醒**：不要把原始 `Fediory/HVI-CIDNet` 仓库原封不动直接喂 `5760×2880` 原图！原模型单跑会出现显存 OOM / 分块接缝 / 360° 经度接缝 / 暗部 4:2:0 紫绿彩斑 / 极暗拉灰失真。本仓库 `python/pano_enhance/enhancer.py` 与 `demo/js/ai-enhancer.js` 内置的 **6 步前后处理管线（47e5387 自然模式基线）** 才是最终通过客户验收的完整算法。

---

## 二、ONNX 模型规格与转换细节

### 2.1 输入输出张量定义

| 项 | 名称 | 形状 (Shape) | 数据类型 | 数值范围与通道顺序 |
| :--- | :--- | :--- | :--- | :--- |
| **输入** | `input` | `[1, 3, H, W]`（动态高宽） | `float32` | **RGB** 顺序，归一化至 `[0.0, 1.0]`；**`H`、`W` 必须为 8 的整数倍**（UNet 3 级下采样要求） |
| **输出** | `output` | `[1, 3, H, W]` | `float32` | **RGB** 顺序，已做 `[0.0, 1.0]` 裁剪 |

### 2.2 为什么能从 ~8MB 压缩到 4.03MB 且跨端通用？

1. **算子重构（`OnnxFriendlyRGBHVI`）**：官方 PyTorch 代码 `HVI_transform.py` 中使用了 `torch.Tensor(B, H, W)`（会导致动态尺寸固化）、布尔索引赋值（生成 `NonZero` / `ScatterND`）以及 `atan2`（部分 WebGPU / 端侧运行时不兼容）。导出时将其重写为纯逐元素 `torch.where` + `atan` 算子，**与官方 PyTorch 前向输出最大绝对误差 `≤ 1e-6`**，同时彻底支持任意 8 倍数动态分辨率。
2. **权重量化存储 / FP32 计算**：模型权重以 **FP16** 打包压缩至 **4.03 MB**，运行时在算子内部保持 FP32 数值精度（与纯 FP32 ONNX 实测最大差异 `0.000722`，肉眼与指标均无损），兼顾极致分发体积与全平台数值稳定性。

---

## 三、Python 端模型加载与部署最佳实践

### 3.1 模型路径解析优先级

`PanoEnhancer` 按以下顺序定位 ONNX 文件：

1. 构造函数显式传参：`PanoEnhancer(model_path="/opt/models/hvi_cidnet_lolv2_web.onnx")`
2. 环境变量：`export PANO_ENHANCE_MODEL_PATH=/opt/models/hvi_cidnet_lolv2_web.onnx`
3. 默认相对路径：自动查找仓库根目录下的 `demo/models/hvi_cidnet_lolv2_web.onnx`

> 部署打包时只需随 Python 代码一起拷贝 **`hvi_cidnet_lolv2_web.onnx`（4.03 MB）单个文件**，全程离线运行，**无任何外网下载行为**。

### 3.2 执行后端选择（CPU / NVIDIA CUDA / Windows DirectML）

| 场景 | 安装依赖 | 初始化方式 | 单图参考耗时（5.7K 端到端） |
| :--- | :--- | :--- | :--- |
| **通用 CPU 服务器 / 开发机** | `pip install onnxruntime numpy opencv-python-headless` | `PanoEnhancer(device="cpu")` | 推理 ~250~600ms，全流程 ~1.0~1.8s |
| **NVIDIA CUDA GPU 服务器** | 先卸载 `onnxruntime`，再装 `pip install onnxruntime-gpu` | `PanoEnhancer(device="auto")` 或 `device="cuda"` | 推理 ~15~40ms，全流程 ~0.5~0.9s |
| **Windows 无 CUDA 核显/独显** | `pip install onnxruntime-directml` | `PanoEnhancer(device="auto")` | 自动命中 `DmlExecutionProvider` |

> 注意：`onnxruntime`（CPU 版）和 `onnxruntime-gpu` 不能同时安装在同一 Python 环境中，切换 GPU 时请先 `pip uninstall -y onnxruntime` 再装 `onnxruntime-gpu`。

### 3.3 生产服务加载规范（并发、内存与线程）

1. **务必单例复用 `PanoEnhancer`**：
   - `ort.InferenceSession` 初始化约需 `80~200ms`，**切勿在每个 HTTP 请求或批量循环内部重复 `PanoEnhancer()`**。
   - 在 FastAPI / Flask / Celery Worker 启动阶段初始化一次全局实例，`session.run()` 本身是线程安全的。
2. **多进程 Worker 线程数配置**：
   - 若使用 `gunicorn -w 4` 或多进程批处理，建议为每个进程显式限制 `PanoEnhancer(cpu_threads=2)`（避免多进程争抢全部 CPU 核心造成线程抖动）。
3. **峰值内存与大图支持（5.7K / 72MP）**：
   - 神经网络固定在低分辨率（默认 `640×320`，含 360° 水平填充 `672×320`）执行，**推理显存/内存恒定 < 120 MB**，与原图分辨率无关。
   - 全分辨率引导上采样采用分条带流式处理（默认 `strip_height=512` 行），即使处理 `5760×2880`（16.6MP）或 `11968×5984`（72MP）全景图，额外工作内存也控制在 ~150 MB 以内。
4. **精确复现 `47e5387` 自然模式的固定参数**：
   - `dark_mode="natural"`、`strength="auto"`、`infer_width=640`、`is360=True`（2:1 全景自动识别）。

---

## 四、如需基于 PyTorch 二次微调 / 重新导出 ONNX

如果贵方算法团队后续采集了更多专属工地暗光成对数据，希望在官方 PyTorch 仓库上微调权重并替换本 SDK 的 ONNX 模型，流程如下：

1. 克隆原始仓库：`git clone https://github.com/Fediory/HVI-CIDNet.git`
2. 以 `LOLv2-real/best_PSNR.pth` 作为预训练初始化权重进行微调（注意不要引入生成式感知损失/GAN 损失，保持 L1 + SSIM/PSNR 回归损失以维持零幻觉特性）。
3. 导出动态 ONNX 时，将 `RGB_HVI` 颜色空间变换替换为纯逐元素算子（无 `NonZero`/`ScatterND`/`atan2`），设置 `dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}}`，输入/输出命名保持 `input` / `output`。
4. 可选将权重以 FP16 封装压缩体积（`onnxconverter_common` 或 `onnx` float16 权重转换，保持 I/O 为 `float32`），替换 `demo/models/hvi_cidnet_lolv2_web.onnx` 后运行 `python python/test_python_sdk.py` 与 `node demo/test/test-sampling.js` 即可同时升级 Python 端与 Web 端！
