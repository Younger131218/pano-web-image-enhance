# Pano Web Image Enhance · 施工全景影像纯 Web 端智能优化引擎

> **GPT 交接 · 2026-12-25**　用户认可「自然微提亮」效果。默认不使用参考图。自然算法独立提交为 `47e5387`，参考图提亮为可选实验。后续开发请先读 [交接说明](GPT_HANDOFF.md)。
> **Python 后端集成 · 2026-12-28**　新增纯 Python ONNX SDK（零 PyTorch 依赖，1:1 对齐 `47e5387` 自然模式与四档分流）：详见 [python/README.md](python/README.md) 与 [模型及加载说明](python/MODEL_GUIDE.md)。

> 100% 纯浏览器端离线运行（零客户端、零后端算力）、跨平台兼容（Windows / macOS / Linux / 统信 UOS / 银河麒麟及无独显办公本），专为 **Insta360 等 2:1 360° 全景施工巡检影像** 打造的零幻觉、无噪点、无过曝、360° 无缝影像增强 SDK 与工作台。

## 核心特性

- **双档暗部复原效果（客户按需自选）**：
  - **模式① 自然微提亮（`darkMode: 'natural'`，默认推荐）**：针对极暗/弱光影像克制微提亮（自适应强度 `0.30~0.72`），保留真实明暗氛围不发灰、不失真；优良高分图自动降至 `0.18` 防止劣化。
  - **模式② 清晰强复原（`darkMode: 'bright'`）**：暗部细节优先，强力拉清深暗区管线与设备（强度 `1.0`），同样保持无噪点、零过曝、零幻觉。
- **零幻觉轻量神经网络 + WebGL2 16-bit 浮点双引擎**：
  - 集成自 `HVI-CIDNet (CVPR 2025, MIT)` 的 **4.03 MB** 静态离线 ONNX 模型，搭配暗部 4:2:0 色度预清洗、全图单次 360° 水平环绕推理、原图 SNR 门控引导上采样与空间平滑高光保护；
  - 自动探测 **WebGPU** 硬件加速，无独显或国产化浏览器自动无缝回退 **单线程 CPU WASM SIMD**（无需服务器配置 COOP/COEP 响应头，内网 `iframe` 开箱即用）；
  - 同步提供 17 个 GLSL ES 3.00 浮点着色器（`RGBA16F`），支持 60fps 实时卷帘对比、360° 球面漫游、局部羽化蒙版与手动精细调参。
- **智能多维分流诊断（`SiteAutoDiagnose`）**：
  - 自动执行 360° 球面积加权并排除底部 28% 安全帽/车顶天底干扰；
  - 毫秒级识别 **曝光异常（极暗/过曝）** 与 **模糊/运动拖影拉花**，输出结构化建议：
    - `reject`：极暗/极亮（默认跳过或仅 Web 微提亮，**禁止送生成式 AI 防幻觉**）
    - `ai_blur_artifact`：非极暗但存在明显**模糊或运动拖影拉花**（建议交由服务端 AI 去模糊/修拉花）
    - `enhance_strong`：常规弱光偏暗、大光比、扬尘偏色、IQA 高分漏判暗帧（交由 Web 端优化）
    - `skip`：光线充沛且清晰的优良帧（默认跳过不改动）
- **平滑集成与元数据无损保留**：
  - 兼容原 `GisImagePipeline` 调用习惯，支持无头 API 调用与可视化工作台双形态；
  - 纯前端二进制无损提取与回写 JPEG `EXIF / GPS / GPano XMP` 全景标签。

---

## 快速启动

```bash
# 1. 启动本地静态服务（默认端口 8139）
python serve.py

# 2. 浏览器访问工作台
# http://127.0.0.1:8139/demo/index.html

# 3. 运行核心单元测试（JpegMetadata / SiteAutoDiagnose / 17 GLSL Shaders）
node demo/test/run-tests.js
```

---

## 目录结构

```text
├── serve.py                        # 零依赖本地静态开发服务器
├── Web版二次开发指南.md            # 面向前端集成方的完整 SDK 二次开发与 API 手册
├── GPT_HANDOFF.md                  # AI / 开发接手基线说明（47e5387）
├── README.md                       # 本说明文档
├── python/                         # ★ 纯 Python ONNX 后端 SDK（零 PyTorch，1:1 对齐 47e5387）
│   ├── README.md                   # Python 5 分钟快速集成指南
│   ├── MODEL_GUIDE.md              # 原始 HVI-CIDNet 仓库、权重选型、ONNX 规格与加载部署规范
│   ├── requirements.txt            # 极简依赖：onnxruntime + numpy + opencv-python-headless
│   ├── cli.py                      # 单图/批量目录 + IQA 分流命令行工具
│   ├── test_python_sdk.py          # Python SDK 自动化回归测试
│   └── pano_enhance/               # 核心包（enhancer.py + diagnose.py）
└── demo/                           # 可直接交付部署的纯静态 Web 包
    ├── index.html                  # 完整可视化工作台（卷帘/双视图/360°球面/批量分流）
    ├── css/app.css                 # 工作台样式
    ├── js/
    │   ├── ai-enhancer.js          # HVI-CIDNet 4MB ONNX 双档无噪复原引擎 (WebGPU/WASM)
    │   ├── image-processing.js     # GisImagePipeline 核心门面与 WebGL2 16F 渲染引擎
    │   ├── webgl-shaders.js        # 17 个 GLSL ES 3.00 浮点计算摄影着色器
    │   ├── auto-diagnose.js        # 360° 球面物理诊断、模糊/拖影检测与四档分流器
    │   ├── jpeg-metadata.js        # JPEG EXIF / GPS / GPano XMP 无损回写器
    │   ├── processing-worker.js    # OffscreenCanvas 异步处理 Worker
    │   └── app.js                  # 工作台交互与批量队列调度逻辑
    ├── libs/ort/                   # 离线 onnxruntime-web@1.21.0 (WebGPU + WASM SIMD)
    ├── models/
    │   └── hvi_cidnet_lolv2_web.onnx  # 4.03MB 轻量静态离线模型
    └── test/
        ├── run-tests.js            # 核心模块单元测试
        ├── run-e2e-benchmark.mjs   # WebGL2 端到端基准测试
        ├── test-browser-neural.mjs # 真实浏览器 WebGPU / 纯 CPU WASM 双后端实测
        └── generate-10-ab-samples.mjs # 全分辨率 A/B 样本批量生成脚本
```

---

## 核心 SDK 调用示例

```js
await GisImagePipeline.ready();

// 1. 毫秒级画质诊断与分流（支持传入上游 IQA 评分）
const diag = GisImagePipeline.diagnose(imgData, { iqaScore: 2.02 });
// diag.action: 'reject' | 'ai_blur_artifact' | 'enhance_strong' | 'skip'

// 2. 纯浏览器端双档零幻觉高清复原
const outNatural = await GisImagePipeline.enhanceNeural(imgData, {
  is360: true,
  darkMode: 'natural' // 'natural'(自然微提亮·推荐) | 'bright'(清晰强复原)
});

// 3. 极速纯 WebGL2 物理增强（约 20ms）
const outFast = GisImagePipeline.processPipeline(imgData, diag.suggestedParams, {
  is360: true,
  metrics: diag.metrics
});
```

详细接口文档、参数说明、批量与无损元数据导出示例请参阅 [Web版二次开发指南.md](./Web版二次开发指南.md)。

---

## 后续升级规划（Roadmap）

- [ ] **Web 一阶段 + AI 二阶段联测**：结合真实 10 组样本验证“常规/极暗走 Web、模糊拖影走 AI”全链路指标
- [ ] **拉花/拼接异常精细化检测**：扩充车载/手持 360° 运动拖影实测集，进一步校准 `blurScore` 与 `smearRatio` 阈值
- [ ] **国产化终端兼容回归**：在统信 UOS / 银河麒麟及主流政企内网浏览器完成自动化兼容性回归
- [ ] **自定义参数微调滑块联动**：支持业务侧直接配置「极暗微提亮上限」与 IQA 联动阈值模板
