# 施工全景影像智能增强系统 · Web 集成 Demo（v2.0 WebGL2）

零依赖纯前端 **WebGL2（RGBA16F 16-bit 浮点）** 影像增强工作台与 SDK，专为 **Insta360 施工现场全景数据** 优化，并向下兼容原 `GisImagePipeline` 接口。

## 快速开始

```bash
python serve.py 8139
# 浏览器打开 http://127.0.0.1:8139/demo/index.html
```

## 核心特性

- **零重库依赖**：移除 10MB `opencv.js`，核心仅 4 个纯 JS 文件（< 80KB），零 WASM 编译等待；
- **60fps 实时 GPU 渲染**：16-bit 浮点全链计算，2K 渲染 ~10–16ms，5.7K（5760×2880）全分辨率 ~150ms；
- **最佳确定性算法（零幻觉）**：暗部加权 YCbCr 彩噪/亮噪分离降噪 → 线性光物理曝光 → Guided Filter 无光晕阴影恢复 & Filmic 高光滚降 → 暗通道物理去雾 → AMD CAS 对比度自适应亮度锐化 + RL 反卷积去模糊 → Bradford 独立 Temp/Tint & Vibrance；
- **360° 施工全景专属适配**：全空间滤波 X 轴 `GL_REPEAT` 水平无缝（接缝差从 33+ 降至 ~1.3）、球面积加权且自动排除底部 28% 安全帽/平板、内置 360° 球面交互预览与卷帘对比；
- **IQA 四档分流与元数据无损保留**：支持导入 `score_dict.json` 批量智能分流（拦截死黑废帧防 AI 幻觉、兜底漏判暗帧、优良图直通/轻抛光），导出 JPEG 自动无损回写 EXIF/GPS/`GPano` XMP。

详细二次开发文档与算法原理解析见根目录 [Web版二次开发指南.md](../Web版二次开发指南.md)。
