# 施工全景参考图提亮试验

在工作台“一键优化”中选择正常曝光、阴影层次清楚的同类场景图，调整参考强度后点击“按参考图提亮”。批量模式选择同名选项。滑块调整后重新执行，0% 等于自然模式。参考图仅在当前页面内存保留亮度统计值。单图和批量均以全分辨率原图分流，仅处理 enhance_strong。其他帧单图保留当前画面，批量跳过且不导出。

## 技术选择

[直方图匹配文档](https://scikit-image.org/docs/stable/auto_examples/color_exposure/plot_histogram_matching.html)介绍了逐通道匹配。对照采用离散逆累积分布，可能改变安全色与亮窗。[Zero-DCE](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf)用曲线调节明暗。[LRFT](https://doi.org/10.1016/j.patrec.2024.10.013)研究人工构建参考图与局部特征迁移。本项目自行实现局部亮度调整，未引入这些项目的代码、模型或依赖，浏览器可离线使用。

模板中位亮度不在 40 至 210、P90 与 P15 相差不足 25 或过亮面积超过 15% 时拒绝。根据模板与自然结果的 P15、P50 差值按 35% 和 65% 混合，乘 0.6 后限制在 0 至 30，再乘用户强度。P90 控制高光衰减起点。用约 32×32 像素的网格估计局部亮度，双线性插值，全景水平环绕。按局部反差调整增益，高色度按比例调整 RGB，近灰区域主要加等量亮度。峰值不高于 4 或达到 210 的像素不变。模板不提供纹理或白平衡，也不用于压暗偏亮照片。

~~~js
const profile = GisImagePipeline.createToneReference(referenceImageData, { is360: true });
const opts = { is360: true };
if (GisImagePipeline.diagnose(original, opts).action === 'enhance_strong') {
  const out = await GisImagePipeline.enhanceNeural(original, { ...opts, darkMode: 'natural' });
  GisImagePipeline.applyToneReference(out, profile, 0.75, opts); // 原地修改 out，返回基础增量
}
~~~

## 现场试验

使用前次 640×320 WASM 推理、5760×2880 自然模式 PNG。以第 10 张 1795421682479.jpg 原图为模板，P15、P50、P90 分别为 63、135、185。按清单 IQA，第 1、6 张拦截，第 9、10 张跳过，处理第 2、3、4、5、7、8 张，强度 75%。全景顶部 2073 行逐像素统计，各帧等权，无纬度加权。与上次 10 帧统计口径不同。

| 方法 | 亮度均值 | Y < 25 | Y > 245 | 强边缘对比度 | 平坦暗区相邻差 | 接缝差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 自然模式 | 63.62 | 8.26% | 0.046% | 20.03 | 0.127 | 0.858 |
| 逐通道直方图匹配 | 133.83 | 2.41% | 2.852% | 15.35 | 0.346 | 1.709 |
| 全局限幅曲线 | 78.11 | 1.05% | 0.046% | 17.18 | 0.161 | 0.864 |
| 局部参考提亮 | 81.95 | 0.34% | 0.046% | 19.31 | 0.149 | 0.883 |

Y 为 0.2126R + 0.7152G + 0.0722B。强边缘、平坦暗区定义沿用[采样评估](sampling-review.md)。接缝差为首末列亮度绝对差均值。局部方案较自然模式强边缘均值降低约 3.6%，平坦暗区相邻差上升约 17.6%。Node 单次附加用时 559 至 1355 ms，中位数约 0.60 秒，不含推理。高光保护针对 JPEG 导出前。调参与评估用了同一批图，未测跨项目泛化、识别准确率或浏览器耗时。

运行 node demo/test/test-reference.js 验证边界。客户数据及本地重测脚本在 Git 忽略的 test-output/site10 下。从仓库根目录运行 node test-output/site10/reference.cjs 依赖前次 PNG、同级 bocaccio 样本目录、Python、Pillow、NumPy 和 OpenCV。
