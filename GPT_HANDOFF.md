# GPT / Codex 交接 · 2026-12-25

## 用户已认可的效果

用户满意的是对比页里的「自然模式」。基线提交为 47e53877f3c332acce20d864cba6bce65b9f678d，起点为 8f6a8f4。自然模式不调用参考模板。后续 AI 请保留这个默认效果，试验另开分支，保留同图对比。

精确复现本轮全景对照时使用原始 RGBA 输入和以下参数。工作台默认推理宽度随设备变化，WASM 默认 512，WebGPU 默认 640，逐像素结果可能不同。

~~~js
const out = await GisImagePipeline.enhanceNeural(original, {
  is360: true, darkMode: 'natural', strength: 'auto',
  preferBackend: 'wasm', inferWidth: 640
});
~~~

- 自然模式使用离线 HVI-CIDNet、面积降采样、引导上采样及有限边缘补偿。详见[实测报告](demo/test/sampling-review.md)。
- 第二次提交加入独立的「按参考图提亮」入口。仅显式使用该入口时才在自然结果上叠加参考调整。75% 是实验设置，用户尚未确认参考模式优于自然模式。参见[参考图报告](demo/test/reference-review.md)。
- 客户现场图和对比输出不入库。本机数据在同级 bocaccio/ab_test_10_samples，结果在 test-output/site10。自然结果为文件名后缀 .2.png，模板试验为 .ref.png。
- 用 python serve.py 启动，打开 http://127.0.0.1:8139/demo/index.html 。回归命令为 node demo/test/run-tests.js、node demo/test/test-sampling.js 和 node demo/test/test-reference.js。最后一项从第二次提交开始提供。
- 10 帧参与调参，未独立验收。建议后续以自然模式为对照，在新场景核查弱光设备、围挡、文字、亮窗和经度接缝，另测识别召回率与浏览器整链路。尚未验证参考模式的完整浏览器交互。不要将亮度改善等同于识别提升。
