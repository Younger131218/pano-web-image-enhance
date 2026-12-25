// node demo/test/test-sampling.js [旧版 ai-enhancer.js 路径]
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { pathToFileURL } = require('node:url');
const diagnose = require('../js/auto-diagnose.js');
const ort = require('../libs/ort/ort.webgpu.min.js');

function stripes(phase, vertical = true, width = 1024, height = 512) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const pos = vertical ? i % width : Math.floor(i / width);
    const value = (pos + phase) % 4 === 0 ? 0 : 120;
    data.fill(value, i * 4, i * 4 + 3);
    data[i * 4 + 3] = 255;
  }
  return { data, width, height };
}

function testDiagnosis() {
  for (const vertical of [true, false]) {
    for (let phase = 0; phase < 4; phase++) {
      const img = stripes(phase, vertical);
      const metrics = diagnose.analyzeImage(img);
      assert.ok(Math.abs(metrics.meanLuma - 90) < 2);
      assert.ok(Math.abs(metrics.dark25Ratio - 0.25) < 0.015);
      assert.equal(metrics.meanLuma, diagnose.analyzeImage(img).meanLuma);
      assert.notEqual(diagnose.route(metrics).action, 'reject');
    }
  }
}

async function run(oldPath) {
  testDiagnosis();
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = pathToFileURL(__dirname + '/../libs/ort/').href;
  const session = await ort.InferenceSession.create(
    fs.readFileSync(__dirname + '/../models/hvi_cidnet_lolv2_web.onnx'),
    { executionProviders: ['wasm'] }
  );
  try {
    // 使用本地模型字节，避免 Node 通过浏览器相对 URL 加载资源。
    const context = {
      module: { exports: {} }, Math, Float32Array, Uint8ClampedArray, performance,
      ort: { Tensor: ort.Tensor, env: { wasm: {} }, InferenceSession: { create: async () => session } }
    };
    vm.runInNewContext(fs.readFileSync(oldPath || __dirname + '/../js/ai-enhancer.js', 'utf8'), context);
    const api = context.module.exports;
    const strengths = [], means = [];
    for (let phase = 0; phase < 4; phase++) {
      const img = stripes(phase, true, 512, 256);
      const out = await api.enhance(img, { is360: true, inferWidth: 128 });
      strengths.push(out._appliedStrength);
      let sum = 0;
      for (let i = 0; i < out.data.length; i += 4) {
        sum += 0.299 * out.data[i] + 0.587 * out.data[i + 1] + 0.114 * out.data[i + 2];
        assert.equal(out.data[i + 3], 255);
      }
      means.push(Number((sum / (img.width * img.height)).toFixed(3)));
    }
    console.log({ strengths, means });
    if (!oldPath) {
      assert.deepEqual(strengths, [0.43, 0.43, 0.43, 0.43]);
      assert.ok(Math.max(...means) - Math.min(...means) < 1);
      const odd = stripes(0, false, 513, 257);
      const out = await api.enhance(odd, { is360: false, inferWidth: 128 });
      assert.equal(out._appliedStrength, 0.43);
      // 增强强度为零时必须逐字节不变，包括非不透明像素。
      odd.data[3] = 127;
      const identity = await api.enhance(odd, { strength: 0, inferWidth: 128 });
      assert.deepEqual(identity.data, odd.data);
      // 无纹理输入不应被边缘补偿改变。单独验证平面边界和全景环绕。
      const text = fs.readFileSync(__dirname + '/../js/ai-enhancer.js', 'utf8');
      vm.runInNewContext(text.replace('    configure: configure,', '    restoreEdges: restoreEdges, configure: configure,'), context);
      const restore = context.module.exports.restoreEdges;
      const pixels = values => Uint8ClampedArray.from(values.flatMap(v => [v,v,v,127]));
      const src = pixels([20,50,80,110]);
      const dst = pixels([30,60,90,110]);
      restore(src, dst, 4, 1, false, 1);
      assert.deepEqual(dst, pixels([30,60,88,112]));
      const seam = pixels([30,60,90,110]);
      restore(src, seam, 4, 1, true, 1);
      assert.deepEqual(seam, pixels([28,60,88,113]));
      const flat = pixels([50,50,50,50]);
      restore(flat, flat, 2, 2, true, 1);
      assert.deepEqual(flat, pixels([50,50,50,50]));
    }
  } finally {
    await session.release();
  }
}

if (require.main === module) run(process.argv[2]).catch(err => {
  console.error(err);
  process.exitCode = 1;
});
module.exports = run;
