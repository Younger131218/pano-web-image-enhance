/**
 * Node 算法与元数据单元测试（无需浏览器）
 * 运行：node demo/test/run-tests.js
 */
'use strict';

const assert = require('assert');
const JpegMetadata = require('../js/jpeg-metadata.js');
const Diagnose = require('../js/auto-diagnose.js');
const Shaders = require('../js/webgl-shaders.js');

let passed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log('  [PASS]', name);
  } catch (err) {
    console.error('  [FAIL]', name, '\n   ', err.message);
    process.exitCode = 1;
  }
}

console.log('=== 1. JpegMetadata (EXIF / Orientation / GPano XMP) ===');

function buildSyntheticJpegWithMeta(orientationVal, w, h) {
  // 构造最小合法 EXIF APP1 (Little-Endian TIFF, 含 Orientation Tag 0x0112)
  const tiff = Buffer.alloc(26);
  tiff.write('II', 0, 'ascii');
  tiff.writeUInt16LE(42, 2);
  tiff.writeUInt32LE(8, 4);     // IFD0 offset
  tiff.writeUInt16LE(1, 8);     // 1 entry
  tiff.writeUInt16LE(0x0112, 10); // Orientation
  tiff.writeUInt16LE(3, 12);    // SHORT
  tiff.writeUInt32LE(1, 14);    // count
  tiff.writeUInt16LE(orientationVal, 18); // value
  const exifPayload = Buffer.concat([Buffer.from('Exif\0\0', 'ascii'), tiff]);
  const app1Exif = Buffer.alloc(4 + exifPayload.length);
  app1Exif[0] = 0xff; app1Exif[1] = 0xe1;
  app1Exif.writeUInt16BE(exifPayload.length + 2, 2);
  exifPayload.copy(app1Exif, 4);

  // 构造 GPano XMP APP1
  const xmpHeader = 'http://ns.adobe.com/xap/1.0/\0';
  const xmpXml = `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:GPano="http://ns.google.com/photos/1.0/panorama/" GPano:ProjectionType="equirectangular" GPano:FullPanoWidthPixels="${w}" GPano:FullPanoHeightPixels="${h}"/></rdf:RDF></x:xmpmeta>`;
  const xmpPayload = Buffer.from(xmpHeader + xmpXml, 'utf8');
  const app1Xmp = Buffer.alloc(4 + xmpPayload.length);
  app1Xmp[0] = 0xff; app1Xmp[1] = 0xe1;
  app1Xmp.writeUInt16BE(xmpPayload.length + 2, 2);
  xmpPayload.copy(app1Xmp, 4);

  // SOI + APP1(EXIF) + APP1(XMP) + SOS + EOI
  return Buffer.concat([
    Buffer.from([0xff, 0xd8]),
    app1Exif,
    app1Xmp,
    Buffer.from([0xff, 0xda, 0x00, 0x04, 0x00, 0x00, 0xff, 0xd9])
  ]);
}

test('extract 正确识别 EXIF + GPano equirectangular 并归正 Orientation=1', () => {
  const src = buildSyntheticJpegWithMeta(6, 5760, 2880);
  const meta = JpegMetadata.extract(src);
  assert.strictEqual(meta.isJpeg, true);
  assert.strictEqual(meta.hasExif, true);
  assert.strictEqual(meta.hasGpano, true);
  assert.strictEqual(meta.isEquirectangular, true);
  assert.strictEqual(meta.segments.length, 2);
  // 检查 Orientation 已被置为 1（位于 seg[10+18] = offset 28）
  const dv = new DataView(meta.segments[0].buffer, meta.segments[0].byteOffset, meta.segments[0].byteLength);
  assert.strictEqual(dv.getUint16(28, true), 1);
});

test('inject 正确回写 EXIF + GPano 并同步更新缩放后的宽高', () => {
  const src = buildSyntheticJpegWithMeta(3, 5760, 2880);
  const meta = JpegMetadata.extract(src);
  const cleanJpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x06, 0x4a, 0x46, 0x49, 0x46, 0xff, 0xda, 0x00, 0x02, 0xff, 0xd9]);
  const injected = JpegMetadata.inject(cleanJpeg, meta, { width: 4096, height: 2048 });
  const reMeta = JpegMetadata.extract(injected);
  assert.strictEqual(reMeta.hasExif, true);
  assert.strictEqual(reMeta.hasGpano, true);
  assert.strictEqual(reMeta.isEquirectangular, true);
  const xmpStr = Buffer.from(reMeta.segments[1]).toString('utf8');
  assert.ok(xmpStr.includes('GPano:FullPanoWidthPixels="4096"'));
  assert.ok(xmpStr.includes('GPano:FullPanoHeightPixels="2048"'));
});

console.log('\n=== 2. SiteAutoDiagnose (天底排除 / 球面积加权 / IQA 四档分流) ===');

function makeSolidImage(w, h, r, g, b, bottomBandRgb) {
  const data = new Uint8ClampedArray(w * h * 4);
  const cutY = Math.floor(h * 0.72);
  for (let y = 0; y < h; y++) {
    const useBot = bottomBandRgb && y >= cutY;
    const rr = useBot ? bottomBandRgb[0] : r;
    const gg = useBot ? bottomBandRgb[1] : g;
    const bb = useBot ? bottomBandRgb[2] : b;
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      data[i] = rr; data[i + 1] = gg; data[i + 2] = bb; data[i + 3] = 255;
    }
  }
  return { data, width: w, height: h };
}

function makeRichScene(w, h, baseLuma, span) {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = Math.max(0, Math.min(255, Math.round(baseLuma + Math.sin(x * 0.13) * Math.cos(y * 0.11) * span)));
      const i = (y * w + x) * 4;
      data[i] = v; data[i + 1] = v; data[i + 2] = v; data[i + 3] = 255;
    }
  }
  return { data, width: w, height: h };
}

test('360° 全景检测与天底 28% 安全帽/发光平板排除有效', () => {
  assert.strictEqual(Diagnose.detectIs360(5760, 2880), true);
  assert.strictEqual(Diagnose.detectIs360(4000, 3000), false);

  // 上方 72% 全是亮度 20，下方 28% 全是纯白 255（模拟安全帽+平板）
  const img = makeSolidImage(1024, 512, 20, 20, 20, [255, 255, 255]);
  const m = Diagnose.analyzeImage(img, { is360: true });
  assert.ok(Math.abs(m.meanLuma - 20) < 0.5, '排除天底后亮度应为 ~20，实际为 ' + m.meanLuma);
});

test('四档分流：死黑废帧被准确拦截（reject），防止 AI 无中生有', () => {
  const deadBlack = makeSolidImage(1024, 512, 5, 5, 5, [220, 200, 20]);
  const m = Diagnose.analyzeImage(deadBlack, { is360: true });
  const r = Diagnose.route(m, { iqaScore: 1.05 });
  assert.strictEqual(r.action, 'reject');
});

test('四档分流：高分但漏判的极暗场景被自动兜底为 enhance_strong', () => {
  const missedDark = makeRichScene(1024, 512, 24, 18);
  const m = Diagnose.analyzeImage(missedDark, { is360: true });
  const r = Diagnose.route(m, { iqaScore: 2.98 });
  assert.strictEqual(r.action, 'enhance_strong');
  assert.ok(r.suggestedParams.shadowRecovery > 45);
});

test('四档分流：高分且光线优良图不重修（skip 或 enhance_mild）', () => {
  const clean = makeRichScene(1024, 512, 115, 55);
  const m = Diagnose.analyzeImage(clean, { is360: true });
  const r = Diagnose.route(m, { iqaScore: 3.01 });
  assert.ok(r.action === 'skip' || r.action === 'enhance_mild', '实际: ' + r.action);
});

test('四档分流：非极暗但存在明显水平运动拖影/模糊时路由至 ai_blur_artifact', () => {
  // 构造亮度充足(95)但被严重水平拉丝拖影(横向几乎恒定、纵向有条纹)的运动拖影图
  const w = 1024, h = 512;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const band = Math.round(95 + Math.sin(y * 0.25) * 45);
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const v = Math.max(0, Math.min(255, band + Math.round(Math.sin(x * 0.01) * 4)));
      data[i] = v; data[i + 1] = v; data[i + 2] = v; data[i + 3] = 255;
    }
  }
  const m = Diagnose.analyzeImage({ data, width: w, height: h }, { is360: true });
  const r = Diagnose.route(m, { iqaScore: 2.15 });
  assert.strictEqual(r.action, 'ai_blur_artifact', '拖影图应路由给 AI，实际: ' + r.action + ' smear=' + m.smearRatio + ' blur=' + m.blurScore);
});

test('一键参数推导：strength=0 时严格为中性恒等参数', () => {
  const img = makeRichScene(1024, 512, 30, 20);
  const m = Diagnose.analyzeImage(img, { is360: true });
  const p0 = Diagnose.deriveAutoParams(m, 0);
  assert.strictEqual(p0.exposureEV, 0);
  assert.strictEqual(p0.gamma, 1.0);
  assert.strictEqual(p0.shadowRecovery, 20);
  assert.strictEqual(p0.highlightCompression, 20);
  assert.strictEqual(p0.dehaze, 0);
  assert.strictEqual(p0.denoise, 0);
  assert.strictEqual(p0.usmSharpen, 0);
});

console.log('\n=== 3. GLSL Shader 模块完整性检查 ===');
test('全部 17 个 GLSL ES 3.00 着色器源码存在且包含 #version 300 es', () => {
  const keys = Object.keys(Shaders);
  assert.strictEqual(keys.length, 17);
  keys.forEach((k) => {
    assert.ok(Shaders[k].includes('#version 300 es'), k + ' 缺少 #version 300 es');
  });
});

console.log(`\n单元测试完成：${passed} 项通过。`);
