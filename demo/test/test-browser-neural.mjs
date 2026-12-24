/**
 * 100% 纯浏览器端（无头 Edge）实测：
 *   1. WebGPU 硬件加速路径（独显/现代核显电脑）
 *   2. 纯 CPU WASM 路径（强制关闭 GPU，模拟国产化 统信UOS/银河麒麟/无独显办公电脑）
 *   3. 零后端、零 COOP/COEP 响应头，直接输出纯浏览器端实拍复原对比图！
 *
 * 运行：node demo/test/test-browser-neural.mjs
 */
import http from 'http';
import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..', '..');
const DATA_ROOT = 'E:\\桌面\\临时\\周正洋测试-20261223114952\\图像优化2K测试\\图像优化2K测试';
const OUT_DIR = path.resolve(ROOT, 'test-output');
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.css': 'text/css; charset=utf-8',
  '.jpg': 'image/jpeg'
};

function runnerHtml() {
  return `<!DOCTYPE html><html><head><meta charset="utf-8"></head><body>
<script src="/demo/libs/ort/ort.webgpu.min.js"></script>
<script src="/demo/js/jpeg-metadata.js"></script>
<script src="/demo/js/auto-diagnose.js"></script>
<script src="/demo/js/webgl-shaders.js"></script>
<script src="/demo/js/ai-enhancer.js"></script>
<script src="/demo/js/image-processing.js"></script>
<script>
SiteNeuralEnhancer.configure({
  modelUrl: '/demo/models/hvi_cidnet_lolv2_web.onnx',
  wasmBase: '/demo/libs/ort/'
});

async function load2k(url) {
  const blob = await (await fetch(url)).blob();
  const bmp = await createImageBitmap(blob);
  const w = 2048, h = 1024;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  return ctx.getImageData(0, 0, w, h);
}

function stats(imgData) {
  const m = SiteAutoDiagnose.analyzeImage(imgData, { is360: true });
  const W = imgData.width, H = imgData.height, d = imgData.data;
  let seam = 0;
  for (let y = 0; y < H; y++) {
    const a = y * W * 4, b = (y * W + W - 1) * 4;
    seam += (Math.abs(d[a]-d[b]) + Math.abs(d[a+1]-d[b+1]) + Math.abs(d[a+2]-d[b+2])) / 3;
  }
  return {
    luma: Number(m.meanLuma.toFixed(1)),
    dark25: Number((m.dark25Ratio * 100).toFixed(1)),
    overexp: Number((m.overexpRatio * 100).toFixed(2)),
    seam: Number((seam / H).toFixed(2))
  };
}

function makeCompareB64(orig, enh, label) {
  const pw = 1440, ph = 720, hdr = 38;
  const c = document.createElement('canvas');
  c.width = pw; c.height = (ph + hdr) * 2;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, c.width, c.height);
  function draw(img, row, title, col) {
    const y0 = row * (ph + hdr);
    ctx.fillStyle = '#1e293b'; ctx.fillRect(0, y0, pw, hdr);
    ctx.fillStyle = col; ctx.fillRect(0, y0, 8, hdr);
    ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 18px "Microsoft YaHei", sans-serif';
    ctx.fillText(title, 16, y0 + 25);
    const t = document.createElement('canvas'); t.width = img.width; t.height = img.height;
    t.getContext('2d').putImageData(img, 0, 0);
    ctx.drawImage(t, 0, y0 + hdr, pw, ph);
  }
  const s0 = stats(orig), s1 = stats(enh);
  draw(orig, 0, '1. 原始影像 | 亮度 ' + s0.luma + ' / 暗区 ' + s0.dark25 + '%', '#94a3b8');
  draw(enh,  1, '2. ' + label + ' | 亮度 ' + s1.luma + ' / 暗区 ' + s1.dark25 + '% / 过曝 ' + s1.overexp + '% / 360°接缝差 ' + s1.seam, '#10b981');
  return c.toDataURL('image/jpeg', 0.92).split(',')[1];
}

window.runBrowserTest = async function () {
  const out = { runs: [], images: {} };
  const img1 = await load2k('/data/images/1795421668979.jpg');
  const img2 = await load2k('/data/images/1795421706479.jpg');

  // 1) Auto (WebGPU 优先)
  const r1 = await GisImagePipeline.enhanceNeural(img1, { is360: true, preferBackend: 'auto' });
  out.runs.push({ name: '1795421668979 (auto/WebGPU)', backend: r1._backend, size: r1._inferSize, inferMs: r1._inferMs, totalMs: r1._elapsedMs, stats: stats(r1) });
  out.images['browser_web_1795421668979.jpg'] = makeCompareB64(img1, r1, '纯浏览器端 HVI-CIDNet (' + r1._backend.toUpperCase() + ' ' + r1._inferSize + ' · 推理 ' + r1._inferMs + 'ms / 总计 ' + r1._elapsedMs + 'ms)');

  const r2 = await GisImagePipeline.enhanceNeural(img2, { is360: true, preferBackend: 'auto' });
  out.runs.push({ name: '1795421706479 (auto/WebGPU)', backend: r2._backend, size: r2._inferSize, inferMs: r2._inferMs, totalMs: r2._elapsedMs, stats: stats(r2) });
  out.images['browser_web_1795421706479.jpg'] = makeCompareB64(img2, r2, '纯浏览器端 HVI-CIDNet (' + r2._backend.toUpperCase() + ' ' + r2._inferSize + ' · 推理 ' + r2._inferMs + 'ms / 总计 ' + r2._elapsedMs + 'ms)');

  // 2) 强制纯 CPU WASM（模拟无独显国产化电脑：统信 UOS / 银河麒麟 / 普通办公本）
  const rWasm = await GisImagePipeline.enhanceNeural(img1, { is360: true, preferBackend: 'wasm', inferWidth: 512 });
  out.runs.push({ name: '1795421668979 (强制纯CPU WASM·模拟国产/无独显)', backend: rWasm._backend, size: rWasm._inferSize, inferMs: rWasm._inferMs, totalMs: rWasm._elapsedMs, stats: stats(rWasm) });
  return out;
};
</script></body></html>`;
}

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (u === '/test.html') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(runnerHtml());
    return;
  }
  const fp = u.startsWith('/data/')
    ? path.join(DATA_ROOT, u.slice(6))
    : path.join(ROOT, u.slice(1));
  if (!fs.existsSync(fp) || fs.statSync(fp).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(fp).toLowerCase()] || 'application/octet-stream' });
  fs.createReadStream(fp).pipe(res);
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const cdpPort = 9820 + Math.floor(Math.random() * 100);
const prof = path.join(OUT_DIR, '_edge_ort_' + Date.now());
const proc = spawn(EDGE_PATH, [
  '--headless=new', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${prof}`,
  '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu', '--enable-webgl', '--ignore-gpu-blocklist',
  `http://127.0.0.1:${port}/test.html`
], { stdio: 'ignore' });

let wsUrl = null;
for (let i = 0; i < 40; i++) {
  await new Promise(r => setTimeout(r, 250));
  try {
    const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
    const p = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
    if (p) { wsUrl = p.webSocketDebuggerUrl; break; }
  } catch {}
}
const ws = new WebSocket(wsUrl);
await new Promise((resolve, reject) => { ws.addEventListener('open', resolve); ws.addEventListener('error', reject); });
let seq = 0; const pending = new Map(); const errs = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id).resolve(m.result); pending.delete(m.id); }
  else if (m.method === 'Runtime.exceptionThrown') errs.push(m.params.exceptionDetails?.text || 'err');
});
const send = (method, params = {}) => new Promise(resolve => { const id = ++seq; pending.set(id, { resolve }); ws.send(JSON.stringify({ id, method, params })); });

try {
  await send('Runtime.enable');
  for (let i = 0; i < 40; i++) {
    const chk = await send('Runtime.evaluate', { expression: 'typeof window.runBrowserTest === "function"', returnByValue: true });
    if (chk.result?.value) break;
    await new Promise(r => setTimeout(r, 200));
  }
  const res = await send('Runtime.evaluate', { expression: 'window.runBrowserTest()', awaitPromise: true, returnByValue: true });
  if (res.exceptionDetails) throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
  const data = res.result.value;
  console.log('\n=== 纯浏览器端 HVI-CIDNet (4.03MB ONNX) 实测结果 ===');
  for (const r of data.runs) {
    console.log(`  [${r.name}] 后端=${r.backend} | 尺度=${r.size} | 推理=${r.inferMs}ms | 总计(含2K引导上采样)=${r.totalMs}ms | 亮度=${r.stats.luma} 暗区=${r.stats.dark25}% 过曝=${r.stats.overexp}% 接缝差=${r.stats.seam}`);
  }
  console.log('浏览器页面异常数:', errs.length);
  for (const [k, b64] of Object.entries(data.images)) {
    const p = path.join(OUT_DIR, k);
    fs.writeFileSync(p, Buffer.from(b64, 'base64'));
    console.log('已保存纯浏览器端实拍对比图:', p);
  }
} finally {
  ws.close(); proc.kill(); server.close();
  setTimeout(() => { try { fs.rmSync(prof, { recursive: true, force: true }); } catch {} }, 800);
}
