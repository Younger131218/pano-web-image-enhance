/**
 * 生成 10 组（差 / 中 / 好全覆盖）5760×2880 全分辨率 A/B 测试集
 * =====================================================================
 * 100% 在真实无头 Edge 浏览器中运行我们的纯前端 Web 引擎（HVI-CIDNet 4.03MB ONNX + 引导上采样），
 * 输出：
 *   ab_test_10_samples/
 *   ├── 00_原图_original/             10 张原始 5760×2880 全景图
 *   ├── 01_Web端优化结果_web_out/     10 张纯 Web 端全分辨率优化结果（原文件名，可直接喂给 AI 二次优化）
 *   ├── 02_AI二次优化结果_ai_stage2/  空目录，供用户放入 AI 二次优化后的成果
 *   └── manifest_10_samples.json      每张图的初评分数、质量分级、原图/Web优化后指标与耗时
 *
 * 运行：node demo/test/generate-10-ab-samples.mjs
 */
import http from 'http';
import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..', '..');
const DATA_ROOT = 'E:\\桌面\\临时\\周正洋测试-20261223114952\\图像优化2K测试\\图像优化2K测试\\images';
const AB_ROOT = path.resolve(ROOT, 'ab_test_10_samples');
const DIR_ORIG = path.join(AB_ROOT, '00_原图_original');
const DIR_WEB = path.join(AB_ROOT, '01_Web端优化结果_web_out');
const DIR_AI2 = path.join(AB_ROOT, '02_AI二次优化结果_ai_stage2');
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';

fs.mkdirSync(DIR_ORIG, { recursive: true });
fs.mkdirSync(DIR_WEB, { recursive: true });
fs.mkdirSync(DIR_AI2, { recursive: true });

const SAMPLES = [
  // 【差 · <2.0 分】3 组
  { file: '1795421713479.jpg', tier: '差 (极暗底线)',     iqaBefore: 1.081, note: '原图几乎死黑，之前单跑 AI 幻觉成纯白弧形展厅' },
  { file: '1795421774479.jpg', tier: '差 (暗区含设备)',   iqaBefore: 1.669, note: '暗区+红白柱+背景绿色剪叉车，之前单跑 AI 抹掉了剪叉车' },
  { file: '1795421781479.jpg', tier: '差 (暗区含围挡)',   iqaBefore: 1.934, note: '暗区+红安全围挡，之前单跑 AI 把围挡改写成红砖墙' },
  // 【中 · 2.0~2.7 分】4 组（常规主力区间）
  { file: '1795421668979.jpg', tier: '中 (偏暗弱光)',     iqaBefore: 2.023, note: '弱光偏暗、红围挡+安全帽+暗通道，主力提质样本' },
  { file: '1795421706479.jpg', tier: '中 (暗区+亮窗)',    iqaBefore: 2.028, note: '大面积暗区+亮窗+右侧穿孔护栏，测去噪与网孔锐度' },
  { file: '1795421781979.jpg', tier: '中 (中低分偏暗)',   iqaBefore: 2.317, note: '2.3分偏暗通道，验证暗部构件忠实度' },
  { file: '1795421740479.jpg', tier: '中 (顶灯眩光+跨缝)', iqaBefore: 2.674, note: '地下室顶灯眩光+木方堆垛+安全帽横跨 360° 接缝' },
  // 【好 · >=2.8 分】3 组（含 1 张高分漏判暗帧 + 2 张真正优良图）
  { file: '1795421710479.jpg', tier: '好-异常 (高分漏判极暗)', iqaBefore: 2.981, note: '评分 2.98 但实测亮度仅 11.6，验证 IQA 漏判兜底' },
  { file: '1795421679979.jpg', tier: '好 (大光比明亮)',   iqaBefore: 3.016, note: '左侧窗洞过曝+中间暗走廊+工人，测高光保护与温和提暗' },
  { file: '1795421682479.jpg', tier: '好 (优良样板)',     iqaBefore: 3.014, note: '光线充沛、「中建科工」背心清晰，测自适应克制不降质' },
];

// 先拷贝 10 张原图到 00_原图_original/
for (const s of SAMPLES) {
  fs.copyFileSync(path.join(DATA_ROOT, s.file), path.join(DIR_ORIG, s.file));
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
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

function calcStats(imgData) {
  const m = SiteAutoDiagnose.analyzeImage(imgData, { is360: true });
  const W = imgData.width, H = imgData.height, d = imgData.data;
  let seam = 0;
  for (let y = 0; y < H; y += 2) {
    const a = y * W * 4, b = (y * W + W - 1) * 4;
    seam += (Math.abs(d[a]-d[b]) + Math.abs(d[a+1]-d[b+1]) + Math.abs(d[a+2]-d[b+2])) / 3;
  }
  return {
    luma: Number(m.meanLuma.toFixed(1)),
    p50: m.p50, p90: m.p90,
    dark25: Number((m.dark25Ratio * 100).toFixed(1)),
    overexp: Number((m.overexpRatio * 100).toFixed(2)),
    entropy: Number(m.entropy.toFixed(2)),
    seam: Number((seam / (H / 2)).toFixed(2))
  };
}

window.processOneFull5760 = async function (fname) {
  const resp = await fetch('/orig/' + fname);
  const origBuf = await resp.arrayBuffer();
  const meta = JpegMetadata.extract(origBuf);
  const blob = new Blob([origBuf], { type: 'image/jpeg' });
  const bmp = await createImageBitmap(blob);
  const W = bmp.width, H = bmp.height;

  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d');
  ctx.drawImage(bmp, 0, 0, W, H);
  bmp.close();
  const srcData = ctx.getImageData(0, 0, W, H);
  const origStats = calcStats(srcData);

  // 执行纯浏览器端 HVI-CIDNet + 亮度自适应强度 + 360° 无缝引导上采样到全分辨率 5760×2880
  const outData = await GisImagePipeline.enhanceNeural(srcData, {
    is360: true,
    strength: 'auto',
    preferBackend: 'auto'
  });
  const webStats = calcStats(outData);

  ctx.putImageData(outData, 0, 0);
  const outBlob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.94));
  const finalBlob = await JpegMetadata.injectIntoBlob(outBlob, meta, { width: W, height: H });

  // 通过 POST 回传给本地 Node 落盘，避免大 base64 经 CDP 传输
  const upResp = await fetch('/save/' + encodeURIComponent(fname), {
    method: 'POST',
    body: await finalBlob.arrayBuffer()
  });
  if (!upResp.ok) throw new Error('保存失败: ' + upResp.status);

  return {
    file: fname,
    resolution: W + 'x' + H,
    backend: outData._backend,
    inferSize: outData._inferSize,
    appliedStrength: outData._appliedStrength,
    inferMs: Number(outData._inferMs),
    totalMs: Number(outData._elapsedMs),
    origStats,
    webStats,
    outputSizeKB: Math.round(finalBlob.size / 1024)
  };
};
</script></body></html>`;
}

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  if (req.method === 'POST' && u.startsWith('/save/')) {
    const fname = path.basename(u.slice(6));
    const chunks = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      fs.writeFileSync(path.join(DIR_WEB, fname), Buffer.concat(chunks));
      res.writeHead(200); res.end('ok');
    });
    return;
  }
  if (u === '/batch10.html') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(runnerHtml());
    return;
  }
  const fp = u.startsWith('/orig/')
    ? path.join(DIR_ORIG, path.basename(u.slice(6)))
    : path.join(ROOT, u.slice(1));
  if (!fs.existsSync(fp) || fs.statSync(fp).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(fp).toLowerCase()] || 'application/octet-stream' });
  fs.createReadStream(fp).pipe(res);
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const cdpPort = 9860 + Math.floor(Math.random() * 100);
const prof = path.join(ROOT, 'test-output', '_edge_ab10_' + Date.now());
const proc = spawn(EDGE_PATH, [
  '--headless=new', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${prof}`,
  '--no-first-run', '--no-default-browser-check', '--enable-unsafe-webgpu', '--enable-webgl', '--ignore-gpu-blocklist',
  `http://127.0.0.1:${port}/batch10.html`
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
let seq = 0; const pending = new Map();
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id).resolve(m.result); pending.delete(m.id); }
});
const send = (method, params = {}) => new Promise(resolve => { const id = ++seq; pending.set(id, { resolve }); ws.send(JSON.stringify({ id, method, params })); });

try {
  await send('Runtime.enable');
  for (let i = 0; i < 40; i++) {
    const chk = await send('Runtime.evaluate', { expression: 'typeof window.processOneFull5760 === "function"', returnByValue: true });
    if (chk.result?.value) break;
    await new Promise(r => setTimeout(r, 200));
  }

  const manifest = [];
  console.log('=== 开始在真实浏览器中全分辨率 (5760×2880) 生成 10 组 Web 端优化结果 ===');
  for (const s of SAMPLES) {
    const ev = await send('Runtime.evaluate', {
      expression: `window.processOneFull5760(${JSON.stringify(s.file)})`,
      awaitPromise: true,
      returnByValue: true
    });
    if (ev.exceptionDetails) throw new Error(ev.exceptionDetails.exception?.description || ev.exceptionDetails.text);
    const r = ev.result.value;
    const item = { ...s, ...r };
    manifest.push(item);
    console.log(`  [${s.tier}] ${s.file} (初评 ${s.iqaBefore}) | 强度=${r.appliedStrength} | ${r.backend} ${r.inferMs}ms / 5.7K总计 ${r.totalMs}ms | 亮度 ${r.origStats.luma}->${r.webStats.luma} | 暗区 ${r.origStats.dark25}%->${r.webStats.dark25}% | 过曝 ${r.webStats.overexp}% | 接缝差 ${r.webStats.seam}`);
  }

  fs.writeFileSync(path.join(AB_ROOT, 'manifest_10_samples.json'), JSON.stringify(manifest, null, 2), 'utf8');
  console.log('\n全部 10 组 5760×2880 样本已生成完毕！目录：', AB_ROOT);
} finally {
  ws.close(); proc.kill(); server.close();
  setTimeout(() => { try { fs.rmSync(prof, { recursive: true, force: true }); } catch {} }, 800);
}
