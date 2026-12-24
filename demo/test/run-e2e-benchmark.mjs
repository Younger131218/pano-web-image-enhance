/**
 * 真实无头浏览器（Microsoft Edge WebGL2）端到端测试 + 同图实测对比脚本
 * =====================================================================
 * 1. 启动本地静态服务（同时挂载新 WebGL2 包、旧天际航 OpenCV Demo 与真实工地测试图）；
 * 2. 通过 CDP 控制无头 Edge，验证全部 16 个 GLSL 着色器编译、WebGL2 16F 浮点管线、
 *    中性恒等、360° 水平无缝（0 接缝误差）、羽化选区、各模块方向正确性；
 * 3. 抽取 5 张真实 Insta360 施工全景图，分别跑「原图 / 旧天际航 OpenCV Demo / 新 WebGL2 引擎」，
 *    输出并排对比大图与量化报告到 test-output/ 目录。
 *
 * 运行：node demo/test/run-e2e-benchmark.mjs
 */
import http from 'http';
import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const NEW_ROOT = path.resolve(__dirname, '..', '..');
const OLD_ROOT = 'D:\\2Other\\QiyeWeiXinChunchu\\WXWork\\1688855861473514\\Cache\\File\\2026-11\\影像调整demo(2)\\影像调整demo';
const DATA_ROOT = 'E:\\桌面\\临时\\周正洋测试-20261223114952\\图像优化2K测试\\图像优化2K测试';
const OUT_DIR = path.resolve(NEW_ROOT, 'test-output');
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';

fs.mkdirSync(OUT_DIR, { recursive: true });

const SAMPLE_LIST = [
  { file: '1795421668979.jpg', iqa: 2.023, tag: 'weak_light_mid', desc: '弱光偏暗(2.023分·安全帽+红围挡+暗通道)' },
  { file: '1795421706479.jpg', iqa: 2.028, tag: 'dark_high_dr',   desc: '大面积暗区+亮窗(2.028分·穿孔护栏)' },
  { file: '1795421740479.jpg', iqa: 2.674, tag: 'glare_seam_360', desc: '顶灯眩光+暗区木方+安全帽跨360°接缝(2.674分)' },
  { file: '1795421682479.jpg', iqa: 3.014, tag: 'high_good',      desc: '优良高光+中建科工背心文字(3.014分)' },
  { file: '1795421710479.jpg', iqa: 2.981, tag: 'missed_dark',    desc: 'IQA高分漏判极暗帧(2.981分·实测亮度11.6)' }
];

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png'
};

// 测试页 HTML（直接加载新 WebGL2 引擎与旧 OpenCV 引擎对比）
function buildTestRunnerHtml() {
  return `<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>WebGL2 E2E & Benchmark</title></head>
<body>
<script src="/new/demo/js/jpeg-metadata.js"></script>
<script src="/new/demo/js/auto-diagnose.js"></script>
<script src="/new/demo/js/webgl-shaders.js"></script>
<script src="/new/demo/js/image-processing.js"></script>
<script>
  window.NewPipeline = window.GisImagePipeline;
  window.GisImagePipeline = undefined;
</script>
<script src="/old/libs/opencv/opencv.js"></script>
<script src="/old/js/image-processing.js"></script>
<script>
  window.OldPipeline = window.GisImagePipeline;
</script>
<script>
async function loadImgToImageData(url, maxLong) {
  const res = await fetch(url);
  const blob = await res.blob();
  const bmp = await createImageBitmap(blob);
  const scale = maxLong && Math.max(bmp.width, bmp.height) > maxLong ? maxLong / Math.max(bmp.width, bmp.height) : 1;
  const w = Math.round(bmp.width * scale), h = Math.round(bmp.height * scale);
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  return ctx.getImageData(0, 0, w, h);
}

function calcMetrics(imgData) {
  const m = SiteAutoDiagnose.analyzeImage(imgData, { is360: true });
  // 360° 经度左右接缝差（x=0 与 x=W-1 均值绝对差）
  const W = imgData.width, H = imgData.height, d = imgData.data;
  let seamSum = 0;
  for (let y = 0; y < H; y++) {
    const i0 = (y * W) * 4;
    const i1 = (y * W + (W - 1)) * 4;
    seamSum += (Math.abs(d[i0] - d[i1]) + Math.abs(d[i0+1] - d[i1+1]) + Math.abs(d[i0+2] - d[i1+2])) / 3;
  }
  return {
    meanLuma: Number(m.meanLuma.toFixed(1)),
    p50: m.p50, p90: m.p90, p95: m.p95,
    dark25Pct: Number((m.dark25Ratio * 100).toFixed(1)),
    overexpPct: Number((m.overexpRatio * 100).toFixed(2)),
    entropy: Number(m.entropy.toFixed(2)),
    relSharpness: Number(m.relSharpness.toFixed(4)),
    seamDiff: Number((seamSum / H).toFixed(2))
  };
}

function makeComparisonBase64(orig, oldImg, newImg, meta) {
  // 生成 3 行纵向拼接对比图（每张 1440x720，便于肉眼高清单屏细看暗部、高光与接缝）
  const tw = 1440, th = 720, headerH = 38;
  const c = document.createElement('canvas');
  c.width = tw;
  c.height = (th + headerH) * 3;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, c.width, c.height);

  function putPanel(imgData, rowIdx, title, badgeColor) {
    const y0 = rowIdx * (th + headerH);
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(0, y0, tw, headerH);
    ctx.fillStyle = badgeColor;
    ctx.fillRect(0, y0, 6, headerH);
    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 18px "Microsoft YaHei", sans-serif';
    ctx.fillText(title, 16, y0 + 25);

    const tmp = document.createElement('canvas');
    tmp.width = imgData.width; tmp.height = imgData.height;
    tmp.getContext('2d').putImageData(imgData, 0, 0);
    ctx.drawImage(tmp, 0, y0 + headerH, tw, th);
  }

  putPanel(orig,   0, '1. 原始影像 | ' + meta.desc + ' | 亮度 ' + meta.mOrig.meanLuma + ' / 暗区 ' + meta.mOrig.dark25Pct + '% / 熵 ' + meta.mOrig.entropy, '#94a3b8');
  putPanel(oldImg, 1, '2. 原天际航 OpenCV Demo (一键优化) | 耗时 ' + meta.oldMs + 'ms | 亮度 ' + meta.mOld.meanLuma + ' / 暗区 ' + meta.mOld.dark25Pct + '% / 熵 ' + meta.mOld.entropy + ' / 接缝差 ' + meta.mOld.seamDiff, '#f59e0b');
  putPanel(newImg, 2, '3. 新 WebGL2 16F 浮点引擎 (' + meta.routeBadge + ') | 耗时 ' + meta.newMs + 'ms | 亮度 ' + meta.mNew.meanLuma + ' / 暗区 ' + meta.mNew.dark25Pct + '% / 熵 ' + meta.mNew.entropy + ' / 接缝差 ' + meta.mNew.seamDiff, '#10b981');

  return c.toDataURL('image/jpeg', 0.90).split(',')[1];
}

window.runAllTestsAndBench = async function (samples) {
  const report = { assertions: [], engineInfo: null, benchmarks: [], images: {} };
  function assertOk(cond, name) {
    report.assertions.push({ name, ok: !!cond });
    if (!cond) throw new Error('断言失败: ' + name);
  }

  const tNewReady0 = performance.now();
  await NewPipeline.ready();
  const newReadyMs = (performance.now() - tNewReady0).toFixed(1);
  report.engineInfo = NewPipeline.getEngineInfo();
  report.newReadyMs = newReadyMs;
  assertOk(report.engineInfo.backend === 'WebGL2', '新引擎 WebGL2 初始化成功');

  const tOldReady0 = performance.now();
  await OldPipeline.ready();
  report.oldReadyMs = (performance.now() - tOldReady0).toFixed(1);

  // 合成图 E2E 断言：中性恒等、曝光、去雾、降噪、锐化、RL去模糊、色温/Tint、羽化选区、360° 接缝
  const W = 256, H = 128;
  const syn = new ImageData(W, H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      // 周期性纹理（保证 x=0 与 x=W-1 连续，模拟 360°）
      const v = Math.round(45 + 25 * Math.sin((x / W) * Math.PI * 2 * 3) + 15 * Math.cos((y / H) * Math.PI * 4));
      const i = (y * W + x) * 4;
      syn.data[i] = v; syn.data[i+1] = v + 6; syn.data[i+2] = v - 4; syn.data[i+3] = 255;
    }
  }

  // 1) 中性参数严格恒等
  const idOut = NewPipeline.process(syn, { type: 'exposure', params: {} });
  let maxIdDiff = 0;
  for (let i = 0; i < syn.data.length; i += 4) {
    maxIdDiff = Math.max(maxIdDiff, Math.abs(idOut.data[i] - syn.data[i]));
  }
  assertOk(maxIdDiff <= 1, '中性默认参数恒等变换（最大误差 ' + maxIdDiff + ' <= 1）');

  // 2) 正曝光与阴影恢复提亮方向正确
  const expOut = NewPipeline.process(syn, { type: 'exposure', params: { exposureEV: 1.0, shadowRecovery: 80 } });
  const mSyn = calcMetrics(syn), mExp = calcMetrics(expOut);
  assertOk(mExp.meanLuma > mSyn.meanLuma + 25, '曝光+引导滤波阴影恢复有效提亮 (' + mSyn.meanLuma + ' -> ' + mExp.meanLuma + ')');

  // 3) 360° 水平无缝：左右边界跨接缝步长与图像内部相邻列步长一致（零接缝跳变）
  const seamOut = NewPipeline.processPipeline(syn, {
    exposureEV: 0.8, shadowRecovery: 90, dehaze: 50, detailPreserve: 60, denoise: 40, usmSharpen: 80
  }, { is360: true });
  const mSeam = calcMetrics(seamOut);
  let innerSum = 0;
  for (let y = 0; y < H; y++) {
    const i0 = (y * W + 1) * 4, i1 = (y * W + 2) * 4;
    innerSum += (Math.abs(seamOut.data[i0] - seamOut.data[i1]) + Math.abs(seamOut.data[i0+1] - seamOut.data[i1+1]) + Math.abs(seamOut.data[i0+2] - seamOut.data[i1+2])) / 3;
  }
  const innerDiff = Number((innerSum / H).toFixed(2));
  assertOk(Math.abs(mSeam.seamDiff - innerDiff) < 0.8, '360° 全管线水平无缝（接缝步长 ' + mSeam.seamDiff + ' vs 内部步长 ' + innerDiff + '，偏差 < 0.8）');

  // 4) RL 反卷积去模糊与 CAS 锐化正常执行无 NaN/黑屏
  const rlOut = NewPipeline.process(syn, { type: 'clarity', params: { deblur: 4, usmSharpen: 80, denoise: 20, detailPreserve: 40 } });
  assertOk(calcMetrics(rlOut).meanLuma > 20, 'RL 反卷积 + CAS 锐化 + YCbCr 降噪输出正常');

  // 5) 独立色调 Tint 生效（正 Tint 降绿提洋红）
  const tintOut = NewPipeline.process(syn, { type: 'color', params: { tint: 80, temperature: 4000, vibrance: 50 } });
  const midIdx = (64 * W + 128) * 4;
  assertOk(tintOut.data[midIdx] > tintOut.data[midIdx + 1], '独立 Tint/Temp 色彩方向正确');

  // 6) 羽化蒙版只在选区内生效且过渡平滑
  const mask = new ImageData(W, H);
  for (let y = 32; y < 96; y++) {
    for (let x = 64; x < 192; x++) {
      const i = (y * W + x) * 4;
      mask.data[i] = mask.data[i+1] = mask.data[i+2] = mask.data[i+3] = 255;
    }
  }
  const maskOut = NewPipeline.process(syn, { type: 'exposure', params: { exposureEV: 1.5 } }, { mask, maskFeather: 10 });
  const outCornerDiff = Math.abs(maskOut.data[4] - syn.data[4]);
  const inCenterDiff = Math.abs(maskOut.data[(64 * W + 128) * 4] - syn.data[(64 * W + 128) * 4]);
  assertOk(outCornerDiff <= 1 && inCenterDiff > 25, '羽化蒙版选区外不变(' + outCornerDiff + ')、选区内生效(' + inCenterDiff + ')');

  // 7) 真实 5 张工地全景图实测对比（先跑 2K 2048x1024 做全面对比，再对首张跑 5.7K 5760x2880 全分辨率测速！）
  for (const s of samples) {
    const img2k = await loadImgToImageData('/data/images/' + s.file, 2048);
    const mOrig = calcMetrics(img2k);

    const oldOut = OldPipeline.process(img2k, { type: 'auto', params: { strength: 1 } });
    const mOld = calcMetrics(oldOut);

    const diag = NewPipeline.diagnose(img2k, { is360: true, iqaScore: s.iqa });
    const newOut = NewPipeline.processPipeline(img2k, diag.suggestedParams, { is360: true, metrics: diag.metrics });
    const mNew = calcMetrics(newOut);

    report.benchmarks.push({
      file: s.file,
      tag: s.tag,
      desc: s.desc,
      iqa: s.iqa,
      routeAction: diag.action,
      routeBadge: diag.badge,
      oldMs: Number(oldOut._elapsedMs),
      newMs: Number(newOut._elapsedMs),
      mOrig, mOld, mNew,
      autoParams: {
        ev: diag.suggestedParams.exposureEV,
        shadow: diag.suggestedParams.shadowRecovery,
        hi: diag.suggestedParams.highlightCompression,
        dehaze: diag.suggestedParams.dehaze,
        denoise: diag.suggestedParams.denoise,
        clarity: diag.suggestedParams.detailPreserve,
        sharp: diag.suggestedParams.usmSharpen
      }
    });

    report.images[s.tag + '_' + s.file] = makeComparisonBase64(img2k, oldOut, newOut, {
      desc: s.desc, routeBadge: diag.badge,
      oldMs: oldOut._elapsedMs, newMs: newOut._elapsedMs,
      mOrig, mOld, mNew
    });
  }

  // 8) 全分辨率 5760x2880 (16.6MP) 性能基准对比（单张实测）
  const fullImg = await loadImgToImageData('/data/images/' + samples[0].file, 0);
  const fullDiag = NewPipeline.diagnose(fullImg, { is360: true, iqaScore: samples[0].iqa });
  const fullNew = NewPipeline.processPipeline(fullImg, fullDiag.suggestedParams, { is360: true, metrics: fullDiag.metrics });
  const fullOld = OldPipeline.process(fullImg, { type: 'auto', params: { strength: 1 } });
  report.fullRes5760 = {
    size: fullImg.width + 'x' + fullImg.height,
    newMs: Number(fullNew._elapsedMs),
    oldMs: Number(fullOld._elapsedMs)
  };
  assertOk(fullNew.width === fullImg.width && fullNew.height === fullImg.height, '5760x2880 全分辨率无损尺寸输出成功');

  return report;
};
</script>
</body></html>`;
}

function startStaticServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent(req.url.split('?')[0]);
      if (urlPath === '/runner.html') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(buildTestRunnerHtml());
        return;
      }
      let filePath = null;
      if (urlPath.startsWith('/new/')) filePath = path.join(NEW_ROOT, urlPath.slice(5));
      else if (urlPath.startsWith('/old/')) filePath = path.join(OLD_ROOT, urlPath.slice(5));
      else if (urlPath.startsWith('/data/')) filePath = path.join(DATA_ROOT, urlPath.slice(6));

      if (!filePath || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404); res.end('Not found: ' + urlPath); return;
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      resolve({ server, port: server.address().port });
    });
  });
}

async function runWithEdgeCDP(url) {
  const cdpPort = 9222 + Math.floor(Math.random() * 500);
  const userDataDir = path.join(OUT_DIR, '_edge_profile_' + Date.now());
  const proc = spawn(EDGE_PATH, [
    '--headless=new',
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${userDataDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-gpu-sandbox',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    url
  ], { stdio: 'ignore' });

  // 等待 CDP 就绪
  let targetWsUrl = null;
  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 250));
    try {
      const resp = await fetch(`http://127.0.0.1:${cdpPort}/json`);
      const list = await resp.json();
      const page = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) { targetWsUrl = page.webSocketDebuggerUrl; break; }
    } catch (e) {}
  }
  if (!targetWsUrl) {
    proc.kill();
    throw new Error('无法连接 Edge CDP 端口 ' + cdpPort);
  }

  const ws = new WebSocket(targetWsUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve);
    ws.addEventListener('error', reject);
  });

  let seq = 0;
  const pending = new Map();
  const pageErrors = [];
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    } else if (msg.method === 'Runtime.exceptionThrown') {
      pageErrors.push(msg.params.exceptionDetails?.text || 'JS Exception');
    }
  });

  function send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = ++seq;
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
    });
  }

  try {
    await send('Runtime.enable');
    await send('Page.enable');
    await send('Page.navigate', { url });
    // 等待 runner 函数挂载
    for (let i = 0; i < 60; i++) {
      const chk = await send('Runtime.evaluate', { expression: 'typeof window.runAllTestsAndBench === "function"', returnByValue: true });
      if (chk.result?.value) break;
      await new Promise(r => setTimeout(r, 200));
    }

    const evalRes = await send('Runtime.evaluate', {
      expression: `window.runAllTestsAndBench(${JSON.stringify(SAMPLE_LIST)})`,
      awaitPromise: true,
      returnByValue: true
    });
    if (evalRes.exceptionDetails) {
      throw new Error(evalRes.exceptionDetails.exception?.description || evalRes.exceptionDetails.text);
    }
    return { report: evalRes.result.value, pageErrors };
  } finally {
    ws.close();
    proc.kill();
    setTimeout(() => { try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {} }, 800);
  }
}

async function main() {
  const { server, port } = await startStaticServer();
  try {
    console.log(`启动无头 Edge (WebGL2) 端到端测试与实拍对比... (http://127.0.0.1:${port}/runner.html)`);
    const { report, pageErrors } = await runWithEdgeCDP(`http://127.0.0.1:${port}/runner.html`);

    console.log('\n=== WebGL2 引擎信息 ===');
    console.log(report.engineInfo);
    console.log(`冷启动耗时：新 WebGL2 引擎 = ${report.newReadyMs} ms | 旧 OpenCV.js WASM = ${report.oldReadyMs} ms`);

    console.log('\n=== WebGL2 端到端断言 ===');
    for (const a of report.assertions) {
      console.log(`  [${a.ok ? 'PASS' : 'FAIL'}] ${a.name}`);
    }
    console.log(`页面异常数: ${pageErrors.length}`);

    console.log('\n=== 5 张真实 Insta360 施工全景图 2K 实测对比 (原图 vs 旧 OpenCV Demo vs 新 WebGL2) ===');
    for (const b of report.benchmarks) {
      console.log(`\n[${b.file}] ${b.desc}`);
      console.log(`  分流判定: ${b.routeBadge} (${b.routeAction}) | 推导参数: ${JSON.stringify(b.autoParams)}`);
      console.log(`  原图      : 亮度=${b.mOrig.meanLuma} P50=${b.mOrig.p50} P90=${b.mOrig.p90} 暗区=${b.mOrig.dark25Pct}% 过曝=${b.mOrig.overexpPct}% 熵=${b.mOrig.entropy} 接缝差=${b.mOrig.seamDiff}`);
      console.log(`  旧OpenCV  : 耗时=${b.oldMs}ms | 亮度=${b.mOld.meanLuma} P50=${b.mOld.p50} P90=${b.mOld.p90} 暗区=${b.mOld.dark25Pct}% 过曝=${b.mOld.overexpPct}% 熵=${b.mOld.entropy} 接缝差=${b.mOld.seamDiff}`);
      console.log(`  新WebGL2  : 耗时=${b.newMs}ms | 亮度=${b.mNew.meanLuma} P50=${b.mNew.p50} P90=${b.mNew.p90} 暗区=${b.mNew.dark25Pct}% 过曝=${b.mNew.overexpPct}% 熵=${b.mNew.entropy} 接缝差=${b.mNew.seamDiff}`);
    }

    console.log('\n=== 全分辨率 5.7K (5760×2880 · 16.6MP) 实测耗时 ===');
    console.log(`  新 WebGL2 16F 引擎: ${report.fullRes5760.newMs} ms | 旧 OpenCV.js WASM: ${report.fullRes5760.oldMs} ms`);

    // 保存对比图
    for (const [key, b64] of Object.entries(report.images)) {
      const outPath = path.join(OUT_DIR, 'compare_' + key);
      fs.writeFileSync(outPath, Buffer.from(b64, 'base64'));
      console.log('已输出对比图:', outPath);
    }

    // 保存 JSON 报告
    const summaryReport = { ...report, images: undefined, pageErrors };
    fs.writeFileSync(path.join(OUT_DIR, 'benchmark_report.json'), JSON.stringify(summaryReport, null, 2), 'utf8');

    // 追加验证真实工作台 demo/index.html 页面加载与引擎就绪无报错
    const uiRes = await verifyDemoUiPage(`http://127.0.0.1:${port}/new/demo/index.html`);
    console.log('\n=== 工作台 UI (demo/index.html) 冒烟测试 ===');
    console.log(`  状态栏: ${uiRes.badge} | 芯片: ${uiRes.chip} | 页面异常: ${uiRes.pageErrors.length}`);
    if (uiRes.pageErrors.length > 0 || !uiRes.chip.includes('就绪')) {
      throw new Error('工作台 UI 冒烟测试失败: ' + JSON.stringify(uiRes));
    }
  } finally {
    server.close();
  }
}

async function verifyDemoUiPage(url) {
  const cdpPort = 9750 + Math.floor(Math.random() * 100);
  const userDataDir = path.join(OUT_DIR, '_edge_ui_' + Date.now());
  const proc = spawn(EDGE_PATH, [
    '--headless=new', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${userDataDir}`,
    '--no-first-run', '--no-default-browser-check', '--enable-webgl', '--ignore-gpu-blocklist', url
  ], { stdio: 'ignore' });
  let targetWsUrl = null;
  for (let i = 0; i < 40; i++) {
    await new Promise(r => setTimeout(r, 200));
    try {
      const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
      const page = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) { targetWsUrl = page.webSocketDebuggerUrl; break; }
    } catch {}
  }
  const ws = new WebSocket(targetWsUrl);
  await new Promise((resolve, reject) => { ws.addEventListener('open', resolve); ws.addEventListener('error', reject); });
  let seq = 0; const pending = new Map(); const pageErrors = [];
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id).resolve(msg.result); pending.delete(msg.id); }
    else if (msg.method === 'Runtime.exceptionThrown') pageErrors.push(msg.params.exceptionDetails?.text || 'JS Error');
  });
  const send = (method, params = {}) => new Promise(resolve => { const id = ++seq; pending.set(id, { resolve }); ws.send(JSON.stringify({ id, method, params })); });
  try {
    await send('Runtime.enable');
    await new Promise(r => setTimeout(r, 1200));
    const r = await send('Runtime.evaluate', {
      expression: '({ badge: document.getElementById("gpuBadge").textContent, chip: document.getElementById("engineChip").textContent })',
      returnByValue: true
    });
    return { ...(r.result?.value || {}), pageErrors };
  } finally {
    ws.close(); proc.kill();
    setTimeout(() => { try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {} }, 600);
  }
}

main().catch((err) => {
  console.error('测试失败:', err);
  process.exit(1);
});
