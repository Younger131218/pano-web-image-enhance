/**
 * 影像处理异步 Worker（OffscreenCanvas + WebGL2）
 * =====================================================================
 * 在独立线程加载零依赖 WebGL2 浮点渲染管线，负责全分辨率导出与批量处理，
 * 避免阻塞 UI 主线程。若环境不支持 OffscreenCanvas WebGL2，自动回报 error，
 * 主线程平滑回退同步/分帧 GPU 管线。
 */
importScripts(
  'jpeg-metadata.js',
  'auto-diagnose.js',
  'webgl-shaders.js',
  'image-processing.js'
);

GisImagePipeline.ready().then(function () {
  self.postMessage({ type: 'ready', info: GisImagePipeline.getEngineInfo() });

  self.onmessage = function (e) {
    var msg = e.data;
    if (!msg) return;

    if (msg.type === 'process') {
      try {
        var out = GisImagePipeline.process(msg.source, msg.config, {
          mask: msg.mask || null,
          maskFeather: msg.maskFeather,
          invertMask: msg.invertMask,
          is360: msg.is360,
          onProgress: function (p) { self.postMessage({ type: 'progress', id: msg.id, pct: p }); }
        });
        var elapsed = out._elapsedMs;
        self.postMessage({
          type: 'result',
          id: msg.id,
          ok: true,
          pixels: out.data,
          width: out.width,
          height: out.height,
          elapsedMs: elapsed,
          autoParams: out._autoParams || null
        }, [out.data.buffer]);
      } catch (err) {
        self.postMessage({
          type: 'result',
          id: msg.id,
          ok: false,
          error: (err && err.message) || String(err)
        });
      }
      return;
    }

    if (msg.type === 'batchFile') {
      // 串行批量处理单个 File/Blob：解码 → 诊断分流 → GPU全分辨率渲染 → 编码 + 元数据回写
      handleBatchFile(msg).then(function (res) {
        self.postMessage(res);
      }).catch(function (err) {
        self.postMessage({
          type: 'batchResult',
          id: msg.id,
          ok: false,
          name: msg.name,
          error: (err && err.message) || String(err)
        });
      });
    }
  };
}).catch(function (err) {
  self.postMessage({ type: 'error', error: (err && err.message) || String(err) });
});

async function handleBatchFile(msg) {
  var t0 = performance.now();
  var file = msg.file;
  var origBuf = await file.arrayBuffer();
  var meta = JpegMetadata.extract(origBuf);
  var bitmap = await createImageBitmap(file);
  var w = bitmap.width, h = bitmap.height;

  var c2d = new OffscreenCanvas(w, h);
  var ctx = c2d.getContext('2d');
  ctx.drawImage(bitmap, 0, 0, w, h);
  bitmap.close();
  var imgData = ctx.getImageData(0, 0, w, h);

  var is360 = SiteAutoDiagnose.detectIs360(w, h, meta);
  var metrics = SiteAutoDiagnose.analyzeImage(imgData, { is360: is360 });
  var routeInfo = SiteAutoDiagnose.route(metrics, {
    iqaScore: msg.iqaScore,
    thresholds: msg.thresholds
  });

  // 根据模式决定是跳过/拦截还是执行增强
  if (msg.mode === 'smart_route' && (routeInfo.action === 'reject' || routeInfo.action === 'skip')) {
    return {
      type: 'batchResult',
      id: msg.id,
      ok: true,
      name: msg.name,
      action: routeInfo.action,
      badge: routeInfo.badge,
      reason: routeInfo.reason,
      metrics: {
        meanLuma: metrics.meanLuma,
        p90: metrics.p90,
        entropy: metrics.entropy,
        nearBlackRatio: metrics.nearBlackRatio
      },
      blob: routeInfo.action === 'skip' ? file : null,
      elapsedMs: (performance.now() - t0).toFixed(0)
    };
  }

  var paramsToUse;
  if (msg.mode === 'manual' && msg.params) {
    paramsToUse = msg.params;
  } else if (msg.mode === 'preset' && msg.presetKey && SiteAutoDiagnose.PRESETS[msg.presetKey]) {
    paramsToUse = SiteAutoDiagnose.PRESETS[msg.presetKey].params;
  } else {
    paramsToUse = routeInfo.suggestedParams;
  }

  var out = GisImagePipeline.processPipeline(imgData, paramsToUse, {
    is360: is360,
    metrics: metrics
  });

  ctx.putImageData(out, 0, 0);
  var mime = msg.format === 'png' ? 'image/png' : 'image/jpeg';
  var quality = msg.quality || 0.93;
  var rawBlob = await c2d.convertToBlob({ type: mime, quality: quality });
  var finalBlob = (mime === 'image/jpeg' && msg.preserveMetadata !== false)
    ? await JpegMetadata.injectIntoBlob(rawBlob, meta, { width: w, height: h })
    : rawBlob;

  return {
    type: 'batchResult',
    id: msg.id,
    ok: true,
    name: msg.name,
    action: routeInfo.action,
    badge: routeInfo.badge,
    reason: routeInfo.reason,
    metaSummary: meta.summary,
    metrics: {
      meanLuma: metrics.meanLuma,
      p90: metrics.p90,
      entropy: metrics.entropy,
      nearBlackRatio: metrics.nearBlackRatio
    },
    blob: finalBlob,
    elapsedMs: (performance.now() - t0).toFixed(0)
  };
}
