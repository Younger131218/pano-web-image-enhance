/**
 * 施工全景影像智能增强系统 · WebGL2 工作台 UI 逻辑
 * 特性：60fps GPU 实时预览 / 卷帘对比 / 双视图 / 360°球面交互 / 软羽化选区 /
 *      实时球面积加权直方图 / IQA 四档分流 / EXIF+GPS+GPano 无损导出 / 本地批量队列
 */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };

  /* ================= 状态 ================= */
  var engineReady = false;
  var renderer = null;             // 主视图 WebGL2 交互渲染器
  var imgLoaded = false;
  var imgName = '', imgW = 0, imgH = 0;
  var origFileMeta = null;         // JpegMetadata.extract() 提取的 EXIF/GPS/GPano
  var fullWorkImageData = null;    // 当前工作基准（原图或定稿后的全分辨率 ImageData）
  var origImageData = null;        // 原始全分辨率 ImageData（用于一键还原）
  var previewImageData = null;     // 长边 <= 3072 的 GPU 预览纹理基准（流畅且超清）
  var origPreviewData = null;      // 原始预览图（用于卷帘对比原图）
  var baseMetrics = null;          // 当前工作图物理诊断结果
  var is360 = false;

  var activeTab = 'exposure';      // exposure | clarity | color
  var viewMode = 'split';          // split | h | v | sphere
  var splitX = 0.5;                // 卷帘分割比例 0~1
  var showClipping = false;
  var holdOrig = false;

  // 2D 视图变换
  var zoom = 1, panX = 0, panY = 0;
  // 360° 球面视角
  var sphereYaw = 0, spherePitch = 0, sphereFov = 1.35;

  // 选区与羽化蒙版
  var selTool = null;              // poly | lasso | null
  var selPoints = null;            // 闭合选区（原图坐标）
  var tempPoints = [];
  var cursorPt = null;
  var lassoDrawing = false;
  var maskFeather = 14;
  var invertMask = false;

  // 撤销/恢复栈
  var undoStack = [], redoStack = [];
  var burstTimer = null, burstBaseline = null;

  // 统一参数（与 GisImagePipeline.UNIFIED_DEFAULTS 一致）
  function cloneParams(p) { return JSON.parse(JSON.stringify(p)); }
  var params = cloneParams(GisImagePipeline.UNIFIED_DEFAULTS);
  var autoWbGains = null;

  // 异步 Worker
  var procWorker = null, workerReady = false, workerFailed = false;
  var workerJobs = {}, workerSeq = 0;

  /* ================= 参数面板定义 ================= */
  var DEFS = {
    exposure: [
      { key: 'exposureEV', label: '曝光补偿 (线性光)', type: 'range', min: -3.0, max: 3.0, step: 0.05, fmt: function (v) { return (v > 0 ? '+' : '') + v.toFixed(2) + ' EV'; } },
      { key: 'shadowRecovery', label: '阴影恢复 (引导滤波无光晕)', type: 'range', min: 20, max: 100, step: 1, fmt: function (v) { return v <= 20 ? '关' : Math.round(v - 20) + '%'; } },
      { key: 'highlightCompression', label: '高光压缩 (Filmic滚降)', type: 'range', min: 20, max: 100, step: 1, fmt: function (v) { return v <= 20 ? '关' : Math.round(v - 20) + '%'; } },
      { key: 'dehaze', label: '物理去雾 (暗通道+引导)', type: 'range', min: 0, max: 100, step: 1, fmt: function (v) { return Math.round(v) + '%'; } },
      { key: 'contrast', label: 'S曲线对比度', type: 'range', min: 0, max: 100, step: 1, fmt: function (v) { return Math.round(v) + '%'; } },
      { key: 'gamma', label: 'Gamma 中调', type: 'range', min: 0.4, max: 2.2, step: 0.02, fmt: function (v) { return v.toFixed(2); } }
    ],
    clarity: [
      { key: 'denoise', label: '暗部彩噪/亮噪分离降噪', type: 'range', min: 0, max: 60, step: 1, fmt: function (v) { return Math.round(v) + '%'; } },
      { key: 'detailPreserve', label: '清晰度 Clarity (无光晕)', type: 'range', min: 0, max: 100, step: 1, fmt: function (v) { return Math.round(v) + '%'; } },
      { key: 'usmSharpen', label: 'CAS 自适应亮度锐化', type: 'range', min: 0, max: 200, step: 1, fmt: function (v) { return Math.round(v) + '%'; } },
      { key: 'deblur', label: 'RL 反卷积去模糊', type: 'range', min: 0, max: 10, step: 0.5, fmt: function (v) { return v <= 0.5 ? '关' : v.toFixed(1) + 'px'; } },
      { key: 'edgeEnhance', label: '结构边缘增强 (无描边)', type: 'range', min: 0, max: 100, step: 1, fmt: function (v) { return Math.round(v) + '%'; } }
    ],
    color: [
      { key: 'whiteBalance', label: '白平衡模式', type: 'select', options: ['日光(不校正)', '鲁棒自动白平衡(Shades-of-Gray)', '阴天(6500K)', '钨丝灯(3200K)', '荧光灯(4200K)', '阴影(7500K)'], values: ['daylight', 'auto', 'cloudy', 'tungsten', 'fluorescent', 'shade'] },
      { key: 'temperature', label: '独立色温 (暖 ↔ 冷)', type: 'range', min: 2500, max: 9500, step: 25, fmt: function (v) { return Math.round(v) + 'K'; } },
      { key: 'tint', label: '独立色调 Tint (绿 ↔ 洋红)', type: 'range', min: -100, max: 100, step: 1, fmt: function (v) { return (v > 0 ? '+' : '') + Math.round(v); } },
      { key: 'vibrance', label: '自然饱和度 (保安全帽不溢色)', type: 'range', min: -50, max: 100, step: 1, fmt: function (v) { return (v > 0 ? '+' : '') + Math.round(v) + '%'; } },
      { key: 'saturation', label: '全局饱和度', type: 'range', min: -50, max: 100, step: 1, fmt: function (v) { return (v > 0 ? '+' : '') + Math.round(v) + '%'; } },
      { key: 'hueShift', label: '色相偏移', type: 'range', min: -180, max: 180, step: 1, fmt: function (v) { return Math.round(v) + '°'; } },
      { key: 'colorBalance', label: '单通道色彩倾向', type: 'select', options: ['中性', '增强红色', '增强绿色', '增强蓝色'], values: ['auto', 'red', 'green', 'blue'] }
    ]
  };

  /* ================= 通用 UI 辅助 ================= */
  var toastTimer = null;
  function toast(msg) {
    var t = $('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove('show'); }, 2400);
  }
  function setStatus(msg) { $('statusText').textContent = msg; }

  /* ================= 初始化引擎与 Worker ================= */
  GisImagePipeline.ready().then(function () {
    engineReady = true;
    renderer = GisImagePipeline.createInteractiveRenderer($('resCanvas'));
    var info = GisImagePipeline.getEngineInfo();
    $('gpuBadge').textContent = info.backend + ' · ' + info.precision + ' · MaxTex ' + info.maxTextureSize;
    $('gpuBadge').classList.add('ok');
    $('engineChip').textContent = 'WebGL2 就绪';
    $('engineChip').classList.add('ready');
    setStatus('WebGL2 浮点引擎就绪，打开或拖拽施工全景影像开始处理');
    renderParamPanel();
    updateButtons();
  }).catch(function (err) {
    $('engineChip').textContent = 'WebGL2 不可用';
    setStatus('引擎初始化失败：' + err.message);
  });

  (function initWorker() {
    try {
      procWorker = new Worker('js/processing-worker.js');
    } catch (e) {
      workerFailed = true;
      return;
    }
    procWorker.onmessage = function (e) {
      var m = e.data;
      if (!m) return;
      if (m.type === 'ready') { workerReady = true; return; }
      if (m.type === 'error') { workerFailed = true; return; }
      var job = workerJobs[m.id];
      if (!job) return;
      if (m.type === 'progress') { if (job.onProgress) job.onProgress(m.pct); return; }
      delete workerJobs[m.id];
      if (m.type === 'batchResult') {
        job.resolve(m);
      } else if (m.ok) {
        var img = new ImageData(m.pixels, m.width, m.height);
        img._elapsedMs = m.elapsedMs;
        job.resolve(img);
      } else {
        job.reject(new Error(m.error || 'Worker 处理失败'));
      }
    };
    procWorker.onerror = function () { workerFailed = true; };
  })();

  function runProcessAsync(source, config, opts) {
    opts = opts || {};
    return new Promise(function (resolve, reject) {
      if (procWorker && workerReady && !workerFailed) {
        var id = ++workerSeq;
        workerJobs[id] = { resolve: resolve, reject: reject, onProgress: opts.onProgress };
        procWorker.postMessage({
          type: 'process', id: id, source: source, config: config,
          mask: opts.mask || null, maskFeather: opts.maskFeather,
          invertMask: opts.invertMask, is360: opts.is360
        });
      } else {
        setTimeout(function () {
          try {
            resolve(GisImagePipeline.process(source, config, opts));
          } catch (err) { reject(err); }
        }, 16);
      }
    });
  }

  /* ================= 加载影像 ================= */
  $('btnOpen').addEventListener('click', function () { $('fileInput').click(); });
  $('fileInput').addEventListener('change', function (e) {
    if (e.target.files && e.target.files[0]) loadImageFile(e.target.files[0]);
    e.target.value = '';
  });

  ['srcBody', 'resBody'].forEach(function (id) {
    var el = $(id);
    el.addEventListener('dragover', function (e) { e.preventDefault(); });
    el.addEventListener('drop', function (e) {
      e.preventDefault();
      if (e.dataTransfer.files && e.dataTransfer.files[0]) loadImageFile(e.dataTransfer.files[0]);
    });
  });

  async function loadImageFile(file) {
    if (!engineReady) { toast('引擎尚未就绪'); return; }
    setStatus('正在解码影像：' + file.name + ' …');
    try {
      var buf = await file.arrayBuffer();
      origFileMeta = JpegMetadata.extract(buf);
      var bitmap = await createImageBitmap(file);
      imgW = bitmap.width;
      imgH = bitmap.height;
      imgName = file.name;

      // 提取全分辨率 ImageData
      var cFull = document.createElement('canvas');
      cFull.width = imgW; cFull.height = imgH;
      var ctxF = cFull.getContext('2d');
      ctxF.drawImage(bitmap, 0, 0);
      origImageData = ctxF.getImageData(0, 0, imgW, imgH);
      fullWorkImageData = origImageData;

      // 生成原图 URL 用于双视图左侧
      var url = URL.createObjectURL(file);
      $('srcImg').onload = function () { URL.revokeObjectURL(url); };
      $('srcImg').src = url;

      // 生成 GPU 实时预览纹理（最高 3072px 长边，保证 60fps 丝滑且 4K 显示清晰）
      var maxPrev = Math.min(3072, renderer.maxTextureSize);
      origPreviewData = GisImagePipeline.downscaleToMax(bitmap, maxPrev);
      previewImageData = origPreviewData;
      bitmap.close();

      is360 = SiteAutoDiagnose.detectIs360(imgW, imgH, origFileMeta);
      $('chk360Mode').checked = is360;
      $('panoBadge').style.display = is360 ? 'inline-block' : 'none';
      $('metaBadge').style.display = 'inline-block';
      $('metaBadge').textContent = origFileMeta.summary;

      imgLoaded = true;
      params = cloneParams(GisImagePipeline.UNIFIED_DEFAULTS);
      autoWbGains = null;
      selPoints = null; tempPoints = []; selTool = null; invertMask = false;
      undoStack = []; redoStack = [];
      zoom = 1; panX = 0; panY = 0; sphereYaw = 0; spherePitch = 0;

      renderer.uploadSource(previewImageData, is360);
      renderer.uploadMask(null, is360);

      $('srcPh').style.display = 'none';
      $('resPh').style.display = 'none';
      $('srcHolder').classList.add('visible');
      $('resHolder').classList.add('visible');
      $('srcMetaName').textContent = imgName;
      $('srcMetaSize').textContent = imgW + '×' + imgH + ' (' + ((imgW * imgH) / 1e6).toFixed(1) + 'MP)';
      $('resMetaName').textContent = imgName;
      $('resMetaSize').textContent = '实时 GPU 预览 ' + previewImageData.width + '×' + previewImageData.height;

      runDiagnosis();
      renderParamPanel();
      fitViewToContainer();
      requestGpuRender(true);
      updateButtons();
      setStatus('已载入 ' + imgName + '（' + imgW + '×' + imgH + (is360 ? ' · 已自动启用 360° 无缝模式' : '') + '）');
    } catch (err) {
      toast('载入失败：' + err.message);
      setStatus('载入失败：' + err.message);
    }
  }

  /* ================= 物理诊断 + IQA 分流 + 实时直方图 ================= */
  function runDiagnosis() {
    if (!imgLoaded) return;
    var scoreVal = $('iqaScoreInput').value.trim();
    var iqaScore = scoreVal === '' ? null : parseFloat(scoreVal);
    var res = GisImagePipeline.diagnose(previewImageData, {
      is360: is360,
      iqaScore: iqaScore
    });
    baseMetrics = res.metrics;
    autoWbGains = res.metrics.wbGains;

    var card = $('diagCard');
    card.className = 'diag-card ' + res.action;
    $('diagBadge').textContent = res.badge + (res.iqaScore !== null ? (' · 评分 ' + res.iqaScore.toFixed(2)) : '');
    $('diagMetrics').textContent =
      '亮度 ' + res.metrics.meanLuma.toFixed(1) +
      ' | P90 ' + res.metrics.p90 +
      ' | 熵 ' + res.metrics.entropy.toFixed(2) +
      ' | 暗区 ' + Math.round(res.metrics.dark25Ratio * 100) + '%';
    $('diagReason').textContent = res.reason;
    drawHistogram(res.metrics.hist64);
    return res;
  }

  function drawHistogram(h64) {
    var c = $('histCanvas');
    var ctx = c.getContext('2d');
    var W = c.width, H = c.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#0d121a';
    ctx.fillRect(0, 0, W, H);

    // 网格参考线
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.beginPath();
    for (var g = 1; g < 4; g++) {
      var gx = (W * g) / 4;
      ctx.moveTo(gx, 0); ctx.lineTo(gx, H);
    }
    ctx.stroke();

    function drawChannel(arr, fillStyle) {
      ctx.fillStyle = fillStyle;
      ctx.beginPath();
      ctx.moveTo(0, H);
      for (var i = 0; i < 64; i++) {
        var x = (i / 63) * W;
        var y = H - Math.min(1, arr[i]) * (H - 6);
        ctx.lineTo(x, y);
      }
      ctx.lineTo(W, H);
      ctx.closePath();
      ctx.fill();
    }
    drawChannel(h64.r, 'rgba(239, 68, 68, 0.28)');
    drawChannel(h64.g, 'rgba(34, 197, 94, 0.28)');
    drawChannel(h64.b, 'rgba(59, 130, 246, 0.30)');
    drawChannel(h64.luma, 'rgba(226, 232, 240, 0.48)');
  }

  $('btnReDiag').addEventListener('click', function () {
    runDiagnosis();
    toast('已更新画质诊断与分流建议');
  });
  $('iqaScoreInput').addEventListener('change', runDiagnosis);
  $('chk360Mode').addEventListener('change', function () {
    is360 = $('chk360Mode').checked;
    $('panoBadge').style.display = is360 ? 'inline-block' : 'none';
    if (imgLoaded) {
      runDiagnosis();
      requestGpuRender(true);
    }
  });

  /* ================= 60fps WebGL2 渲染调度 ================= */
  var rafId = 0, needPipelineRecompute = true;
  function requestGpuRender(recomputePipeline) {
    if (!imgLoaded || !renderer) return;
    if (recomputePipeline) needPipelineRecompute = true;
    if (rafId) return;
    rafId = requestAnimationFrame(function () {
      rafId = 0;
      var t0 = performance.now();
      if (needPipelineRecompute) {
        needPipelineRecompute = false;
        var pExec = cloneParams(params);
        if (pExec.whiteBalance === 'auto' && autoWbGains) pExec._wbGains = autoWbGains;
        if (baseMetrics && baseMetrics.atmLight) pExec._atmLight = baseMetrics.atmLight;
        renderer.renderPipeline(pExec, {
          is360: is360,
          useMask: !!selPoints,
          maskFeather: maskFeather * (previewImageData.width / Math.max(1, imgW)),
          invertMask: invertMask
        });
      }
      presentCanvas();
      var ms = (performance.now() - t0).toFixed(1);
      $('perfChip').textContent = 'GPU: ' + ms + ' ms';
      $('flagChip').textContent = is360 ? '360° Seamless' : '2D Standard';
    });
  }

  function presentCanvas() {
    var canvas = $('resCanvas');
    if (viewMode === 'sphere') {
      var rect = $('resBody').getBoundingClientRect();
      var cw = Math.max(320, Math.round(rect.width * (window.devicePixelRatio || 1)));
      var ch = Math.max(240, Math.round(rect.height * (window.devicePixelRatio || 1)));
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw; canvas.height = ch;
      }
      var cmp = holdOrig ? 1 : ($('chkSphereSplit').checked ? 2 : 0);
      renderer.presentSphere360({
        yaw: sphereYaw, pitch: spherePitch, fov: sphereFov,
        compare: cmp, splitX: splitX
      });
    } else {
      if (canvas.width !== previewImageData.width || canvas.height !== previewImageData.height) {
        canvas.width = previewImageData.width;
        canvas.height = previewImageData.height;
      }
      var dMode = holdOrig ? 1 : (viewMode === 'split' ? 2 : 0);
      renderer.present2D({
        mode: dMode,
        splitX: splitX,
        showClipping: showClipping
      });
    }
  }

  /* ================= 视图模式与缩放平移 ================= */
  function setViewMode(mode) {
    viewMode = mode;
    $('viewsWrap').className = 'mode-' + mode;
    document.querySelectorAll('#viewModeGroup .tb-btn').forEach(function (b) {
      b.classList.toggle('active', b.getAttribute('data-vmode') === mode);
    });
    $('sphereHint').style.display = (mode === 'sphere' && imgLoaded) ? 'flex' : 'none';
    updateSplitOverlay();
    fitViewToContainer();
    requestGpuRender(false);
  }

  document.querySelectorAll('#viewModeGroup .tb-btn').forEach(function (btn) {
    btn.addEventListener('click', function () { setViewMode(btn.getAttribute('data-vmode')); });
  });
  $('chkSphereSplit').addEventListener('change', function () {
    updateSplitOverlay();
    requestGpuRender(false);
  });

  function fitViewToContainer() {
    if (!imgLoaded) return;
    if (viewMode === 'sphere') {
      var rb = $('resBody').getBoundingClientRect();
      var rh = $('resHolder');
      rh.style.width = rb.width + 'px';
      rh.style.height = rb.height + 'px';
      rh.style.transform = 'none';
      return;
    }
    var body = $('resBody');
    var bw = Math.max(200, body.clientWidth - 28);
    var bh = Math.max(160, body.clientHeight - 28);
    var scale = Math.min(bw / imgW, bh / imgH);
    var dispW = Math.round(imgW * scale);
    var dispH = Math.round(imgH * scale);
    ['srcHolder', 'resHolder'].forEach(function (id) {
      var h = $(id);
      h.style.width = dispW + 'px';
      h.style.height = dispH + 'px';
    });
    zoom = 1; panX = 0; panY = 0;
    applyTransform();
    renderSelOverlays();
  }

  function applyTransform() {
    if (viewMode === 'sphere') return;
    var tf = 'translate(' + panX + 'px,' + panY + 'px) scale(' + zoom + ')';
    $('srcHolder').style.transform = tf;
    $('resHolder').style.transform = tf;
    updateSplitOverlay();
  }

  function updateSplitOverlay() {
    var show = imgLoaded && (viewMode === 'split' || (viewMode === 'sphere' && $('chkSphereSplit').checked));
    $('splitOverlay').style.display = show ? 'block' : 'none';
    if (!show) return;
    if (viewMode === 'sphere') {
      $('splitLine').style.left = (splitX * 100) + '%';
    } else {
      var holderRect = $('resHolder').getBoundingClientRect();
      var bodyRect = $('resBody').getBoundingClientRect();
      var px = holderRect.left - bodyRect.left + holderRect.width * splitX;
      $('splitLine').style.left = Math.max(0, Math.min(bodyRect.width, px)) + 'px';
    }
  }

  // 卷帘拖拽
  var draggingSplit = false;
  $('splitLine').addEventListener('mousedown', function (e) {
    e.stopPropagation();
    draggingSplit = true;
  });
  window.addEventListener('mousemove', function (e) {
    if (!draggingSplit) return;
    if (viewMode === 'sphere') {
      var rb = $('resBody').getBoundingClientRect();
      splitX = Math.max(0.02, Math.min(0.98, (e.clientX - rb.left) / rb.width));
    } else {
      var hr = $('resHolder').getBoundingClientRect();
      splitX = Math.max(0.02, Math.min(0.98, (e.clientX - hr.left) / Math.max(1, hr.width)));
    }
    updateSplitOverlay();
    requestGpuRender(false);
  });
  window.addEventListener('mouseup', function () { draggingSplit = false; });

  // 平移、缩放与 360° 球面旋转
  var panning = false, panStartX = 0, panStartY = 0, startPanX = 0, startPanY = 0;
  var startYaw = 0, startPitch = 0;

  ['srcBody', 'resBody'].forEach(function (id) {
    var body = $(id);
    body.addEventListener('mousedown', function (e) {
      if (!imgLoaded || e.button !== 0 || draggingSplit) return;
      if (selTool && viewMode !== 'sphere') {
        handleSelectionDown(e, id === 'srcBody' ? 'srcHolder' : 'resHolder');
        return;
      }
      panning = true;
      panStartX = e.clientX; panStartY = e.clientY;
      startPanX = panX; startPanY = panY;
      startYaw = sphereYaw; startPitch = spherePitch;
    });
    body.addEventListener('wheel', function (e) {
      if (!imgLoaded) return;
      e.preventDefault();
      if (viewMode === 'sphere') {
        sphereFov = Math.max(0.45, Math.min(2.1, sphereFov + (e.deltaY > 0 ? 0.08 : -0.08)));
        requestGpuRender(false);
      } else {
        var factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        zoom = Math.max(0.2, Math.min(10, zoom * factor));
        applyTransform();
      }
    }, { passive: false });
    body.addEventListener('mousemove', function (e) {
      if (!imgLoaded) return;
      var holder = $(id === 'srcBody' ? 'srcHolder' : 'resHolder');
      var pt = evtToImg(e, holder);
      if (pt) $('coordChip').textContent = Math.round(pt[0]) + ', ' + Math.round(pt[1]);
      if (selTool && viewMode !== 'sphere') {
        handleSelectionMove(e, holder);
      }
    });
    body.addEventListener('dblclick', function () {
      if (selTool === 'poly' && tempPoints.length >= 3) finishSelection();
    });
  });

  window.addEventListener('mousemove', function (e) {
    if (!panning) return;
    var dx = e.clientX - panStartX, dy = e.clientY - panStartY;
    if (viewMode === 'sphere') {
      sphereYaw = startYaw - dx * 0.005;
      spherePitch = Math.max(-1.45, Math.min(1.45, startPitch + dy * 0.005));
      requestGpuRender(false);
    } else {
      panX = startPanX + dx;
      panY = startPanY + dy;
      applyTransform();
    }
  });
  window.addEventListener('mouseup', function () {
    panning = false;
    if (lassoDrawing && tempPoints.length >= 3) {
      lassoDrawing = false;
      finishSelection();
    }
  });

  $('btnZoomIn').addEventListener('click', function () { zoom = Math.min(10, zoom * 1.25); applyTransform(); });
  $('btnZoomOut').addEventListener('click', function () { zoom = Math.max(0.2, zoom / 1.25); applyTransform(); });
  $('btnReset').addEventListener('click', fitViewToContainer);
  $('btnPan').addEventListener('click', function () {
    selTool = null; tempPoints = []; lassoDrawing = false;
    updateSelToolUI(); renderSelOverlays();
  });
  $('btnClipWarn').addEventListener('click', function () {
    showClipping = !showClipping;
    $('btnClipWarn').classList.toggle('active', showClipping);
    requestGpuRender(false);
  });

  // 按住看原图 / 空格键瞬切
  $('btnHoldOrig').addEventListener('mousedown', function () { holdOrig = true; requestGpuRender(false); });
  window.addEventListener('mouseup', function () { if (holdOrig) { holdOrig = false; requestGpuRender(false); } });
  window.addEventListener('keydown', function (e) {
    if (e.code === 'Space' && imgLoaded && document.activeElement.tagName !== 'INPUT') {
      e.preventDefault();
      if (!holdOrig) { holdOrig = true; requestGpuRender(false); }
    }
    if (e.key === 'Escape' && selTool) {
      selTool = null; tempPoints = []; lassoDrawing = false;
      updateSelToolUI(); renderSelOverlays();
    }
  });
  window.addEventListener('keyup', function (e) {
    if (e.code === 'Space' && holdOrig) { holdOrig = false; requestGpuRender(false); }
  });
  window.addEventListener('resize', fitViewToContainer);

  /* ================= 局部选区与羽化蒙版 ================= */
  function evtToImg(e, holder) {
    var rect = holder.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    var x = ((e.clientX - rect.left) / rect.width) * imgW;
    var y = ((e.clientY - rect.top) / rect.height) * imgH;
    return [Math.max(0, Math.min(imgW, x)), Math.max(0, Math.min(imgH, y))];
  }

  function handleSelectionDown(e, holderId) {
    var pt = evtToImg(e, $(holderId));
    if (!pt) return;
    if (selTool === 'poly') {
      tempPoints.push(pt);
      renderSelOverlays();
    } else if (selTool === 'lasso') {
      tempPoints = [pt];
      lassoDrawing = true;
      renderSelOverlays();
    }
  }

  function handleSelectionMove(e, holder) {
    var pt = evtToImg(e, holder);
    if (!pt) return;
    cursorPt = pt;
    if (selTool === 'lasso' && lassoDrawing) {
      var last = tempPoints[tempPoints.length - 1];
      if (!last || Math.hypot(pt[0] - last[0], pt[1] - last[1]) > 8) {
        tempPoints.push(pt);
        renderSelOverlays();
      }
    } else if (selTool === 'poly' && tempPoints.length) {
      renderSelOverlays();
    }
  }

  function finishSelection() {
    pushUndoSnapshot();
    selPoints = tempPoints.slice();
    tempPoints = [];
    selTool = null;
    updateSelToolUI();
    uploadPreviewMask();
    renderSelOverlays();
    requestGpuRender(true);
    updateButtons();
    toast('已应用局部软羽化选区（羽化 ' + maskFeather + 'px）');
  }

  function buildMaskCanvas(w, h) {
    var c = document.createElement('canvas');
    c.width = w; c.height = h;
    var ctx = c.getContext('2d');
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, w, h);
    if (selPoints && selPoints.length >= 3) {
      var sx = w / imgW, sy = h / imgH;
      ctx.fillStyle = '#fff';
      ctx.beginPath();
      selPoints.forEach(function (p, i) {
        if (i === 0) ctx.moveTo(p[0] * sx, p[1] * sy);
        else ctx.lineTo(p[0] * sx, p[1] * sy);
      });
      ctx.closePath();
      ctx.fill();
    }
    return c;
  }

  function uploadPreviewMask() {
    if (!renderer || !imgLoaded) return;
    if (!selPoints) {
      renderer.uploadMask(null, is360);
      return;
    }
    var mc = buildMaskCanvas(previewImageData.width, previewImageData.height);
    renderer.uploadMask(mc, is360);
  }

  function renderSelOverlays() {
    ['srcSelOv', 'resSelOv'].forEach(function (id) {
      var ov = $(id);
      var holder = ov.parentElement;
      var w = holder.clientWidth || 1, h = holder.clientHeight || 1;
      ov.width = w; ov.height = h;
      var ctx = ov.getContext('2d');
      ctx.clearRect(0, 0, w, h);
      if (!imgLoaded) return;
      var sx = w / imgW, sy = h / imgH;
      var pts = selPoints || (tempPoints.length ? tempPoints : null);
      if (!pts) return;
      ctx.save();
      ctx.strokeStyle = selPoints ? '#38bdf8' : '#fbbf24';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      pts.forEach(function (p, i) {
        if (i === 0) ctx.moveTo(p[0] * sx, p[1] * sy);
        else ctx.lineTo(p[0] * sx, p[1] * sy);
      });
      if (selPoints) ctx.closePath();
      else if (selTool === 'poly' && cursorPt) ctx.lineTo(cursorPt[0] * sx, cursorPt[1] * sy);
      ctx.stroke();
      ctx.restore();
    });
  }

  function updateSelToolUI() {
    $('btnPoly').classList.toggle('active', selTool === 'poly');
    $('btnLasso').classList.toggle('active', selTool === 'lasso');
    $('btnInvertSel').classList.toggle('active', invertMask);
    ['srcBody', 'resBody'].forEach(function (id) { $(id).classList.toggle('drawing', !!selTool); });
  }

  $('btnPoly').addEventListener('click', function () {
    if (viewMode === 'sphere') { toast('请切换到 2D 视图绘制选区'); return; }
    selTool = selTool === 'poly' ? null : 'poly';
    tempPoints = [];
    updateSelToolUI();
    $('selHint').textContent = selTool ? '左键依次点选顶点，双击闭合选区（Esc 取消）' : '可选绘制局部区域，GPU 高斯羽化消除接缝';
  });
  $('btnLasso').addEventListener('click', function () {
    if (viewMode === 'sphere') { toast('请切换到 2D 视图绘制选区'); return; }
    selTool = selTool === 'lasso' ? null : 'lasso';
    tempPoints = [];
    updateSelToolUI();
    $('selHint').textContent = selTool ? '按住左键自由勾画，松手自动闭合' : '可选绘制局部区域，GPU 高斯羽化消除接缝';
  });
  $('btnInvertSel').addEventListener('click', function () {
    invertMask = !invertMask;
    updateSelToolUI();
    requestGpuRender(true);
  });
  $('btnClearSel').addEventListener('click', function () {
    pushUndoSnapshot();
    selPoints = null; tempPoints = []; invertMask = false;
    uploadPreviewMask();
    renderSelOverlays();
    updateSelToolUI();
    requestGpuRender(true);
    updateButtons();
  });
  $('featherRange').addEventListener('input', function () {
    maskFeather = Number(this.value);
    $('featherVal').textContent = maskFeather + 'px';
    requestGpuRender(true);
  });

  /* ================= 参数面板渲染与绑定 ================= */
  document.querySelectorAll('.type-row .panel-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      activeTab = btn.getAttribute('data-type');
      document.querySelectorAll('.type-row .panel-btn').forEach(function (b) {
        b.classList.toggle('active', b === btn);
      });
      renderParamPanel();
    });
  });

  function renderParamPanel() {
    var area = $('paramArea');
    area.innerHTML = '';
    var list = DEFS[activeTab] || [];
    list.forEach(function (def) {
      var wrap = document.createElement('div');
      wrap.className = 'param-item';
      var hdr = document.createElement('div');
      hdr.className = 'param-hdr';
      var lbl = document.createElement('span');
      lbl.textContent = def.label;
      var valSpan = document.createElement('span');
      valSpan.className = 'param-val';
      hdr.appendChild(lbl);
      if (def.type === 'range') {
        valSpan.textContent = def.fmt(params[def.key]);
        hdr.appendChild(valSpan);
      }
      wrap.appendChild(hdr);

      if (def.type === 'range') {
        var inp = document.createElement('input');
        inp.type = 'range';
        inp.min = def.min; inp.max = def.max; inp.step = def.step;
        inp.value = params[def.key];
        inp.disabled = !imgLoaded;
        inp.addEventListener('input', function () {
          if (!burstBaseline) burstBaseline = captureSnapshot();
          params[def.key] = parseFloat(inp.value);
          valSpan.textContent = def.fmt(params[def.key]);
          requestGpuRender(true);
          clearTimeout(burstTimer);
          burstTimer = setTimeout(commitBurstUndo, 450);
        });
        wrap.appendChild(inp);
      } else {
        var sel = document.createElement('select');
        sel.disabled = !imgLoaded;
        def.options.forEach(function (optText, i) {
          var o = document.createElement('option');
          o.value = def.values[i]; o.textContent = optText;
          if (params[def.key] === def.values[i]) o.selected = true;
          sel.appendChild(o);
        });
        sel.addEventListener('change', function () {
          pushUndoSnapshot();
          params[def.key] = sel.value;
          requestGpuRender(true);
        });
        wrap.appendChild(sel);
      }
      area.appendChild(wrap);
    });
  }

  /* ================= 一键双档高清无噪复原 (自然微提亮 vs 清晰强复原) & 极速物理优化 ================= */
  var toneReference = null;
  $('referenceAmount').addEventListener('input', function () {
    $('referencePercent').textContent = this.value + '%';
  });
  $('pickReference').addEventListener('click', function () { $('referenceFile').click(); });
  $('referenceFile').addEventListener('change', async function () {
    var file = this.files[0];
    if (!file) return;
    this.value = '';
    $('pickReference').disabled = true;
    var bitmap;
    try {
      bitmap = await createImageBitmap(file);
      var pano = SiteAutoDiagnose.detectIs360(bitmap.width, bitmap.height);
      toneReference = GisImagePipeline.createToneReference(bitmap, { is360: pano });
      $('referenceInfo').textContent = file.name + ' · 中位亮度 ' + toneReference.p50 + ' · 仅建议增强帧生效';
    } catch (err) {
      toneReference = null;
      $('referenceInfo').textContent = '加载参考图失败，请重新选择。' + err.message;
    } finally {
      if (bitmap) bitmap.close();
      $('pickReference').disabled = false;
      updateButtons();
    }
  });
  $('applyReference').addEventListener('click', function () {
    if (!toneReference || !origImageData) return;
    var d = GisImagePipeline.diagnose(origImageData, {
      is360: is360, iqaScore: parseFloat($('iqaScoreInput').value)
    });
    if (d.action !== 'enhance_strong') {
      setStatus('未套用参考图，原图诊断为' + d.badge);
      toast('未套用参考图 · ' + d.badge);
      return;
    }
    runNeuralMode('natural', toneReference, Number($('referenceAmount').value) / 100);
  });

  async function runNeuralMode(darkMode, reference, amount) {
    if (!imgLoaded) return;
    var btnMild = $('neuralMildBtn'), btnBright = $('neuralAutoBtn');
    $('applyReference').disabled = true;
    $('pickReference').disabled = true;
    var started = performance.now();
    var source = origImageData || fullWorkImageData;
    if (btnMild) btnMild.disabled = true;
    if (btnBright) btnBright.disabled = true;
    $('progressFill').style.width = '8%';
    var modeLabel = reference ? '参考图提亮' : (darkMode === 'bright') ? '清晰强复原' : '自然微提亮';
    try {
      // 始终基于 origImageData 执行，方便客户在「自然微提亮」与「清晰强复原」两档效果间自由一键切换不叠加！
      var out = await GisImagePipeline.enhanceNeural(source, {
        is360: is360,
        darkMode: darkMode,
        onProgress: function (pct, msg) {
          $('progressFill').style.width = pct + '%';
          if (msg) setStatus(msg);
        }
      });
      if (source !== (origImageData || fullWorkImageData)) return;
      if (reference) {
        var lift = GisImagePipeline.applyToneReference(out, reference, amount, { is360: is360 });
        if (!lift) modeLabel = '无额外提亮，已按自然模式处理';
        else modeLabel += ' ' + Math.round(amount * 100) + '%';
        out._elapsedMs = Math.round(performance.now() - started);
      }
      pushUndoSnapshot();
      fullWorkImageData = out;
      previewImageData = GisImagePipeline.downscaleToMax(out, Math.min(3072, renderer.maxTextureSize));
      params = cloneParams(GisImagePipeline.UNIFIED_DEFAULTS);
      renderer.uploadCompareOrig(origPreviewData, is360);
      renderer.uploadSource(previewImageData, is360, { keepCompareOrig: true });
      runDiagnosis();
      renderParamPanel();
      requestGpuRender(true);
      var msgDone = modeLabel + '完成（强度 ' + out._appliedStrength + ' · ' + (out._backend || 'web').toUpperCase() + ' ' + out._inferSize + ' · 推理 ' + out._inferMs + 'ms / 总耗时 ' + out._elapsedMs + 'ms），可随时切换另一档效果或滑块微调';
      setStatus(msgDone);
      toast(modeLabel + '完成 · 强度 ' + out._appliedStrength + ' · ' + out._elapsedMs + 'ms');
    } catch (err) {
      toast(modeLabel + '失败：' + err.message);
      setStatus(modeLabel + '失败：' + err.message);
    } finally {
      $('pickReference').disabled = false;
      $('applyReference').disabled = !imgLoaded || !toneReference;
      if (btnMild) btnMild.disabled = !imgLoaded;
      if (btnBright) btnBright.disabled = !imgLoaded;
      setTimeout(function () { $('progressFill').style.width = '0%'; }, 400);
    }
  }
  if ($('neuralMildBtn')) $('neuralMildBtn').addEventListener('click', function () { runNeuralMode('natural'); });
  $('neuralAutoBtn').addEventListener('click', function () { runNeuralMode('bright'); });

  $('autoBtn').addEventListener('click', function () {
    if (!imgLoaded) return;
    var diag = runDiagnosis();
    pushUndoSnapshot();
    var ap = diag.suggestedParams;
    for (var k in GisImagePipeline.UNIFIED_DEFAULTS) {
      if (ap[k] !== undefined) params[k] = ap[k];
    }
    if (ap._wbGains) autoWbGains = ap._wbGains;
    renderParamPanel();
    requestGpuRender(true);
    toast(diag.action === 'reject'
      ? '提示：此帧有效信息极低，建议跳过不优化（已按安全上限试提亮供参考）'
      : ('已应用极速物理参数（' + diag.badge + '），滑块已同步'));
  });

  $('btnResetParams').addEventListener('click', function () {
    if (!imgLoaded) return;
    pushUndoSnapshot();
    params = cloneParams(GisImagePipeline.UNIFIED_DEFAULTS);
    renderParamPanel();
    requestGpuRender(true);
    toast('参数已归零');
  });

  document.querySelectorAll('.preset-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      if (!imgLoaded) return;
      var key = btn.getAttribute('data-preset');
      var preset = GisImagePipeline.PRESETS[key];
      if (!preset) return;
      pushUndoSnapshot();
      for (var k in GisImagePipeline.UNIFIED_DEFAULTS) {
        params[k] = preset.params[k] !== undefined ? preset.params[k] : GisImagePipeline.UNIFIED_DEFAULTS[k];
      }
      renderParamPanel();
      requestGpuRender(true);
      toast('已套用预设：' + preset.name);
    });
  });

  /* ================= 撤销 / 恢复 / 一键还原 ================= */
  function captureSnapshot() {
    return {
      params: cloneParams(params),
      fullWorkImageData: fullWorkImageData,
      previewImageData: previewImageData,
      selPoints: selPoints ? selPoints.map(function (p) { return p.slice(); }) : null,
      invertMask: invertMask
    };
  }
  function pushUndoSnapshot(snap) {
    undoStack.push(snap || captureSnapshot());
    if (undoStack.length > 25) undoStack.shift();
    redoStack = [];
    updateButtons();
  }
  function commitBurstUndo() {
    if (burstBaseline) {
      pushUndoSnapshot(burstBaseline);
      burstBaseline = null;
    }
  }
  function applySnapshot(s) {
    params = cloneParams(s.params);
    var workChanged = (fullWorkImageData !== s.fullWorkImageData);
    fullWorkImageData = s.fullWorkImageData;
    previewImageData = s.previewImageData;
    selPoints = s.selPoints ? s.selPoints.map(function (p) { return p.slice(); }) : null;
    invertMask = s.invertMask;
    if (workChanged) {
      renderer.uploadSource(previewImageData, is360);
      runDiagnosis();
    }
    uploadPreviewMask();
    renderSelOverlays();
    updateSelToolUI();
    renderParamPanel();
    requestGpuRender(true);
    updateButtons();
  }

  $('btnUndo').addEventListener('click', function () {
    commitBurstUndo();
    if (!undoStack.length) return;
    redoStack.push(captureSnapshot());
    applySnapshot(undoStack.pop());
  });
  $('btnRedo').addEventListener('click', function () {
    if (!redoStack.length) return;
    undoStack.push(captureSnapshot());
    applySnapshot(redoStack.pop());
  });
  $('btnRestore').addEventListener('click', function () {
    if (!imgLoaded) return;
    pushUndoSnapshot();
    fullWorkImageData = origImageData;
    previewImageData = origPreviewData;
    params = cloneParams(GisImagePipeline.UNIFIED_DEFAULTS);
    renderer.uploadSource(previewImageData, is360);
    runDiagnosis();
    renderParamPanel();
    requestGpuRender(true);
    toast('已一键还原为原始影像（可撤销）');
  });

  /* ================= 全分辨率定稿 & 无损元数据保存 ================= */
  async function bakeFullResolution() {
    if (!imgLoaded) return null;
    $('progressFill').style.width = '15%';
    setStatus('正在全分辨率 GPU 浮点渲染（' + imgW + '×' + imgH + '）…');
    var pExec = cloneParams(params);
    if (pExec.whiteBalance === 'auto' && autoWbGains) pExec._wbGains = autoWbGains;
    if (baseMetrics && baseMetrics.atmLight) pExec._atmLight = baseMetrics.atmLight;

    var fullMask = null;
    if (selPoints) {
      var mc = buildMaskCanvas(imgW, imgH);
      fullMask = mc.getContext('2d').getImageData(0, 0, imgW, imgH);
    }

    var out = await runProcessAsync(fullWorkImageData, { type: 'pipeline', params: pExec }, {
      mask: fullMask,
      maskFeather: maskFeather,
      invertMask: invertMask,
      is360: is360,
      onProgress: function (p) { $('progressFill').style.width = p + '%'; }
    });
    $('progressFill').style.width = '100%';
    setTimeout(function () { $('progressFill').style.width = '0%'; }, 400);
    return out;
  }

  $('execBtn').addEventListener('click', async function () {
    if (!imgLoaded) return;
    try {
      var out = await bakeFullResolution();
      pushUndoSnapshot();
      fullWorkImageData = out;
      previewImageData = GisImagePipeline.downscaleToMax(out, Math.min(3072, renderer.maxTextureSize));
      params = cloneParams(GisImagePipeline.UNIFIED_DEFAULTS);
      renderer.uploadCompareOrig(origPreviewData, is360);
      renderer.uploadSource(previewImageData, is360, { keepCompareOrig: true });
      runDiagnosis();
      renderParamPanel();
      requestGpuRender(true);
      setStatus('全分辨率定稿完成（耗时 ' + out._elapsedMs + 'ms），可继续叠加微调或直接保存');
      toast('全分辨率定稿完成 · ' + out._elapsedMs + 'ms');
    } catch (err) {
      toast('定稿失败：' + err.message);
    }
  });

  async function saveResultImage() {
    if (!imgLoaded) return;
    try {
      var out = await bakeFullResolution();
      var c = document.createElement('canvas');
      c.width = out.width; c.height = out.height;
      c.getContext('2d').putImageData(out, 0, 0);
      var fmt = $('exportFmt').value;
      var mime = fmt === 'png' ? 'image/png' : 'image/jpeg';
      var ext = fmt === 'png' ? '.png' : '.jpg';

      var rawBlob = await new Promise(function (resolve) {
        c.toBlob(resolve, mime, 0.93);
      });
      var finalBlob = (mime === 'image/jpeg' && origFileMeta && origFileMeta.segments.length)
        ? await JpegMetadata.injectIntoBlob(rawBlob, origFileMeta, { width: out.width, height: out.height })
        : rawBlob;

      var outName = imgName.replace(/\.[^.]+$/, '') + '_enhanced' + ext;
      var a = document.createElement('a');
      a.href = URL.createObjectURL(finalBlob);
      a.download = outName;
      a.click();
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 5000);
      setStatus('已导出 ' + outName + '（' + (finalBlob.size / 1024 / 1024).toFixed(2) + ' MB' +
        (mime === 'image/jpeg' && origFileMeta && origFileMeta.segments.length ? ' · 已无损保留 ' + origFileMeta.summary : '') + '）');
      toast('已保存 ' + outName);
    } catch (err) {
      toast('导出失败：' + err.message);
    }
  }

  $('btnSave').addEventListener('click', saveResultImage);
  $('saveBtn').addEventListener('click', saveResultImage);

  /* ================= 批量处理与人为可控 IQA 分流弹窗 ================= */
  var batchFiles = [];
  var batchChecked = [];
  var batchScoreMap = {};
  var batchOutDirHandle = null;

  $('btnBatch').addEventListener('click', function () { $('batchModal').style.display = 'flex'; });
  $('btnCloseBatch').addEventListener('click', function () { $('batchModal').style.display = 'none'; });
  $('btnBatchPickFiles').addEventListener('click', function () { $('batchFilesInput').click(); });
  $('btnBatchPickJson').addEventListener('click', function () { $('batchJsonInput').click(); });

  $('batchFilesInput').addEventListener('change', function (e) {
    batchFiles = Array.from(e.target.files || []);
    batchChecked = batchFiles.map(function (f) {
      var sc = batchScoreMap[f.name];
      if (sc === undefined) return true;
      var thRej = parseFloat($('thReject').value) || 1.5;
      var thHi = parseFloat($('thHigh').value) || 2.8;
      return sc >= thRej && sc < thHi; // 极黑废帧(<1.5)与高分优图(>=2.8)默认不勾选，人为可随时改选
    });
    e.target.value = '';
    renderBatchTable();
  });

  $('batchJsonInput').addEventListener('change', async function (e) {
    var files = Array.from(e.target.files || []);
    e.target.value = '';
    files.sort(function (a, b) {
      return (/bad/i.test(a.name) ? 1 : 0) - (/bad/i.test(b.name) ? 1 : 0);
    });
    for (var i = 0; i < files.length; i++) {
      try {
        var obj = JSON.parse(await files[i].text());
        for (var k in obj) batchScoreMap[k] = Number(obj[k]);
      } catch (err) {
        toast('JSON 解析失败：' + files[i].name);
      }
    }
    var thRej = parseFloat($('thReject').value) || 1.5;
    var thHi = parseFloat($('thHigh').value) || 2.8;
    batchChecked = batchFiles.map(function (f) {
      var sc = batchScoreMap[f.name];
      if (sc === undefined) return true;
      return sc >= thRej && sc < thHi;
    });
    toast('已导入评分条目：' + Object.keys(batchScoreMap).length + ' 条（已按阈值预勾选低中分图）');
    renderBatchTable();
  });

  $('chkBatchAll').addEventListener('change', function () {
    var v = this.checked;
    batchChecked = batchChecked.map(function () { return v; });
    document.querySelectorAll('.b-chk').forEach(function (c) { c.checked = v; });
    updateBatchSummary();
  });

  $('btnBatchPickOutDir').addEventListener('click', async function () {
    if (typeof window.showDirectoryPicker !== 'function') {
      toast('当前浏览器不支持直接写本地目录，将在处理后提供下载');
      return;
    }
    try {
      batchOutDirHandle = await window.showDirectoryPicker({ mode: 'readwrite' });
      $('batchOutDirLabel').textContent = '目标目录：' + batchOutDirHandle.name;
    } catch (e) { /* 用户取消 */ }
  });

  function updateBatchSummary() {
    var selCount = batchChecked.filter(Boolean).length;
    var matched = batchFiles.filter(function (f) { return batchScoreMap[f.name] !== undefined; }).length;
    $('batchSummary').textContent = '已选影像 ' + batchFiles.length + ' 张 · 已匹配评分 ' + matched + ' 张 · 当前人工勾选待优化 ' + selCount + ' 张（其余默认跳过不优化）';
    $('btnBatchStart').disabled = !selCount || !engineReady;
    $('btnBatchScan').disabled = !batchFiles.length || !engineReady;
  }

  function renderBatchTable() {
    var tb = $('batchTbody');
    tb.innerHTML = '';
    batchFiles.forEach(function (f, idx) {
      var sc = batchScoreMap[f.name];
      var tr = document.createElement('tr');
      tr.id = 'brow-' + idx;
      tr.innerHTML =
        '<td><input type="checkbox" class="b-chk" data-idx="' + idx + '"' + (batchChecked[idx] ? ' checked' : '') + '></td>' +
        '<td>' + f.name + '</td>' +
        '<td>' + (sc !== undefined ? sc.toFixed(3) : '-') + '</td>' +
        '<td class="b-act">-</td>' +
        '<td class="b-met">-</td>' +
        '<td class="b-ms">-</td>' +
        '<td class="b-st">' + (batchChecked[idx] ? '待优化' : '人为跳过') + '</td>';
      tb.appendChild(tr);
    });
    tb.querySelectorAll('.b-chk').forEach(function (chk) {
      chk.addEventListener('change', function () {
        var i = Number(this.getAttribute('data-idx'));
        batchChecked[i] = this.checked;
        var st = $('brow-' + i).querySelector('.b-st');
        if (st.textContent === '待优化' || st.textContent === '人为跳过') {
          st.textContent = this.checked ? '待优化' : '人为跳过';
        }
        updateBatchSummary();
      });
    });
    updateBatchSummary();
  }

  // 预扫描所有文件（快速缩略图物理诊断 + IQA 评分，自动把极黑废帧与高分优图取消勾选，供人工最终拍板）
  $('btnBatchScan').addEventListener('click', async function () {
    if (!batchFiles.length) return;
    $('btnBatchScan').disabled = true;
    var thresholds = {
      rejectScore: parseFloat($('thReject').value) || 1.5,
      highScore: parseFloat($('thHigh').value) || 2.8
    };
    for (var i = 0; i < batchFiles.length; i++) {
      var f = batchFiles[i];
      var tr = $('brow-' + i);
      tr.querySelector('.b-st').textContent = '扫描中…';
      try {
        var bmp = await createImageBitmap(f);
        var thumb = GisImagePipeline.downscaleToMax(bmp, 512);
        bmp.close();
        var diag = GisImagePipeline.diagnose(thumb, {
          iqaScore: batchScoreMap[f.name],
          thresholds: thresholds
        });
        var shouldOpt = diag.action === 'enhance_strong';
        batchChecked[i] = shouldOpt;
        tr.querySelector('.b-chk').checked = shouldOpt;
        var cls = diag.action === 'reject' ? 'tag-reject'
          : (diag.action === 'enhance_strong' ? 'tag-strong' : 'tag-skip');
        tr.querySelector('.b-act').innerHTML = '<span class="' + cls + '">' + diag.badge + '</span>';
        tr.querySelector('.b-met').textContent = diag.metrics.meanLuma.toFixed(1) + ' / ' + diag.metrics.p90;
        tr.querySelector('.b-st').textContent = shouldOpt ? '待优化（已自动勾选）' : '默认跳过（可手动勾选）';
      } catch (err) {
        tr.querySelector('.b-st').textContent = '扫描失败';
      }
    }
    updateBatchSummary();
    toast('预扫描完成：已自动取消勾选极暗废帧与高分优图，你可手动增删勾选');
  });

  $('btnBatchStart').addEventListener('click', async function () {
    if (!batchFiles.length) return;
    var mode = $('batchMode').value;
    var batchRef = toneReference;
    var amount = Number($('referenceAmount').value) / 100;
    if (mode === 'reference' && !batchRef) {
      toast('请先在一键优化中选择参考图');
      return;
    }
    $('btnBatchStart').disabled = true;
    var doneCount = 0, skipCount = 0, errCount = 0;

    for (var i = 0; i < batchFiles.length; i++) {
      var f = batchFiles[i];
      var tr = $('brow-' + i);
      if (!batchChecked[i]) {
        skipCount++;
        tr.querySelector('.b-st').textContent = '已跳过（未勾选）';
        continue;
      }
      tr.querySelector('.b-st').textContent = '优化中…';
      try {
        var t0 = performance.now();
        var origBuf = await f.arrayBuffer();
        var meta = JpegMetadata.extract(origBuf);
        var bmp = await createImageBitmap(f);
        var w = bmp.width, h = bmp.height;
        var c = document.createElement('canvas'); c.width = w; c.height = h;
        var ctx = c.getContext('2d');
        ctx.drawImage(bmp, 0, 0);
        bmp.close();
        var imgData = ctx.getImageData(0, 0, w, h);
        var is360Local = SiteAutoDiagnose.detectIs360(w, h, meta);
        var metrics = SiteAutoDiagnose.analyzeImage(imgData, { is360: is360Local });

        var out;
        if (mode === 'reference') {
          var route = SiteAutoDiagnose.route(metrics, {
            iqaScore: batchScoreMap[f.name],
            thresholds: {
              rejectScore: parseFloat($('thReject').value) || 1.5,
              highScore: parseFloat($('thHigh').value) || 2.8
            }
          });
          if (route.action !== 'enhance_strong') {
            skipCount++;
            tr.querySelector('.b-st').textContent = '参考模式跳过 · ' + route.badge;
            continue;
          }
          out = await GisImagePipeline.enhanceNeural(imgData, { is360: is360Local, darkMode: 'natural' });
          GisImagePipeline.applyToneReference(out, batchRef, amount, { is360: is360Local });
        } else if (mode === 'neural_natural' || mode === 'neural') {
          out = await GisImagePipeline.enhanceNeural(imgData, { is360: is360Local, darkMode: 'natural' });
        } else if (mode === 'neural_bright') {
          out = await GisImagePipeline.enhanceNeural(imgData, { is360: is360Local, darkMode: 'bright' });
        } else if (mode === 'manual') {
          out = GisImagePipeline.processPipeline(imgData, cloneParams(params), { is360: is360Local, metrics: metrics });
        } else {
          var ap = SiteAutoDiagnose.deriveAutoParams(metrics, 1.0);
          out = GisImagePipeline.processPipeline(imgData, ap, { is360: is360Local, metrics: metrics });
        }

        ctx.putImageData(out, 0, 0);
        var rawBlob = await new Promise(function (r) { c.toBlob(r, 'image/jpeg', 0.93); });
        var finalBlob = await JpegMetadata.injectIntoBlob(rawBlob, meta, { width: w, height: h });
        var ms = Math.round(performance.now() - t0);
        doneCount++;

        tr.querySelector('.b-met').textContent = metrics.meanLuma.toFixed(1) + ' / ' + metrics.p90;
        tr.querySelector('.b-ms').textContent = ms + 'ms' + (out._backend ? ' (' + out._backend + ')' : '');

        if (batchOutDirHandle) {
          var outName = f.name.replace(/\.[^.]+$/, '') + '.jpg';
          var fh = await batchOutDirHandle.getFileHandle(outName, { create: true });
          var ws = await fh.createWritable();
          await ws.write(finalBlob);
          await ws.close();
          tr.querySelector('.b-st').textContent = '已写入目录';
        } else {
          var dl = document.createElement('a');
          dl.textContent = '下载结果';
          dl.href = URL.createObjectURL(finalBlob);
          dl.download = f.name.replace(/\.[^.]+$/, '') + '_enhanced.jpg';
          dl.style.color = '#34d399';
          tr.querySelector('.b-st').innerHTML = '';
          tr.querySelector('.b-st').appendChild(dl);
        }
      } catch (err) {
        errCount++;
        tr.querySelector('.b-st').textContent = '失败: ' + err.message;
      }
      $('batchSummary').textContent =
        '完成 ' + doneCount + ' 张 | 跳过 ' + skipCount + ' 张' + (errCount ? (' | 失败 ' + errCount + ' 张') : '');
    }
    $('btnBatchStart').disabled = false;
    toast('批量处理完成：优化 ' + doneCount + ' 张，跳过 ' + skipCount + ' 张');
  });

  /* ================= 按钮状态同步 ================= */
  function updateButtons() {
    var ready = engineReady && imgLoaded;
    $('applyReference').disabled = !ready || !toneReference || $('pickReference').disabled;
    ['btnSave', 'saveBtn', 'neuralMildBtn', 'neuralAutoBtn', 'autoBtn', 'btnResetParams', 'btnPoly', 'btnLasso',
      'btnInvertSel', 'btnClearSel', 'featherRange', 'execBtn', 'btnReDiag', 'btnRestore']
      .forEach(function (id) { if ($(id)) $(id).disabled = !ready; });
    document.querySelectorAll('.type-row .panel-btn, .preset-btn').forEach(function (b) {
      b.disabled = !ready;
    });
    $('btnUndo').disabled = !undoStack.length;
    $('btnRedo').disabled = !redoStack.length;
  }
})();
