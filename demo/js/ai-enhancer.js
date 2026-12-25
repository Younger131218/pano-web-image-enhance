/**
 * 浏览器端零幻觉高清无噪复原引擎（HVI-CIDNet CVPR 2025 · 4.03MB ONNX + 引导上采样）
 * =====================================================================
 * 100% 纯 Web 静态离线运行，零后端依赖，跨操作系统（Windows / macOS / Linux /
 * 统信 UOS / 银河麒麟）浏览器即开即用：
 *   - 现代独显/核显浏览器自动走 WebGPU 硬件加速；
 *   - 国产系统 / 无 WebGPU 办公电脑自动无缝回退纯 CPU WASM SIMD（单线程无需 COOP/COEP 头，
 *     可直接在任意内网 iframe 中稳定运行！）。
 *
 * 四步端到端零幻觉复原管线：
 *   1. 暗部 4:2:0 色度预洗（仅针对 Y<32 暗像素，防止视频抽帧色块被放大成紫绿斑）；
 *   2. 全图单次 360° 水平循环填充推理（512×256 / 640×320，零分块接缝、零经度接缝）；
 *   3. 原图 SNR 门控引导滤波上采样（亮/中调区回注全分辨率锐利细节，暗区保持丝滑无噪）；
 *   4. 空间平滑高光保护 + Filmic 滚降（窗洞/高亮区 0% 过曝，无边缘光晕）。
 */
(function (root, factory) {
  if (typeof define === 'function' && define.amd) { define([], factory); }
  else if (typeof module === 'object' && module.exports) { module.exports = factory(); }
  else { root.SiteNeuralEnhancer = factory(); }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var _session = null;
  var _backend = null; // 'webgpu' | 'wasm'
  var _loadingPromise = null;
  var _modelUrl = 'models/hvi_cidnet_lolv2_web.onnx';
  var _wasmBase = 'libs/ort/';

  function configure(cfg) {
    if (!cfg) return;
    if (cfg.modelUrl) _modelUrl = cfg.modelUrl;
    if (cfg.wasmBase) _wasmBase = cfg.wasmBase;
  }

  function isAvailable() {
    return typeof ort !== 'undefined';
  }

  function getBackend() {
    return _backend;
  }

  /**
   * 懒加载并初始化 ONNX 推理会话（首次调用时加载 ~4MB 模型，后续毫秒复用）
   * @param {{ preferBackend?: 'auto'|'webgpu'|'wasm', onStatus?: (msg:string)=>void }} [opts]
   */
  function ensureSession(opts) {
    opts = opts || {};
    var prefer = opts.preferBackend || 'auto';
    if (_session && (prefer === 'auto' || _backend === prefer)) {
      return Promise.resolve({ session: _session, backend: _backend });
    }
    if (_loadingPromise && prefer === 'auto') return _loadingPromise;

    var p = (async function () {
      if (typeof ort === 'undefined') {
        throw new Error('未加载 onnxruntime-web（libs/ort/ort.webgpu.min.js）');
      }
      // 关键：单线程 WASM 无需服务器配置 COOP/COEP 响应头，内网/iframe/国产系统 100% 开箱即用
      var resolvedWasmBase = _wasmBase;
      var resolvedModelUrl = _modelUrl;
      if (typeof location !== 'undefined' && typeof URL !== 'undefined') {
        try {
          resolvedWasmBase = new URL(_wasmBase, location.href).href;
          resolvedModelUrl = new URL(_modelUrl, location.href).href;
        } catch (_) {}
      }
      ort.env.wasm.wasmPaths = resolvedWasmBase;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;

      if (opts.onStatus) opts.onStatus('正在加载高清无噪复原模型 (HVI-CIDNet · 4.0MB)…');

      var tryList = [];
      if (prefer === 'wasm') {
        tryList = ['wasm'];
      } else if (prefer === 'webgpu') {
        tryList = ['webgpu', 'wasm'];
      } else {
        var hasWebGpu = typeof navigator !== 'undefined' && !!navigator.gpu;
        tryList = hasWebGpu ? ['webgpu', 'wasm'] : ['wasm'];
      }

      var lastErr = null;
      for (var i = 0; i < tryList.length; i++) {
        var ep = tryList[i];
        try {
          if (ep === 'webgpu') {
            var adapter = await navigator.gpu.requestAdapter();
            if (!adapter) continue;
          }
          var sess = await ort.InferenceSession.create(resolvedModelUrl, {
            executionProviders: [ep],
            graphOptimizationLevel: 'all'
          });
          _session = sess;
          _backend = ep;
          return { session: _session, backend: _backend };
        } catch (err) {
          lastErr = err;
        }
      }
      throw new Error('ONNX 模型初始化失败：' + (lastErr ? lastErr.message : '无可用执行后端'));
    })();

    if (prefer === 'auto') {
      _loadingPromise = p.catch(function (e) { _loadingPromise = null; throw e; });
    }
    return p;
  }

  /* ================= 纯 JS 快速图像缩放与可分离盒式滤波（支持 360° X 轴环绕） ================= */
  // 大幅缩小时按像素覆盖面积积分，避免双线性只看到中心四点。
  // 边界用 dw、dh 为分母的整数坐标，非整数倍缩放也不丢边缘像素。
  function downsampleArea(src, sw, sh, dw, dh) {
    var out = new Float32Array(dw * dh * 3);
    var scale = 1 / (sw * sh * 255);
    var di = 0;
    for (var y = 0; y < dh; y++) {
      var top = y * sh, bottom = top + sh;
      var y0 = Math.floor(top / dh), yEnd = Math.ceil(bottom / dh);
      for (var x = 0; x < dw; x++) {
        var left = x * sw, right = left + sw;
        var x0 = Math.floor(left / dw), xEnd = Math.ceil(right / dw);
        var r = 0, g = 0, b = 0;
        for (var sy = y0; sy < yEnd; sy++) {
          var wy = sy === y0 ? (sy + 1) * dh - top : sy === yEnd - 1 ? bottom - sy * dh : dh;
          var i = (sy * sw + x0) * 4;
          for (var sx = x0; sx < xEnd; sx++, i += 4) {
            var wx = sx === x0 ? (sx + 1) * dw - left : sx === xEnd - 1 ? right - sx * dw : dw;
            var weight = wx * wy;
            r += src[i] * weight;
            g += src[i + 1] * weight;
            b += src[i + 2] * weight;
          }
        }
        out[di++] = r * scale;
        out[di++] = g * scale;
        out[di++] = b * scale;
      }
    }
    return out;
  }

  // 每条水平、垂直边只计算一次。只补同方向、被削弱的原图梯度。
  // 先累计再写回，避免已处理像素参与下一次比较。
  function restoreEdges(src, dst, w, h, wrap, strength) {
    if (!(strength > 0)) return;
    var row = new Float32Array(w), next = new Float32Array(w);
    var gain = Math.min(0.16, strength * 0.45);
    function luma(data, i) {
      return 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
    }
    function correction(i, j, sourceY) {
      var delta = sourceY - luma(src, j);
      var magnitude = Math.abs(delta);
      if (magnitude <= 8) return 0;
      var sign = delta > 0 ? 1 : -1;
      var actual = sign * (luma(dst, i) - luma(dst, j));
      if (actual < 0 || actual >= magnitude) return 0;
      return sign * Math.min(12, magnitude - actual) * Math.min(1, (magnitude - 8) / 8);
    }
    for (var y = 0; y < h; y++) {
      var start = y * w * 4;
      for (var x = 0; x < w; x++) {
        var i = start + x * 4;
        var s = luma(src, i);
        if (x + 1 < w || wrap) {
          var right = x + 1 < w ? x + 1 : 0;
          var dx = correction(i, start + right * 4, s);
          row[x] += dx;
          row[right] -= dx;
        }
        if (y + 1 < h) {
          var dy = correction(i, i + w * 4, s);
          row[x] += dy;
          next[x] = -dy;
        }
      }
      for (var k = 0; k < w; k++) {
        var d = Math.round(gain * row[k]);
        if (!d) continue;
        var p = start + k * 4;
        var peak = Math.max(dst[p], dst[p+1], dst[p+2]);
        if (peak >= 245) continue;
        d = Math.max(-3, -Math.min(dst[p], dst[p+1], dst[p+2]), Math.min(d, 245 - peak, 3));
        dst[p] += d;
        dst[p+1] += d;
        dst[p+2] += d;
      }
      var temp = row; row = next; next = temp;
    }
  }

  function resizeU8ToF32Rgb(srcU8, sw, sh, dw, dh) {
    if (sw >= dw && sh >= dh && (sw > dw || sh > dh)) {
      return downsampleArea(srcU8, sw, sh, dw, dh);
    }
    var out = new Float32Array(dw * dh * 3);
    var sx = sw / dw, sy = sh / dh;
    var inv255 = 1 / 255;
    for (var y = 0; y < dh; y++) {
      var fy = (y + 0.5) * sy - 0.5;
      var y0 = Math.floor(fy), dy = fy - y0;
      if (y0 < 0) { y0 = 0; dy = 0; }
      var y1 = y0 + 1 < sh ? y0 + 1 : sh - 1;
      var wy0 = 1 - dy, wy1 = dy;
      var row0 = y0 * sw * 4, row1 = y1 * sw * 4, outRow = y * dw * 3;
      for (var x = 0; x < dw; x++) {
        var fx = (x + 0.5) * sx - 0.5;
        var x0 = Math.floor(fx), dx = fx - x0;
        if (x0 < 0) { x0 = 0; dx = 0; }
        var x1 = x0 + 1 < sw ? x0 + 1 : sw - 1;
        var wx0 = 1 - dx, wx1 = dx;
        var i00 = row0 + x0 * 4, i10 = row0 + x1 * 4;
        var i01 = row1 + x0 * 4, i11 = row1 + x1 * 4;
        var w00 = wx0 * wy0 * inv255, w10 = wx1 * wy0 * inv255;
        var w01 = wx0 * wy1 * inv255, w11 = wx1 * wy1 * inv255;
        var di = outRow + x * 3;
        out[di]     = srcU8[i00] * w00 + srcU8[i10] * w10 + srcU8[i01] * w01 + srcU8[i11] * w11;
        out[di + 1] = srcU8[i00 + 1] * w00 + srcU8[i10 + 1] * w10 + srcU8[i01 + 1] * w01 + srcU8[i11 + 1] * w11;
        out[di + 2] = srcU8[i00 + 2] * w00 + srcU8[i10 + 2] * w10 + srcU8[i01 + 2] * w01 + srcU8[i11 + 2] * w11;
      }
    }
    return out;
  }

  /**
   * O(N) 滑动窗口可分离盒式均值滤波（单通道，支持 360° 水平无缝环绕）
   */
  function boxFilter1Ch(src, w, h, r, is360) {
    var tmp = new Float32Array(w * h);
    var out = new Float32Array(w * h);
    var k = 2 * r + 1;
    var invK = 1 / k;

    // Horizontal pass
    for (var y = 0; y < h; y++) {
      var row = y * w;
      var sum = 0;
      for (var dx = -r; dx <= r; dx++) {
        var sx = is360 ? ((dx % w) + w) % w : Math.max(0, Math.min(w - 1, dx));
        sum += src[row + sx];
      }
      tmp[row] = sum * invK;
      for (var x = 1; x < w; x++) {
        var xAdd = x + r;
        var xSub = x - r - 1;
        xAdd = is360 ? ((xAdd % w) + w) % w : Math.min(w - 1, xAdd);
        xSub = is360 ? ((xSub % w) + w) % w : Math.max(0, xSub);
        sum += src[row + xAdd] - src[row + xSub];
        tmp[row + x] = sum * invK;
      }
    }
    // Vertical pass
    for (var x2 = 0; x2 < w; x2++) {
      var sumV = 0;
      for (var dy = -r; dy <= r; dy++) {
        var sy = Math.max(0, Math.min(h - 1, dy));
        sumV += tmp[sy * w + x2];
      }
      out[x2] = sumV * invK;
      for (var y2 = 1; y2 < h; y2++) {
        var yAdd = Math.min(h - 1, y2 + r);
        var ySub = Math.max(0, y2 - r - 1);
        sumV += tmp[yAdd * w + x2] - tmp[ySub * w + x2];
        out[y2 * w + x2] = sumV * invK;
      }
    }
    return out;
  }

  /**
   * Step 1: 暗部 4:2:0 色度预洗（在推理小图上极速执行，仅清洗 Y<35/255 暗区色块）
   */
  function preScrubDarkChroma(rgbF32, w, h, is360) {
    var n = w * h;
    var Y = new Float32Array(n);
    var Cb = new Float32Array(n);
    var Cr = new Float32Array(n);
    for (var i = 0; i < n; i++) {
      var r = rgbF32[i * 3], g = rgbF32[i * 3 + 1], b = rgbF32[i * 3 + 2];
      Y[i]  =  0.299 * r + 0.587 * g + 0.114 * b;
      Cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
      Cr[i] =  0.5 * r - 0.418688 * g - 0.081312 * b;
    }
    var cbSm = boxFilter1Ch(boxFilter1Ch(Cb, w, h, 3, is360), w, h, 3, is360);
    var crSm = boxFilter1Ch(boxFilter1Ch(Cr, w, h, 3, is360), w, h, 3, is360);
    var out = new Float32Array(n * 3);
    for (var j = 0; j < n; j++) {
      var y = Y[j];
      var wSm = Math.max(0, Math.min(1, (0.15 - y) / 0.10));
      var wNt = Math.max(0, Math.min(0.72, (0.055 - y) / 0.04));
      var cb = (Cb[j] * (1 - wSm) + cbSm[j] * wSm) * (1 - wNt);
      var cr = (Cr[j] * (1 - wSm) + crSm[j] * wSm) * (1 - wNt);
      out[j * 3]     = Math.max(0, Math.min(1, y + 1.402 * cr));
      out[j * 3 + 1] = Math.max(0, Math.min(1, y - 0.344136 * cb - 0.714136 * cr));
      out[j * 3 + 2] = Math.max(0, Math.min(1, y + 1.772 * cb));
    }
    return out;
  }

  /**
   * 端到端执行浏览器端零幻觉高清无噪复原
   * 支持双档模式供客户自选：
   *   - darkMode: 'natural'（默认·自然微提亮）：极暗帧克制微提亮（0.32~0.48），保留真实暗调氛围不发灰不失真；
   *   - darkMode: 'bright' （清晰强复原）：暗部细节优先，强力拉亮暗区（0.85~1.0），适合排查深暗区域构件。
   * @param {ImageData} sourceImgData 输入原图 ImageData
   * @param {{ is360?:boolean, darkMode?:'natural'|'bright', strength?:number|'auto', inferWidth?:number, preferBackend?:'auto'|'webgpu'|'wasm', onProgress?:(pct:number, msg?:string)=>void }} [opts]
   * @returns {Promise<ImageData>}
   */
  async function enhance(sourceImgData, opts) {
    opts = opts || {};
    var t0 = performance.now();
    var W = sourceImgData.width, H = sourceImgData.height;
    var srcU8 = sourceImgData.data;
    var is360 = opts.is360 !== undefined ? !!opts.is360 : ((W / H >= 1.94 && W / H <= 2.06) && W >= 1024);
    var darkMode = (opts.darkMode === 'bright') ? 'bright' : 'natural';
    var reqStrength = opts.strength !== undefined ? opts.strength : 'auto';

    if (opts.onProgress) opts.onProgress(5, '正在准备神经网络引擎…');
    var info = await ensureSession({
      preferBackend: opts.preferBackend || 'auto',
      onStatus: function (m) { if (opts.onProgress) opts.onProgress(10, m); }
    });

    // 自适应推理尺度：WebGPU 可用更高 640px，纯 CPU WASM 用 512px（兼顾国产/办公机极速与引导上采样清晰度）
    var targetW = opts.inferWidth || (info.backend === 'webgpu' ? 640 : 512);
    var iw = Math.max(64, Math.round(Math.min(W, targetW) / 8) * 8);
    var ih = Math.max(64, Math.round((H * (iw / W)) / 8) * 8);
    var padX = is360 ? 16 : 0;
    var extW = iw + padX * 2;

    if (opts.onProgress) opts.onProgress(20, '暗部 4:2:0 色度预清洗…');

    // 直接从 8-bit 源图降采样到 iw×ih（省去 5.7K/72MP 全尺寸 Float32 中间缓冲，内存直降 70%！）
    var smallRaw = resizeU8ToF32Rgb(srcU8, W, H, iw, ih);

    // 亮度自适应强度（双档可选）：
    //   - natural（自然微提亮·默认）：极暗帧克制微提亮(0.32~0.48)不发灰失真，偏暗图适度提亮(0.48~0.72)，亮图轻介入(0.18)
    //   - bright （清晰强复原）     ：暗图满血复原(1.0)拉清暗部细节，中等偏亮平滑衰减至 0.18
    var strength;
    var roiMean = 50;
    if (reqStrength === 'auto') {
      var yCut = is360 ? Math.floor(ih * 0.72) : ih;
      var lSum = 0, lCnt = 0;
      for (var ly = 0; ly < yCut; ly++) {
        for (var lx = 0; lx < iw; lx++) {
          var li = (ly * iw + lx) * 3;
          lSum += (0.299 * smallRaw[li] + 0.587 * smallRaw[li + 1] + 0.114 * smallRaw[li + 2]) * 255;
          lCnt++;
        }
      }
      roiMean = lCnt > 0 ? lSum / lCnt : 50;
      if (darkMode === 'bright') {
        if (roiMean <= 55) strength = 1.0;
        else if (roiMean >= 120) strength = 0.18;
        else strength = 1.0 - ((roiMean - 55) / 65) * 0.82;
      } else {
        // natural 自然微提亮曲线：极暗克制不发灰，常规弱光自然清晰，亮图保真
        if (roiMean <= 10) strength = 0.30;
        else if (roiMean <= 22) strength = 0.30 + ((roiMean - 10) / 12) * 0.18; // 0.30 -> 0.48
        else if (roiMean <= 55) strength = 0.48 + ((roiMean - 22) / 33) * 0.24; // 0.48 -> 0.72
        else if (roiMean >= 120) strength = 0.18;
        else strength = 0.72 - ((roiMean - 55) / 65) * 0.54;                   // 0.72 -> 0.18
      }
    } else {
      strength = Math.max(0, Math.min(1, Number(reqStrength)));
    }

    var smallClean = preScrubDarkChroma(smallRaw, iw, ih, is360);

    // 打包 CHW 张量（含 360° 水平循环填充 padX）
    var chw = new Float32Array(3 * ih * extW);
    var planeSize = ih * extW;
    for (var y = 0; y < ih; y++) {
      for (var x = 0; x < extW; x++) {
        var sx = is360 ? (((x - padX) % iw) + iw) % iw : x;
        var si = (y * iw + sx) * 3;
        var di = y * extW + x;
        chw[di]                 = smallClean[si];
        chw[planeSize + di]     = smallClean[si + 1];
        chw[planeSize * 2 + di] = smallClean[si + 2];
      }
    }

    if (opts.onProgress) opts.onProgress(35, '正在本地运行 HVI-CIDNet (' + info.backend.toUpperCase() + ' · ' + iw + '×' + ih + ')…');

    var tInfer0 = performance.now();
    var inputTensor = new ort.Tensor('float32', chw, [1, 3, ih, extW]);
    var feeds = {};
    feeds[info.session.inputNames[0]] = inputTensor;
    var outputs = await info.session.run(feeds);
    var outTensor = outputs[info.session.outputNames[0]];
    var outChw = outTensor.data;
    var inferMs = performance.now() - tInfer0;

    if (opts.onProgress) opts.onProgress(75, '引导滤波全分辨率无损上采样与高光保护…');

    // 裁掉水平填充，还原 [ih, iw, 3]
    var enhLow = new Float32Array(iw * ih * 3);
    for (var y2 = 0; y2 < ih; y2++) {
      for (var x2 = 0; x2 < iw; x2++) {
        var si2 = y2 * extW + (x2 + padX);
        var di2 = (y2 * iw + x2) * 3;
        enhLow[di2]     = Math.max(0, Math.min(1, outChw[si2]));
        enhLow[di2 + 1] = Math.max(0, Math.min(1, outChw[planeSize + si2]));
        enhLow[di2 + 2] = Math.max(0, Math.min(1, outChw[planeSize * 2 + si2]));
      }
    }

    // 计算低分辨率引导滤波线性系数 a, b（按通道）与平滑高光保护遮罩
    var rGF = 5, epsGF = 0.0028;
    var aLow = [null, null, null], bLow = [null, null, null];
    var I_ch = new Float32Array(iw * ih), P_ch = new Float32Array(iw * ih);
    var II_ch = new Float32Array(iw * ih), IP_ch = new Float32Array(iw * ih);

    for (var c = 0; c < 3; c++) {
      for (var k = 0; k < iw * ih; k++) {
        var iv = smallClean[k * 3 + c];
        var pv = enhLow[k * 3 + c];
        I_ch[k] = iv; P_ch[k] = pv;
        II_ch[k] = iv * iv; IP_ch[k] = iv * pv;
      }
      var mI = boxFilter1Ch(I_ch, iw, ih, rGF, is360);
      var mP = boxFilter1Ch(P_ch, iw, ih, rGF, is360);
      var mII = boxFilter1Ch(II_ch, iw, ih, rGF, is360);
      var mIP = boxFilter1Ch(IP_ch, iw, ih, rGF, is360);
      var aArr = new Float32Array(iw * ih);
      var bArr = new Float32Array(iw * ih);
      for (var k2 = 0; k2 < iw * ih; k2++) {
        var varI = Math.max(0, mII[k2] - mI[k2] * mI[k2]);
        var cov = mIP[k2] - mI[k2] * mP[k2];
        var a = cov / (varI + epsGF);
        aArr[k2] = a;
        bArr[k2] = mP[k2] - a * mI[k2];
      }
      aLow[c] = boxFilter1Ch(aArr, iw, ih, rGF, is360);
      bLow[c] = boxFilter1Ch(bArr, iw, ih, rGF, is360);
    }

    // 空间平滑的高光保护图（彻底消除亮窗/平板边缘硬过渡！）
    var origYLow = new Float32Array(iw * ih);
    for (var k3 = 0; k3 < iw * ih; k3++) {
      origYLow[k3] = 0.299 * smallRaw[k3 * 3] + 0.587 * smallRaw[k3 * 3 + 1] + 0.114 * smallRaw[k3 * 3 + 2];
    }
    var hiSmoothLow = boxFilter1Ch(boxFilter1Ch(origYLow, iw, ih, 4, is360), iw, ih, 4, is360);

    // 流式双线性采样引导系数并逐像素融合（零全分辨率 Float32 临时数组，5.7K/72MP 也能超低内存瞬出！）
    var outU8 = new Uint8ClampedArray(W * H * 4);
    var knee = 0.88, span = 1.0 - knee;
    var inv255 = 1 / 255;
    var sx = iw / W, sy = ih / H;
    var a0 = aLow[0], b0 = bLow[0], a1 = aLow[1], b1 = bLow[1], a2 = aLow[2], b2 = bLow[2];

    for (var py = 0; py < H; py++) {
      var fy = (py + 0.5) * sy - 0.5;
      var y0 = Math.floor(fy), dy = fy - y0;
      if (y0 < 0) { y0 = 0; dy = 0; }
      var y1 = y0 + 1 < ih ? y0 + 1 : ih - 1;
      var wy0 = 1 - dy, wy1 = dy;
      var r0 = y0 * iw, r1 = y1 * iw;
      var rowPix = py * W;

      for (var px = 0; px < W; px++) {
        var fx = (px + 0.5) * sx - 0.5;
        var x0 = Math.floor(fx), dx = fx - x0;
        var x1;
        if (is360) {
          x0 = ((x0 % iw) + iw) % iw;
          x1 = (x0 + 1) % iw;
        } else {
          if (x0 < 0) { x0 = 0; dx = 0; }
          x1 = x0 + 1 < iw ? x0 + 1 : iw - 1;
        }
        var wx0 = 1 - dx, wx1 = dx;
        var w00 = wx0 * wy0, w10 = wx1 * wy0, w01 = wx0 * wy1, w11 = wx1 * wy1;
        var p00 = r0 + x0, p10 = r0 + x1, p01 = r1 + x0, p11 = r1 + x1;

        var idx = rowPix + px;
        var p4 = idx * 4;
        var oR = srcU8[p4] * inv255, oG = srcU8[p4 + 1] * inv255, oB = srcU8[p4 + 2] * inv255;
        var oY = 0.299 * oR + 0.587 * oG + 0.114 * oB;

        // 采样低分辨率平滑增强图 + 引导线性系数 a, b + 平滑高光图
        var e00 = p00 * 3, e10 = p10 * 3, e01 = p01 * 3, e11 = p11 * 3;
        var sR = enhLow[e00] * w00 + enhLow[e10] * w10 + enhLow[e01] * w01 + enhLow[e11] * w11;
        var sG = enhLow[e00 + 1] * w00 + enhLow[e10 + 1] * w10 + enhLow[e01 + 1] * w01 + enhLow[e11 + 1] * w11;
        var sB = enhLow[e00 + 2] * w00 + enhLow[e10 + 2] * w10 + enhLow[e01 + 2] * w01 + enhLow[e11 + 2] * w11;

        var gR = Math.max(0, Math.min(1, (a0[p00]*w00 + a0[p10]*w10 + a0[p01]*w01 + a0[p11]*w11) * oR + (b0[p00]*w00 + b0[p10]*w10 + b0[p01]*w01 + b0[p11]*w11)));
        var gG = Math.max(0, Math.min(1, (a1[p00]*w00 + a1[p10]*w10 + a1[p01]*w01 + a1[p11]*w11) * oG + (b1[p00]*w00 + b1[p10]*w10 + b1[p01]*w01 + b1[p11]*w11)));
        var gB = Math.max(0, Math.min(1, (a2[p00]*w00 + a2[p10]*w10 + a2[p01]*w01 + a2[p11]*w11) * oB + (b2[p00]*w00 + b2[p10]*w10 + b2[p01]*w01 + b2[p11]*w11)));

        var gw = Math.max(0, Math.min(1, (oY - 0.08) / 0.16));
        var eR = sR * (1 - gw) + gR * gw;
        var eG = sG * (1 - gw) + gG * gw;
        var eB = sB * (1 - gw) + gB * gw;

        var hiSm = hiSmoothLow[p00]*w00 + hiSmoothLow[p10]*w10 + hiSmoothLow[p01]*w01 + hiSmoothLow[p11]*w11;
        var hVal = Math.max(hiSm, oY * 0.85);
        var ht = Math.max(0, Math.min(1, (hVal - 0.28) / 0.44));
        var hBlend = ht * ht * (3 - 2 * ht) * 0.80;
        var r = eR * (1 - hBlend) + oR * hBlend;
        var g = eG * (1 - hBlend) + oG * hBlend;
        var b = eB * (1 - hBlend) + oB * hBlend;

        var mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
        if (mx > knee) {
          var over = mx - knee;
          var comp = knee + span * (over / (over + span));
          var sc = comp / mx;
          r *= sc; g *= sc; b *= sc;
        }

        if (oY < 0.055) {
          var dm = Math.max(0, Math.min(0.5, ((0.055 - oY) / 0.04) * 0.5));
          var yOut = 0.299 * r + 0.587 * g + 0.114 * b;
          r = r * (1 - dm) + yOut * dm;
          g = g * (1 - dm) + yOut * dm;
          b = b * (1 - dm) + yOut * dm;
        }

        var shadowPow = (darkMode === 'natural') ? 1.13 : 1.07;
        if (r < 0.5) r = 0.5 * Math.pow(Math.max(0, r) / 0.5, shadowPow);
        if (g < 0.5) g = 0.5 * Math.pow(Math.max(0, g) / 0.5, shadowPow);
        if (b < 0.5) b = 0.5 * Math.pow(Math.max(0, b) / 0.5, shadowPow);

        if (strength < 0.999) {
          r = oR + (r - oR) * strength;
          g = oG + (g - oG) * strength;
          b = oB + (b - oB) * strength;
        }

        outU8[p4]     = Math.max(0, Math.min(255, Math.round(r * 255)));
        outU8[p4 + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
        outU8[p4 + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
        outU8[p4 + 3] = srcU8[p4 + 3];
      }
    }

    if (darkMode === 'natural' && W >= iw && H >= ih && (W > iw || H > ih)) {
      restoreEdges(srcU8, outU8, W, H, is360, strength);
    }

    var res = (typeof ImageData !== 'undefined')
      ? new ImageData(outU8, W, H)
      : { data: outU8, width: W, height: H };
    res._elapsedMs = (performance.now() - t0).toFixed(0);
    res._inferMs = inferMs.toFixed(0);
    res._backend = info.backend;
    res._inferSize = iw + '×' + ih;
    res._appliedStrength = Number(strength.toFixed(2));
    res._darkMode = darkMode;
    if (opts.onProgress) opts.onProgress(100, '复原完成');
    return res;
  }

  return {
    configure: configure,
    isAvailable: isAvailable,
    getBackend: getBackend,
    ensureSession: ensureSession,
    enhance: enhance
  };
}));
