/**
 * 施工全景影像智能诊断、IQA 双因子分流与自适应一键优化模块
 * =====================================================================
 * 针对 Insta360 施工现场全景数据实测特征设计：
 *  1. 360° 球面积加权（cos(latitude)）+ 自动排除底部 28% 安全帽/发光平板天底干扰；
 *  2. 毫秒级计算有效场景亮度、P5/P50/P90/P98、死黑占比、过曝占比、信息熵、
 *     暗通道雾度指数、Shades-of-Gray(p=6) 鲁棒白平衡增益与大气光 A；
 *  3. IQA 评分 + 物理信号双因子四档分流决策器（拦截死黑废帧防 AI 幻觉、
 *     兜底 IQA 漏判极暗帧、保护优良原图不降质）；
 *  4. 连续光滑的自适应参数推导（可直接回填 UI 滑块，拒绝黑盒与硬阈值跳变）。
 */
(function (root, factory) {
  if (typeof define === 'function' && define.amd) { define([], factory); }
  else if (typeof module === 'object' && module.exports) { module.exports = factory(); }
  else { root.SiteAutoDiagnose = factory(); }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var DEFAULT_THRESHOLDS = {
    rejectScore: 1.5,          // IQA 低于此值且物理无信号直接拦截废帧
    aiScore: 2.0,              // 客户上游 AI 阈值（<2 原本走 AI）
    highScore: 2.8,            // 高分优图线
    deadBlackP90: 20,          // 有效场景 P90 < 20 视为死黑无信息
    deadBlackEntropy: 2.2,     // 有效场景信息熵 < 2.2 视为无可视化结构
    deadBlackRatio: 0.72,      // 有效场景灰度<10占比 > 72%
    overexpRejectRatio: 0.40,  // 全泛白过曝占比 > 40%
    missedDarkLuma: 45,        // 高分但有效亮度 < 45，判定为 IQA 漏判暗图
    nadirExclude: 0.28         // 360° 全景默认忽略底部 28%（安全帽+手持平板）
  };

  /**
   * 5 套施工现场专业预设配方
   */
  var PRESETS = {
    indoor_dark: {
      name: '室内暗光巡检',
      desc: '强效暗部恢复 + 暗部彩噪去块 + 荧光灯绿偏校正',
      params: {
        exposureEV: 0.95, gamma: 1.12, contrast: 18,
        highlightCompression: 42, shadowRecovery: 82,
        dehaze: 18, denoise: 34, detailPreserve: 28,
        deblur: 0, usmSharpen: 42, edgeEnhance: 0,
        whiteBalance: 'auto', temperature: 5500, tint: 6,
        saturation: 0, vibrance: 18, hueShift: 0, colorBalance: 'auto'
      }
    },
    high_dr_window: {
      name: '室内外大光比',
      desc: '强压窗洞过曝 + 无光晕提亮背光走廊，平衡阴阳脸',
      params: {
        exposureEV: 0.35, gamma: 1.05, contrast: 22,
        highlightCompression: 76, shadowRecovery: 74,
        dehaze: 15, denoise: 22, detailPreserve: 30,
        deblur: 0, usmSharpen: 38, edgeEnhance: 0,
        whiteBalance: 'daylight', temperature: 5500, tint: 0,
        saturation: 0, vibrance: 14, hueShift: 0, colorBalance: 'auto'
      }
    },
    site_dehaze: {
      name: '工地扬尘去雾',
      desc: '物理暗通道去雾 + 局部结构通透，驱散浮尘与眩光灰雾',
      params: {
        exposureEV: 0.10, gamma: 1.0, contrast: 20,
        highlightCompression: 35, shadowRecovery: 32,
        dehaze: 58, denoise: 16, detailPreserve: 36,
        deblur: 0, usmSharpen: 48, edgeEnhance: 0,
        whiteBalance: 'auto', temperature: 5500, tint: 0,
        saturation: 0, vibrance: 16, hueShift: 0, colorBalance: 'auto'
      }
    },
    ai_recognition_prep: {
      name: '要素识别预处理',
      desc: '高信噪比、保文字/构件锐利、克制饱和、零伪影，专供下游识别模型',
      params: {
        exposureEV: 0.55, gamma: 1.06, contrast: 16,
        highlightCompression: 48, shadowRecovery: 64,
        dehaze: 24, denoise: 26, detailPreserve: 24,
        deblur: 0, usmSharpen: 34, edgeEnhance: 0,
        whiteBalance: 'auto', temperature: 5500, tint: 0,
        saturation: 0, vibrance: 8, hueShift: 0, colorBalance: 'auto'
      }
    },
    mild_polish: {
      name: '优良图轻抛光',
      desc: '保护高光与色彩，微提暗角与微反差，绝不过度修图',
      params: {
        exposureEV: 0.08, gamma: 1.0, contrast: 10,
        highlightCompression: 32, shadowRecovery: 28,
        dehaze: 10, denoise: 8, detailPreserve: 16,
        deblur: 0, usmSharpen: 24, edgeEnhance: 0,
        whiteBalance: 'daylight', temperature: 5500, tint: 0,
        saturation: 0, vibrance: 8, hueShift: 0, colorBalance: 'auto'
      }
    }
  };

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function smoothstep(e0, e1, x) {
    var t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  }

  /**
   * 判断是否为 2:1 等距柱状 360° 全景图
   */
  function detectIs360(width, height, meta) {
    if (meta && meta.isEquirectangular) return true;
    if (!width || !height) return false;
    var ratio = width / height;
    return ratio >= 1.94 && ratio <= 2.06 && width >= 1024;
  }

  /**
   * 对 RGBA ImageData 执行毫秒级物理画质统计分析
   * 内部按步长降采样至 ~256x128 级，16MP 大图也仅耗时 ~2ms。
   *
   * @param {{ data:Uint8ClampedArray|Uint8Array, width:number, height:number }} img
   * @param {{ is360?:boolean, nadirExclude?:number }} [opts]
   */
  function analyzeImage(img, opts) {
    opts = opts || {};
    var w = img.width, h = img.height, data = img.data;
    var is360 = opts.is360 !== undefined ? !!opts.is360 : detectIs360(w, h);
    var nadirRatio = is360
      ? (opts.nadirExclude !== undefined ? opts.nadirExclude : DEFAULT_THRESHOLDS.nadirExclude)
      : 0;

    var stepX = Math.max(1, Math.floor(w / 256));
    var stepY = Math.max(1, Math.floor(h / 128));
    var yMax = Math.max(1, Math.floor(h * (1 - nadirRatio)));

    var hist = new Float64Array(256);
    var histR = new Float64Array(256);
    var histG = new Float64Array(256);
    var histB = new Float64Array(256);
    var totalW = 0;
    var sumL = 0, sumL2 = 0;
    var nearBlackW = 0, dark25W = 0, overexpW = 0;
    var darkChSum = 0;

    // Shades-of-Gray (p=6 范数) 鲁棒白平衡：排除过曝、极暗、高饱和安全帽/围挡
    var wbR6 = 0, wbG6 = 0, wbB6 = 0, wbW = 0;
    // 大气光估计：收集暗通道较亮像素的最大均值
    var atmCandidates = [];

    // 清晰度与运动拖影拉花代理（横/纵梯度能量 + 方向各向异性）
    var gradSum = 0, gradCount = 0;
    var gxSum = 0, gySum = 0, gxyCount = 0;
    var sideGxSum = 0, sideGySum = 0, sideCount = 0;
    var yTopBlur = is360 ? Math.floor(h * 0.14) : 0;

    // 每格取一个可复现的样本，避免固定步长与脚手架、格栅等周期纹理同步。
    // 相邻格的坐标分别用于同一行/列的梯度，避免斜向差分污染拖影方向。
    var lastY = new Int32Array(Math.ceil(w / stepX));
    var seed = 0x243f6a88;
    function offset(size) {
      if (size === 1) return 0;
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return Math.floor(seed * size / 4294967296);
    }
    for (var top = 0; top < yMax; top += stepY) {
      var prevX = -1;
      for (var left = 0, col = 0; left < w; left += stepX, col++) {
        var x = left + offset(Math.min(stepX, w - left));
        var y = top + offset(Math.min(stepY, yMax - top));
        var upOff = lastY[col] * w * 4;
        lastY[col] = y;
        var rowOff = y * w * 4;
        var latWeight = is360
          ? Math.max(0.08, Math.cos(((y + 0.5) / h - 0.5) * Math.PI))
          : 1;
        var idx = rowOff + x * 4;
        var r = data[idx], g = data[idx + 1], b = data[idx + 2];
        var l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        var li = l > 255 ? 255 : (l < 0 ? 0 : (l + 0.5) | 0);

        hist[li] += latWeight;
        histR[r] += latWeight;
        histG[g] += latWeight;
        histB[b] += latWeight;
        totalW += latWeight;
        sumL += l * latWeight;
        sumL2 += l * l * latWeight;

        if (l < 10) nearBlackW += latWeight;
        if (l < 25) dark25W += latWeight;
        if (l > 245) overexpW += latWeight;

        var minC = r < g ? (r < b ? r : b) : (g < b ? g : b);
        var maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
        darkChSum += minC * latWeight;

        if (minC > 130 && maxC < 250) {
          atmCandidates.push(minC * 1000 + l);
        }

        // 鲁棒白平衡样本筛选：剔除死黑(<18)、近过曝(>238)、高饱和彩色(安全帽/红围挡)
        var sat = maxC > 1 ? (maxC - minC) / maxC : 0;
        if (l >= 18 && l <= 238 && sat < 0.42) {
          var rn = r / 255, gn = g / 255, bn = b / 255;
          var r2 = rn * rn, g2 = gn * gn, b2 = bn * bn;
          wbR6 += (r2 * r2 * r2) * latWeight;
          wbG6 += (g2 * g2 * g2) * latWeight;
          wbB6 += (b2 * b2 * b2) * latWeight;
          wbW += latWeight;
        }

        if (prevX >= 0) {
          var pIdx = rowOff + prevX * 4;
          var prevL = 0.2126 * data[pIdx] + 0.7152 * data[pIdx + 1] + 0.0722 * data[pIdx + 2];
          var dxL = Math.abs(l - prevL);
          gradSum += dxL;
          gradCount++;
          if (y >= yTopBlur && top >= stepY) {
            var uIdx = upOff + x * 4;
            var uL = 0.2126 * data[uIdx] + 0.7152 * data[uIdx + 1] + 0.0722 * data[uIdx + 2];
            var dyL = Math.abs(l - uL);
            gxSum += dxL;
            gySum += dyL;
            gxyCount++;
            // 360° 移动拍摄时，画面左右两侧(前向垂直侧带)最易出现水平运动拖影拉丝
            var xn = x / w;
            if (is360 && ((xn > 0.08 && xn < 0.32) || (xn > 0.68 && xn < 0.92))) {
              sideGxSum += dxL;
              sideGySum += dyL;
              sideCount++;
            }
          }
        }
        prevX = x;
      }
    }

    if (totalW <= 0) totalW = 1;
    var meanLuma = sumL / totalW;
    var stdLuma = Math.sqrt(Math.max(0, sumL2 / totalW - meanLuma * meanLuma));
    var nearBlackRatio = nearBlackW / totalW;
    var dark25Ratio = dark25W / totalW;
    var overexpRatio = overexpW / totalW;
    var darkChannelMean = darkChSum / totalW;

    // 计算分位数 P5 / P15 / P50 / P90 / P95 / P98
    function percentile(p) {
      var target = p * totalW;
      var acc = 0;
      for (var i = 0; i < 256; i++) {
        acc += hist[i];
        if (acc >= target) return i;
      }
      return 255;
    }
    var p5 = percentile(0.05), p15 = percentile(0.15), p50 = percentile(0.50);
    var p90 = percentile(0.90), p95 = percentile(0.95), p98 = percentile(0.98);

    // 64-bin Shannon 信息熵（满值 6.0）
    var entropy = 0;
    for (var bIdx = 0; bIdx < 64; bIdx++) {
      var binW = hist[bIdx * 4] + hist[bIdx * 4 + 1] + hist[bIdx * 4 + 2] + hist[bIdx * 4 + 3];
      if (binW > 0) {
        var prob = binW / totalW;
        entropy -= prob * Math.log(prob) / Math.LN2;
      }
    }

    // 鲁棒 Shades-of-Gray (p=6) 白平衡增益（严格限幅，防止色偏反转）
    var wbGains = [1.0, 1.0, 1.0];
    var colorCastScore = 0;
    if (wbW > totalW * 0.04) {
      var er = Math.pow(wbR6 / wbW, 1 / 6);
      var eg = Math.pow(wbG6 / wbW, 1 / 6);
      var eb = Math.pow(wbB6 / wbW, 1 / 6);
      var avgE = (er + eg + eb) / 3;
      if (er > 0.03 && eg > 0.03 && eb > 0.03) {
        var gR = clamp(avgE / er, 0.84, 1.20);
        var gG = clamp(avgE / eg, 0.88, 1.14);
        var gB = clamp(avgE / eb, 0.84, 1.20);
        // 温和收敛（70% 校正），保留现场自然氛围不过度发冷
        wbGains = [lerp(1, gR, 0.7), lerp(1, gG, 0.7), lerp(1, gB, 0.7)];
        colorCastScore = Math.abs(gR - 1) + Math.abs(gG - 1) + Math.abs(gB - 1);
      }
    }

    // 大气光估计（去雾用，限制在合理范围 [0.76, 0.94]）
    var atmScalar = clamp((p95 / 255) * 0.88 + 0.12, 0.76, 0.94);
    var atmLight = [atmScalar, atmScalar, atmScalar];

    // 雾度/发灰指数：黑电平(p5)抬高且暗通道均值高
    var hazeIndex = clamp((p5 - 12) / 55 * 0.6 + clamp((darkChannelMean - 30) / 80, 0, 1) * 0.4, 0, 1);

    // 归一化清晰度代理 + 运动拖影各向异性（检测模糊与水平拉丝拉花）
    var avgGrad = gradCount > 0 ? gradSum / gradCount : 0;
    var relSharpness = avgGrad / (meanLuma + 12);
    var gxMean = gxyCount > 0 ? gxSum / gxyCount : 0;
    var gyMean = gxyCount > 0 ? gySum / gxyCount : 0;
    var motionAniso = (gxMean > 0.2 && gyMean > 0.2)
      ? Math.max(gyMean / gxMean, gxMean / gyMean) : 1.0;
    var sideAniso = (sideCount > 16 && sideGxSum > 0.2 && sideGySum > 0.2)
      ? Math.max(sideGySum / sideGxSum, sideGxSum / sideGySum) : motionAniso;
    var smearRatio = Number(Math.max(motionAniso, sideAniso).toFixed(2));
    // 综合模糊/拖影指数 (0~100, 越大越模糊/拖影越重)
    var blurScore = Math.round(clamp(
      smoothstep(0.085, 0.028, relSharpness) * 65 +
      smoothstep(1.38, 2.05, smearRatio) * 55,
      0, 100
    ));

    // 压缩 64-bin 归一化直方图（供 UI 实时直方图渲染）
    var hist64 = { luma: new Float32Array(64), r: new Float32Array(64), g: new Float32Array(64), b: new Float32Array(64) };
    var maxBin = 1e-6;
    for (var k = 0; k < 64; k++) {
      var lSum = 0, rSum = 0, gSum = 0, bSum = 0;
      for (var m = 0; m < 4; m++) {
        lSum += hist[k * 4 + m];
        rSum += histR[k * 4 + m];
        gSum += histG[k * 4 + m];
        bSum += histB[k * 4 + m];
      }
      hist64.luma[k] = lSum;
      hist64.r[k] = rSum;
      hist64.g[k] = gSum;
      hist64.b[k] = bSum;
      if (lSum > maxBin) maxBin = lSum;
    }
    for (var k2 = 0; k2 < 64; k2++) {
      hist64.luma[k2] /= maxBin;
      hist64.r[k2] /= maxBin;
      hist64.g[k2] /= maxBin;
      hist64.b[k2] /= maxBin;
    }

    return {
      width: w,
      height: h,
      is360: is360,
      nadirExcluded: nadirRatio,
      meanLuma: meanLuma,
      stdLuma: stdLuma,
      p5: p5, p15: p15, p50: p50, p90: p90, p95: p95, p98: p98,
      dynamicRange: p95 - p5,
      nearBlackRatio: nearBlackRatio,
      dark25Ratio: dark25Ratio,
      overexpRatio: overexpRatio,
      entropy: entropy,
      hazeIndex: hazeIndex,
      colorCastScore: colorCastScore,
      relSharpness: relSharpness,
      smearRatio: smearRatio,
      blurScore: blurScore,
      wbGains: wbGains,
      atmLight: atmLight,
      hist64: hist64
    };
  }

  /**
   * 根据物理分析结果 + 可选 IQA 评分，连续光滑地推导最佳常规增强参数
   * （零幻觉、保高光、暗部先去彩噪再提亮、好图克制不降质）
   */
  function deriveAutoParams(metrics, strength) {
    var s = strength !== undefined ? clamp(strength, 0, 1) : 1.0;
    var ml = metrics.meanLuma;
    var p50 = metrics.p50;
    var p90 = metrics.p90;
    var p95 = metrics.p95;
    var darkR = metrics.dark25Ratio;

    // 1. 目标亮度向 ~108 温和靠拢，但受高光 P95 严格约束避免窗洞炸白
    var darkness = smoothstep(110, 16, p50); // 0=亮, 1=极暗
    var rawEV = clamp((Math.log(108 / Math.max(ml, 10)) / Math.LN2) * 0.52, -0.35, 1.55);
    // 如果高光已经较高（大光比场景），压低全局 EV，改靠局部阴影恢复拉暗部！
    var hiGuard = 1.0 - 0.65 * smoothstep(145, 225, p95);
    var exposureEV = Number((rawEV * hiGuard * s).toFixed(2));

    // 2. Gamma 温和辅助暗部中调（不发灰）
    var gamma = Number(lerp(1.0, ml < 65 ? lerp(1.04, 1.20, darkness) : (ml > 165 ? 0.96 : 1.0), s).toFixed(2));

    // 3. 局部阴影恢复（Guided Filter 无光晕提亮核心！）
    //    暗图重点发力；亮图若存在局部暗角(darkR > 3%)也给予轻度阴影打开
    var shadowNeed = clamp(darkness * 0.75 + smoothstep(0.03, 0.68, darkR) * 0.45, 0, 1);
    var shadowRecovery = Math.round(lerp(20, 20 + shadowNeed * 74, s)); // 20=关闭, 最高~94

    // 4. 高光压缩（保护窗洞/工程灯不死白）
    var hiNeed = clamp(smoothstep(155, 240, p95) * 0.60 + smoothstep(0.008, 0.04, metrics.overexpRatio) * 0.45, 0, 1);
    var highlightCompression = Math.round(lerp(20, 20 + hiNeed * 60, s));

    // 5. 局部微反差 / 对比度（增加立体感与通透黑场）
    var drLow = smoothstep(145, 50, metrics.dynamicRange);
    var contrast = Math.round(lerp(0, 14 + drLow * 24, s));

    // 6. 物理去雾（工地扬尘/眩光泛白时启用，亮图克制防拉暗）
    var dehazeNeed = metrics.hazeIndex * smoothstep(25, 60, ml) * smoothstep(145, 90, ml);
    var dehaze = Math.round(lerp(0, clamp(dehazeNeed * 55 + (ml > 45 && ml < 110 ? 8 : 0), 0, 52), s));

    // 7. 多尺度 À-Trous 暗部自适应降噪（提亮越大，降噪给足，彻底压平暗区颗粒与8×8块噪！）
    var liftMagnitude = clamp(exposureEV / 1.2 + (shadowRecovery - 20) / 68, 0, 1.8);
    var denoise = Math.round(lerp(0, clamp(10 + liftMagnitude * 38, 0, 58), s));

    // 8. 无光晕 Clarity（已内置原图 SNR 门控，不放大暗噪）+ 亮度锐化
    var detailPreserve = Math.round(lerp(0, clamp(16 + drLow * 20 + (metrics.relSharpness < 0.045 ? 10 : 0), 10, 42), s));
    var usmSharpen = Math.round(lerp(0, clamp(24 + (metrics.relSharpness < 0.045 ? 20 : 8) - darkness * 12, 12, 50), s));

    // 9. 自然饱和度 Vibrance（提暗沉灰感，保护安全帽/围挡不溢色）
    var vibrance = Math.round(lerp(0, clamp(8 + darkness * 12 + metrics.hazeIndex * 10, 6, 24), s));

    // 10. 鲁棒自动白平衡（色偏明显时启用）
    var useAutoWB = metrics.colorCastScore > 0.09 && s > 0.1;

    return {
      exposureEV: exposureEV,
      gamma: gamma,
      contrast: contrast,
      highlightCompression: highlightCompression,
      shadowRecovery: shadowRecovery,
      dehaze: dehaze,
      denoise: denoise,
      detailPreserve: detailPreserve,
      deblur: 0,
      usmSharpen: usmSharpen,
      edgeEnhance: 0,
      whiteBalance: useAutoWB ? 'auto' : 'daylight',
      temperature: 5500,
      tint: 0,
      saturation: 0,
      vibrance: vibrance,
      hueShift: 0,
      colorBalance: 'auto',
      _wbGains: useAutoWB
        ? [lerp(1, metrics.wbGains[0], s), lerp(1, metrics.wbGains[1], s), lerp(1, metrics.wbGains[2], s)]
        : [1, 1, 1],
      _atmLight: metrics.atmLight
    };
  }

  /**
   * IQA 评分 + 物理信号双因子四档分流决策器
   * @param {object} metrics analyzeImage() 结果
   * @param {{ iqaScore?:number|null, thresholds?:object }} [opts]
   */
  function route(metrics, opts) {
    opts = opts || {};
    var th = {};
    for (var k in DEFAULT_THRESHOLDS) th[k] = DEFAULT_THRESHOLDS[k];
    if (opts.thresholds) {
      for (var k2 in opts.thresholds) {
        if (opts.thresholds[k2] !== undefined) th[k2] = opts.thresholds[k2];
      }
    }

    var score = (opts.iqaScore !== undefined && opts.iqaScore !== null && !isNaN(Number(opts.iqaScore)))
      ? Number(opts.iqaScore) : null;

    var isDeadBlack = (metrics.p90 < th.deadBlackP90 && metrics.entropy < th.deadBlackEntropy) ||
                      (metrics.nearBlackRatio > th.deadBlackRatio && metrics.p90 < th.deadBlackP90 + 4);
    var isBlownWhite = metrics.overexpRatio > th.overexpRejectRatio && metrics.entropy < 2.4;
    // 非极暗但出现明显运动拖影拉花或失焦模糊（客户指定：中等型模糊/拉花才交由 AI 优化）
    var isBlurOrSmear = !isDeadBlack && !isBlownWhite && metrics.meanLuma >= 22 &&
                        (metrics.blurScore >= 58 || (metrics.smearRatio >= 1.72 && metrics.relSharpness < 0.085));

    var action, badge, reason, recommendedStrength;

    // 1. 废帧/极暗安全阀（绝不送 AI 防幻觉；客户建议跳过或仅 Web 端轻度微提亮）
    if (isDeadBlack || isBlownWhite || (score !== null && score < th.rejectScore && metrics.p90 < 28)) {
      action = 'reject';
      badge = '极暗/过曝（建议跳过或微提亮 · 禁送AI）';
      reason = isBlownWhite
        ? '有效区域大面积过曝泛白（>' + Math.round(metrics.overexpRatio * 100) + '%），建议跳过或仅做 Web 温和压高光'
        : '有效区域极暗（P90=' + metrics.p90 + '，死黑=' + Math.round(metrics.nearBlackRatio * 100) + '%），禁送 AI 防幻觉；建议跳过或选用 Web「自然微提亮」';
      recommendedStrength = 0.0;
    }
    // 2. 非极暗但存在明显模糊 / 运动拖影拉花 → 建议路由至服务端 AI 优化！
    else if (isBlurOrSmear) {
      action = 'ai_blur_artifact';
      badge = '建议送 AI（模糊 / 运动拖影拉花）';
      reason = '画面具备足够亮度锚点（亮度 ' + metrics.meanLuma.toFixed(1) + '），但检测到明显模糊/运动拖影（拖影比 ' + metrics.smearRatio + '，模糊指数 ' + metrics.blurScore + '），适合调用 AI 去模糊与拉花修复';
      recommendedStrength = 0.0;
    }
    // 3. 高分但物理极暗（兜底 IQA 漏判暗帧！）
    else if (score !== null && score >= th.highScore && metrics.meanLuma < th.missedDarkLuma) {
      action = 'enhance_strong';
      badge = 'Web 常规优化（IQA 漏判暗图兜底）';
      reason = 'IQA 评分较高（' + score.toFixed(2) + '），但有效施工区实测偏暗（亮度 ' + metrics.meanLuma.toFixed(1) + '，暗区 ' + Math.round(metrics.dark25Ratio * 100) + '%），已自动兜底交由 Web 端零幻觉优化';
      recommendedStrength = 1.0;
    }
    // 4. 高分且物理画质优良 → 默认直通不干预
    else if ((score !== null && score >= th.highScore && metrics.meanLuma >= th.missedDarkLuma) ||
             (score === null && metrics.meanLuma >= 65 && metrics.dark25Ratio < 0.25)) {
      action = 'skip';
      badge = '高分优图直通（无需优化）';
      reason = '原图评分与实测亮度、清晰度均达标（亮度 ' + metrics.meanLuma.toFixed(1) + '，拖影比 ' + metrics.smearRatio + '），默认直通不改动';
      recommendedStrength = 0.0;
    }
    // 5. 其余弱光偏暗 / 大光比 / 发灰偏色 → Web 端常规优化主力
    else {
      action = 'enhance_strong';
      badge = 'Web 常规优化（零幻觉保真）';
      reason = '结构清晰无拉花（P90=' + metrics.p90 + '，拖影比 ' + metrics.smearRatio + '），存在偏暗/大光比（亮度 ' + metrics.meanLuma.toFixed(1) + '），交由 Web 端常规算法优化（可选「自然微提亮」或「清晰强复原」）';
      recommendedStrength = 1.0;
    }

    var suggestedParams = deriveAutoParams(metrics, recommendedStrength > 0 ? recommendedStrength : 1.0);
    return {
      action: action,
      badge: badge,
      reason: reason,
      iqaScore: score,
      recommendedStrength: recommendedStrength,
      suggestedParams: suggestedParams,
      metrics: metrics
    };
  }

  return {
    DEFAULT_THRESHOLDS: DEFAULT_THRESHOLDS,
    PRESETS: PRESETS,
    detectIs360: detectIs360,
    analyzeImage: analyzeImage,
    deriveAutoParams: deriveAutoParams,
    route: route
  };
}));
