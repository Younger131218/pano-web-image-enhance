/**
 * 施工全景影像处理核心引擎（WebGL2 16-bit 浮点计算摄影管线 · v2.0）
 * =====================================================================
 * 完全向下兼容原「GIS图像处理系统」Web 包 `GisImagePipeline` 接口，
 * 彻底移除 10MB OpenCV.js WASM 依赖，全面升级为纯原生 WebGL2（RGBA16F）
 * 浮点计算摄影管线，核心体积 < 80KB，零编译等待，60fps 实时响应。
 *
 * 向下兼容 API（客户原有集成代码无需重写）：
 *   GisImagePipeline.ready()                       -> Promise<true>（瞬时就绪）
 *   GisImagePipeline.process(source, config, opts) -> ImageData（附 _elapsedMs）
 *   GisImagePipeline.downscaleToMax(source, maxLong)
 *   GisImagePipeline.DEFAULT_PARAMS
 *
 * v2 新增能力 API：
 *   GisImagePipeline.processPipeline(source, allParams, opts) -> ImageData（单次全浮点管线，零中间 8-bit 截断）
 *   GisImagePipeline.diagnose(source, opts)        -> 物理诊断 + IQA 四档分流 + 推荐参数
 *   GisImagePipeline.PRESETS                       -> 5 套施工现场专业预设
 *   GisImagePipeline.JpegMetadata                  -> EXIF/GPS/GPano XMP 无损保留模块
 *   GisImagePipeline.createInteractiveRenderer(canvas) -> 60fps GPU 交互渲染器（2D双视图/卷帘/360°球面）
 *   GisImagePipeline.getEngineInfo()               -> WebGL2 能力/浮点精度/最大纹理上限信息
 */
(function (root, factory) {
  if (typeof define === 'function' && define.amd) { define([], factory); }
  else if (typeof module === 'object' && module.exports) { module.exports = factory(); }
  else { root.GisImagePipeline = factory(); }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var Shaders = (typeof self !== 'undefined' && self.SiteEnhanceShaders)
    || (typeof require === 'function' ? tryRequire('./webgl-shaders.js') : null);
  var Diagnose = (typeof self !== 'undefined' && self.SiteAutoDiagnose)
    || (typeof require === 'function' ? tryRequire('./auto-diagnose.js') : null);
  var MetaLib = (typeof self !== 'undefined' && self.JpegMetadata)
    || (typeof require === 'function' ? tryRequire('./jpeg-metadata.js') : null);
  var NeuralLib = (typeof self !== 'undefined' && self.SiteNeuralEnhancer)
    || (typeof require === 'function' ? tryRequire('./ai-enhancer.js') : null);

  function tryRequire(p) {
    try { return require(p); } catch (e) { return null; }
  }

  /* ================= 参数定义（全中性默认 = 严格恒等变换） ================= */
  var DEFAULT_PARAMS = {
    exposure: {
      exposureEV: 0,
      gamma: 1.0,
      contrast: 0,
      highlightCompression: 20, // 20 = 关闭（兼容原版协议）
      shadowRecovery: 20,       // 20 = 关闭
      dehaze: 0                 // v2 新增：0 ~ 100 % 物理暗通道去雾
    },
    clarity: {
      deblur: 0,                // 0 ~ 10 px（迭代 Richardson-Lucy 真去模糊）
      usmSharpen: 0,            // 0 ~ 200 %（CAS 自适应亮度锐化 + 噪声门限）
      edgeEnhance: 0,           // 0 ~ 100 %（温和局部结构边缘增强，无 Canny 白线）
      denoise: 0,               // 0 ~ 60 %（暗部加权 YCbCr 彩噪/亮噪分离降噪）
      detailPreserve: 0         // 0 ~ 100 %（Guided Filter 无光晕 Clarity 微反差）
    },
    color: {
      whiteBalance: 'daylight', // auto|daylight|cloudy|tungsten|fluorescent|shade
      temperature: 5500,        // 2500 ~ 9500 K（v2 独立全程生效）
      tint: 0,                  // v2 新增：-100 ~ 100（绿-洋红轴，治工地荧光灯偏绿）
      saturation: 0,            // -50 ~ 100 %
      vibrance: 0,              // v2 新增：-50 ~ 100 %（自然饱和度，保安全帽/围挡不溢色）
      hueShift: 0,              // -180 ~ 180 °
      colorBalance: 'auto'      // auto|red|green|blue
    }
  };

  var UNIFIED_DEFAULTS = {
    exposureEV: 0, gamma: 1.0, contrast: 0, highlightCompression: 20, shadowRecovery: 20, dehaze: 0,
    deblur: 0, usmSharpen: 0, edgeEnhance: 0, denoise: 0, detailPreserve: 0,
    whiteBalance: 'daylight', temperature: 5500, tint: 0, saturation: 0, vibrance: 0, hueShift: 0, colorBalance: 'auto'
  };

  var WB_PRESET_GAINS = {
    daylight:    [1.00, 1.00, 1.00],
    cloudy:      [1.07, 1.00, 0.94],
    tungsten:    [0.83, 1.00, 1.24],
    fluorescent: [0.98, 0.91, 1.08],
    shade:       [1.11, 1.00, 0.90]
  };

  function mergeUnified(p) {
    var out = {};
    for (var k in UNIFIED_DEFAULTS) {
      out[k] = (p && p[k] !== undefined) ? p[k] : UNIFIED_DEFAULTS[k];
    }
    if (p && p._wbGains) out._wbGains = p._wbGains;
    if (p && p._atmLight) out._atmLight = p._atmLight;
    return out;
  }

  function isToneNeutral(u) {
    return Math.abs(u.exposureEV) < 1e-5 &&
      Math.abs(u.gamma - 1.0) < 1e-5 &&
      u.contrast <= 0.01 &&
      u.highlightCompression <= 20.01 &&
      u.shadowRecovery <= 20.01 &&
      u.dehaze <= 0.01 &&
      u.detailPreserve <= 0.01;
  }

  function isColorNeutral(u) {
    var hasWb = u.whiteBalance !== 'daylight' || (u._wbGains && (
      Math.abs(u._wbGains[0] - 1) + Math.abs(u._wbGains[1] - 1) + Math.abs(u._wbGains[2] - 1) > 0.005
    ));
    return !hasWb &&
      Math.abs(u.temperature - 5500) < 1 &&
      Math.abs(u.tint) < 0.5 &&
      u.colorBalance === 'auto' &&
      Math.abs(u.vibrance) < 0.5 &&
      Math.abs(u.saturation) < 0.5 &&
      Math.abs(u.hueShift) < 0.5;
  }

  function isAllNeutral(u) {
    return isToneNeutral(u) && isColorNeutral(u) &&
      u.denoise <= 0.01 && u.deblur <= 0.5 && u.usmSharpen <= 0.01 && u.edgeEnhance <= 0.01;
  }

  /* ================= 图像输入归一化 ================= */
  function toImageData(source) {
    if (!source) throw new Error('输入影像为空');
    if (source.width !== undefined && source.height !== undefined &&
        (source.data instanceof Uint8ClampedArray || source.data instanceof Uint8Array)) {
      return source;
    }
    if (typeof HTMLCanvasElement !== 'undefined' && source instanceof HTMLCanvasElement) {
      return source.getContext('2d').getImageData(0, 0, source.width, source.height);
    }
    if (typeof OffscreenCanvas !== 'undefined' && source instanceof OffscreenCanvas) {
      return source.getContext('2d').getImageData(0, 0, source.width, source.height);
    }
    if ((typeof HTMLImageElement !== 'undefined' && source instanceof HTMLImageElement) ||
        (typeof ImageBitmap !== 'undefined' && source instanceof ImageBitmap)) {
      var w = source.naturalWidth || source.width;
      var h = source.naturalHeight || source.height;
      var c = create2DCanvas(w, h);
      var ctx = c.getContext('2d');
      ctx.drawImage(source, 0, 0, w, h);
      return ctx.getImageData(0, 0, w, h);
    }
    throw new Error('不支持的输入影像类型');
  }

  function create2DCanvas(w, h) {
    if (typeof document !== 'undefined') {
      var c = document.createElement('canvas');
      c.width = w; c.height = h;
      return c;
    }
    if (typeof OffscreenCanvas !== 'undefined') {
      return new OffscreenCanvas(w, h);
    }
    throw new Error('当前环境不支持 Canvas');
  }

  function makeImageData(u8clamped, w, h) {
    if (typeof ImageData !== 'undefined') {
      return new ImageData(u8clamped, w, h);
    }
    return { data: u8clamped, width: w, height: h };
  }

  /* ================= WebGL2 浮点渲染引擎核心类 ================= */
  function WebGL2PipelineEngine(canvas) {
    this.canvas = canvas;
    var gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance'
    });
    if (!gl) throw new Error('WebGL2 上下文创建失败');
    this.gl = gl;
    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    this.extFloat = !!gl.getExtension('EXT_color_buffer_float');
    this.useFloat16 = this._probeFloat16();
    this.programs = {};
    this.vao = this._createQuadVAO();
    this.fboPool = {};
    this.origTex = null;
    this.origW = 0;
    this.origH = 0;
    this.origIs360 = false;
    this.maskTex = null;
    this.maskW = 0;
    this.maskH = 0;
    this.lastOutFbo = null;
    this._compileAll();
  }

  WebGL2PipelineEngine.prototype._probeFloat16 = function () {
    var gl = this.gl;
    if (!this.extFloat) return false;
    var tex = gl.createTexture();
    var fb = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 4, 4, 0, gl.RGBA, gl.HALF_FLOAT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    var ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fb);
    gl.deleteTexture(tex);
    return ok;
  };

  WebGL2PipelineEngine.prototype._createQuadVAO = function () {
    var gl = this.gl;
    var vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    var vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this._quadVbo = vbo;
    return vao;
  };

  WebGL2PipelineEngine.prototype._compileProgram = function (vsSrc, fsSrc, name) {
    var gl = this.gl;
    function compile(type, src) {
      var sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        var info = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error('Shader [' + name + '] 编译失败: ' + info);
      }
      return sh;
    }
    var vs = compile(gl.VERTEX_SHADER, vsSrc);
    var fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    var prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.bindAttribLocation(prog, 0, 'aPos');
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      var log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error('Program [' + name + '] 链接失败: ' + log);
    }
    var uniforms = {};
    var count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (var i = 0; i < count; i++) {
      var u = gl.getActiveUniform(prog, i);
      if (u) uniforms[u.name] = gl.getUniformLocation(prog, u.name);
    }
    return { program: prog, u: uniforms };
  };

  WebGL2PipelineEngine.prototype._compileAll = function () {
    if (!Shaders) throw new Error('未加载 webgl-shaders.js（SiteEnhanceShaders）');
    var map = {
      srgbToLin:   Shaders.FS_SRGB_TO_LINEAR,
      denoise:     Shaders.FS_DENOISE_YCBCR,
      darkMin1D:   Shaders.FS_DARK_MIN_1D,
      guidedPrep:  Shaders.FS_GUIDED_PREP,
      box1D:       Shaders.FS_BOX_1D,
      guidedAB:    Shaders.FS_GUIDED_AB,
      toneDehaze:  Shaders.FS_TONE_DEHAZE,
      rlRatio:     Shaders.FS_RL_RATIO,
      rlUpdate:    Shaders.FS_RL_UPDATE,
      sharpenCas:  Shaders.FS_SHARPEN_CAS,
      atrousDen:   Shaders.FS_ATROUS_DENOISE,
      colorGrade:  Shaders.FS_COLOR_GRADE,
      maskFeather: Shaders.FS_MASK_FEATHER_1D,
      composite:   Shaders.FS_COMPOSITE_OUT,
      displayView: Shaders.FS_DISPLAY_VIEW,
      sphere360:   Shaders.FS_SPHERE_360
    };
    for (var k in map) {
      this.programs[k] = this._compileProgram(Shaders.VS_QUAD, map[k], k);
    }
  };

  WebGL2PipelineEngine.prototype._setWrap = function (tex, is360) {
    var gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, is360 ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  };

  WebGL2PipelineEngine.prototype._ensureFbo = function (key, w, h, wantFloat, is360) {
    var gl = this.gl;
    var isFloat = wantFloat && this.useFloat16;
    var cur = this.fboPool[key];
    if (cur && cur.w === w && cur.h === h && cur.isFloat === isFloat) {
      if (cur.is360 !== is360) {
        this._setWrap(cur.tex, is360);
        cur.is360 = is360;
      }
      return cur;
    }
    if (cur) {
      gl.deleteFramebuffer(cur.fb);
      gl.deleteTexture(cur.tex);
    }
    var tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, is360 ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (isFloat) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    var fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    var entry = { fb: fb, tex: tex, w: w, h: h, isFloat: isFloat, is360: is360 };
    this.fboPool[key] = entry;
    return entry;
  };

  WebGL2PipelineEngine.prototype.uploadSource = function (source, is360, opts) {
    var gl = this.gl;
    var w = source.naturalWidth || source.width;
    var h = source.naturalHeight || source.height;
    if (!this.origTex) this.origTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.origTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, is360 ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (source.data instanceof Uint8ClampedArray || source.data instanceof Uint8Array) {
      var pixels = source.data instanceof Uint8Array ? source.data : new Uint8Array(source.data.buffer, source.data.byteOffset, source.data.byteLength);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    }
    this.origW = w;
    this.origH = h;
    this.origIs360 = !!is360;
    if ((!opts || !opts.keepCompareOrig) && this.compareOrigTex) {
      gl.deleteTexture(this.compareOrigTex);
      this.compareOrigTex = null;
    }
  };

  WebGL2PipelineEngine.prototype.uploadCompareOrig = function (source, is360) {
    var gl = this.gl;
    var w = source.naturalWidth || source.width;
    var h = source.naturalHeight || source.height;
    if (!this.compareOrigTex) this.compareOrigTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.compareOrigTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, is360 ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (source.data instanceof Uint8ClampedArray || source.data instanceof Uint8Array) {
      var pixels = source.data instanceof Uint8Array ? source.data : new Uint8Array(source.data.buffer, source.data.byteOffset, source.data.byteLength);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    }
  };

  WebGL2PipelineEngine.prototype.uploadMask = function (maskSource, is360) {
    var gl = this.gl;
    if (!maskSource) {
      this.maskW = 0; this.maskH = 0;
      return;
    }
    var w = maskSource.width, h = maskSource.height;
    if (!this.maskTex) this.maskTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, is360 ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (maskSource.data instanceof Uint8ClampedArray || maskSource.data instanceof Uint8Array) {
      var p = maskSource.data instanceof Uint8Array ? maskSource.data : new Uint8Array(maskSource.data.buffer, maskSource.data.byteOffset, maskSource.data.byteLength);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, p);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, maskSource);
    }
    this.maskW = w;
    this.maskH = h;
  };

  WebGL2PipelineEngine.prototype._bindTex = function (unit, tex) {
    var gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
  };

  WebGL2PipelineEngine.prototype._drawTo = function (fbo, w, h) {
    var gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo ? fbo.fb : null);
    gl.viewport(0, 0, fbo ? fbo.w : w, fbo ? fbo.h : h);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };

  WebGL2PipelineEngine.prototype._runBox2Pass = function (inTex, tempFbo, outFbo, radius) {
    var gl = this.gl;
    var p = this.programs.box1D;
    gl.useProgram(p.program);
    gl.uniform1i(p.u.uTex, 0);
    gl.uniform1i(p.u.uRadius, radius);
    // Horizontal
    this._bindTex(0, inTex);
    gl.uniform2f(p.u.uDir, 1.0 / tempFbo.w, 0.0);
    this._drawTo(tempFbo);
    // Vertical
    this._bindTex(0, tempFbo.tex);
    gl.uniform2f(p.u.uDir, 0.0, 1.0 / outFbo.h);
    this._drawTo(outFbo);
  };

  /**
   * 在已上传的 origTex 上执行全浮点计算摄影管线，结果写入 outSrgb FBO
   */
  WebGL2PipelineEngine.prototype.renderPipeline = function (unifiedParams, opts) {
    opts = opts || {};
    var gl = this.gl;
    var w = this.origW, h = this.origH;
    var is360 = opts.is360 !== undefined ? !!opts.is360 : this.origIs360;
    this._setWrap(this.origTex, is360);

    var u = mergeUnified(unifiedParams);
    var outSrgb = this._ensureFbo('outSrgb', w, h, false, is360);

    // 全部参数中性 → 直接透传原图，保证严格恒等变换
    if (isAllNeutral(u)) {
      var lin0 = this._ensureFbo('linA', w, h, true, is360);
      var pS2L0 = this.programs.srgbToLin;
      gl.useProgram(pS2L0.program);
      this._bindTex(0, this.origTex);
      gl.uniform1i(pS2L0.u.uTex, 0);
      this._drawTo(lin0);

      var pComp0 = this.programs.composite;
      gl.useProgram(pComp0.program);
      this._bindTex(0, this.origTex);
      this._bindTex(1, lin0.tex);
      gl.uniform1i(pComp0.u.uOrigTex, 0);
      gl.uniform1i(pComp0.u.uProcLinTex, 1);
      gl.uniform1i(pComp0.u.uUseMask, 0);
      gl.uniform1i(pComp0.u.uInvertMask, 0);
      gl.uniform1i(pComp0.u.uFlipY, 0);
      this._drawTo(outSrgb);
      this.lastOutFbo = outSrgb;
      return outSrgb;
    }

    var linA = this._ensureFbo('linA', w, h, true, is360);
    var linB = this._ensureFbo('linB', w, h, true, is360);

    // Step 1: sRGB → Linear Light (RGBA16F)
    var pS2L = this.programs.srgbToLin;
    gl.useProgram(pS2L.program);
    this._bindTex(0, this.origTex);
    gl.uniform1i(pS2L.u.uTex, 0);
    this._drawTo(linA);
    var cur = linA, next = linB;
    function swap() { var t = cur; cur = next; next = t; }

    // Step 2: 提亮前轻量色度预清洗（仅针对极端暗图先柔化 JPEG 4:2:0 彩块，防放大色偏）
    var liftBoost = Math.min(1.0, Math.max(0.0, u.exposureEV / 1.4 + (u.shadowRecovery - 20) / 75));
    if (u.denoise > 12 && liftBoost > 0.3) {
      var pDenPre = this.programs.denoise;
      gl.useProgram(pDenPre.program);
      this._bindTex(0, cur.tex);
      gl.uniform1i(pDenPre.u.uTex, 0);
      gl.uniform2f(pDenPre.u.uTexelSize, 1.0 / w, 1.0 / h);
      gl.uniform1f(pDenPre.u.uStrength, Math.min(0.55, (u.denoise / 60.0) * 0.6));
      gl.uniform1f(pDenPre.u.uShadowBoost, liftBoost);
      this._drawTo(next);
      swap();
    }

    // Step 3: 影调与物理去雾（引导滤波基础层/细节层分解 + 线性曝光 + 无光晕阴影高光 + Filmic + Clarity）
    if (!isToneNeutral(u)) {
      var qw = Math.max(64, Math.min(1024, Math.ceil(w / 4)));
      var qh = Math.max(64, Math.min(1024, Math.ceil(h / 4)));
      var qA = this._ensureFbo('qA', qw, qh, true, is360);
      var qB = this._ensureFbo('qB', qw, qh, true, is360);
      var qLumaAB = this._ensureFbo('qLumaAB', qw, qh, true, is360);
      var qTransAB = this._ensureFbo('qTransAB', qw, qh, true, is360);

      // 3a) 自引导对数亮度 Guided Filter → qLumaAB
      var pPrep = this.programs.guidedPrep;
      gl.useProgram(pPrep.program);
      this._bindTex(0, cur.tex);
      gl.uniform1i(pPrep.u.uGuideTex, 0);
      gl.uniform1i(pPrep.u.uMode, 0);
      this._drawTo(qA);

      var gfRadius = Math.max(6, Math.min(14, Math.round(Math.max(qw, qh) / 48)));
      this._runBox2Pass(qA.tex, qB, qA, gfRadius);

      var pAB = this.programs.guidedAB;
      gl.useProgram(pAB.program);
      this._bindTex(0, qA.tex);
      gl.uniform1i(pAB.u.uMeanTex, 0);
      gl.uniform1f(pAB.u.uEps, 0.0055);
      this._drawTo(qB);
      this._runBox2Pass(qB.tex, qA, qLumaAB, gfRadius);

      // 3b) 暗通道先验 + Guided Filter 透射率细化（仅 dehaze > 0 时计算）
      var atm = u._atmLight || [0.88, 0.88, 0.88];
      if (u.dehaze > 0.01) {
        var qDark = this._ensureFbo('qDark', qw, qh, true, is360);
        var pMin = this.programs.darkMin1D;
        gl.useProgram(pMin.program);
        this._bindTex(0, cur.tex);
        gl.uniform1i(pMin.u.uTex, 0);
        gl.uniform1i(pMin.u.uRadius, 3);
        gl.uniform1i(pMin.u.uMode, 0);
        gl.uniform3f(pMin.u.uAtmLight, atm[0], atm[1], atm[2]);
        gl.uniform2f(pMin.u.uDir, 1.0 / qw, 0.0);
        this._drawTo(qA);

        this._bindTex(0, qA.tex);
        gl.uniform1i(pMin.u.uMode, 1);
        gl.uniform2f(pMin.u.uDir, 0.0, 1.0 / qh);
        this._drawTo(qDark);

        gl.useProgram(pPrep.program);
        this._bindTex(0, cur.tex);
        this._bindTex(1, qDark.tex);
        gl.uniform1i(pPrep.u.uGuideTex, 0);
        gl.uniform1i(pPrep.u.uPTex, 1);
        gl.uniform1i(pPrep.u.uMode, 1);
        gl.uniform1f(pPrep.u.uOmega, 0.88);
        this._drawTo(qA);

        var dRad = Math.max(5, Math.min(12, Math.round(Math.max(qw, qh) / 56)));
        this._runBox2Pass(qA.tex, qB, qA, dRad);

        gl.useProgram(pAB.program);
        this._bindTex(0, qA.tex);
        gl.uniform1i(pAB.u.uMeanTex, 0);
        gl.uniform1f(pAB.u.uEps, 0.0025);
        this._drawTo(qB);
        this._runBox2Pass(qB.tex, qA, qTransAB, dRad);
      }

      // 3c) 主影调融合 Pass
      var pTone = this.programs.toneDehaze;
      gl.useProgram(pTone.program);
      this._bindTex(0, cur.tex);
      this._bindTex(1, qLumaAB.tex);
      this._bindTex(2, qTransAB.tex);
      gl.uniform1i(pTone.u.uTex, 0);
      gl.uniform1i(pTone.u.uLumaAB, 1);
      gl.uniform1i(pTone.u.uTransAB, 2);
      gl.uniform1f(pTone.u.uExposureEV, u.exposureEV);
      gl.uniform1f(pTone.u.uGamma, u.gamma);
      gl.uniform1f(pTone.u.uContrast, Math.max(0, u.contrast / 100.0));
      gl.uniform1f(pTone.u.uHighlightComp, Math.max(0, (u.highlightCompression - 20.0) / 80.0));
      gl.uniform1f(pTone.u.uShadowRec, Math.max(0, (u.shadowRecovery - 20.0) / 80.0));
      gl.uniform1f(pTone.u.uDehaze, Math.max(0, u.dehaze / 100.0));
      gl.uniform1f(pTone.u.uClarity, Math.max(0, u.detailPreserve / 100.0));
      gl.uniform3f(pTone.u.uAtmLight, atm[0], atm[1], atm[2]);
      this._drawTo(next);
      swap();
    }

    // Step 3B: 提亮后 3 级多尺度边缘停止 À-Trous 小波降噪（step = 1, 2, 4 → 17×17 感受野）
    //          精准消除提亮后放大的细颗粒、8×8 JPEG 块噪与 16×16 彩斑，同时由 uOrigTex 保护亮区锐利！
    if (u.denoise > 0.01) {
      var pAt = this.programs.atrousDen;
      var denNorm = Math.min(1.0, u.denoise / 60.0);
      var steps = denNorm > 0.45 ? [1.0, 2.0, 4.0] : (denNorm > 0.18 ? [1.0, 2.0] : [1.0]);
      gl.useProgram(pAt.program);
      gl.uniform1i(pAt.u.uTex, 0);
      gl.uniform1i(pAt.u.uOrigTex, 1);
      gl.uniform2f(pAt.u.uTexelSize, 1.0 / w, 1.0 / h);
      gl.uniform1f(pAt.u.uStrength, denNorm);
      gl.uniform1f(pAt.u.uShadowLift, liftBoost);
      this._bindTex(1, this.origTex);
      for (var si = 0; si < steps.length; si++) {
        this._bindTex(0, cur.tex);
        gl.uniform1f(pAt.u.uStep, steps[si]);
        this._drawTo(next);
        swap();
      }
    }

    // Step 4: Richardson-Lucy 迭代反卷积真去模糊（deblur > 0.5 px 时触发）
    if (u.deblur > 0.5) {
      var rlObs = cur;
      var rlEstA = next;
      var rlEstB = this._ensureFbo('linC', w, h, true, is360);
      var rlRatio = this._ensureFbo('linD', w, h, true, is360);
      // 拷贝 rlObs 到 rlEstA 作为初始估计
      var pRLR = this.programs.rlRatio;
      var pRLU = this.programs.rlUpdate;
      var iters = Math.min(5, Math.max(2, Math.round(u.deblur * 0.55)));
      var sigma = Math.min(2.0, Math.max(0.65, u.deblur * 0.22));
      var damp = Math.min(0.85, 0.35 + u.deblur * 0.05);

      var estCur = rlObs;
      var estDst = rlEstA;
      for (var it = 0; it < iters; it++) {
        gl.useProgram(pRLR.program);
        this._bindTex(0, rlObs.tex);
        this._bindTex(1, estCur.tex);
        gl.uniform1i(pRLR.u.uObsTex, 0);
        gl.uniform1i(pRLR.u.uEstTex, 1);
        gl.uniform2f(pRLR.u.uTexelSize, 1.0 / w, 1.0 / h);
        gl.uniform1f(pRLR.u.uSigma, sigma);
        this._drawTo(rlRatio);

        gl.useProgram(pRLU.program);
        this._bindTex(0, estCur.tex);
        this._bindTex(1, rlRatio.tex);
        gl.uniform1i(pRLU.u.uEstTex, 0);
        gl.uniform1i(pRLU.u.uRatioTex, 1);
        gl.uniform2f(pRLU.u.uTexelSize, 1.0 / w, 1.0 / h);
        gl.uniform1f(pRLU.u.uSigma, sigma);
        gl.uniform1f(pRLU.u.uDamp, damp);
        this._drawTo(estDst);

        estCur = estDst;
        estDst = (estCur === rlEstA) ? rlEstB : rlEstA;
      }
      cur = estCur;
      next = (cur === linA) ? linB : linA;
    }

    // Step 5: AMD CAS 对比度自适应亮度锐化 + 原图 SNR 门控 + 噪声门限
    if (u.usmSharpen > 0.01 || u.edgeEnhance > 0.01) {
      var pSh = this.programs.sharpenCas;
      gl.useProgram(pSh.program);
      this._bindTex(0, cur.tex);
      this._bindTex(1, this.origTex);
      gl.uniform1i(pSh.u.uTex, 0);
      gl.uniform1i(pSh.u.uOrigTex, 1);
      gl.uniform2f(pSh.u.uTexelSize, 1.0 / w, 1.0 / h);
      gl.uniform1f(pSh.u.uSharpen, u.usmSharpen / 100.0);
      gl.uniform1f(pSh.u.uEdgeEnhance, u.edgeEnhance / 100.0);
      this._drawTo(next);
      swap();
    }

    // Step 6: Bradford 色彩管线（鲁棒 WB + 独立 Temp/Tint + 色彩平衡 + Vibrance + HSV）
    if (!isColorNeutral(u)) {
      var wbG = [1, 1, 1];
      if (u.whiteBalance === 'auto') {
        wbG = u._wbGains || [1, 1, 1];
      } else if (WB_PRESET_GAINS[u.whiteBalance]) {
        wbG = WB_PRESET_GAINS[u.whiteBalance];
      }
      var cbG = [
        u.colorBalance === 'red' ? 1.15 : 1.0,
        u.colorBalance === 'green' ? 1.15 : 1.0,
        u.colorBalance === 'blue' ? 1.15 : 1.0
      ];
      var pCol = this.programs.colorGrade;
      gl.useProgram(pCol.program);
      this._bindTex(0, cur.tex);
      gl.uniform1i(pCol.u.uTex, 0);
      gl.uniform3f(pCol.u.uWbGains, wbG[0], wbG[1], wbG[2]);
      gl.uniform1f(pCol.u.uTempShift, (u.temperature - 5500.0) / 4000.0);
      gl.uniform1f(pCol.u.uTintShift, u.tint / 100.0);
      gl.uniform3f(pCol.u.uColorBal, cbG[0], cbG[1], cbG[2]);
      gl.uniform1f(pCol.u.uVibrance, u.vibrance / 100.0);
      gl.uniform1f(pCol.u.uSaturation, u.saturation / 100.0);
      gl.uniform1f(pCol.u.uHueShift, u.hueShift);
      this._drawTo(next);
      swap();
    }

    // Step 7: 蒙版羽化（可选，支持 0~80px 软边缘 + 360° 水平无缝羽化）
    var useMask = !!(opts.useMask && this.maskTex && this.maskW > 0);
    var activeMaskTex = this.maskTex;
    if (useMask) {
      var featherPx = opts.maskFeather !== undefined ? Math.max(0, Math.min(80, opts.maskFeather)) : 12;
      if (featherPx > 0.5) {
        var mFboA = this._ensureFbo('maskA', this.maskW, this.maskH, false, is360);
        var mFboB = this._ensureFbo('maskB', this.maskW, this.maskH, false, is360);
        var pMF = this.programs.maskFeather;
        gl.useProgram(pMF.program);
        gl.uniform1i(pMF.u.uMaskTex, 0);
        gl.uniform1f(pMF.u.uRadius, featherPx);
        this._bindTex(0, this.maskTex);
        gl.uniform2f(pMF.u.uDir, 1.0 / this.maskW, 0.0);
        this._drawTo(mFboA);
        this._bindTex(0, mFboA.tex);
        gl.uniform2f(pMF.u.uDir, 0.0, 1.0 / this.maskH);
        this._drawTo(mFboB);
        activeMaskTex = mFboB.tex;
      }
    }

    // Step 8: 最终合成输出（软蒙版混合 + Linear → sRGB + 三角抖动防断层）
    var pComp = this.programs.composite;
    gl.useProgram(pComp.program);
    this._bindTex(0, this.origTex);
    this._bindTex(1, cur.tex);
    if (useMask) this._bindTex(2, activeMaskTex);
    gl.uniform1i(pComp.u.uOrigTex, 0);
    gl.uniform1i(pComp.u.uProcLinTex, 1);
    gl.uniform1i(pComp.u.uMaskTex, 2);
    gl.uniform1i(pComp.u.uUseMask, useMask ? 1 : 0);
    gl.uniform1i(pComp.u.uInvertMask, opts.invertMask ? 1 : 0);
    gl.uniform1i(pComp.u.uFlipY, 0);
    this._drawTo(outSrgb);

    this.lastOutFbo = outSrgb;
    return outSrgb;
  };

  WebGL2PipelineEngine.prototype.readOutPixels = function () {
    var gl = this.gl;
    var fbo = this.lastOutFbo;
    if (!fbo) throw new Error('尚未执行渲染');
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fb);
    var buf = new Uint8Array(fbo.w * fbo.h * 4);
    gl.readPixels(0, 0, fbo.w, fbo.h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return makeImageData(new Uint8ClampedArray(buf.buffer), fbo.w, fbo.h);
  };

  /**
   * 直接输出到绑定的可见 Canvas（60fps 零 readPixels 交互显示）
   */
  WebGL2PipelineEngine.prototype.present2D = function (displayOpts) {
    displayOpts = displayOpts || {};
    var gl = this.gl;
    if (!this.lastOutFbo || !this.origTex) return;
    var cw = this.canvas.width, ch = this.canvas.height;
    var p = this.programs.displayView;
    gl.useProgram(p.program);
    this._bindTex(0, this.compareOrigTex || this.origTex);
    this._bindTex(1, this.lastOutFbo.tex);
    gl.uniform1i(p.u.uOrigTex, 0);
    gl.uniform1i(p.u.uOutTex, 1);
    gl.uniform1i(p.u.uMode, displayOpts.mode || 0); // 0=result, 1=orig, 2=split
    gl.uniform1f(p.u.uSplitX, displayOpts.splitX !== undefined ? displayOpts.splitX : 0.5);
    gl.uniform1i(p.u.uShowClipping, displayOpts.showClipping ? 1 : 0);
    this._drawTo(null, cw, ch);
  };

  WebGL2PipelineEngine.prototype.presentSphere360 = function (sphereOpts) {
    sphereOpts = sphereOpts || {};
    var gl = this.gl;
    if (!this.lastOutFbo || !this.origTex) return;
    var cw = this.canvas.width, ch = this.canvas.height;
    var refTex = this.compareOrigTex || this.origTex;
    // 确保球面采样水平无缝
    this._setWrap(refTex, true);
    this._setWrap(this.lastOutFbo.tex, true);
    var p = this.programs.sphere360;
    gl.useProgram(p.program);
    this._bindTex(0, refTex);
    this._bindTex(1, this.lastOutFbo.tex);
    gl.uniform1i(p.u.uOrigTex, 0);
    gl.uniform1i(p.u.uOutTex, 1);
    gl.uniform1f(p.u.uYaw, sphereOpts.yaw || 0);
    gl.uniform1f(p.u.uPitch, sphereOpts.pitch || 0);
    gl.uniform1f(p.u.uFov, sphereOpts.fov || 1.35);
    gl.uniform1f(p.u.uAspect, cw / Math.max(1, ch));
    gl.uniform1i(p.u.uCompare, sphereOpts.compare || 0);
    gl.uniform1f(p.u.uSplitX, sphereOpts.splitX !== undefined ? sphereOpts.splitX : 0.5);
    this._drawTo(null, cw, ch);
  };

  WebGL2PipelineEngine.prototype.dispose = function () {
    var gl = this.gl;
    for (var k in this.fboPool) {
      gl.deleteFramebuffer(this.fboPool[k].fb);
      gl.deleteTexture(this.fboPool[k].tex);
    }
    this.fboPool = {};
    if (this.origTex) { gl.deleteTexture(this.origTex); this.origTex = null; }
    if (this.compareOrigTex) { gl.deleteTexture(this.compareOrigTex); this.compareOrigTex = null; }
    if (this.maskTex) { gl.deleteTexture(this.maskTex); this.maskTex = null; }
    for (var p in this.programs) gl.deleteProgram(this.programs[p].program);
    this.programs = {};
    if (this._quadVbo) gl.deleteBuffer(this._quadVbo);
    if (this.vao) gl.deleteVertexArray(this.vao);
  };

  /* ================= 单例无头 WebGL2 引擎（供 process / Worker 调用） ================= */
  var _headlessEngine = null;
  function getHeadlessEngine() {
    if (_headlessEngine) return _headlessEngine;
    var canvas = (typeof OffscreenCanvas !== 'undefined')
      ? new OffscreenCanvas(16, 16)
      : create2DCanvas(16, 16);
    _headlessEngine = new WebGL2PipelineEngine(canvas);
    return _headlessEngine;
  }

  /* ================= 超大图像自动 Overlap 分块渲染（突破 GPU MAX_TEXTURE_SIZE） ================= */
  function cropWithWrap(imgData, sx, sy, sw, sh, is360) {
    var W = imgData.width, H = imgData.height, src = imgData.data;
    var out = new Uint8ClampedArray(sw * sh * 4);
    for (var y = 0; y < sh; y++) {
      var gy = Math.max(0, Math.min(H - 1, sy + y));
      var dstRow = y * sw * 4;
      var srcRow = gy * W * 4;
      for (var x = 0; x < sw; x++) {
        var gx = sx + x;
        if (is360) gx = ((gx % W) + W) % W;
        else gx = Math.max(0, Math.min(W - 1, gx));
        var si = srcRow + gx * 4;
        var di = dstRow + x * 4;
        out[di] = src[si]; out[di + 1] = src[si + 1]; out[di + 2] = src[si + 2]; out[di + 3] = src[si + 3];
      }
    }
    return makeImageData(out, sw, sh);
  }

  function processTiled(engine, imgData, unifiedParams, opts) {
    var W = imgData.width, H = imgData.height;
    var is360 = opts.is360;
    var pad = 64;
    var tileMax = Math.min(2048, Math.max(512, engine.maxTextureSize - pad * 2));
    var outBuf = new Uint8ClampedArray(W * H * 4);
    var maskData = opts.mask ? toImageData(opts.mask) : null;

    var cols = Math.ceil(W / tileMax);
    var rows = Math.ceil(H / tileMax);
    var total = cols * rows, done = 0;

    for (var r = 0; r < rows; r++) {
      var y0 = r * tileMax;
      var th = Math.min(tileMax, H - y0);
      for (var c = 0; c < cols; c++) {
        var x0 = c * tileMax;
        var tw = Math.min(tileMax, W - x0);
        var tileSrc = cropWithWrap(imgData, x0 - pad, y0 - pad, tw + pad * 2, th + pad * 2, is360);
        engine.uploadSource(tileSrc, false);
        var useMask = false;
        if (maskData) {
          var tileMask = cropWithWrap(maskData, x0 - pad, y0 - pad, tw + pad * 2, th + pad * 2, is360);
          engine.uploadMask(tileMask, false);
          useMask = true;
        }
        engine.renderPipeline(unifiedParams, {
          is360: false,
          useMask: useMask,
          maskFeather: opts.maskFeather,
          invertMask: opts.invertMask
        });
        var tileOut = engine.readOutPixels();
        var stride = tw + pad * 2;
        for (var y = 0; y < th; y++) {
          var srcOff = ((y + pad) * stride + pad) * 4;
          var dstOff = ((y0 + y) * W + x0) * 4;
          outBuf.set(tileOut.data.subarray(srcOff, srcOff + tw * 4), dstOff);
        }
        done++;
        if (opts.onProgress) opts.onProgress(Math.round(10 + (done / total) * 88));
      }
    }
    return makeImageData(outBuf, W, H);
  }

  /* ================= 核心对外 API ================= */
  function ready() {
    return new Promise(function (resolve, reject) {
      try {
        if (typeof document !== 'undefined' || typeof OffscreenCanvas !== 'undefined') {
          getHeadlessEngine();
        }
        resolve(true); // 严格保持 resolve(true)，与原版契约一致
      } catch (err) {
        reject(err);
      }
    });
  }

  function getEngineInfo() {
    try {
      var eng = getHeadlessEngine();
      return {
        backend: 'WebGL2',
        precision: eng.useFloat16 ? 'RGBA16F (16-bit 浮点)' : 'RGBA8 (8-bit 抖动回退)',
        maxTextureSize: eng.maxTextureSize,
        extColorBufferFloat: eng.extFloat
      };
    } catch (e) {
      return { backend: 'Unavailable', error: e.message };
    }
  }

  function diagnose(source, opts) {
    if (!Diagnose) throw new Error('未加载 auto-diagnose.js');
    var img = toImageData(source);
    var metrics = Diagnose.analyzeImage(img, opts);
    return Diagnose.route(metrics, opts);
  }

  /**
   * v2 统一全浮点管线入口（推荐：曝光+去雾+降噪+清晰度+色彩一次 GPU 浮点链完成）
   */
  function processPipeline(source, allParams, opts) {
    opts = opts || {};
    var t0 = (typeof performance !== 'undefined') ? performance.now() : Date.now();
    var imgData = toImageData(source);
    if (opts.onProgress) opts.onProgress(5);

    var is360 = opts.is360 !== undefined
      ? !!opts.is360
      : (Diagnose ? Diagnose.detectIs360(imgData.width, imgData.height) : false);

    var u = mergeUnified(allParams);

    // 若需要自动白平衡或去雾大气光，先毫秒级分析（支持复用外部传入的 metrics）
    if ((u.whiteBalance === 'auto' && !u._wbGains) || (u.dehaze > 0.01 && !u._atmLight)) {
      if (Diagnose) {
        var m = opts.metrics || Diagnose.analyzeImage(imgData, { is360: is360 });
        if (u.whiteBalance === 'auto' && !u._wbGains) u._wbGains = m.wbGains;
        if (u.dehaze > 0.01 && !u._atmLight) u._atmLight = m.atmLight;
      }
    }

    var engine = getHeadlessEngine();
    var result;
    if (imgData.width > engine.maxTextureSize || imgData.height > engine.maxTextureSize) {
      result = processTiled(engine, imgData, u, {
        is360: is360,
        mask: opts.mask,
        maskFeather: opts.maskFeather,
        invertMask: opts.invertMask,
        onProgress: opts.onProgress
      });
    } else {
      engine.uploadSource(imgData, is360);
      var useMask = false;
      if (opts.mask) {
        engine.uploadMask(toImageData(opts.mask), is360);
        useMask = true;
      }
      if (opts.onProgress) opts.onProgress(35);
      engine.renderPipeline(u, {
        is360: is360,
        useMask: useMask,
        maskFeather: opts.maskFeather,
        invertMask: opts.invertMask
      });
      if (opts.onProgress) opts.onProgress(85);
      result = engine.readOutPixels();
    }

    if (opts.onProgress) opts.onProgress(100);
    result._elapsedMs = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1);
    result._is360 = is360;
    return result;
  }

  /**
   * 向下兼容原版 `GisImagePipeline.process(source, config, opts)`
   * config.type: 'exposure' | 'clarity' | 'color' | 'auto' | 'pipeline'
   */
  function process(source, config, opts) {
    config = config || {};
    opts = opts || {};
    var type = config.type || 'pipeline';
    if (type === 'pipeline') {
      return processPipeline(source, config.params || {}, opts);
    }
    if (type === 'auto') {
      if (!Diagnose) throw new Error('未加载 auto-diagnose.js');
      var imgData = toImageData(source);
      var is360 = opts.is360 !== undefined ? !!opts.is360 : Diagnose.detectIs360(imgData.width, imgData.height);
      var metrics = opts.metrics || Diagnose.analyzeImage(imgData, { is360: is360 });
      var strength = (config.params && config.params.strength !== undefined) ? config.params.strength : 1.0;
      var autoParams = Diagnose.deriveAutoParams(metrics, strength);
      var res = processPipeline(imgData, autoParams, {
        is360: is360,
        mask: opts.mask,
        maskFeather: opts.maskFeather,
        invertMask: opts.invertMask,
        onProgress: opts.onProgress,
        metrics: metrics
      });
      res._autoParams = autoParams;
      res._metrics = metrics;
      return res;
    }
    var def = DEFAULT_PARAMS[type];
    if (!def) throw new Error('未知处理类型: ' + type);
    var p = {};
    for (var k in def) {
      p[k] = (config.params && config.params[k] !== undefined) ? config.params[k] : def[k];
    }
    return processPipeline(source, p, opts);
  }

  /**
   * 长边降采样（兼容原版工具函数，基于 Canvas 高质量缩放）
   */
  function downscaleToMax(source, maxLong) {
    maxLong = maxLong || 2048;
    var w = source.naturalWidth || source.width;
    var h = source.naturalHeight || source.height;
    var longSide = Math.max(w, h);
    var scale = longSide > maxLong ? maxLong / longSide : 1;
    var nw = Math.max(1, Math.round(w * scale));
    var nh = Math.max(1, Math.round(h * scale));
    var c = create2DCanvas(nw, nh);
    var ctx = c.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    if (source.data instanceof Uint8ClampedArray) {
      var tmp = create2DCanvas(w, h);
      tmp.getContext('2d').putImageData(source, 0, 0);
      ctx.drawImage(tmp, 0, 0, nw, nh);
    } else {
      ctx.drawImage(source, 0, 0, nw, nh);
    }
    return ctx.getImageData(0, 0, nw, nh);
  }

  function createInteractiveRenderer(canvas) {
    return new WebGL2PipelineEngine(canvas);
  }

  // 仅保存亮度分位点，批量复用时无需保留参考图或它的场景内容。
  function createToneReference(source, opts) {
    var m = Diagnose.analyzeImage(toImageData(source), opts);
    if (m.p50 < 40 || m.p50 > 210 || m.p90 - m.p15 < 25 || m.overexpRatio > 0.15) {
      throw new Error('请选用曝光正常、明暗层次清楚的参考图');
    }
    return Object.freeze({ p15: m.p15, p50: m.p50, p90: m.p90 });
  }

  // 在自然模式的输出上原地操作。以最亮通道确定余量，高饱和色按比例提亮。
  function applyToneReference(output, ref, amount, opts) {
    if (!ref || ![ref.p15, ref.p50, ref.p90].every(Number.isFinite) ||
        ref.p15 < 0 || ref.p15 > ref.p50 || ref.p50 > ref.p90 || ref.p90 > 255 ||
        ref.p50 < 40 || ref.p50 > 210 || ref.p90 - ref.p15 < 25) {
      throw new Error('参考图亮度参数无效');
    }
    if (!Number.isFinite(amount) || amount < 0 || amount > 1) throw new Error('参考强度应在 0 到 1 之间');
    if (!amount) return 0;
    var m = Diagnose.analyzeImage(output, opts);
    // 只补亮度缺口。阴影和中间调均已达标时不再提亮。
    var gap = 0.35 * (ref.p15 - m.p15) + 0.65 * (ref.p50 - m.p50);
    var lift = Math.min(30, Math.max(0, gap) * 0.6) * amount;
    if (lift < 0.5) return 0;
    var data = output.data, width = output.width, height = output.height;
    var wrap = m.is360;
    // 在低分辨率网格估计局部照明，逐像素双线性插值，避免直接放大细小噪点。
    var cols = Math.ceil(width / 32), rows = Math.ceil(height / 32);
    var grid = new Float32Array(cols * rows);
    for (var gy = 0; gy < rows; gy++) {
      for (var gx = 0; gx < cols; gx++) {
        var sum = 0, count = 0;
        var endY = Math.floor((gy + 1) * height / rows);
        var startX = Math.floor(gx * width / cols), endX = Math.floor((gx + 1) * width / cols);
        for (var sy = Math.floor(gy * height / rows); sy < endY; sy++) {
          for (var sx = startX; sx < endX; sx++) {
            var j = (sy * width + sx) * 4;
            sum += 0.2126 * data[j] + 0.7152 * data[j+1] + 0.0722 * data[j+2];
            count++;
          }
        }
        grid[gy * cols + gx] = sum / count;
      }
    }
    var shoulder = Math.min(150, Math.max(100, ref.p90 * 0.75));
    var limit = new Float32Array(256);
    for (var v = 0; v < 256; v++) {
      limit[v] = Math.max(0, Math.min(1, (v - 4) / 16, (210 - v) / (210 - shoulder)));
    }
    for (var y = 0; y < height; y++) {
      var fy = (y + 0.5) * rows / height - 0.5;
      var y0 = Math.floor(fy), dy = fy - y0;
      var upper = Math.max(0, y0) * cols, lower = Math.min(rows - 1, y0 + 1) * cols;
      for (var x = 0; x < width; x++) {
        var i = (y * width + x) * 4;
        var peak = Math.max(data[i], data[i+1], data[i+2]);
        if (!limit[peak] || !data[i+3]) continue;
        var fx = (x + 0.5) * cols / width - 0.5;
        var x0 = Math.floor(fx), dx = fx - x0;
        var x1 = x0 + 1 < cols ? x0 + 1 : wrap ? 0 : cols - 1;
        if (x0 < 0) x0 = wrap ? cols - 1 : 0;
        var top = grid[upper+x0] * (1-dx) + grid[upper+x1] * dx;
        var bottom = grid[lower+x0] * (1-dx) + grid[lower+x1] * dx;
        var local = top * (1-dy) + bottom * dy;
        var luma = 0.2126 * data[i] + 0.7152 * data[i+1] + 0.0722 * data[i+2];
        var diff = luma - local;
        var detail = Math.sign(diff) * Math.min(0.44, Math.max(0, Math.abs(diff) - 9) / 40);
        var delta = lift * Math.min(1, local / 34) * (1 + detail) * limit[peak];
        var chroma = peak - Math.min(data[i], data[i+1], data[i+2]);
        var colorWeight = Math.min(1, chroma / 36);
        var scale = 1 + delta * colorWeight / peak;
        var neutral = delta * (1 - colorWeight);
        data[i] = Math.round(data[i] * scale + neutral);
        data[i+1] = Math.round(data[i+1] * scale + neutral);
        data[i+2] = Math.round(data[i+2] * scale + neutral);
      }
    }
    return lift;
  }

  function enhanceNeural(source, opts) {
    if (!NeuralLib) return Promise.reject(new Error('未加载 ai-enhancer.js'));
    var img = toImageData(source);
    return NeuralLib.enhance(img, opts);
  }

  return {
    version: '2.1.0-hybrid-webgpu',
    ready: ready,
    process: process,
    processPipeline: processPipeline,
    createToneReference: createToneReference,
    applyToneReference: applyToneReference,
    enhanceNeural: enhanceNeural,
    diagnose: diagnose,
    downscaleToMax: downscaleToMax,
    createInteractiveRenderer: createInteractiveRenderer,
    getEngineInfo: getEngineInfo,
    DEFAULT_PARAMS: DEFAULT_PARAMS,
    UNIFIED_DEFAULTS: UNIFIED_DEFAULTS,
    PRESETS: Diagnose ? Diagnose.PRESETS : {},
    JpegMetadata: MetaLib || null,
    Diagnose: Diagnose || null,
    NeuralEnhancer: NeuralLib || null
  };
}));
