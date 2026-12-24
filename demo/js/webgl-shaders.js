/**
 * GLSL ES 3.00 浮点计算摄影着色器库（WebGL2）
 * =====================================================================
 * 全管线在 Linear Light（RGBA16F 半精度浮点）下运行，彻底消除 8-bit 截断断层，
 * 所有空间滤波纹理支持 X 轴 GL_REPEAT 环绕采样，确保 360° 全景 0 接缝。
 *
 * 包含着色器：
 *  1. VS_QUAD            全屏矩形顶点着色器
 *  2. FS_SRGB_TO_LINEAR  精确 IEC 61966-2-1 sRGB → 线性光 + 同步写入 YCbCr/亮度
 *  3. FS_DENOISE_YCBCR   暗部加权、亮度引导的 YCbCr 分离保边双边降噪（重清彩噪、保边去块）
 *  4. FS_DARK_MIN_1D     可分离 1D 最小池化（用于快速暗通道 DCP）
 *  5. FS_GUIDED_PREP     准备引导滤波输入 [I, p, I*I, I*p]（支持自引导与跨图引导）
 *  6. FS_BOX_1D          可分离 1D 均值盒式滤波（O(1) 复杂度实现大半径 Guided Filter）
 *  7. FS_GUIDED_AB       计算引导滤波线性回归系数 [a, b]
 *  8. FS_TONE_DEHAZE     线性曝光 + DCP 物理去雾 + Guided Filter 无光晕局部色调映射 + ACES/Filmic 滚降 + Clarity
 *  9. FS_SHARPEN_CAS     AMD CAS 启发式对比度自适应亮度锐化 + 噪声门限（防光晕、防炸噪点）
 * 10. FS_RL_RATIO        Richardson-Lucy 反卷积迭代比值 Pass（真实去模糊）
 * 11. FS_RL_UPDATE       Richardson-Lucy 反卷积边缘阻尼更新 Pass
 * 12. FS_COLOR_GRADE     Bradford 色度适应（独立 Temp + Tint）+ 鲁棒白平衡 + 色彩平衡 + 感知自然饱和度 Vibrance + HSL
 * 13. FS_MASK_FEATHER_1D 可分离高斯蒙版羽化（0~80px 软边缘无接缝）
 * 14. FS_COMPOSITE_OUT   软蒙版融合 + 精确 Linear → sRGB + 三角抖动（Dither）防断层输出
 * 15. FS_DISPLAY_VIEW    2D 原图/结果/卷帘对比 + 斑马纹高光/死黑警示显示
 * 16. FS_SPHERE_360      360° 等距柱状球面交互漫游预览（支持球面实时原图/结果对比）
 */
(function (root, factory) {
  if (typeof define === 'function' && define.amd) { define([], factory); }
  else if (typeof module === 'object' && module.exports) { module.exports = factory(); }
  else { root.SiteEnhanceShaders = factory(); }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var VS_QUAD = `#version 300 es
precision highp float;
in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

  /* 1. 精确 sRGB → Linear Light（保留 Alpha） */
  var FS_SRGB_TO_LINEAR = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;

vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), c));
}

void main() {
  vec4 c = texture(uTex, vUv);
  fragColor = vec4(srgbToLinear(clamp(c.rgb, 0.0, 1.0)), c.a);
}
`;

  /* 2. 暗部加权、亮度引导的 YCbCr 分离保边降噪（在 sRGB 感知域做降噪更贴合 JPEG 噪声分布，输出回 Linear） */
  var FS_DENOISE_YCBCR = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;       // Linear RGB 输入
uniform vec2 uTexelSize;
uniform float uStrength;      // 0 ~ 1（来自 denoise / 60）
uniform float uShadowBoost;   // 暗部额外加权（0 ~ 1，提亮前抑制暗部 JPEG 彩斑）

vec3 linearToSrgb(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}
vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), c));
}
vec3 rgbToYcbcr(vec3 c) {
  float y  =  0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
  float cb = -0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b;
  float cr =  0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b;
  return vec3(y, cb, cr);
}
vec3 ycbcrToRgb(vec3 ycc) {
  float r = ycc.x + 1.402 * ycc.z;
  float g = ycc.x - 0.344136 * ycc.y - 0.714136 * ycc.z;
  float b = ycc.x + 1.772 * ycc.y;
  return vec3(r, g, b);
}

void main() {
  vec4 centerLin = texture(uTex, vUv);
  if (uStrength <= 0.001) {
    fragColor = centerLin;
    return;
  }
  vec3 centerS = linearToSrgb(centerLin.rgb);
  vec3 cYcc = rgbToYcbcr(centerS);

  // 暗部噪声远高于亮部：暗部增强降噪，亮部保持建筑/文字锐利
  float darkWeight = 1.0 + uShadowBoost * 1.4 * smoothstep(0.45, 0.06, cYcc.x);
  float sigmaY = (0.018 + uStrength * 0.055) * darkWeight;
  float sigmaC = (0.045 + uStrength * 0.14) * darkWeight; // 色度通道放宽范围强力抹平彩斑
  float inv2SigmaY2 = 0.5 / max(sigmaY * sigmaY, 1e-5);
  float inv2SigmaC2 = 0.5 / max(sigmaC * sigmaC, 1e-5);

  float sumY = 0.0, wSumY = 0.0;
  vec2 sumC = vec2(0.0);
  float wSumC = 0.0;

  // 5x5 空间核（色度用步长 1.5 覆盖更广的 JPEG 4:2:0 彩斑）
  for (int dy = -2; dy <= 2; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      vec2 off = vec2(float(dx), float(dy));
      float d2 = dot(off, off);
      float wSpatial = exp(-d2 * 0.18);

      // 亮度采样（半径 2）
      vec3 sYcc = rgbToYcbcr(linearToSrgb(texture(uTex, vUv + off * uTexelSize).rgb));
      float dyVal = sYcc.x - cYcc.x;
      float wY = wSpatial * exp(-(dyVal * dyVal) * inv2SigmaY2);
      sumY += sYcc.x * wY;
      wSumY += wY;

      // 色度采样（亮度引导 + 宽步长 2.2，强力消除暗部 8x8 JPEG 红绿/紫黄彩块同时不越界溢色）
      vec3 sC = rgbToYcbcr(linearToSrgb(texture(uTex, vUv + off * uTexelSize * 2.2).rgb));
      float dGuide = sC.x - cYcc.x;
      vec2 dc = sC.yz - cYcc.yz;
      float wC = wSpatial * exp(-(dGuide * dGuide) * (inv2SigmaY2 * 0.40) - dot(dc, dc) * inv2SigmaC2);
      sumC += sC.yz * wC;
      wSumC += wC;
    }
  }

  float outY = mix(cYcc.x, sumY / max(wSumY, 1e-5), clamp(uStrength * 0.85 * darkWeight, 0.0, 0.88));
  vec2 outC = mix(cYcc.yz, sumC / max(wSumC, 1e-5), clamp(uStrength * 1.15 * darkWeight, 0.0, 0.96));
  vec3 outRgb = clamp(ycbcrToRgb(vec3(outY, outC)), 0.0, 1.0);
  fragColor = vec4(srgbToLinear(outRgb), centerLin.a);
}
`;

  /* 3. 可分离 1D 最小值池化（快速暗通道计算：Pass 0 对 RGB 取 min，Pass 1 直接对 R 取 min） */
  var FS_DARK_MIN_1D = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uDir;      // (texel.x, 0) 或 (0, texel.y)
uniform int uRadius;    // 例如 4
uniform int uMode;      // 0 = 从线性 RGB 计算 min(r/A,g/A,b/A); 1 = 对 R 通道取 min
uniform vec3 uAtmLight;

void main() {
  float m = 1e6;
  for (int i = -6; i <= 6; i++) {
    if (i < -uRadius || i > uRadius) continue;
    vec4 s = texture(uTex, vUv + uDir * float(i));
    float v;
    if (uMode == 0) {
      vec3 srgb = pow(max(s.rgb, vec3(0.0)), vec3(1.0 / 2.2));
      vec3 norm = srgb / max(uAtmLight, vec3(0.1));
      v = min(norm.r, min(norm.g, norm.b));
    } else {
      v = s.r;
    }
    m = min(m, v);
  }
  fragColor = vec4(m, m, m, 1.0);
}
`;

  /* 4. 引导滤波预处理：打包 [I, p, I*I, I*p] 到 RGBA16F
        uMode=0: 自引导对数亮度 (I = p = logLumaNorm)，用于无光晕局部色调映射与 Clarity
        uMode=1: 亮度引导透射率 (I = sRGB Luma, p = roughTransmission)，用于去雾 */
  var FS_GUIDED_PREP = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uGuideTex; // Linear RGB
uniform sampler2D uPTex;     // 仅 uMode=1 时使用（暗通道）
uniform int uMode;
uniform float uOmega;        // 去雾权重 ~0.88

float getLinLuma(vec3 c) {
  return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
}
float linToLogNorm(float y) {
  // 覆盖 2^-12 (~0.00024) 到 2^2 (4.0) 共 14 档动态范围
  return clamp((log2(y + 0.000244) + 12.0) / 14.0, 0.0, 1.0);
}

void main() {
  vec3 lin = texture(uGuideTex, vUv).rgb;
  float y = getLinLuma(lin);
  float I, p;
  if (uMode == 0) {
    I = linToLogNorm(y);
    p = I;
  } else {
    I = pow(clamp(y, 0.0, 1.0), 1.0 / 2.2);
    float darkVal = texture(uPTex, vUv).r;
    p = clamp(1.0 - uOmega * darkVal, 0.08, 1.0);
  }
  fragColor = vec4(I, p, I * I, I * p);
}
`;

  /* 5. 可分离 1D 盒式均值滤波（Guided Filter 核心，支持任意大半径 O(r)） */
  var FS_BOX_1D = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uDir;
uniform int uRadius; // 1 ~ 16

void main() {
  vec4 sum = vec4(0.0);
  float count = 0.0;
  for (int i = -16; i <= 16; i++) {
    if (i < -uRadius || i > uRadius) continue;
    sum += texture(uTex, vUv + uDir * float(i));
    count += 1.0;
  }
  fragColor = sum / count;
}
`;

  /* 6. 计算引导滤波线性系数 a, b：covIp / (varI + eps) */
  var FS_GUIDED_AB = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uMeanTex; // [meanI, meanP, meanII, meanIP]
uniform float uEps;

void main() {
  vec4 m = texture(uMeanTex, vUv);
  float meanI = m.x;
  float meanP = m.y;
  float varI = max(m.z - meanI * meanI, 0.0);
  float covIP = m.w - meanI * meanP;
  float a = covIP / (varI + uEps);
  float b = meanP - a * meanI;
  fragColor = vec4(a, b, 0.0, 1.0);
}
`;

  /* 7. 核心影调融合 Pass：物理去雾 + 线性曝光 + 引导滤波无光晕阴影/高光 + Filmic 滚降 + Clarity */
  var FS_TONE_DEHAZE = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uTex;          // Linear RGB（降噪后）
uniform sampler2D uLumaAB;       // 引导滤波系数 [meanA, meanB]（对数亮度）
uniform sampler2D uTransAB;      // 引导滤波系数 [meanA, meanB]（去雾透射率）

uniform float uExposureEV;       // -3 ~ 3
uniform float uGamma;            // 0.4 ~ 2.2
uniform float uContrast;         // 0 ~ 1
uniform float uHighlightComp;    // 0 ~ 1（已从 20~100 归一到 0~1）
uniform float uShadowRec;        // 0 ~ 1（已从 20~100 归一到 0~1）
uniform float uDehaze;           // 0 ~ 1
uniform float uClarity;          // 0 ~ 1（detailPreserve）
uniform vec3  uAtmLight;         // 线性域大气光

float getLinLuma(vec3 c) {
  return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
}
float linToLogNorm(float y) {
  return clamp((log2(y + 0.000244) + 12.0) / 14.0, 0.0, 1.0);
}
float logNormToLin(float n) {
  return max(exp2(n * 14.0 - 12.0) - 0.000244, 0.0);
}
// 温和 Filmic 高光滚降（在 0.80 以下近乎恒等，高于 0.80 柔和压缩防死白截断）
float filmicRolloff(float x, float knee) {
  if (x <= knee) return x;
  float over = x - knee;
  float span = max(1.0 - knee, 0.05);
  return knee + span * (over / (over + span));
}

void main() {
  vec4 src = texture(uTex, vUv);
  vec3 rgb = max(src.rgb, vec3(0.0));
  float y0 = getLinLuma(rgb);

  // ---- Step A: 物理感知暗通道去雾（含天空/高光保护，在感知域按 He-DCP 求解再转回线性） ----
  if (uDehaze > 0.001) {
    float guideS = pow(clamp(y0, 0.0, 1.0), 1.0 / 2.2);
    vec2 tAB = texture(uTransAB, vUv).rg;
    float tRaw = clamp(tAB.x * guideS + tAB.y, 0.12, 1.0);
    // 保护高亮窗洞/天空，避免去雾导致高亮区偏蓝或噪点爆炸
    float tFloor = mix(0.24, 0.72, smoothstep(0.55, 0.92, guideS));
    float tSafe = max(tRaw, tFloor);
    vec3 sC = pow(clamp(rgb, 0.0, 1.0), vec3(1.0 / 2.2));
    vec3 dehazedS = clamp((sC - uAtmLight * (1.0 - tSafe)) / tSafe, 0.0, 1.0);
    rgb = mix(rgb, pow(dehazedS, vec3(2.2)), uDehaze * 0.85);
    y0 = getLinLuma(rgb);
  }

  // ---- Step B: 引导滤波无光晕基础层/细节层分解 ----
  float lNorm = linToLogNorm(y0);
  vec2 lAB = texture(uLumaAB, vUv).rg;
  float baseL = clamp(lAB.x * lNorm + lAB.y, 0.0, 1.0);
  float detailL = lNorm - baseL;

  // ---- Step C: 物理曝光 + 局部阴影恢复 + 高光压缩（全部在 log 基础层上操作） ----
  float newBase = baseL;

  // 1) 线性曝光 EV：log2 域严格等价于乘 2^EV，按 14 档归一
  //    同时对极高光做软阻尼，避免提亮暗部时把亮窗一起推爆
  float evDamp = (uExposureEV > 0.0) ? mix(1.0, 0.25, smoothstep(0.72, 0.95, baseL)) : 1.0;
  newBase += (uExposureEV * evDamp) / 14.0;

  // 2) 无光晕阴影恢复（专治地下室/钢结构背光死黑，按基础层精准作用暗部）
  if (uShadowRec > 0.001) {
    float shadowMask = smoothstep(0.76, 0.16, baseL);
    // 锚定极深纯噪底(baseL<0.10)防止死黑噪点泛灰，主力拉升 0.14~0.72 真实暗部结构
    float floorGuard = smoothstep(0.05, 0.22, baseL);
    float boostStops = uShadowRec * 2.85 * shadowMask * (0.22 + 0.78 * floorGuard);
    newBase += boostStops / 14.0;
  }

  // 3) 无光晕高光压缩（仅精准压回过曝窗洞与顶灯，不拉暗正常明亮墙面）
  if (uHighlightComp > 0.001) {
    float hiMask = smoothstep(0.68, 0.96, newBase);
    float pullStops = uHighlightComp * 1.75 * hiMask;
    newBase -= pullStops / 14.0;
  }

  // 4) 局部结构清晰度 Clarity（严格按“原图”基础亮度 baseL 门控，绝不放大极暗区传感器噪点！）
  //    原图极暗区(baseL<0.32)细节层以噪点为主，反而不升反抑；原图有足够信噪比区域才增强结构立体感
  float snrMask = smoothstep(0.24, 0.46, baseL) * smoothstep(0.96, 0.76, baseL);
  float clarityGain = 1.0;
  if (uClarity > 0.001) {
    clarityGain = 1.0 + uClarity * 1.25 * snrMask;
  }
  // 极暗区提亮时主动轻压微噪细节层，防止暗部颗粒炸出
  if (uShadowRec > 0.15) {
    float darkNoiseSuppress = mix(1.0, 0.62, smoothstep(0.36, 0.14, baseL) * uShadowRec);
    clarityGain *= darkNoiseSuppress;
  }
  float boostedDetail = detailL * clarityGain;
  // 温和双曲正切防极端过冲
  boostedDetail = 0.15 * tanh(boostedDetail / 0.15);

  float finalNorm = clamp(newBase + boostedDetail, 0.0, 1.0);
  float newY = logNormToLin(finalNorm);

  // 5) Gamma（感知中调调节，作用在亮度上保护色相）
  if (abs(uGamma - 1.0) > 0.001) {
    float sY = pow(clamp(newY, 0.0, 1.0), 1.0 / 2.2);
    sY = pow(sY, 1.0 / uGamma);
    newY = pow(sY, 2.2);
  }

  // 6) 感知 S 曲线对比度（在感知亮度上做温和 S 曲线，不破坏高光和黑场）
  if (uContrast > 0.001) {
    float sY = pow(clamp(newY, 0.0, 1.0), 1.0 / 2.2);
    float mid = 0.48;
    float sCurve = sY + uContrast * 0.28 * sin(3.14159265 * (sY - mid)) * (1.0 - abs(sY - 0.5) * 1.4);
    // 用经典三次 S 曲线增强立体感
    float cAmt = uContrast * 0.55;
    float smoothS = sY * sY * (3.0 - 2.0 * sY);
    float outS = clamp(mix(sY, mix(smoothS, sCurve, 0.35), cAmt), 0.0, 1.0);
    newY = pow(outS, 2.2);
  }

  // 7) Filmic 柔和肩部滚降（永不生硬死白）
  float knee = mix(0.84, 0.68, uHighlightComp);
  newY = filmicRolloff(newY, knee);

  // 8) 色相守恒重构 RGB（强提亮极暗区时针对极低信噪比像素平滑抑彩噪，保护正常暗部色彩）
  float gain = newY / max(y0, 0.00015);
  gain = min(gain, 16.0);
  vec3 outRgb = rgb * gain;

  if (gain > 1.8) {
    float darkNoiseFactor = smoothstep(0.025, 0.002, y0);
    float tDesat = clamp((gain - 1.8) / 9.0, 0.0, 0.24) + darkNoiseFactor * clamp((gain - 2.2) / 6.0, 0.0, 0.42);
    outRgb = mix(outRgb, vec3(newY), clamp(tDesat, 0.0, 0.62));
  }

  // 高光接近 1.0 时向中性白柔和过渡，防止单通道溢出偏品红/黄
  float maxC = max(outRgb.r, max(outRgb.g, outRgb.b));
  if (maxC > 1.0) {
    float compMax = filmicRolloff(maxC, 0.88);
    outRgb *= (compMax / maxC);
  }

  fragColor = vec4(max(outRgb, vec3(0.0)), src.a);
}
`;

  /* 8. Richardson-Lucy 反卷积（比值计算 Pass，真去模糊） */
  var FS_RL_RATIO = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uObsTex; // 原始观测 Linear RGB
uniform sampler2D uEstTex; // 当前估计 Linear RGB
uniform vec2 uTexelSize;
uniform float uSigma;      // 0.6 ~ 2.2

vec3 blur3x3(sampler2D tex, vec2 uv, vec2 ts, float s) {
  float w0 = 1.0;
  float w1 = exp(-0.5 / max(s * s, 0.15));
  float w2 = exp(-1.0 / max(s * s, 0.15));
  vec3 acc = texture(tex, uv).rgb * w0;
  acc += (texture(tex, uv + vec2(ts.x, 0.0)).rgb + texture(tex, uv - vec2(ts.x, 0.0)).rgb +
          texture(tex, uv + vec2(0.0, ts.y)).rgb + texture(tex, uv - vec2(0.0, ts.y)).rgb) * w1;
  acc += (texture(tex, uv + vec2(ts.x, ts.y)).rgb + texture(tex, uv + vec2(-ts.x, ts.y)).rgb +
          texture(tex, uv + vec2(ts.x, -ts.y)).rgb + texture(tex, uv + vec2(-ts.x, -ts.y)).rgb) * w2;
  return acc / (w0 + 4.0 * w1 + 4.0 * w2);
}

void main() {
  vec3 obs = max(texture(uObsTex, vUv).rgb, vec3(0.0));
  vec3 convEst = blur3x3(uEstTex, vUv, uTexelSize, uSigma);
  vec3 ratio = (obs + 0.002) / (convEst + 0.002);
  fragColor = vec4(clamp(ratio, 0.25, 3.5), 1.0);
}
`;

  /* 9. Richardson-Lucy 更新 Pass（带局部极值阻尼防止振铃光晕） */
  var FS_RL_UPDATE = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uEstTex;
uniform sampler2D uRatioTex;
uniform vec2 uTexelSize;
uniform float uSigma;
uniform float uDamp; // 0 ~ 1 混合强度

vec3 blur3x3(sampler2D tex, vec2 uv, vec2 ts, float s) {
  float w0 = 1.0;
  float w1 = exp(-0.5 / max(s * s, 0.15));
  float w2 = exp(-1.0 / max(s * s, 0.15));
  vec3 acc = texture(tex, uv).rgb * w0;
  acc += (texture(tex, uv + vec2(ts.x, 0.0)).rgb + texture(tex, uv - vec2(ts.x, 0.0)).rgb +
          texture(tex, uv + vec2(0.0, ts.y)).rgb + texture(tex, uv - vec2(0.0, ts.y)).rgb) * w1;
  acc += (texture(tex, uv + vec2(ts.x, ts.y)).rgb + texture(tex, uv + vec2(-ts.x, ts.y)).rgb +
          texture(tex, uv + vec2(ts.x, -ts.y)).rgb + texture(tex, uv + vec2(-ts.x, -ts.y)).rgb) * w2;
  return acc / (w0 + 4.0 * w1 + 4.0 * w2);
}

void main() {
  vec4 est = texture(uEstTex, vUv);
  vec3 corr = blur3x3(uRatioTex, vUv, uTexelSize, uSigma);
  vec3 updated = est.rgb * mix(vec3(1.0), corr, uDamp);
  // 局部 5 邻域极值守护（抑制振铃白边）
  vec3 nL = texture(uEstTex, vUv - vec2(uTexelSize.x, 0.0)).rgb;
  vec3 nR = texture(uEstTex, vUv + vec2(uTexelSize.x, 0.0)).rgb;
  vec3 nU = texture(uEstTex, vUv - vec2(0.0, uTexelSize.y)).rgb;
  vec3 nD = texture(uEstTex, vUv + vec2(0.0, uTexelSize.y)).rgb;
  vec3 lo = min(est.rgb, min(min(nL, nR), min(nU, nD))) * 0.85;
  vec3 hi = max(est.rgb, max(max(nL, nR), max(nU, nD))) * 1.15;
  fragColor = vec4(clamp(updated, lo, hi), est.a);
}
`;

  /* 10. AMD FidelityFX CAS 启发式对比度自适应亮度锐化 + 原图 SNR 门控 + 噪声门限（绝不锐化暗部噪点） */
  var FS_SHARPEN_CAS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;        // Linear RGB
uniform sampler2D uOrigTex;    // 原始 sRGB（用于判断原图信噪比，极暗提亮区禁止锐化噪点）
uniform vec2 uTexelSize;
uniform float uSharpen;        // 0 ~ 2 (usmSharpen / 100)
uniform float uEdgeEnhance;    // 0 ~ 1 (edgeEnhance / 100)

float linToPerceptualY(vec3 c) {
  float y = dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
  return sqrt(y); // 近似感知域
}

void main() {
  vec4 src = texture(uTex, vUv);
  if (uSharpen <= 0.001 && uEdgeEnhance <= 0.001) {
    fragColor = src;
    return;
  }

  // 原图亮度信噪比门控：原本极暗(<0.14 sRGB)的像素提亮后禁止强锐化，避免把颗粒拉出来
  vec3 origS = texture(uOrigTex, vUv).rgb;
  float origY = dot(origS, vec3(0.299, 0.587, 0.114));
  float origSnr = smoothstep(0.07, 0.24, origY);

  vec3 c  = max(src.rgb, vec3(0.0));
  vec3 n  = max(texture(uTex, vUv + vec2(0.0, -uTexelSize.y)).rgb, vec3(0.0));
  vec3 s  = max(texture(uTex, vUv + vec2(0.0,  uTexelSize.y)).rgb, vec3(0.0));
  vec3 w  = max(texture(uTex, vUv + vec2(-uTexelSize.x, 0.0)).rgb, vec3(0.0));
  vec3 e  = max(texture(uTex, vUv + vec2( uTexelSize.x, 0.0)).rgb, vec3(0.0));

  float yC = linToPerceptualY(c);
  float yN = linToPerceptualY(n), yS = linToPerceptualY(s);
  float yW = linToPerceptualY(w), yE = linToPerceptualY(e);

  float mn = min(yC, min(min(yN, yS), min(yW, yE)));
  float mx = max(yC, max(max(yN, yS), max(yW, yE)));
  float avg4 = 0.25 * (yN + yS + yW + yE);
  float detail = yC - avg4;

  // 1) 自适应噪声门限（原图越暗，门限越高，平坦暗墙绝不锐化）
  float threshLo = mix(0.022, 0.007, origSnr);
  float noiseGate = smoothstep(threshLo, threshLo * 3.0, abs(detail));
  // 2) CAS 对比度自适应权重：高对比硬边缘自动减弱防白边光晕，中等纹理充分锐化
  float amp = clamp(min(mn, 1.0 - mx) / max(mx, 0.05), 0.0, 1.0);
  amp = sqrt(amp);

  float effSharp = uSharpen * (0.20 + 0.80 * origSnr);
  float deltaY = detail * effSharp * 0.95 * noiseGate * (0.45 + 0.55 * amp);

  // 3) 温和局部结构边缘增强（用大步长 2px 亮度微分替代原 Demo 生硬的 Canny 描边）
  if (uEdgeEnhance > 0.001) {
    vec2 ts2 = uTexelSize * 2.0;
    float yN2 = linToPerceptualY(texture(uTex, vUv + vec2(0.0, -ts2.y)).rgb);
    float yS2 = linToPerceptualY(texture(uTex, vUv + vec2(0.0,  ts2.y)).rgb);
    float yW2 = linToPerceptualY(texture(uTex, vUv + vec2(-ts2.x, 0.0)).rgb);
    float yE2 = linToPerceptualY(texture(uTex, vUv + vec2( ts2.x, 0.0)).rgb);
    float structDetail = yC - 0.25 * (yN2 + yS2 + yW2 + yE2);
    float sGate = smoothstep(0.014, 0.048, abs(structDetail));
    deltaY += clamp(structDetail, -0.08, 0.08) * uEdgeEnhance * (0.35 + 0.65 * origSnr) * 0.65 * sGate;
  }

  // 防过冲钳位
  float newYC = clamp(yC + deltaY, max(0.0, mn * 0.85), min(1.3, mx * 1.15 + 0.02));
  float ratio = (newYC * newYC) / max(yC * yC, 1e-5);
  ratio = clamp(ratio, 0.5, 2.0);
  fragColor = vec4(c * ratio, src.a);
}
`;

  /* 10B. 多尺度边缘停止 À-Trous 小波降噪（SVGF / Dammertz HPG 2010 标准，提亮后执行！）
          step = 1, 2, 4 三级空洞 5x5 卷积 → 覆盖 17x17 感受野：
          - 依据原图亮度 uOrigTex 精准识别“被强提亮的暗区”，亮区几乎零损失、暗区强力去颗粒+去8x8块噪+清彩斑；
          - B3-Spline 核 + Y/CbCr 分离边缘停止函数，严格锁定梁柱/围挡/文字结构边缘不糊！ */
  var FS_ATROUS_DENOISE = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uTex;        // 提亮后的 Linear RGB
uniform sampler2D uOrigTex;    // 原始 sRGB（驱动像素级 SNR 噪声地图）
uniform vec2  uTexelSize;
uniform float uStep;           // 1.0 → 2.0 → 4.0
uniform float uStrength;       // 0 ~ 1（denoise / 60）
uniform float uShadowLift;     // 0 ~ 1（本次提亮幅度，越大暗部降噪权重越高）

vec3 linearToSrgb(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}
vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), c));
}
vec3 rgbToYcbcr(vec3 c) {
  float y  =  0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
  float cb = -0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b;
  float cr =  0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b;
  return vec3(y, cb, cr);
}
vec3 ycbcrToRgb(vec3 ycc) {
  float r = ycc.x + 1.402 * ycc.z;
  float g = ycc.x - 0.344136 * ycc.y - 0.714136 * ycc.z;
  float b = ycc.x + 1.772 * ycc.y;
  return vec3(r, g, b);
}

void main() {
  vec4 centerLin = texture(uTex, vUv);
  if (uStrength <= 0.001) {
    fragColor = centerLin;
    return;
  }

  vec3 origS = texture(uOrigTex, vUv).rgb;
  float origY = dot(origS, vec3(0.299, 0.587, 0.114));
  // 像素级噪声权重：原图极暗(<0.16)且被提亮时 = 1.0；原图已明亮(>0.38)时快速衰减，保护清晰建筑与文字！
  float darkMap = smoothstep(0.42, 0.08, origY);
  float localStr = clamp(uStrength * (0.18 + (0.82 + 0.45 * uShadowLift) * darkMap), 0.0, 1.0);
  if (localStr <= 0.02) {
    fragColor = centerLin;
    return;
  }

  vec3 cS = clamp(linearToSrgb(centerLin.rgb), 0.0, 1.0);
  vec3 cYcc = rgbToYcbcr(cS);

  // 随尺度 step 递减亮噪停止阈值（细尺度强清颗粒，粗尺度仅平大面积块斑、严守穿孔护栏/文字/柱边细节！）
  // 色度阈值始终宽松以彻底清除 16×16 暗部彩斑
  float scaleDecay = (uStep > 3.0) ? 0.52 : ((uStep > 1.5) ? 0.72 : 1.0);
  float sigmaY = (0.026 + localStr * 0.082) * scaleDecay;
  float sigmaC = (0.065 + localStr * 0.185);
  float inv2Y = 0.5 / max(sigmaY * sigmaY, 1e-5);
  float inv2C = 0.5 / max(sigmaC * sigmaC, 1e-5);

  // B3-Spline 1D 权重 [1/16, 1/4, 3/8, 1/4, 1/16]
  float k[5];
  k[0] = 0.0625; k[1] = 0.25; k[2] = 0.375; k[3] = 0.25; k[4] = 0.0625;

  float sumY = 0.0, wSumY = 0.0;
  vec2 sumC = vec2(0.0);
  float wSumC = 0.0;

  for (int dy = -2; dy <= 2; dy++) {
    float wy = k[dy + 2];
    for (int dx = -2; dx <= 2; dx++) {
      float wKern = wy * k[dx + 2];
      vec2 uv = vUv + vec2(float(dx), float(dy)) * uTexelSize * uStep;
      vec3 sS = clamp(linearToSrgb(texture(uTex, uv).rgb), 0.0, 1.0);
      vec3 sYcc = rgbToYcbcr(sS);

      float dY = sYcc.x - cYcc.x;
      vec2 dC = sYcc.yz - cYcc.yz;

      // 亮度边缘停止权重：平滑噪点颗粒但锁死真实墙柱/围挡边界
      float edgeY = exp(-(dY * dY) * inv2Y - dot(dC, dC) * (inv2C * 0.35));
      float wY = wKern * edgeY;
      sumY += sYcc.x * wY;
      wSumY += wY;

      // 色度边缘停止权重（亮度引导）：宽范围清彩斑但不越过物体轮廓溢色
      float edgeC = exp(-(dY * dY) * (inv2Y * 0.35) - dot(dC, dC) * inv2C);
      float wC = wKern * edgeC;
      sumC += sYcc.yz * wC;
      wSumC += wC;
    }
  }

  float mixY = clamp(localStr * 0.96, 0.0, 0.96);
  float mixC = clamp(localStr * 1.15, 0.0, 0.99);
  float outY = mix(cYcc.x, sumY / max(wSumY, 1e-5), mixY);
  vec2 outC = mix(cYcc.yz, sumC / max(wSumC, 1e-5), mixC);
  vec3 outRgb = clamp(ycbcrToRgb(vec3(outY, outC)), 0.0, 1.0);
  fragColor = vec4(srgbToLinear(outRgb), centerLin.a);
}
`;

  /* 11. 感知色彩管线：Bradford 色度适应（独立 Temp + Tint）+ 鲁棒白平衡 + 色彩平衡 + 自然饱和度 Vibrance + 饱和度/色相 */
  var FS_COLOR_GRADE = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uTex;      // Linear RGB
uniform vec3  uWbGains;      // 白平衡通道增益（线性近似）
uniform float uTempShift;    // -1 (暖/低K) ~ +1 (冷/高K)
uniform float uTintShift;    // -1 (绿) ~ +1 (洋红，治工地荧光灯偏绿)
uniform vec3  uColorBal;     // 单通道增强（红/绿/蓝）
uniform float uVibrance;     // -1 ~ 1（保护已饱和安全帽/围挡）
uniform float uSaturation;   // -0.5 ~ 1.0
uniform float uHueShift;     // -180 ~ 180 度

vec3 linearToSrgb(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}
vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), c));
}
vec3 rgb2hsv(vec3 c) {
  vec4 K = vec4(0.0, -1.0/3.0, 2.0/3.0, -1.0);
  vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
  vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
  float d = q.x - min(q.w, q.y);
  float e = 1e-6;
  return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}
vec3 hsv2rgb(vec3 c) {
  vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
  vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
  return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

void main() {
  vec4 src = texture(uTex, vUv);
  vec3 rgb = max(src.rgb, vec3(0.0));

  // 1) 线性域 Bradford 风格白平衡 + 独立 Temp（蓝黄轴）与 Tint（绿洋红轴）
  //    线性域换算为增益的 2.2 次方或直接平滑比例，再保持亮度近似守恒
  float yBefore = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  vec3 wbLin = pow(max(uWbGains, vec3(0.1)), vec3(1.6));

  // Bradford LMS 近似色温/色调适应：
  // uTempShift > 0 (偏冷/高K → 降R提B), uTempShift < 0 (偏暖/低K → 提R降B)
  // uTintShift > 0 (去绿偏洋红 → 降G提RB), uTintShift < 0 (偏绿 → 提G)
  vec3 ttGain = vec3(
    1.0 - 0.24 * uTempShift + 0.08 * uTintShift,
    1.0 - 0.16 * uTintShift,
    1.0 + 0.26 * uTempShift + 0.08 * uTintShift
  );
  rgb *= wbLin * max(ttGain, vec3(0.2)) * uColorBal;

  // 保持白平衡前后亮度大致恒定，避免调色温引起画面忽明忽暗
  float yAfter = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  if (yAfter > 1e-4 && yBefore > 1e-4) {
    float lumaFix = clamp(yBefore / yAfter, 0.75, 1.35);
    rgb *= mix(1.0, lumaFix, 0.75);
  }

  // 2) 感知自然饱和度 Vibrance（选择性提色，保护已高饱和的黄色安全帽/红色围挡不溢色）
  vec3 srgb = clamp(linearToSrgb(rgb), 0.0, 1.0);
  if (abs(uVibrance) > 0.001) {
    float mx = max(srgb.r, max(srgb.g, srgb.b));
    float mn = min(srgb.r, min(srgb.g, srgb.b));
    float sat = mx > 0.001 ? (mx - mn) / mx : 0.0;
    float avg = dot(srgb, vec3(0.299, 0.587, 0.114));
    // 低饱和区增益大，高饱和区自动衰减趋近 0
    float amt = uVibrance * (1.0 - sat * sat) * 0.85;
    srgb = clamp(mix(vec3(avg), srgb, 1.0 + amt), 0.0, 1.0);
  }

  // 3) 标准饱和度 + 色相偏移（HSV 回绕）
  if (abs(uSaturation) > 0.001 || abs(uHueShift) > 0.001) {
    vec3 hsv = rgb2hsv(srgb);
    if (abs(uHueShift) > 0.001) {
      hsv.x = fract(hsv.x + uHueShift / 360.0);
    }
    if (abs(uSaturation) > 0.001) {
      hsv.y = clamp(hsv.y * (1.0 + uSaturation), 0.0, 1.0);
    }
    srgb = hsv2rgb(hsv);
  }

  fragColor = vec4(srgbToLinear(srgb), src.a);
}
`;

  /* 12. 可分离 1D 高斯蒙版羽化（用于软选区边界无痕过渡） */
  var FS_MASK_FEATHER_1D = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uMaskTex;
uniform vec2 uDir;
uniform float uRadius; // 0 ~ 80 px

void main() {
  if (uRadius <= 0.5) {
    fragColor = texture(uMaskTex, vUv);
    return;
  }
  float sigma = max(uRadius * 0.45, 0.5);
  float inv2s2 = 0.5 / (sigma * sigma);
  float sum = 0.0, wSum = 0.0;
  // 采样 21 个均匀分布点覆盖 [-uRadius, +uRadius]
  for (int i = -10; i <= 10; i++) {
    float d = (float(i) / 10.0) * uRadius;
    float w = exp(-d * d * inv2s2);
    sum += texture(uMaskTex, vUv + uDir * d).r * w;
    wSum += w;
  }
  float v = sum / max(wSum, 1e-5);
  fragColor = vec4(v, v, v, 1.0);
}
`;

  /* 13. 最终合成输出：软羽化蒙版融合 + Linear → sRGB + 三角抖动（Dither）防 8-bit 断层 */
  var FS_COMPOSITE_OUT = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uOrigTex;     // 原始 sRGB 纹理
uniform sampler2D uProcLinTex;  // 处理后 Linear RGB 纹理
uniform sampler2D uMaskTex;     // 羽化后蒙版（R 通道 0~1）
uniform int uUseMask;
uniform int uInvertMask;
uniform int uFlipY;

vec3 linearToSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

void main() {
  vec2 uv = uFlipY == 1 ? vec2(vUv.x, 1.0 - vUv.y) : vUv;
  vec4 orig = texture(uOrigTex, uv);
  vec4 procLin = texture(uProcLinTex, uv);
  vec3 procSrgb = linearToSrgb(procLin.rgb);

  // 极轻微三角分布抖动 (±0.5/255)，消除暗部拉亮后的 8-bit 阶梯色带
  float d1 = hash12(gl_FragCoord.xy);
  float d2 = hash12(gl_FragCoord.xy + 17.3);
  float dither = (d1 + d2 - 1.0) / 255.0;
  procSrgb = clamp(procSrgb + dither, 0.0, 1.0);

  vec3 finalRgb = procSrgb;
  if (uUseMask == 1) {
    float m = texture(uMaskTex, uv).r;
    if (uInvertMask == 1) m = 1.0 - m;
    finalRgb = mix(orig.rgb, procSrgb, clamp(m, 0.0, 1.0));
  }
  fragColor = vec4(finalRgb, orig.a);
}
`;

  /* 14. 交互显示 Pass：支持 2D 卷帘对比、仅结果、仅原图、以及高光过曝/死黑斑马纹警示 */
  var FS_DISPLAY_VIEW = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uOrigTex;   // sRGB 原图
uniform sampler2D uOutTex;    // sRGB 处理结果
uniform int uMode;            // 0=仅结果, 1=仅原图, 2=卷帘对比
uniform float uSplitX;        // 0 ~ 1 卷帘分割线（图像 UV 坐标）
uniform int uShowClipping;    // 1=叠加高光红/死黑蓝警示

void main() {
  vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
  vec4 orig = texture(uOrigTex, uv);
  vec4 res  = texture(uOutTex, uv);
  vec4 col;
  if (uMode == 1) {
    col = orig;
  } else if (uMode == 2) {
    col = uv.x < uSplitX ? orig : res;
  } else {
    col = res;
  }

  if (uShowClipping == 1) {
    float mx = max(col.r, max(col.g, col.b));
    float luma = dot(col.rgb, vec3(0.299, 0.587, 0.114));
    float stripe = step(0.5, fract((gl_FragCoord.x + gl_FragCoord.y) * 0.12));
    if (mx > 0.985 && stripe > 0.5) {
      col.rgb = mix(col.rgb, vec3(1.0, 0.18, 0.18), 0.72); // 高光溢出警示红
    } else if (luma < 0.025 && stripe > 0.5) {
      col.rgb = mix(col.rgb, vec3(0.18, 0.52, 1.0), 0.65); // 死黑无细节警示蓝
    }
  }
  fragColor = col;
}
`;

  /* 15. 360° 等距柱状球面交互预览（直接在 WebGL2 中把全景图映射为沉浸球面，支持卷帘对比） */
  var FS_SPHERE_360 = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uOrigTex;
uniform sampler2D uOutTex;
uniform float uYaw;      // 水平旋转弧度
uniform float uPitch;    // 俯仰弧度
uniform float uFov;      // 垂直视场角弧度（如 1.35）
uniform float uAspect;   // 画布宽高比
uniform int uCompare;    // 0=仅结果, 1=仅原图, 2=左右卷帘对比
uniform float uSplitX;   // 屏幕 0~1

const float PI = 3.14159265359;

void main() {
  // 屏幕归一化 [-1, 1]
  vec2 ndc = vUv * 2.0 - 1.0;
  float tanHalf = tan(uFov * 0.5);
  vec3 dir = normalize(vec3(ndc.x * tanHalf * uAspect, ndc.y * tanHalf, 1.0));

  // 绕 X 轴 Pitch 旋转
  float cp = cos(uPitch), sp = sin(uPitch);
  vec3 d1 = vec3(dir.x, dir.y * cp - dir.z * sp, dir.y * sp + dir.z * cp);
  // 绕 Y 轴 Yaw 旋转
  float cy = cos(uYaw), sy = sin(uYaw);
  vec3 d2 = vec3(d1.x * cy + d1.z * sy, d1.y, -d1.x * sy + d1.z * cy);

  float lon = atan(d2.x, d2.z);           // [-PI, PI]
  float lat = asin(clamp(d2.y, -1.0, 1.0)); // [-PI/2, PI/2]
  vec2 eqUv = vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);

  vec4 orig = texture(uOrigTex, eqUv);
  vec4 res  = texture(uOutTex, eqUv);
  if (uCompare == 1) fragColor = orig;
  else if (uCompare == 2) fragColor = (vUv.x < uSplitX) ? orig : res;
  else fragColor = res;
}
`;

  return {
    VS_QUAD: VS_QUAD,
    FS_SRGB_TO_LINEAR: FS_SRGB_TO_LINEAR,
    FS_DENOISE_YCBCR: FS_DENOISE_YCBCR,
    FS_DARK_MIN_1D: FS_DARK_MIN_1D,
    FS_GUIDED_PREP: FS_GUIDED_PREP,
    FS_BOX_1D: FS_BOX_1D,
    FS_GUIDED_AB: FS_GUIDED_AB,
    FS_TONE_DEHAZE: FS_TONE_DEHAZE,
    FS_RL_RATIO: FS_RL_RATIO,
    FS_RL_UPDATE: FS_RL_UPDATE,
    FS_SHARPEN_CAS: FS_SHARPEN_CAS,
    FS_ATROUS_DENOISE: FS_ATROUS_DENOISE,
    FS_COLOR_GRADE: FS_COLOR_GRADE,
    FS_MASK_FEATHER_1D: FS_MASK_FEATHER_1D,
    FS_COMPOSITE_OUT: FS_COMPOSITE_OUT,
    FS_DISPLAY_VIEW: FS_DISPLAY_VIEW,
    FS_SPHERE_360: FS_SPHERE_360
  };
}));
