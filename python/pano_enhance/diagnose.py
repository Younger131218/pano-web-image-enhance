"""360° 施工全景影像物理画质诊断与四档分流决策模块

1:1 对齐 Git 基线 `47e5387` (`demo/js/auto-diagnose.js`)：
  1. 360° 球面积加权 cos(lat) + 自动排除底部 28% 安全帽/发光平板天底干扰；
  2. 每格采用固定种子 LCG (0x243f6a88) 确定性采样，避免与脚手架/格栅周期条纹产生采样相位跳变；
  3. 输出曝光指标 (meanLuma / P5~P98 / dark25 / overexp / entropy)、雾度、色偏、
     清晰度与 360° 侧带运动拖影比 (smearRatio / blurScore)；
  4. 四档业务分流：reject / ai_blur_artifact / enhance_strong / skip。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "rejectScore": 1.5,         # IQA 低于此值且物理无信号直接拦截废帧（禁送 AI）
    "aiScore": 2.0,             # 上游 AI 原阈值
    "highScore": 2.8,           # 高分优图线
    "deadBlackP90": 20.0,       # 有效场景 P90 < 20 视为死黑无信息
    "deadBlackEntropy": 2.2,    # 有效场景信息熵 < 2.2 视为无可视化结构
    "deadBlackRatio": 0.72,     # 有效场景灰度 < 10 占比 > 72%
    "overexpRejectRatio": 0.40, # 全泛白过曝占比 > 40%
    "missedDarkLuma": 45.0,     # 高分但有效亮度 < 45，判定为 IQA 漏判暗图
    "nadirExclude": 0.28,       # 360° 全景默认忽略底部 28%（安全帽 + 发光平板 / 车顶）
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def detect_is360(width: int, height: int) -> bool:
    """判断是否为 2:1 等距柱状 360° 全景图。"""
    if width <= 0 or height <= 0:
        return False
    ratio = width / float(height)
    return 1.94 <= ratio <= 2.06 and width >= 1024


def analyze_image(
    rgb_u8: np.ndarray,
    *,
    is360: Optional[bool] = None,
    nadir_exclude: Optional[float] = None,
) -> Dict[str, Any]:
    """对 RGB uint8 图像执行毫秒级物理画质统计分析（与 JS 版 47e5387 逐格采样一致）。

    Args:
        rgb_u8: shape=(H, W, 3) 或 (H, W, 4) 的 RGB/RGBA uint8 数组（注意：若用 cv2.imread 请先转 RGB）。
        is360: 是否按 360° 2:1 全景加权并排除天底；None 时自动根据宽高比判断。
        nadir_exclude: 底部天底排除比例（默认 0.28）。
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3:
        raise ValueError("rgb_u8 must be HxWx3 or HxWx4 uint8 RGB array")

    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    pano = bool(is360) if is360 is not None else detect_is360(w, h)
    nadir_ratio = (
        (DEFAULT_THRESHOLDS["nadirExclude"] if nadir_exclude is None else float(nadir_exclude))
        if pano
        else 0.0
    )

    step_x = max(1, w // 256)
    step_y = max(1, h // 128)
    y_max = max(1, int(math.floor(h * (1.0 - nadir_ratio))))
    y_top_blur = int(math.floor(h * 0.14)) if pano else 0

    n_cols = (w + step_x - 1) // step_x
    last_y = [0] * n_cols
    seed = 0x243F6A88

    def next_offset(size: int) -> int:
        nonlocal seed
        if size <= 1:
            return 0
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return int(seed * size // 4294967296)

    hist = np.zeros(256, dtype=np.float64)
    total_w = 0.0
    sum_l = 0.0
    sum_l2 = 0.0
    near_black_w = 0.0
    dark25_w = 0.0
    overexp_w = 0.0
    dark_ch_sum = 0.0

    wb_r6 = 0.0
    wb_g6 = 0.0
    wb_b6 = 0.0
    wb_w = 0.0

    grad_sum = 0.0
    grad_count = 0
    gx_sum = 0.0
    gy_sum = 0.0
    gxy_count = 0
    side_gx_sum = 0.0
    side_gy_sum = 0.0
    side_count = 0

    # 为避免 Python 内层反复索引 numpy 标量开销，先抽成紧凑网格坐标再批量取像素
    top_vals = list(range(0, y_max, step_y))
    left_vals = list(range(0, w, step_x))
    n_rows = len(top_vals)
    xs = np.empty((n_rows, n_cols), dtype=np.int32)
    ys = np.empty((n_rows, n_cols), dtype=np.int32)
    for ri, top in enumerate(top_vals):
        size_y = min(step_y, y_max - top)
        for ci, left in enumerate(left_vals):
            size_x = min(step_x, w - left)
            xs[ri, ci] = left + next_offset(size_x)
            ys[ri, ci] = top + next_offset(size_y)

    # 一次性向量化提取网格采样 RGB，再按行计算（确保与 JS 逐格逻辑一致且毫秒级完成）
    pix = rgb_u8[ys, xs, :3].astype(np.float64)  # (n_rows, n_cols, 3)
    luma_grid = 0.2126 * pix[:, :, 0] + 0.7152 * pix[:, :, 1] + 0.0722 * pix[:, :, 2]

    for ri, top in enumerate(top_vals):
        prev_x = -1
        for ci in range(n_cols):
            x = int(xs[ri, ci])
            y = int(ys[ri, ci])
            up_y = last_y[ci]
            last_y[ci] = y

            lat_w = max(0.08, math.cos(((y + 0.5) / h - 0.5) * math.pi)) if pano else 1.0
            r = float(pix[ri, ci, 0])
            g = float(pix[ri, ci, 1])
            b = float(pix[ri, ci, 2])
            l = float(luma_grid[ri, ci])
            li = 255 if l > 255 else (0 if l < 0 else int(l + 0.5))

            hist[li] += lat_w
            total_w += lat_w
            sum_l += l * lat_w
            sum_l2 += l * l * lat_w

            if l < 10.0:
                near_black_w += lat_w
            if l < 25.0:
                dark25_w += lat_w
            if l > 245.0:
                overexp_w += lat_w

            min_c = min(r, g, b)
            max_c = max(r, g, b)
            dark_ch_sum += min_c * lat_w

            sat = (max_c - min_c) / max_c if max_c > 1.0 else 0.0
            if 18.0 <= l <= 238.0 and sat < 0.42:
                rn, gn, bn = r / 255.0, g / 255.0, b / 255.0
                wb_r6 += (rn ** 6) * lat_w
                wb_g6 += (gn ** 6) * lat_w
                wb_b6 += (bn ** 6) * lat_w
                wb_w += lat_w

            if prev_x >= 0:
                pr, pg, pb = rgb_u8[y, prev_x, 0], rgb_u8[y, prev_x, 1], rgb_u8[y, prev_x, 2]
                prev_l = 0.2126 * float(pr) + 0.7152 * float(pg) + 0.0722 * float(pb)
                dx_l = abs(l - prev_l)
                grad_sum += dx_l
                grad_count += 1
                if y >= y_top_blur and top >= step_y:
                    ur, ug, ub = rgb_u8[up_y, x, 0], rgb_u8[up_y, x, 1], rgb_u8[up_y, x, 2]
                    u_l = 0.2126 * float(ur) + 0.7152 * float(ug) + 0.0722 * float(ub)
                    dy_l = abs(l - u_l)
                    gx_sum += dx_l
                    gy_sum += dy_l
                    gxy_count += 1
                    xn = x / float(w)
                    if pano and ((0.08 < xn < 0.32) or (0.68 < xn < 0.92)):
                        side_gx_sum += dx_l
                        side_gy_sum += dy_l
                        side_count += 1
            prev_x = x

    if total_w <= 0.0:
        total_w = 1.0

    mean_luma = sum_l / total_w
    std_luma = math.sqrt(max(0.0, sum_l2 / total_w - mean_luma * mean_luma))
    near_black_ratio = near_black_w / total_w
    dark25_ratio = dark25_w / total_w
    overexp_ratio = overexp_w / total_w
    dark_channel_mean = dark_ch_sum / total_w

    cdf = np.cumsum(hist)

    def percentile(p: float) -> int:
        idx = int(np.searchsorted(cdf, p * total_w, side="left"))
        return min(255, max(0, idx))

    p5, p15, p50 = percentile(0.05), percentile(0.15), percentile(0.50)
    p90, p95, p98 = percentile(0.90), percentile(0.95), percentile(0.98)

    bins64 = hist.reshape(64, 4).sum(axis=1)
    nz = bins64[bins64 > 0]
    probs = nz / total_w
    entropy = float(-np.sum(probs * np.log2(probs)))

    wb_gains = [1.0, 1.0, 1.0]
    color_cast_score = 0.0
    if wb_w > total_w * 0.04:
        er = (wb_r6 / wb_w) ** (1.0 / 6.0)
        eg = (wb_g6 / wb_w) ** (1.0 / 6.0)
        eb = (wb_b6 / wb_w) ** (1.0 / 6.0)
        avg_e = (er + eg + eb) / 3.0
        if er > 0.03 and eg > 0.03 and eb > 0.03:
            g_r = _clamp(avg_e / er, 0.84, 1.20)
            g_g = _clamp(avg_e / eg, 0.88, 1.14)
            g_b = _clamp(avg_e / eb, 0.84, 1.20)
            wb_gains = [_lerp(1.0, g_r, 0.7), _lerp(1.0, g_g, 0.7), _lerp(1.0, g_b, 0.7)]
            color_cast_score = abs(g_r - 1.0) + abs(g_g - 1.0) + abs(g_b - 1.0)

    haze_index = _clamp(
        (p5 - 12.0) / 55.0 * 0.6 + _clamp((dark_channel_mean - 30.0) / 80.0, 0.0, 1.0) * 0.4,
        0.0,
        1.0,
    )

    avg_grad = grad_sum / grad_count if grad_count > 0 else 0.0
    rel_sharpness = avg_grad / (mean_luma + 12.0)
    gx_mean = gx_sum / gxy_count if gxy_count > 0 else 0.0
    gy_mean = gy_sum / gxy_count if gxy_count > 0 else 0.0
    motion_aniso = max(gy_mean / gx_mean, gx_mean / gy_mean) if (gx_mean > 0.2 and gy_mean > 0.2) else 1.0
    side_aniso = (
        max(side_gy_sum / side_gx_sum, side_gx_sum / side_gy_sum)
        if (side_count > 16 and side_gx_sum > 0.2 and side_gy_sum > 0.2)
        else motion_aniso
    )
    smear_ratio = round(max(motion_aniso, side_aniso), 2)
    blur_score = int(
        round(
            _clamp(
                _smoothstep(0.085, 0.028, rel_sharpness) * 65.0
                + _smoothstep(1.38, 2.05, smear_ratio) * 55.0,
                0.0,
                100.0,
            )
        )
    )

    return {
        "width": w,
        "height": h,
        "is360": pano,
        "nadirExcluded": nadir_ratio,
        "meanLuma": round(mean_luma, 3),
        "stdLuma": round(std_luma, 3),
        "p5": p5,
        "p15": p15,
        "p50": p50,
        "p90": p90,
        "p95": p95,
        "p98": p98,
        "dynamicRange": p95 - p5,
        "nearBlackRatio": round(near_black_ratio, 4),
        "dark25Ratio": round(dark25_ratio, 4),
        "overexpRatio": round(overexp_ratio, 4),
        "entropy": round(entropy, 4),
        "hazeIndex": round(haze_index, 4),
        "colorCastScore": round(color_cast_score, 4),
        "relSharpness": round(rel_sharpness, 5),
        "smearRatio": smear_ratio,
        "blurScore": blur_score,
        "wbGains": [round(x, 4) for x in wb_gains],
    }


def route(
    metrics: Dict[str, Any],
    *,
    iqa_score: Optional[float] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """IQA 评分 + 物理信号双因子四档分流决策器。

    Returns:
        dict containing:
          - action: 'reject' | 'ai_blur_artifact' | 'enhance_strong' | 'skip'
          - badge: 中文简短标签
          - reason: 中文决策原因
          - iqaScore: 传入的 IQA 分数或 None
          - metrics: 原始 metrics 字典
    """
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    score = float(iqa_score) if iqa_score is not None else None
    is_dead_black = (
        (metrics["p90"] < th["deadBlackP90"] and metrics["entropy"] < th["deadBlackEntropy"])
        or (metrics["nearBlackRatio"] > th["deadBlackRatio"] and metrics["p90"] < th["deadBlackP90"] + 4)
    )
    is_blown_white = metrics["overexpRatio"] > th["overexpRejectRatio"] and metrics["entropy"] < 2.4
    is_blur_or_smear = (
        not is_dead_black
        and not is_blown_white
        and metrics["meanLuma"] >= 22.0
        and (metrics["blurScore"] >= 58 or (metrics["smearRatio"] >= 1.72 and metrics["relSharpness"] < 0.085))
    )

    if is_dead_black or is_blown_white or (score is not None and score < th["rejectScore"] and metrics["p90"] < 28):
        action = "reject"
        badge = "极暗/过曝（建议跳过或微提亮 · 禁送AI）"
        reason = (
            f"有效区域大面积过曝泛白（>{round(metrics['overexpRatio'] * 100)}%），建议跳过或温和压高光"
            if is_blown_white
            else f"有效区域极暗（P90={metrics['p90']}，死黑={round(metrics['nearBlackRatio'] * 100)}%），禁送 AI 防幻觉；建议跳过或选用自然微提亮"
        )
    elif is_blur_or_smear:
        action = "ai_blur_artifact"
        badge = "建议送 AI（模糊 / 运动拖影拉花）"
        reason = (
            f"画面具备足够亮度锚点（亮度 {metrics['meanLuma']:.1f}），但检测到明显模糊/运动拖影"
            f"（拖影比 {metrics['smearRatio']}，模糊指数 {metrics['blurScore']}），适合调用 AI 去模糊与拉花修复"
        )
    elif score is not None and score >= th["highScore"] and metrics["meanLuma"] < th["missedDarkLuma"]:
        action = "enhance_strong"
        badge = "常规优化（IQA 漏判暗图兜底）"
        reason = (
            f"IQA 评分较高（{score:.2f}），但有效施工区实测偏暗（亮度 {metrics['meanLuma']:.1f}，"
            f"暗区 {round(metrics['dark25Ratio'] * 100)}%），已自动兜底启用零幻觉自然模式复原"
        )
    elif (score is not None and score >= th["highScore"] and metrics["meanLuma"] >= th["missedDarkLuma"]) or (
        score is None and metrics["meanLuma"] >= 65.0 and metrics["dark25Ratio"] < 0.25
    ):
        action = "skip"
        badge = "高分优图直通（无需优化）"
        reason = (
            f"原图评分与实测亮度、清晰度均达标（亮度 {metrics['meanLuma']:.1f}，"
            f"拖影比 {metrics['smearRatio']}），默认直通不改动"
        )
    else:
        action = "enhance_strong"
        badge = "常规优化（零幻觉自然模式）"
        reason = (
            f"结构清晰无拉花（P90={metrics['p90']}，拖影比 {metrics['smearRatio']}），"
            f"存在偏暗/大光比（亮度 {metrics['meanLuma']:.1f}），推荐启用自然模式零幻觉复原"
        )

    return {
        "action": action,
        "badge": badge,
        "reason": reason,
        "iqaScore": score,
        "metrics": metrics,
    }
