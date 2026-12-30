"""
360° 全景影像暗区物理复原模块（专为三维重建/空三 SfM 特征提取优化）
- 零幻觉纯物理光度复原，100% 保持原图 5760x2880 像素几何坐标不变
- 排除底部 28% 安全帽与顶部 15% 天花板干扰评估有效区域亮度
- 亮帧（luma >= luma_thresh）直接跳过，原样无损复制
- 暗帧采用：LAB 亮度通道自适应 Gamma + 死黑 Smoothstep 防阶跃 + 高光保护 + 360° 水平环绕无缝 CLAHE + 极暗帧色度去块
"""

import cv2
import numpy as np


def measure_roi_luma(bgr: np.ndarray) -> float:
    """计算 360° 全景有效区域（排除顶部 15% 与底部 28% 安全帽）的平均亮度 [0, 255]。"""
    small = cv2.resize(bgr, (480, 240), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray[36:173, :]))


def enhance_360_for_at(
    bgr: np.ndarray,
    luma_thresh: float = 68.0,
    target_luma: float = 84.0,
    wrap_pad: int = 256,
) -> tuple[np.ndarray, bool, float, float]:
    """
    对单张 2:1 等距柱状投影全景图执行暗区物理复原。

    返回:
        (out_bgr, was_enhanced, luma_before, luma_after)
    """
    luma_before = measure_roi_luma(bgr)
    if luma_before >= luma_thresh:
        return bgr, False, luma_before, luma_before

    # 1. 转 LAB，仅在 L 亮度通道做曲线提亮，避免偏色
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    Lf = L.astype(np.float32) / 255.0
    target = target_luma / 255.0
    cur = max(luma_before / 255.0, 0.05)
    gamma = float(np.clip(np.log(target) / np.log(cur), 0.38, 0.88))

    # 2. 死黑平滑保护（Smoothstep）：防止 JPEG 死黑区 (0..3/255) 被拉出硬阶跃伪边缘
    toe = np.clip((Lf - 0.008) / 0.032, 0.0, 1.0)
    toe = toe * toe * (3.0 - 2.0 * toe)

    L_pow = np.power(np.maximum(Lf, 1e-5), gamma)
    L_lift = Lf + toe * (L_pow - Lf)

    # 3. 高光保护：防止窗户/灯具过曝丢失特征
    hi = np.clip((Lf - 0.78) / 0.22, 0.0, 1.0)
    L_out = L_lift * (1.0 - 0.55 * hi) + Lf * (0.55 * hi)
    L_u8 = np.clip(L_out * 255.0, 0, 255).astype(np.uint8)

    # 4. 360° 水平循环填充无缝 CLAHE，消除 0°/360° 接缝
    pad = min(wrap_pad, L_u8.shape[1] // 4)
    L_pad = np.concatenate([L_u8[:, -pad:], L_u8, L_u8[:, :pad]], axis=1)
    clip = 2.4 if luma_before < 35.0 else 1.8
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(16, 8))
    L_clahe = clahe.apply(L_pad)[:, pad:-pad]

    w_clahe = 0.65 if luma_before < 35.0 else 0.52
    L_final = cv2.addWeighted(L_clahe, w_clahe, L_u8, 1.0 - w_clahe, 0)

    # 5. 极暗帧色度轻度柔化，抑制 JPEG 4:2:0 色块噪点
    if luma_before < 40.0:
        A = cv2.GaussianBlur(A, (5, 5), 0)
        B = cv2.GaussianBlur(B, (5, 5), 0)

    out_bgr = cv2.cvtColor(cv2.merge([L_final, A, B]), cv2.COLOR_LAB2BGR)
    luma_after = measure_roi_luma(out_bgr)
    return out_bgr, True, luma_before, luma_after
