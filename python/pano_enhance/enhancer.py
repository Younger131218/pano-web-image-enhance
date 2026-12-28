"""施工全景影像零幻觉复原引擎（Python 1:1 对齐 Git 基线 47e5387 自然模式）

依赖极简：仅需 `onnxruntime`（或 `onnxruntime-gpu`）+ `numpy` + `opencv-python-headless`，
完全不需要安装 PyTorch！默认加载仓库内 `demo/models/hvi_cidnet_lolv2_web.onnx` (4.03 MB)。

6 步端到端零幻觉复原管线（与 Web 端 47e5387 完全一致）：
  1. 面积积分降采样（cv2.INTER_AREA）至推理分辨率（默认 640×320），消除周期纹理相位漂移；
  2. 暗部 4:2:0 色度预清洗（仅针对 Y<0.15 暗像素），根除视频抽帧暗部紫绿彩斑；
  3. 单次全图 360° 水平循环填充 HVI-CIDNet ONNX 推理，零分块接缝、零经度接缝；
  4. 引导滤波系数计算（r=5, eps=0.0028）+ 空间平滑高光遮罩（r=4 × 2 pass）；
  5. 分条带流式全分辨率融合（低峰值内存，5.7K/72MP 均可稳健运行）：
     SNR 门控 + 平滑高光保护 + Filmic 膝部滚降 + 暗部轻去饱和 + 暗调 Gamma + 双档自适应强度；
  6. 有限边缘补偿（仅 natural 模式且经过降采样时启用）：补回被削弱的原图同向强边缘（单通道 ≤ 3，跳过 ≥ 245 高光）。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import onnxruntime as ort

from .diagnose import detect_is360

# 默认自动定位仓库内的 4.03MB 离线 ONNX 模型，也支持环境变量 PANO_ENHANCE_MODEL_PATH 覆盖
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "PANO_ENHANCE_MODEL_PATH",
        str(_REPO_ROOT / "demo" / "models" / "hvi_cidnet_lolv2_web.onnx"),
    )
)


@dataclass
class EnhanceResult:
    """单次复原结果与性能/诊断元数据。"""

    image_rgb: np.ndarray        # H×W×3 uint8 RGB
    dark_mode: str               # 'natural' | 'bright'
    applied_strength: float      # 实际生效的混合强度 (0~1)
    infer_size: Tuple[int, int]  # (infer_w, infer_h)
    provider: str                # 实际命中的 ORT 执行后端
    infer_ms: float              # 纯 ONNX 推理耗时 (ms)
    total_ms: float              # 端到端总耗时 (ms)


def _box_filter_1ch(arr: np.ndarray, radius: int, is360: bool) -> np.ndarray:
    """支持 360° 水平环绕 + 垂直边界复制的精确盒式均值滤波。"""
    if radius <= 0:
        return arr.copy()
    k = 2 * radius + 1
    if is360:
        # 水平循环填充 + 垂直边界复制，严格等价于 JS 版 boxFilter1Ch
        pad_x = cv2.copyMakeBorder(arr, 0, 0, radius, radius, cv2.BORDER_WRAP)
        pad_xy = cv2.copyMakeBorder(pad_x, radius, radius, 0, 0, cv2.BORDER_REPLICATE)
        out = cv2.boxFilter(pad_xy, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REPLICATE)
        return out[radius:-radius, radius:-radius]
    return cv2.boxFilter(arr, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REPLICATE)


def _pre_scrub_dark_chroma(rgb_f32: np.ndarray, is360: bool) -> np.ndarray:
    """暗部 4:2:0 色度预清洗（BT.601 YCbCr，仅作用于 Y < 0.15 暗区）。"""
    r, g, b = rgb_f32[:, :, 0], rgb_f32[:, :, 1], rgb_f32[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    cb_sm = _box_filter_1ch(_box_filter_1ch(cb, 3, is360), 3, is360)
    cr_sm = _box_filter_1ch(_box_filter_1ch(cr, 3, is360), 3, is360)

    w_sm = np.clip((0.15 - y) / 0.10, 0.0, 1.0)
    w_nt = np.clip((0.055 - y) / 0.04, 0.0, 0.72)

    cb_out = (cb * (1.0 - w_sm) + cb_sm * w_sm) * (1.0 - w_nt)
    cr_out = (cr * (1.0 - w_sm) + cr_sm * w_sm) * (1.0 - w_nt)

    out = np.empty_like(rgb_f32)
    out[:, :, 0] = np.clip(y + 1.402 * cr_out, 0.0, 1.0)
    out[:, :, 1] = np.clip(y - 0.344136 * cb_out - 0.714136 * cr_out, 0.0, 1.0)
    out[:, :, 2] = np.clip(y + 1.772 * cb_out, 0.0, 1.0)
    return out


def _compute_auto_strength(small_raw: np.ndarray, is360: bool, dark_mode: str) -> float:
    """亮度自适应混合强度（完全对齐 47e5387 双档曲线）。"""
    ih = small_raw.shape[0]
    y_cut = int(ih * 0.72) if is360 else ih
    roi = small_raw[: max(1, y_cut)]
    roi_y = (0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]) * 255.0
    roi_mean = float(roi_y.mean())

    if dark_mode == "bright":
        if roi_mean <= 55.0:
            return 1.0
        if roi_mean >= 120.0:
            return 0.18
        return 1.0 - ((roi_mean - 55.0) / 65.0) * 0.82

    # natural 自然微提亮（客户已认可的 47e5387 默认基线曲线）
    if roi_mean <= 10.0:
        return 0.30
    if roi_mean <= 22.0:
        return 0.30 + ((roi_mean - 10.0) / 12.0) * 0.18
    if roi_mean <= 55.0:
        return 0.48 + ((roi_mean - 22.0) / 33.0) * 0.24
    if roi_mean >= 120.0:
        return 0.18
    return 0.72 - ((roi_mean - 55.0) / 65.0) * 0.54


def _remap_low_strip(
    low_padded: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> np.ndarray:
    """用 OpenCV C++/SIMD cv2.remap 高速双线性采样低分辨率数组（较纯 NumPy 索引提速 ~20x）。"""
    return cv2.remap(
        low_padded,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _restore_edges(src_u8: np.ndarray, dst_u8: np.ndarray, is360: bool, strength: float) -> None:
    """有限边缘补偿（1:1 向量化复现 47e5387 的 restoreEdges，原地修改 dst_u8）。

    每条水平/垂直边只计算一次：仅补回原图本来存在(>8)、增强后同向被削弱的梯度，
    单像素每通道改变量严格限幅 [-3, +3]，并跳过峰值 >= 245 的高光像素。
    """
    if not (strength > 0.0):
        return
    h, w = src_u8.shape[:2]
    gain = min(0.16, strength * 0.45)

    src_y = (
        0.2126 * src_u8[:, :, 0].astype(np.float32)
        + 0.7152 * src_u8[:, :, 1].astype(np.float32)
        + 0.0722 * src_u8[:, :, 2].astype(np.float32)
    )
    dst_y = (
        0.2126 * dst_u8[:, :, 0].astype(np.float32)
        + 0.7152 * dst_u8[:, :, 1].astype(np.float32)
        + 0.0722 * dst_u8[:, :, 2].astype(np.float32)
    )

    acc = np.zeros((h, w), dtype=np.float32)

    def edge_corr(s_diff: np.ndarray, d_diff: np.ndarray) -> np.ndarray:
        mag = np.abs(s_diff)
        sign = np.where(s_diff > 0.0, 1.0, -1.0).astype(np.float32)
        actual = sign * d_diff
        valid = (mag > 8.0) & (actual >= 0.0) & (actual < mag)
        corr = np.zeros_like(s_diff, dtype=np.float32)
        if np.any(valid):
            m = mag[valid]
            a = actual[valid]
            corr[valid] = sign[valid] * np.minimum(12.0, m - a) * np.minimum(1.0, (m - 8.0) / 8.0)
        return corr

    # 水平相邻边 (x, x+1)，360° 模式下包含 (w-1, 0) 经度接缝边
    if is360:
        dx = edge_corr(src_y - np.roll(src_y, -1, axis=1), dst_y - np.roll(dst_y, -1, axis=1))
        acc += dx
        acc -= np.roll(dx, 1, axis=1)
    elif w > 1:
        dx = edge_corr(src_y[:, :-1] - src_y[:, 1:], dst_y[:, :-1] - dst_y[:, 1:])
        acc[:, :-1] += dx
        acc[:, 1:] -= dx

    # 垂直相邻边 (y, y+1)
    if h > 1:
        dy = edge_corr(src_y[:-1, :] - src_y[1:, :], dst_y[:-1, :] - dst_y[1:, :])
        acc[:-1, :] += dy
        acc[1:, :] -= dy

    # JS Math.round 等价（正负半值向 +∞ 舍入：floor(x + 0.5)）
    delta = np.floor(gain * acc + 0.5).astype(np.int16)
    peak = dst_u8.max(axis=2).astype(np.int16)
    valley = dst_u8.min(axis=2).astype(np.int16)
    active = (delta != 0) & (peak < 245)
    if np.any(active):
        d = delta[active]
        lo = np.maximum(-3, -valley[active])
        hi = np.minimum(3, 245 - peak[active])
        d = np.clip(d, lo, hi)
        dst_u8[active] = (dst_u8[active].astype(np.int16) + d[:, None]).astype(np.uint8)


def copy_jpeg_app1_metadata(src_jpeg_bytes: bytes, dst_jpeg_bytes: bytes) -> bytes:
    """将原 JPEG 的 APP1 段（EXIF / GPS / GPano XMP 全景标签）无损拼接回输出 JPEG。"""
    if len(src_jpeg_bytes) < 4 or src_jpeg_bytes[:2] != b"\xff\xd8":
        return dst_jpeg_bytes
    if len(dst_jpeg_bytes) < 4 or dst_jpeg_bytes[:2] != b"\xff\xd8":
        return dst_jpeg_bytes

    # 提取原图所有 APP1 (0xFFE1) 段
    app1_segments: List[bytes] = []
    pos = 2
    n = len(src_jpeg_bytes)
    while pos + 4 <= n and src_jpeg_bytes[pos] == 0xFF:
        marker = src_jpeg_bytes[pos + 1]
        if marker == 0xDA or marker == 0xD9:  # SOS / EOI
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            pos += 2
            continue
        seg_len = int.from_bytes(src_jpeg_bytes[pos + 2 : pos + 4], "big")
        if seg_len < 2 or pos + 2 + seg_len > n:
            break
        if marker == 0xE1:
            app1_segments.append(src_jpeg_bytes[pos : pos + 2 + seg_len])
        pos += 2 + seg_len

    if not app1_segments:
        return dst_jpeg_bytes

    # 插到目标 JPEG 的 SOI (+ 可选 APP0 JFIF) 之后
    insert_at = 2
    if len(dst_jpeg_bytes) >= 6 and dst_jpeg_bytes[2:4] == b"\xff\xe0":
        app0_len = int.from_bytes(dst_jpeg_bytes[4:6], "big")
        if 2 + 2 + app0_len <= len(dst_jpeg_bytes):
            insert_at = 4 + app0_len

    return dst_jpeg_bytes[:insert_at] + b"".join(app1_segments) + dst_jpeg_bytes[insert_at:]


class PanoEnhancer:
    """施工全景影像纯 Python ONNX 复原引擎（建议全局单例复用，避免反复加载模型）。

    Args:
        model_path: ONNX 模型路径，默认读取 `demo/models/hvi_cidnet_lolv2_web.onnx`
                    或环境变量 `PANO_ENHANCE_MODEL_PATH`。
        device: 执行后端选择：
                - 'auto'（默认）：优先 CUDA GPU -> DirectML -> CPU 自动回退
                - 'cuda'：强制 NVIDIA CUDA GPU（需安装 onnxruntime-gpu）
                - 'cpu'：强制纯 CPU（多线程并行）
        cpu_threads: CPU 推理线程数（None 表示交由 onnxruntime 自动调度）。
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        *,
        device: str = "auto",
        cpu_threads: Optional[int] = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"未找到 ONNX 模型文件: {self.model_path}\n"
                f"请确认仓库内 demo/models/hvi_cidnet_lolv2_web.onnx 存在，或通过 model_path / PANO_ENHANCE_MODEL_PATH 指定路径。"
            )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cpu_threads is not None and cpu_threads > 0:
            sess_opts.intra_op_num_threads = int(cpu_threads)

        providers = self._resolve_providers(device)
        self.session = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def _resolve_providers(device: str) -> Sequence[str]:
        avail = set(ort.get_available_providers())
        dev = (device or "auto").lower()
        if dev == "cpu":
            return ["CPUExecutionProvider"]
        if dev == "cuda":
            if "CUDAExecutionProvider" not in avail:
                raise RuntimeError(
                    f"已指定 device='cuda'，但当前 onnxruntime 不可用 CUDAExecutionProvider（可用：{sorted(avail)}）。"
                    f"请卸载 onnxruntime 并安装 onnxruntime-gpu。"
                )
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        # auto: 优先 GPU，无 GPU 无缝回退 CPU
        ordered = []
        for ep in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"):
            if ep in avail:
                ordered.append(ep)
        return ordered or ["CPUExecutionProvider"]

    def enhance_rgb(
        self,
        rgb_u8: np.ndarray,
        *,
        is360: Optional[bool] = None,
        dark_mode: str = "natural",
        strength: Union[str, float] = "auto",
        infer_width: int = 640,
        strip_height: int = 512,
    ) -> EnhanceResult:
        """对单张 RGB uint8 影像执行 1:1 复原。

        Args:
            rgb_u8: shape=(H, W, 3) 的 uint8 RGB 数组。
            is360: 是否 360° 全景（None 时按 2:1 宽高比自动识别）。
            dark_mode: 'natural'（默认·用户已认可的 47e5387 自然微提亮基线）或 'bright'（暗部细节强复原）。
            strength: 'auto'（自适应）或 0.0~1.0 手动强度。
            infer_width: 神经网络推理宽度（默认 640，与 47e5387 精确复现口径一致；可设 512 提速）。
            strip_height: 全分辨率流式融合条带行数（默认 512，防止 5.7K/72MP 峰值内存过高）。
        """
        t0 = time.perf_counter()
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3:
            raise ValueError("rgb_u8 must be HxWx3 uint8 RGB array")
        src_u8 = np.ascontiguousarray(rgb_u8[:, :, :3], dtype=np.uint8)
        H, W = int(src_u8.shape[0]), int(src_u8.shape[1])
        pano = bool(is360) if is360 is not None else detect_is360(W, H)
        mode = "bright" if dark_mode == "bright" else "natural"

        # 1. 计算 8 倍数推理尺寸 + 面积积分降采样 (47e5387 关键改进)
        iw = max(64, int(round(min(W, int(infer_width)) / 8.0) * 8))
        ih = max(64, int(round((H * (iw / float(W))) / 8.0) * 8))
        if W >= iw and H >= ih and (W > iw or H > ih):
            small_raw = cv2.resize(src_u8, (iw, ih), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        else:
            small_raw = cv2.resize(src_u8, (iw, ih), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0

        # 2. 双档亮度自适应强度
        if strength == "auto":
            applied_str = _compute_auto_strength(small_raw, pano, mode)
        else:
            applied_str = float(np.clip(float(strength), 0.0, 1.0))

        # 3. 暗部 4:2:0 色度预清洗 + 360° 水平循环填充推理
        small_clean = _pre_scrub_dark_chroma(small_raw, pano)
        pad_x = 16 if pano else 0
        if pad_x > 0:
            inp_hwc = np.pad(small_clean, ((0, 0), (pad_x, pad_x), (0, 0)), mode="wrap")
        else:
            inp_hwc = small_clean
        chw = np.ascontiguousarray(np.transpose(inp_hwc, (2, 0, 1))[None, :, :, :], dtype=np.float32)

        t_inf0 = time.perf_counter()
        out_chw = self.session.run([self.output_name], {self.input_name: chw})[0]
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        # 裁掉水平填充并转回 HWC [0, 1]
        if pad_x > 0:
            out_chw = out_chw[0, :, :, pad_x : pad_x + iw]
        else:
            out_chw = out_chw[0]
        enh_low = np.clip(np.transpose(out_chw, (1, 2, 0)), 0.0, 1.0).astype(np.float32)

        # 4. 低分辨率引导滤波线性系数 a, b (r=5, eps=0.0028) + 空间平滑高光遮罩 (r=4 × 2)
        r_gf = 5
        eps_gf = 0.0028
        a_low = np.empty((ih, iw, 3), dtype=np.float32)
        b_low = np.empty((ih, iw, 3), dtype=np.float32)
        for c in range(3):
            ic = small_clean[:, :, c]
            pc = enh_low[:, :, c]
            m_i = _box_filter_1ch(ic, r_gf, pano)
            m_p = _box_filter_1ch(pc, r_gf, pano)
            m_ii = _box_filter_1ch(ic * ic, r_gf, pano)
            m_ip = _box_filter_1ch(ic * pc, r_gf, pano)
            var_i = np.maximum(0.0, m_ii - m_i * m_i)
            cov = m_ip - m_i * m_p
            a_c = cov / (var_i + eps_gf)
            b_c = m_p - a_c * m_i
            a_low[:, :, c] = _box_filter_1ch(a_c, r_gf, pano)
            b_low[:, :, c] = _box_filter_1ch(b_c, r_gf, pano)

        orig_y_low = 0.299 * small_raw[:, :, 0] + 0.587 * small_raw[:, :, 1] + 0.114 * small_raw[:, :, 2]
        hi_smooth_low = _box_filter_1ch(_box_filter_1ch(orig_y_low, 4, pano), 4, pano)

        # 5. 分条带全分辨率流式融合（OpenCV C++ cv2.remap + 1px 水平循环填充，兼顾 360° 无缝与极速低内存）
        if pano:
            enh_pad = cv2.copyMakeBorder(enh_low, 0, 0, 1, 1, cv2.BORDER_WRAP)
            a_pad = cv2.copyMakeBorder(a_low, 0, 0, 1, 1, cv2.BORDER_WRAP)
            b_pad = cv2.copyMakeBorder(b_low, 0, 0, 1, 1, cv2.BORDER_WRAP)
            hi_pad = cv2.copyMakeBorder(hi_smooth_low, 0, 0, 1, 1, cv2.BORDER_WRAP)
            fx_1d = np.mod((np.arange(W, dtype=np.float32) + 0.5) * (iw / float(W)) - 0.5, float(iw)) + 1.0
        else:
            enh_pad, a_pad, b_pad, hi_pad = enh_low, a_low, b_low, hi_smooth_low
            fx_1d = np.clip((np.arange(W, dtype=np.float32) + 0.5) * (iw / float(W)) - 0.5, 0.0, float(iw - 1))

        out_u8 = np.empty((H, W, 3), dtype=np.uint8)
        knee = 0.88
        span = 1.0 - knee
        shadow_pow = 1.13 if mode == "natural" else 1.07
        sy_scale = ih / float(H)

        # 预计算 4096 级阴影 Gamma LUT（替代全分辨率逐像素 np.power，提速 ~10x，误差 < 1e-4）
        lut_n = 4096
        lut_x = np.linspace(0.0, 0.5, lut_n, dtype=np.float32)
        shadow_lut = (0.5 * np.power(lut_x / 0.5, shadow_pow)).astype(np.float32)
        lut_scale = np.float32((lut_n - 1) / 0.5)

        for y_start in range(0, H, strip_height):
            y_end = min(H, y_start + strip_height)
            sh_cur = y_end - y_start
            fy_1d = np.clip(
                (np.arange(y_start, y_end, dtype=np.float32) + 0.5) * sy_scale - 0.5,
                0.0,
                float(ih - 1),
            )
            map_x = np.broadcast_to(fx_1d[None, :], (sh_cur, W))
            map_y = np.broadcast_to(fy_1d[:, None], (sh_cur, W))

            o_rgb = src_u8[y_start:y_end].astype(np.float32) * np.float32(1.0 / 255.0)
            o_y = 0.299 * o_rgb[:, :, 0] + 0.587 * o_rgb[:, :, 1] + 0.114 * o_rgb[:, :, 2]

            s_rgb = _remap_low_strip(enh_pad, map_x, map_y)
            a_rgb = _remap_low_strip(a_pad, map_x, map_y)
            b_rgb = _remap_low_strip(b_pad, map_x, map_y)
            g_rgb = np.clip(a_rgb * o_rgb + b_rgb, 0.0, 1.0)

            gw = np.clip((o_y - 0.08) * np.float32(1.0 / 0.16), 0.0, 1.0)[:, :, None]
            e_rgb = s_rgb * (1.0 - gw) + g_rgb * gw

            hi_sm = _remap_low_strip(hi_pad, map_x, map_y)
            h_val = np.maximum(hi_sm, o_y * np.float32(0.85))
            ht = np.clip((h_val - 0.28) * np.float32(1.0 / 0.44), 0.0, 1.0)
            h_blend = (ht * ht * (3.0 - 2.0 * ht) * np.float32(0.80))[:, :, None]
            rgb = e_rgb * (1.0 - h_blend) + o_rgb * h_blend

            # Filmic 高光膝部软滚降
            mx = rgb.max(axis=2)
            over_mask = mx > knee
            if np.any(over_mask):
                mx_ov = mx[over_mask]
                over = mx_ov - knee
                comp = knee + span * (over / (over + span))
                rgb[over_mask] *= (comp / mx_ov)[:, None]

            # 极暗像素轻度去饱和（抑制残余彩噪）
            dark_mask = o_y < 0.055
            if np.any(dark_mask):
                dm = np.clip(((0.055 - o_y[dark_mask]) / 0.04) * 0.5, 0.0, 0.5)[:, None]
                d_rgb = rgb[dark_mask]
                y_out = (0.299 * d_rgb[:, 0] + 0.587 * d_rgb[:, 1] + 0.114 * d_rgb[:, 2])[:, None]
                rgb[dark_mask] = d_rgb * (1.0 - dm) + y_out * dm

            # 暗部扎实 Gamma（LUT 查表，零精度损失、极速）
            low_val = rgb < 0.5
            if np.any(low_val):
                idx_lut = np.clip((rgb[low_val] * lut_scale + 0.5).astype(np.int32), 0, lut_n - 1)
                rgb[low_val] = shadow_lut[idx_lut]

            # 强度混合
            if applied_str < 0.999:
                rgb = o_rgb + (rgb - o_rgb) * np.float32(applied_str)

            out_u8[y_start:y_end] = np.clip(np.floor(rgb * 255.0 + 0.5), 0, 255).astype(np.uint8)

        # 6. 自然模式有限边缘补偿（47e5387 关键改进）
        if mode == "natural" and W >= iw and H >= ih and (W > iw or H > ih):
            _restore_edges(src_u8, out_u8, pano, applied_str)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return EnhanceResult(
            image_rgb=out_u8,
            dark_mode=mode,
            applied_strength=round(applied_str, 2),
            infer_size=(iw, ih),
            provider=self.active_provider,
            infer_ms=round(infer_ms, 1),
            total_ms=round(total_ms, 1),
        )

    def enhance_bgr(self, bgr_u8: np.ndarray, **kwargs) -> EnhanceResult:
        """便捷方法：直接输入 OpenCV BGR 图像（返回结果的 image_rgb 为 RGB，可用 cv2.cvtColor 转回 BGR）。"""
        rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
        return self.enhance_rgb(rgb, **kwargs)

    def enhance_file(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        *,
        jpeg_quality: int = 93,
        preserve_metadata: bool = True,
        **kwargs,
    ) -> EnhanceResult:
        """端到端文件处理（支持中文路径，默认保留原图 JPEG EXIF / GPS / GPano XMP 标签）。"""
        in_p = Path(input_path)
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        raw_bytes = in_p.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"无法解码图像文件: {in_p}")

        res = self.enhance_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), **kwargs)
        out_bgr = cv2.cvtColor(res.image_rgb, cv2.COLOR_RGB2BGR)

        ext = out_p.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            ok, enc = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok:
                raise RuntimeError(f"JPEG 编码失败: {out_p}")
            out_bytes = enc.tobytes()
            if preserve_metadata:
                out_bytes = copy_jpeg_app1_metadata(raw_bytes, out_bytes)
            out_p.write_bytes(out_bytes)
        else:
            ok, enc = cv2.imencode(ext or ".png", out_bgr)
            if not ok:
                raise RuntimeError(f"图像编码失败: {out_p}")
            out_p.write_bytes(enc.tobytes())
        return res
