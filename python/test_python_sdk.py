"""Python SDK 自动化回归与 47e5387 一致性验证测试。

运行方式：
  python python/test_python_sdk.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from pano_enhance import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    PanoEnhancer,
    analyze_image,
    copy_jpeg_app1_metadata,
    detect_is360,
    route,
)

passed = 0


def run_test(name: str, fn) -> None:
    global passed
    fn()
    passed += 1
    print(f"  [PASS] {name}")


def make_solid_pano(w: int, h: int, top_rgb, bot_rgb=None) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = top_rgb
    if bot_rgb is not None:
        img[int(h * 0.72) :, :] = bot_rgb
    return img


def make_rich_scene(w: int, h: int, base_luma: float, span: float) -> np.ndarray:
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    v = np.clip(np.round(base_luma + np.sin(x * 0.13) * np.cos(y * 0.11) * span), 0, 255).astype(np.uint8)
    return np.repeat(v[:, :, None], 3, axis=2)


def test_diagnose_and_routing() -> None:
    assert detect_is360(5760, 2880) is True
    assert detect_is360(4000, 3000) is False

    # 1. 天底排除 28%（底部纯白安全帽/平板不污染顶部暗区亮度）
    img = make_solid_pano(1024, 512, (20, 20, 20), (255, 255, 255))
    m = analyze_image(img, is360=True)
    assert abs(m["meanLuma"] - 20.0) < 0.5, f"expected ~20, got {m['meanLuma']}"

    # 2. 死黑拦截 reject
    dead = make_solid_pano(1024, 512, (5, 5, 5), (220, 200, 20))
    r_dead = route(analyze_image(dead, is360=True), iqa_score=1.05)
    assert r_dead["action"] == "reject", f"expected reject, got {r_dead['action']}"

    # 3. 高分漏判暗图兜底 enhance_strong
    missed = make_rich_scene(1024, 512, 24, 18)
    r_missed = route(analyze_image(missed, is360=True), iqa_score=2.98)
    assert r_missed["action"] == "enhance_strong", f"expected enhance_strong, got {r_missed['action']}"

    # 4. 高分优良直通 skip
    clean = make_rich_scene(1024, 512, 115, 55)
    r_clean = route(analyze_image(clean, is360=True), iqa_score=3.01)
    assert r_clean["action"] == "skip", f"expected skip, got {r_clean['action']}"

    # 5. 非极暗但严重水平运动拖影 -> ai_blur_artifact
    y = np.arange(512, dtype=np.float32)[:, None]
    x = np.arange(1024, dtype=np.float32)[None, :]
    band = np.clip(np.round(95 + np.sin(y * 0.25) * 45 + np.sin(x * 0.01) * 4), 0, 255).astype(np.uint8)
    smear = np.repeat(band[:, :, None], 3, axis=2)
    r_smear = route(analyze_image(smear, is360=True), iqa_score=2.15)
    assert r_smear["action"] == "ai_blur_artifact", f"expected ai_blur_artifact, got {r_smear}"


def test_stripe_sampling_stability() -> None:
    """对齐 47e5387/demo/test/test-sampling.js：竖条纹平移 0~3px 均值稳定在 90 附近且 0/4 误判废帧。"""
    w, h = 1024, 512
    means = []
    for shift in range(4):
        xs = (np.arange(w) + shift) % 4
        row = np.where(xs == 0, 0, 120).astype(np.uint8)
        img = np.broadcast_to(row[None, :, None], (h, w, 3)).copy()
        m = analyze_image(img, is360=True)
        r = route(m)
        assert r["action"] != "reject", f"shift={shift} 误判废帧"
        means.append(m["meanLuma"])
    for mv in means:
        assert abs(mv - 90.0) < 2.0, f"条纹均值漂移过大: {means}"


def test_jpeg_app1_metadata_copy() -> None:
    payload = b"Exif\x00\x00TESTDATA"
    fake_app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    src_jpg = b"\xff\xd8\xff\xe0\x00\x06JFIF" + fake_app1 + b"\xff\xda\x00\x02\xff\xd9"
    dst_jpg = b"\xff\xd8\xff\xe0\x00\x06JFIF\xff\xda\x00\x02\xff\xd9"
    merged = copy_jpeg_app1_metadata(src_jpg, dst_jpg)
    assert fake_app1 in merged, "APP1 元数据未正确回写"


def test_onnx_enhancer_dual_mode_and_seam() -> None:
    assert DEFAULT_MODEL_PATH.is_file(), f"模型文件不存在: {DEFAULT_MODEL_PATH}"
    enhancer = PanoEnhancer(device="cpu")

    # 构造 1024×512 偏暗 360° 无缝周期测试图（左右边界连续）
    y = np.arange(512, dtype=np.float32)[:, None]
    x = np.arange(1024, dtype=np.float32)[None, :]
    theta = (x / 1024.0) * 2.0 * math.pi
    v = np.clip(18.0 + 10.0 * np.cos(theta) + 6.0 * np.sin(y * 0.04), 2, 255).astype(np.uint8)
    dark_pano = np.repeat(v[:, :, None], 3, axis=2)

    res_nat = enhancer.enhance_rgb(dark_pano, is360=True, dark_mode="natural", infer_width=256)
    res_bri = enhancer.enhance_rgb(dark_pano, is360=True, dark_mode="bright", infer_width=256)

    assert res_nat.image_rgb.shape == dark_pano.shape and res_nat.image_rgb.dtype == np.uint8
    assert res_bri.image_rgb.shape == dark_pano.shape and res_bri.image_rgb.dtype == np.uint8

    orig_mean = float(dark_pano[:368].mean())
    nat_mean = float(res_nat.image_rgb[:368].mean())
    bri_mean = float(res_bri.image_rgb[:368].mean())

    # 自然微提亮应克制低于强复原，且两者都高于原图
    assert orig_mean < nat_mean < bri_mean, f"亮度层次异常: orig={orig_mean:.1f}, nat={nat_mean:.1f}, bri={bri_mean:.1f}"
    assert res_nat.applied_strength < res_bri.applied_strength

    # 360° 水平经度接缝连续性（首列 vs 末列平均绝对差 < 2.0）
    seam_nat = float(np.abs(res_nat.image_rgb[:, 0].astype(np.float32) - res_nat.image_rgb[:, -1].astype(np.float32)).mean())
    assert seam_nat < 2.0, f"360° 接缝差过大: {seam_nat:.2f}"


def main() -> None:
    print("=== Pano Enhance Python SDK 自动化测试 ===")
    run_test("360° 诊断、天底排除与四档分流断言 (reject / ai_blur_artifact / enhance_strong / skip)", test_diagnose_and_routing)
    run_test("确定性采样稳定性：竖条纹平移 0~3px 均值稳于 90 且零误判废帧", test_stripe_sampling_stability)
    run_test("JPEG APP1 (EXIF/GPS/GPano) 二进制无损回写", test_jpeg_app1_metadata_copy)
    run_test("ONNX 模型加载、双档自然/强复原亮度层次与 360° 无缝接缝断言", test_onnx_enhancer_dual_mode_and_seam)
    print(f"\n全部 {passed} 项 Python SDK 测试通过！")


if __name__ == "__main__":
    main()
