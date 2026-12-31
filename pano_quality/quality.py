"""PanoQuality V2.0: 5-factor no-reference physical diagnostics for 2:1 construction panoramas.

Factors measured (100% horizontally rotation-invariant, CPU-only):
  1. Exposure & dynamic range (excluding upper sky and lower helmet/mount; separates localized doorway glare)
  2. Noise (Immerkaer 3x3 luminance noise + Lab chroma noise on native-resolution smooth regions)
  3. Sharpness & motion blur (multi-scale noise-debiased gradient ratios + directional anisotropy + dark probe)
  4. Artifacts / tearing ("拉花": local directional smear/tearing, isolated full-height seam break, phase-invariant 8x8 blockiness)
  5. Color naturalness (Lab white-balance tint, hazy desaturation, extreme chroma clipping)
"""
import cv2
import numpy as np

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
_GAMMA_LUT = np.array([min(255, int(round(((i / 255.0) ** 0.45) * 255.0))) for i in range(256)], dtype=np.uint8)


def rolling(v, width):
    """Circular sliding sum across 360-degree panorama longitudes."""
    x = np.concatenate([v, v[:width - 1]])
    s = np.r_[0.0, np.cumsum(x, dtype=np.float64)]
    return s[width:] - s[:-width]


def _gradient_energy(x):
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1)
    return gx * gx, gy * gy


def _measure_sharpness_block(band, dark_col, hot_col, gray_rows, span, sigma_luma, noise_scale=1.0):
    band_w = cv2.copyMakeBorder(band, 0, 0, 16, 16, cv2.BORDER_WRAP)
    fine = cv2.GaussianBlur(band_w, (5, 5), 1.0)
    coarse = cv2.GaussianBlur(fine, (13, 13), 2.5)
    lx, ly = _gradient_energy(coarse)
    hx, hy = _gradient_energy(fine)
    lx, ly = lx[:, 16:-16], ly[:, 16:-16]
    hx, hy = hx[:, 16:-16], hy[:, 16:-16]

    # De-bias fine gradient energy against white-noise leakage so noisy images cannot fake sharpness
    noise_e = ((sigma_luma * noise_scale) ** 2) * 1.20
    hx_c = np.maximum(hx - noise_e, 0.0)
    hy_c = np.maximum(hy - noise_e, 0.0)
    low = lx + ly
    high = hx_c + hy_c

    def axis_ratio(a, b):
        use = a > 900.0
        if use.mean() < 0.001:
            return None
        return float(np.sqrt(b[use].sum(dtype=np.float64) / a[use].sum(dtype=np.float64)))

    sx, sy = axis_ratio(lx, hx_c), axis_ratio(ly, hy_c)

    mask = low > 900.0
    support = rolling(mask.sum(axis=0), span) >= span * len(mask) * 0.0015
    if dark_col is not None and hot_col is not None:
        support &= (rolling(dark_col, span) < 0.65 * span * gray_rows) & (rolling(hot_col, span) < 0.55 * span * gray_rows)

    e_h = rolling(np.sum(high, axis=0, where=mask, dtype=np.float64), span)
    e_l = rolling(np.sum(low, axis=0, where=mask, dtype=np.float64), span)
    ratios = np.sqrt(np.maximum(e_h, 0.0) / np.maximum(e_l, 1.0))
    good = ratios[support]
    if len(good):
        q20, q50, q80 = np.quantile(good, [0.2, 0.5, 0.8]).tolist()
        soft = float((good < 1.32).mean())
    else:
        q20 = q50 = q80 = soft = None

    # Per-window directional sharpness to catch localized horizontal/vertical tearing ("拉花")
    ex_h = rolling(np.sum(hx_c, axis=0, where=(lx > 900.0), dtype=np.float64), span)
    ex_l = rolling(np.sum(lx, axis=0, where=(lx > 900.0), dtype=np.float64), span)
    ey_h = rolling(np.sum(hy_c, axis=0, where=(ly > 900.0), dtype=np.float64), span)
    ey_l = rolling(np.sum(ly, axis=0, where=(ly > 900.0), dtype=np.float64), span)
    valid_dir = (
        (rolling((lx > 900.0).sum(axis=0), span) > 300)
        & (rolling((ly > 900.0).sum(axis=0), span) > 300)
        & support
    )
    if valid_dir.any():
        rx = np.sqrt(np.maximum(ex_h[valid_dir], 0.0) / np.maximum(ex_l[valid_dir], 1.0))
        ry = np.sqrt(np.maximum(ey_h[valid_dir], 0.0) / np.maximum(ey_l[valid_dir], 1.0))
        dir_asym = float(np.quantile(np.abs(np.log(np.maximum(rx, 0.5) / np.maximum(ry, 0.5))), 0.95))
        worst_ax = float(np.quantile(np.minimum(rx, ry), 0.05))
    else:
        dir_asym = 0.0
        worst_ax = None

    return dict(
        sx=sx, sy=sy, support=float(support.mean()),
        sharp20=q20, sharp=q50, sharp80=q80, soft=soft,
        dir_asym=dir_asym, worst_ax=worst_ax,
    )


def features(bgr):
    h, w = bgr.shape[:2]
    if abs(w / h - 2.0) > 0.04 or w < 1024:
        raise ValueError("需要宽度至少 1024 的 2:1 全景图")

    # 1. Exposure & color in effective band (25%..72% height, ignoring sky dome & helmet/tripod mount)
    mid = bgr[round(0.25 * h):round(0.72 * h)]
    small = cv2.resize(mid, (w, 96), interpolation=cv2.INTER_AREA)
    gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray_s.ravel(), minlength=256)
    p10, p50, p90 = [int(v) for v in np.searchsorted(hist.cumsum(), gray_s.size * np.array([0.1, 0.5, 0.9]))]

    span = w // 8
    dark_col = (gray_s < 25).sum(axis=0)
    hot_col = (gray_s >= 245).sum(axis=0)
    dark = float(dark_col.sum() / gray_s.size)
    hot = float(hot_col.sum() / gray_s.size)
    worst_dark = float(rolling(dark_col, span).max() / (span * len(gray_s)))
    worst_hot = float(rolling(hot_col, span).max() / (span * len(gray_s)))
    # Fraction of 45-deg viewing directions with notable highlight clipping (separates single doorway from global overexposure)
    hot_dirs = float((rolling(hot_col, span) / (span * len(gray_s)) > 0.12).mean())

    # 2. Color naturalness (Lab white-balance tint + HSV saturation + chroma clipping)
    lab_s = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    neutral = (gray_s > 35) & (gray_s < 220)
    tint = 0.0
    sat_med = 0.0
    sat_clip = 0.0
    if neutral.mean() > 0.05:
        a_n = lab_s[:, :, 1][neutral].astype(np.float32) - 128.0
        b_n = lab_s[:, :, 2][neutral].astype(np.float32) - 128.0
        tint = float(np.hypot(np.median(a_n), np.median(b_n)))
        sat_clip = float((np.hypot(a_n, b_n) > 55.0).mean())
        sat_med = float(np.median(hsv_s[:, :, 1][neutral]))

    # 3. Native-resolution core band (~37%..60% height) for noise, sharpness, and artifacts ("拉花")
    n = len(mid)
    core_bgr = mid[n // 4:3 * n // 4]
    band = cv2.cvtColor(core_bgr, cv2.COLOR_BGR2GRAY)
    band_f = band.astype(np.float32)

    # 3a. Multi-scale noise estimation (1x pixel noise + 2x ISP/shadow-lifted grain, luma + Lab chroma)
    def _est_luma_noise(img_f, raw_u8):
        fw = cv2.copyMakeBorder(img_f, 0, 0, 1, 1, cv2.BORDER_WRAP)
        lap = np.abs(cv2.filter2D(fw, cv2.CV_32F, _IMMERKAER, borderType=cv2.BORDER_REFLECT_101))[:, 1:-1]
        gx = cv2.Sobel(fw, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)[:, 1:-1]
        gy = cv2.Sobel(fw, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)[:, 1:-1]
        gm = np.abs(gx) + np.abs(gy)
        vn = (raw_u8 > 12) & (raw_u8 < 245)
        if vn.mean() <= 0.03:
            return 0.0
        gt = np.percentile(gm[vn], 40)
        sm = vn & (gm <= max(float(gt), 8.0))
        if sm.sum() <= 500:
            return 0.0
        return float(np.mean(lap[sm]) * np.sqrt(np.pi / 2.0) / 6.0)

    nl_1x = _est_luma_noise(band_f, band)
    band_2x = cv2.resize(band, (w // 2, max(32, len(band) // 2)), interpolation=cv2.INTER_AREA)
    nl_2x = _est_luma_noise(band_2x.astype(np.float32), band_2x)
    noise_luma = max(nl_1x, nl_2x * 1.15)

    c_mid = len(core_bgr) // 2
    half_strip = min(128, c_mid)
    ch_strip = core_bgr[c_mid - half_strip:c_mid + half_strip]
    def _est_chroma_noise(bgr_strip):
        lab_c = cv2.cvtColor(bgr_strip, cv2.COLOR_BGR2LAB)
        gray_c = cv2.cvtColor(bgr_strip, cv2.COLOR_BGR2GRAY)
        vc = (gray_c > 15) & (gray_c < 242)
        if vc.mean() <= 0.03:
            return 0.0
        aw = cv2.copyMakeBorder(lab_c[:, :, 1].astype(np.float32), 0, 0, 1, 1, cv2.BORDER_WRAP)
        bw = cv2.copyMakeBorder(lab_c[:, :, 2].astype(np.float32), 0, 0, 1, 1, cv2.BORDER_WRAP)
        na = np.abs(cv2.filter2D(aw, cv2.CV_32F, _IMMERKAER, borderType=cv2.BORDER_REFLECT_101))[:, 1:-1]
        nb = np.abs(cv2.filter2D(bw, cv2.CV_32F, _IMMERKAER, borderType=cv2.BORDER_REFLECT_101))[:, 1:-1]
        sa = float(np.mean(na[vc]) * np.sqrt(np.pi / 2.0) / 6.0)
        sb = float(np.mean(nb[vc]) * np.sqrt(np.pi / 2.0) / 6.0)
        return float(np.hypot(sa, sb))

    nc_1x = _est_chroma_noise(ch_strip)
    ch_2x = cv2.resize(ch_strip, (w // 2, max(16, len(ch_strip) // 2)), interpolation=cv2.INTER_AREA)
    nc_2x = _est_chroma_noise(ch_2x)
    noise_chroma = max(nc_1x, nc_2x * 1.15)

    # 3b. Sharpness & motion blur (with dark-region probe so dark recoverable images still get sharpness)
    sh = _measure_sharpness_block(band, dark_col, hot_col, len(gray_s), span, noise_luma, noise_scale=1.0)
    dark_probed = False
    if (sh["support"] < 0.45 or sh["sharp"] is None) and p50 < 48 and p90 >= 25:
        lifted = cv2.LUT(band, _GAMMA_LUT)
        # Gamma 0.45 amplifies noise in shadows by ~2.0x; scale noise_e accordingly
        sh_l = _measure_sharpness_block(lifted, None, hot_col, len(gray_s), span, max(noise_luma, 0.5), noise_scale=2.2)
        if sh_l["sharp"] is not None and sh_l["support"] > sh["support"]:
            sh = sh_l
            dark_probed = True

    # 3c. Artifacts / "拉花" (phase-invariant 8x8 blockiness + sign-mixed stitch seam tear)
    sdx = band_f - np.roll(band_f, 1, axis=1)
    dh = np.abs(sdx)
    dv = np.abs(band_f[1:, :] - band_f[:-1, :])
    col_means = dh.mean(axis=0)
    row_means = dv.mean(axis=1)
    h_phases = [float(col_means[o::8].mean()) for o in range(8)]
    v_phases = [float(row_means[o::8].mean()) for o in range(8)]
    blockiness = float(max(
        max(h_phases) / max(float(np.median(h_phases)), 0.5),
        max(v_phases) / max(float(np.median(v_phases)), 0.5),
    ))

    # Stitch-seam tear requires isolated vertical jump + mixed +/- signs (filters out single-sided doorways/pillars) + correlation drop
    left2 = np.maximum(np.roll(dh, 1, axis=1), np.roll(dh, 2, axis=1))
    right2 = np.maximum(np.roll(dh, -1, axis=1), np.roll(dh, -2, axis=1))
    nbr = np.maximum(np.minimum(left2, right2), 1.5)
    spike_px = (dh > 8.0) & (dh > 3.0 * nbr)
    cov = spike_px.mean(axis=0)
    pos = ((sdx > 0) & spike_px).sum(axis=0)
    p_frac = pos / np.maximum(spike_px.sum(axis=0), 1)
    sign_mix = 2.0 * np.minimum(p_frac, 1.0 - p_frac)
    b0 = band_f - band_f.mean(axis=0, keepdims=True)
    b_unit = b0 / (np.sqrt((b0 * b0).sum(axis=0)) + 1e-6)
    c_adj = (b_unit * np.roll(b_unit, 1, axis=1)).sum(axis=0)
    c_nbr = np.minimum(np.roll(c_adj, 1), np.roll(c_adj, -1))
    corr_drop = np.maximum(0.0, c_nbr - c_adj)
    seam_tear = float((cov * sign_mix * np.clip(corr_drop / 0.25, 0.0, 1.0)).max())

    return dict(
        width=w,
        p10=p10, p50=p50, p90=p90,
        dark=dark, hot=hot, worst_dark=worst_dark, worst_hot=worst_hot, hot_dirs=hot_dirs,
        tint=tint, sat_med=sat_med, sat_clip=sat_clip,
        noise_luma=noise_luma, noise_chroma=noise_chroma,
        sx=sh["sx"], sy=sh["sy"], support=sh["support"],
        sharp20=sh["sharp20"], sharp=sh["sharp"], sharp80=sh["sharp80"], soft=sh["soft"],
        dir_asym=sh["dir_asym"], worst_ax=sh["worst_ax"],
        blockiness=blockiness, seam_tear=seam_tear, dark_probed=dark_probed,
    )
