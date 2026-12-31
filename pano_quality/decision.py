"""PanoQuality V2.0: 0-5 multi-factor scoring & platform-compatible triage.

Every image receives:
  - 5 independent sub-scores on [0.00, 5.00]:
      score_exposure  (曝光与动态范围)
      score_sharpness (清晰度与运动模糊)
      score_noise     (噪点控制)
      score_artifact  (拉花与拼接完好度)
      score_color     (色彩自然度)
  - 1 overall score on [0.00, 5.00] (never None!), combining weighted average + bottleneck penalty
  - grade (优秀/良好/一般/较差/极差), main_issue, route, platform_action, reason
"""
from config import DEFAULT_CONFIG, load_config


def ramp(x, start, end):
    if start == end:
        return 0.0
    return max(0.0, min(1.0, (x - start) / (end - start)))


def clamp5(v):
    return max(0.0, min(5.0, float(v)))


def score_factors(m):
    p10, p50, p90 = m["p10"], m["p50"], m["p90"]
    dark, hot = m["dark"], m["hot"]
    worst_dark, worst_hot = m["worst_dark"], m["worst_hot"]
    hot_dirs = m.get("hot_dirs", 0.0)
    dyn = p90 - p10

    # --- 1. 曝光与动态范围 (0-5) ---
    # 区分“大面积过曝/发灰”与“单一洞口/天空局部过亮”
    under_pen = max(
        ramp(dark, 0.08, 0.80),
        ramp(p50, 68.0, 6.0),
        0.55 * ramp(worst_dark, 0.40, 0.92),
    )
    # 仅在多方向同时过曝或整体发白时重罚高光；单一门口/天空洞口（hot_dirs <= 0.25 且 p50 正常）只轻扣
    local_glare_only = (hot_dirs <= 0.25) and (p50 <= 155) and (hot < 0.08)
    if local_glare_only:
        over_pen = 0.28 * ramp(worst_hot, 0.15, 0.65) + 0.20 * ramp(hot, 0.02, 0.08)
    else:
        over_pen = max(
            ramp(hot, 0.04, 0.35),
            ramp(p50, 155.0, 232.0),
            0.80 * ramp(hot_dirs, 0.22, 0.65),
            0.50 * ramp(worst_hot, 0.20, 0.70),
        )
    contrast_pen = 0.55 * ramp(dyn, 65.0, 15.0)

    if p50 <= 12 and dark >= 0.75:
        if p90 < 25:
            # 极暗几乎无信号 -> 0.15 ~ 0.65 分
            s_exp = 0.15 + 0.50 * ramp(p90, 5.0, 25.0)
        else:
            # 极暗但局部仍有信号 -> 0.75 ~ 1.45 分（可尝试轻量提亮/CIDNet）
            s_exp = 0.75 + 0.70 * ramp(p90, 25.0, 65.0)
    elif p50 >= 240 and hot >= 0.60:
        s_exp = 0.30 + 0.50 * (1.0 - ramp(hot, 0.60, 0.95))
    else:
        exp_loss = max(under_pen, over_pen) + 0.20 * min(under_pen, over_pen) + 0.35 * contrast_pen
        s_exp = clamp5(5.0 - 4.2 * min(1.0, exp_loss))

    # --- 2. 噪点控制 (0-5) ---
    # 实测健康全景图 noise_luma ~ 0.1-1.5, noise_chroma ~ 0.1-1.5
    # 轻噪 std=6 -> luma~4.0, chroma~6.5；重噪 std=15 -> luma~9.7, chroma~15.3
    nl = m.get("noise_luma", 0.0)
    nc = m.get("noise_chroma", 0.0)
    n_loss = max(ramp(nl, 1.8, 12.0), 0.90 * ramp(nc, 2.5, 16.0))
    s_noise = clamp5(5.0 - 4.3 * n_loss)

    # --- 3. 清晰度与运动模糊 (0-5) ---
    sx, sy = m.get("sx"), m.get("sy")
    axis = min(v for v in (sx, sy, 2.0) if v is not None)
    sharp = m.get("sharp")
    sharp20 = m.get("sharp20")
    soft = m.get("soft")

    if p50 <= 12 and dark >= 0.75 and p90 < 25:
        # 极暗死黑无可见主体，清晰度不可用，诚实给低分
        s_sharp = 0.60
    elif sharp is None:
        # 极端无纹理/全平画面
        s_sharp = 1.60 if dyn < 20 else 2.20
    else:
        s_mix = 0.60 * sharp + 0.40 * (sharp20 if sharp20 is not None else sharp)
        blur_loss = 0.80 * ramp(s_mix, 1.62, 1.12) + 0.20 * (soft or 0.0)
        # 全局单方向运动拖影惩罚
        motion_loss = 0.92 * ramp(axis, 1.24, 1.07)
        # 暗部探测模式存在额外不确定性，封顶在 4.2
        raw_sharp = clamp5(5.0 - 4.3 * max(blur_loss, motion_loss))
        s_sharp = min(raw_sharp, 4.20) if m.get("dark_probed") else raw_sharp

    # --- 4. 拉花与拼接完好度 (0-5) ---
    # 综合三类拉花信号：
    #  a) 局部方向性拖影/撕裂 (worst_ax 跌破 1.16 且伴随 dir_asym)
    #  b) 全高孤立拼接缝错位 (seam_cov > 0.58)
    #  c) 重度块效应/编码拉花 (blockiness > 1.95)
    worst_ax = m.get("worst_ax")
    dir_asym = m.get("dir_asym", 0.0)
    seam_tear = m.get("seam_tear", 0.0)
    block = m.get("blockiness", 1.0)

    # 局部拉花：要求局部某方向明显拖影（worst_ax 低），避免把全图均匀高斯模糊重复算作拉花
    # 若全图均匀模糊，dir_asym 通常很小 (<0.18)；局部拉花/单向拖影则 worst_ax 极低且方向失衡
    local_tear_pen = 0.0
    if worst_ax is not None:
        # 强烈局部方向撕裂（例如局部 20% 宽水平拉花 worst_ax=1.01, dir_asym=0.31）
        if dir_asym >= 0.22:
            local_tear_pen = max(local_tear_pen, ramp(worst_ax, 1.16, 1.00) * (0.65 + 0.35 * ramp(dir_asym, 0.22, 0.45)))
        # 极端局部方向坍塌（即使 dir_asym 偏低，但局部清晰度远差于全局 sharp）
        if sharp is not None and (sharp - worst_ax) > 0.32:
            local_tear_pen = max(local_tear_pen, ramp(worst_ax, 1.18, 1.00))

    seam_pen = ramp(seam_tear, 0.14, 0.38)
    block_pen = ramp(block, 1.95, 3.60)
    art_loss = max(local_tear_pen, seam_pen, block_pen)
    s_art = clamp5(5.0 - 4.4 * art_loss)

    # --- 5. 色彩自然度 (0-5) ---
    tint = m.get("tint") or 0.0
    sat_med = m.get("sat_med", 22.0)
    sat_clip = m.get("sat_clip", 0.0)
    tint_pen = ramp(tint, 8.0, 28.0)
    clip_pen = ramp(sat_clip, 0.08, 0.35)
    # 过亮伴随低饱和（发白雾化，如文档 2 分过亮示例）
    haze_pen = ramp(p50, 160.0, 215.0) * ramp(sat_med, 24.0, 10.0)
    col_loss = max(tint_pen, 0.85 * clip_pen, 0.75 * haze_pen)
    s_color = clamp5(5.0 - 4.0 * col_loss)

    return dict(
        score_exposure=round(s_exp, 2),
        score_sharpness=round(s_sharp, 2),
        score_noise=round(s_noise, 2),
        score_artifact=round(s_art, 2),
        score_color=round(s_color, 2),
    )


def grade_of(score):
    if score >= 4.0:
        return "优秀"
    if score >= 3.0:
        return "良好"
    if score >= 2.0:
        return "一般"
    if score >= 1.0:
        return "较差"
    return "极差"


def assess(m, cfg=None):
    cfg = cfg or DEFAULT_CONFIG
    w = cfg["weights"]
    subs = score_factors(m)

    base = (
        w["exposure"] * subs["score_exposure"]
        + w["sharpness"] * subs["score_sharpness"]
        + w["noise"] * subs["score_noise"]
        + w["artifact"] * subs["score_artifact"]
        + w["color"] * subs["score_color"]
    )
    min_sub = min(subs.values())
    ref = max(cfg.get("bottleneck_ref", 2.5), 0.1)
    cap = min_sub + cfg.get("bottleneck_offset", 0.40) + cfg.get("bottleneck_slope", 0.30) * min(min_sub / ref, 1.0)
    score = round(clamp5(min(base, cap)), 2)

    grade = grade_of(score)
    thr = float(cfg.get("threshold", 2.0))
    unrec = float(cfg.get("unrecoverable_score", 0.85))

    p50, p90, dark, hot = m["p50"], m["p90"], m["dark"], m["hot"]
    is_dead_black = (p50 <= 12 and dark >= 0.75 and p90 < 25)
    is_dark_recoverable = (p50 < 52 or dark > 0.25) and not is_dead_black

    # 识别最主要扣分项
    factor_labels = {
        "score_exposure": "高光过曝" if (p50 > 150 or hot > 0.08) else ("极暗无信号" if is_dead_black else "暗部欠曝"),
        "score_sharpness": "模糊/运动拖影",
        "score_noise": "噪点偏高",
        "score_artifact": "拉花/拼接异常",
        "score_color": "色彩失真",
    }
    worst_key = min(subs, key=subs.get)
    main_issue = "无明显缺陷" if subs[worst_key] >= 3.5 else factor_labels[worst_key]

    # 结合 0-5 阈值与主导缺陷给出平台兼容分流建议
    if is_dead_black or score < unrec and is_dead_black:
        route = "极暗拦截"
        platform_action = "reject_unrecoverable"
        reason = f"极暗无有效信号（暗部{dark*100:.0f}%，P90={p90}），拦截AI防幻觉，建议补拍"
    elif score < thr:
        # 低于平台优化阈值（默认 2.0 分）：按主导问题决定轻量暗区修复还是重型 AI 深度修复
        other_bad = min(subs["score_sharpness"], subs["score_noise"], subs["score_artifact"]) < 2.1
        if is_dark_recoverable and subs["score_exposure"] <= min(subs["score_sharpness"], subs["score_noise"], subs["score_artifact"]) and not other_bad:
            route = "轻量提亮"
            platform_action = "cidnet_light"
            reason = f"总分<{thr:.1f}且以欠曝为主（曝光{subs['score_exposure']:.2f}），建议CIDNet/轻量提亮后复评"
        else:
            route = "AI深度修复"
            platform_action = "ai_restore"
            reason = f"总分<{thr:.1f}，主导问题：{main_issue}（{worst_key.replace('score_','')}={subs[worst_key]:.2f}）"
    elif score < 3.0:
        # 2.0 ~ 3.0 临界/一般区：默认按 threshold=2.0 跳过重型 AI，但提示轻量可选项
        if is_dark_recoverable and subs["score_exposure"] < 2.6:
            route = "可选轻量提亮"
            platform_action = "skip_or_light"
            reason = f"总分{score:.2f}在临界区，整体偏暗（曝光{subs['score_exposure']:.2f}），可跳过AI或做轻量提亮"
        else:
            route = "保留原图"
            platform_action = "skip"
            reason = f"总分{score:.2f}≥{thr:.1f}（一般可用），次要瑕疵：{main_issue}"
    else:
        route = "保留原图"
        platform_action = "skip"
        if main_issue == "无明显缺陷":
            reason = f"画质{grade}（{score:.2f}分），各维度均衡，直接跳过优化"
        else:
            reason = f"画质{grade}（{score:.2f}分），局部轻微{main_issue}但不影响主体，跳过优化"

    return dict(
        score=score,
        grade=grade,
        main_issue=main_issue,
        route=route,
        platform_action=platform_action,
        reason=reason,
        **subs,
    )
