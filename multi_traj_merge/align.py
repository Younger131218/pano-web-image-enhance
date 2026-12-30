"""
跨轨迹视觉 Sim(3) 空间配准模块
- 自动配对影像目录与 TUM 轨迹文件（frame_trajectory_*.txt）
- 抽帧提取全景有效带 CLAHE + SIFT 特征，利用全景水平偏航角圆周一致性过滤误匹配
- RANSAC + Umeyama 求解 Sim(3) 相似变换 (s, R, t)，同时消除独立原点偏移、航向差与单目 SLAM 尺度漂移
- 支持任意 N >= 2 条同层轨迹的增量式对齐（已对齐批次自动加入联合参考锚点）
"""

import os
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot


@dataclass
class BatchData:
    batch_id: str
    img_dir: str
    traj_path: str
    images: list[str]
    traj: np.ndarray  # shape (N, 8): t, tx, ty, tz, qx, qy, qz, qw
    loop_closure_err: float


def _sync_images_and_traj(imgs: list[str], arr: np.ndarray, dname: str) -> tuple[list[str], np.ndarray]:
    """
    将影像列表与轨迹行对齐（不依赖 pos-404000.txt）：
    - 帧数相等：直接 1-to-1 对应；
    - 轨迹行数略多（常见于首帧时间跳变或末尾多 1 行）：选择时间戳最连续的 len(imgs) 长度连续窗口；
    - 影像略多：按轨迹行数截断末尾多余影像并打印告警。
    """
    n_img, n_traj = len(imgs), len(arr)
    if n_img == n_traj:
        return imgs, arr
    if n_traj > n_img:
        best_start = 0
        best_score = float('inf')
        t = arr[:, 0]
        # 计算每个候选连续窗口的时间步长偏差（优先选严格等间隔 0.5s 的连续段）
        for start in range(n_traj - n_img + 1):
            dts = np.diff(t[start:start + n_img])
            med_dt = float(np.median(dts)) if len(dts) else 0.5
            score = float(np.sum(np.abs(dts - med_dt)))
            if score < best_score - 1e-9:
                best_score = score
                best_start = start
        print(
            f'[Sync] {dname}: 影像 {n_img} 张 vs 轨迹 {n_traj} 行 -> '
            f'自动选取最连续轨迹切片 [{best_start}:{best_start + n_img}] '
            f'(t={t[best_start]:.1f}..{t[best_start + n_img - 1]:.1f}s)'
        )
        return imgs, arr[best_start:best_start + n_img]
    else:
        print(f'[Sync] {dname}: 影像 {n_img} 张 > 轨迹 {n_traj} 行 -> 截断末尾 {n_img - n_traj} 张无轨迹影像')
        return imgs[:n_traj], arr


def discover_batches(input_dir: str, max_count_diff: int = 10) -> list[BatchData]:
    """
    自动扫描 input_dir 下的所有影像子目录与 frame_trajectory_*.txt，
    按影像帧数与轨迹行数最优匹配（支持 ±max_count_diff 行容差，完全不依赖 pos-404000.txt）。
    """
    img_dirs = []
    traj_files = []

    for name in sorted(os.listdir(input_dir)):
        p = os.path.join(input_dir, name)
        if os.path.isdir(p):
            # 跳过本工具自己生成的合并输出目录
            if os.path.exists(os.path.join(p, 'alignment_params.json')):
                continue
            imgs = sorted([f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            if imgs:
                img_dirs.append((name, p, imgs))
        elif name.lower().endswith('.txt') and 'trajectory' in name.lower():
            arr = np.loadtxt(p)
            if arr.ndim == 2 and arr.shape[1] >= 8:
                traj_files.append((name, p, arr))

    if len(img_dirs) < 2:
        raise ValueError(f'在 {input_dir} 下仅找到 {len(img_dirs)} 个影像目录，至少需要 2 个批次。')
    if len(traj_files) < len(img_dirs):
        raise ValueError(f'影像目录数 ({len(img_dirs)}) 大于轨迹文件数 ({len(traj_files)})。')

    # 按帧数差值最小贪心匹配影像目录与轨迹文件
    used_traj = set()
    batches: list[BatchData] = []
    for idx, (dname, dp, imgs) in enumerate(img_dirs):
        best_match = None
        best_diff = max_count_diff + 1
        for ti, (tname, tp, arr) in enumerate(traj_files):
            if ti in used_traj:
                continue
            diff = abs(len(arr) - len(imgs))
            if diff < best_diff:
                best_diff = diff
                best_match = (ti, tname, tp, arr)
        if best_match is None:
            raise ValueError(f'目录 {dname}（{len(imgs)} 张影像）未找到行数相近（±{max_count_diff}）的轨迹文件。')
        ti, tname, tp, arr = best_match
        used_traj.add(ti)
        imgs_sync, arr_sync = _sync_images_and_traj(imgs, arr, dname)
        closure = float(np.linalg.norm(arr_sync[-1, 1:4] - arr_sync[0, 1:4]))
        batches.append(BatchData(
            batch_id=f'B{idx + 1}',
            img_dir=dp,
            traj_path=tp,
            images=imgs_sync,
            traj=arr_sync,
            loop_closure_err=closure,
        ))
    return batches


def extract_sampled_sift(batch: BatchData, sample_step: int = 8, nfeatures: int = 600):
    """按固定步长抽取全景有效带（排除天顶/底部安全帽），做 CLAHE 后提取 SIFT 特征。"""
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    n = len(batch.images)
    step = max(1, sample_step)
    idxs = list(range(0, n, step))
    if (n - 1) not in idxs:
        idxs.append(n - 1)

    feats = []
    for idx in idxs:
        p = os.path.join(batch.img_dir, batch.images[idx])
        data = np.fromfile(p, dtype=np.uint8)
        im = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(im, (720, 360), interpolation=cv2.INTER_AREA)
        band = clahe.apply(small[60:270, :])
        kp, des = sift.detectAndCompute(band, None)
        feats.append((idx, kp, des))
    return feats


def match_batch_features(f_src, f_dst, min_inliers: int = 18):
    """
    跨批次全景特征匹配：
    利用等距柱状投影特性（同层相机垂直偏差 dy 小、水平偏航差 dx 在 720px 圆周上一致）过滤误匹配。
    返回: [(idx_src, idx_dst, inlier_count, yaw_shift_deg), ...]
    """
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs = []
    for iS, kpS, desS in f_src:
        if desS is None or len(desS) < 20:
            continue
        best = (0, -1, 0.0)
        for iD, kpD, desD in f_dst:
            if desD is None or len(desD) < 20:
                continue
            ms = bf.knnMatch(desS, desD, k=2)
            good = [m for m, n in ms if len((m, n)) == 2 and m.distance < 0.72 * n.distance]
            if len(good) < min_inliers:
                continue
            ptsS = np.float32([kpS[m.queryIdx].pt for m in good])
            ptsD = np.float32([kpD[m.trainIdx].pt for m in good])
            dy = np.abs(ptsS[:, 1] - ptsD[:, 1])
            dx = (ptsS[:, 0] - ptsD[:, 0]) % 720
            mask_y = dy < 25
            if int(np.sum(mask_y)) < min_inliers:
                continue
            ang = dx[mask_y] * (2.0 * np.pi / 720.0)
            mean_ang = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
            diff_ang = np.abs(np.arctan2(np.sin(ang - mean_ang), np.cos(ang - mean_ang)))
            inliers = int(np.sum(diff_ang < np.deg2rad(18.0)))
            if inliers > best[0]:
                best = (inliers, iD, float(np.rad2deg(mean_ang)))
        if best[0] >= min_inliers:
            pairs.append((iS, best[1], best[0], best[2]))
    return pairs


def umeyama_sim3(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Umeyama 闭式求解 Sim(3): dst ≈ s * (R @ src) + t。"""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y.T @ X) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    Rm = U @ S @ Vt
    if with_scale:
        var_s = float(np.sum(X ** 2) / len(src))
        s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (Rm @ mu_s)
    pred = (s * (src @ Rm.T)) + t
    err = np.linalg.norm(pred - dst, axis=1)
    return s, Rm, t, err


def ransac_sim3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    thresh: float = 0.55,
    iters: int = 3000,
    seed: int = 42,
):
    """RANSAC + Umeyama 鲁棒 Sim(3) 求解。"""
    if len(src_pts) < 3:
        raise RuntimeError(f'有效跨轨迹匹配对不足（仅 {len(src_pts)} 对，至少需要 3 对）。')
    rng = np.random.default_rng(seed)
    n = len(src_pts)
    best_inl = np.zeros(n, dtype=bool)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            s, Rm, t, _ = umeyama_sim3(src_pts[idx], dst_pts[idx], with_scale=True)
            if not (0.4 < s < 2.5):
                continue
            pred = (s * (src_pts @ Rm.T)) + t
            inl = np.linalg.norm(pred - dst_pts, axis=1) < thresh
            if int(inl.sum()) > int(best_inl.sum()):
                best_inl = inl
        except Exception:
            continue
    if int(best_inl.sum()) < 3:
        raise RuntimeError('RANSAC Sim(3) 未能收敛出足够内点，请检查批次间是否存在物理重叠。')
    s, Rm, t, err = umeyama_sim3(src_pts[best_inl], dst_pts[best_inl], with_scale=True)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return s, Rm, t, best_inl, rmse


def align_all_batches(
    batches: list[BatchData],
    ref_batch_id: str | None = None,
    sample_step: int = 8,
    min_inliers: int = 18,
):
    """
    将所有批次增量式对齐到统一参考坐标系（默认选闭环误差最小的批次为参考）。

    返回:
        (ordered_batches, transforms_dict, report_dict)
    """
    # 1. 选择参考批次
    if ref_batch_id is not None:
        ref = next((b for b in batches if b.batch_id == ref_batch_id), None)
        if ref is None:
            raise ValueError(f'未找到指定的参考批次 {ref_batch_id}，可选：{[b.batch_id for b in batches]}')
    else:
        ref = min(batches, key=lambda b: b.loop_closure_err)

    print(f'[Align] 参考批次: {ref.batch_id} ({os.path.basename(ref.img_dir)}, {len(ref.images)} 帧, 闭环误差={ref.loop_closure_err:.3f}m)')

    # 2. 提取所有批次抽帧 SIFT 特征
    feats = {}
    for b in batches:
        step = max(sample_step, len(b.images) // 65)
        feats[b.batch_id] = extract_sampled_sift(b, sample_step=step)
        print(f'[Align] {b.batch_id}: 提取 SIFT 抽样 {len(feats[b.batch_id])} 帧 (总帧数 {len(b.images)})')

    aligned_ids = [ref.batch_id]
    remaining = [b for b in batches if b.batch_id != ref.batch_id]

    transforms = {
        ref.batch_id: (1.0, np.eye(3), np.zeros(3))
    }
    report = {
        'reference_batch': ref.batch_id,
        'reference_folder': os.path.basename(ref.img_dir),
        'alignments': {},
    }

    # 3. 增量式对齐：每轮选择与“已对齐集合”匹配对最多的批次进行 Sim(3) 求解
    while remaining:
        best_candidate = None
        best_pairs_pts = None

        for cand in remaining:
            src_list, dst_list = [], []
            for aid in aligned_ids:
                ab = next(b for b in batches if b.batch_id == aid)
                s_a, R_a, t_a = transforms[aid]
                matches = match_batch_features(feats[cand.batch_id], feats[aid], min_inliers=min_inliers)
                for iS, iD, _, _ in matches:
                    src_list.append(cand.traj[iS, 1:4])
                    p_dst_aligned = s_a * (R_a @ ab.traj[iD, 1:4]) + t_a
                    dst_list.append(p_dst_aligned)
            if best_candidate is None or len(src_list) > len(best_pairs_pts[0]):
                best_candidate = cand
                best_pairs_pts = (src_list, dst_list)

        src_pts = np.array(best_pairs_pts[0])
        dst_pts = np.array(best_pairs_pts[1])
        s, Rm, t_vec, inl, rmse = ransac_sim3(src_pts, dst_pts, thresh=0.60)
        euler_yxz = Rot.from_matrix(Rm).as_euler('yxz', degrees=True)

        transforms[best_candidate.batch_id] = (s, Rm, t_vec)
        aligned_ids.append(best_candidate.batch_id)
        remaining.remove(best_candidate)

        report['alignments'][best_candidate.batch_id] = {
            'folder': os.path.basename(best_candidate.img_dir),
            'scale': float(s),
            'R': Rm.tolist(),
            't': t_vec.tolist(),
            'euler_yxz_deg': [round(float(x), 3) for x in euler_yxz],
            'inliers': int(inl.sum()),
            'total_matches': int(len(src_pts)),
            'rmse_m': round(rmse, 4),
        }
        print(
            f'[Align] {best_candidate.batch_id} -> {ref.batch_id}: '
            f'inliers={int(inl.sum())}/{len(src_pts)}, s={s:.4f}, '
            f'yaw={euler_yxz[0]:+.2f} deg, RMSE={rmse:.4f} m'
        )

    ordered_batches = [next(b for b in batches if b.batch_id == aid) for aid in aligned_ids]
    return ordered_batches, transforms, report
