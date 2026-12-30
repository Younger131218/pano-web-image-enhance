"""
合并导出与完整性校验模块
- 按统一坐标系变换位置与四元数（R_wc' = R @ R_wc）
- 按批次连续重排为严格 500ms 递增的 13 位毫秒文件名（消除跨批次时间交错）
- 并行执行暗区物理复原（可选）并导出：
  1. 合并影像目录 + pos-404000_仅位置XYZ.txt（推荐，DPS 空三 100% 通过实测版）+ pos-404000.txt（完整 7 列版）
  2. frame_trajectory_merged.txt（TUM 格式）
  3. filename_mapping.csv / alignment_params.json / enhance_report.csv / trajectories_aligned.png
"""

import os
import csv
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot

from align import BatchData
from enhance import enhance_360_for_at, measure_roi_luma


def traj_to_pos(tx, ty, tz, qx, qy, qz, qw, fix_omega_90: bool = False):
    """将 TUM 位姿转换为 pos-404000.txt 格式（2x 尺度、Z 朝上）。"""
    px, py, pz = 2.0 * tx, 2.0 * tz, 2.0 * ty
    e = Rot.from_quat([qx, qy, qz, qw]).as_euler('XYZ', degrees=True)
    shift = 270.0 if fix_omega_90 else 180.0
    a0 = ((e[0] - shift + 180.0) % 360.0) - 180.0
    a1 = -e[1]
    a2 = -e[2]
    return px, py, pz, a0, a1, a2


def save_alignment_plot(ordered_batches: list[BatchData], transforms: dict, out_path: str):
    """输出对齐前 vs Sim(3) 对齐后的 2D 轨迹对比图。"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for b in ordered_batches:
        p = b.traj[:, 1:4]
        axes[0].plot(p[:, 0], p[:, 2], lw=1.8, label=f'{b.batch_id} ({len(b.images)})')
        s, Rm, t_vec = transforms[b.batch_id]
        p_al = (s * (p @ Rm.T)) + t_vec
        axes[1].plot(p_al[:, 0], p_al[:, 2], lw=1.8, label=f'{b.batch_id} aligned (s={s:.3f})')

    axes[0].scatter([0], [0], color='red', s=60, zorder=5, label='Starts at (0,0)')
    axes[0].set_title('Before Alignment (Independent Local SLAM Frames)')
    axes[0].set_xlabel('X (m)')
    axes[0].set_ylabel('Z (m)')
    axes[0].axis('equal')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title('After Visual Sim(3) Alignment (Unified Floor Frame)')
    axes[1].set_xlabel('X (m)')
    axes[1].set_ylabel('Z (m)')
    axes[1].axis('equal')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def export_merged_dataset(
    ordered_batches: list[BatchData],
    transforms: dict,
    align_report: dict,
    output_dir: str,
    enable_enhance: bool = True,
    luma_thresh: float = 68.0,
    fix_omega_90: bool = False,
    workers: int = 8,
    step_ms: int = 500,
):
    """执行轨迹变换、影像合并/暗区复原导出与全量完整性校验。"""
    img_out_dir = os.path.join(output_dir, 'merged_images')
    os.makedirs(img_out_dir, exist_ok=True)

    # 起始毫秒时间戳优先沿用参考批次首帧数字时间戳
    first_stem = os.path.splitext(ordered_batches[0].images[0])[0]
    base_ts_ms = int(first_stem) if first_stem.isdigit() else 1795421512242

    traj_lines = []
    pos_full_lines = []
    pos_xyz_lines = []
    mapping_rows = []
    tasks = []

    global_idx = 0
    for b in ordered_batches:
        s, Rm, t_vec = transforms[b.batch_id]
        for i, orig_name in enumerate(b.images):
            p_src = b.traj[i, 1:4]
            q_src = b.traj[i, 4:8]

            p_al = s * (Rm @ p_src) + t_vec
            R_al = Rm @ Rot.from_quat(q_src).as_matrix()
            q_al = Rot.from_matrix(R_al).as_quat()
            if q_al[3] < 0:
                q_al = -q_al

            t_sec = global_idx * (step_ms / 1000.0)
            merged_name = f'{base_ts_ms + global_idx * step_ms}.jpg'

            traj_lines.append(
                f'{t_sec:.1f} {p_al[0]:.17g} {p_al[1]:.17g} {p_al[2]:.17g} '
                f'{q_al[0]:.17g} {q_al[1]:.17g} {q_al[2]:.17g} {q_al[3]:.17g}\n'
            )

            px, py, pz, a0, a1, a2 = traj_to_pos(
                p_al[0], p_al[1], p_al[2], q_al[0], q_al[1], q_al[2], q_al[3],
                fix_omega_90=fix_omega_90,
            )
            pos_full_lines.append(
                f'{merged_name} {px:.10f} {py:.10f} {pz:.10f} {a0:.15g} {a1:.15g} {a2:.15g}\n'
            )
            pos_xyz_lines.append(
                f'{merged_name} {px:.10f} {py:.10f} {pz:.10f}\n'
            )

            mapping_rows.append([
                global_idx, f'{t_sec:.1f}', merged_name, b.batch_id,
                os.path.basename(b.img_dir), orig_name,
                f'{p_al[0]:.6f}', f'{p_al[1]:.6f}', f'{p_al[2]:.6f}',
            ])

            tasks.append((global_idx, b.batch_id, merged_name, os.path.join(b.img_dir, orig_name), os.path.join(img_out_dir, merged_name)))
            global_idx += 1

    # 写出轨迹、POS、映射表、配准参数与对比图
    with open(os.path.join(output_dir, 'frame_trajectory_merged.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(traj_lines)
    with open(os.path.join(img_out_dir, 'pos-404000.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(pos_full_lines)
    with open(os.path.join(img_out_dir, 'pos-404000_仅位置XYZ.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(pos_xyz_lines)
    with open(os.path.join(output_dir, 'filename_mapping.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['global_idx', 'traj_time_s', 'merged_filename', 'batch_id', 'original_folder', 'original_filename', 'aligned_x', 'aligned_y', 'aligned_z'])
        w.writerows(mapping_rows)
    with open(os.path.join(output_dir, 'alignment_params.json'), 'w', encoding='utf-8') as f:
        json.dump(align_report, f, indent=2, ensure_ascii=False)
    save_alignment_plot(ordered_batches, transforms, os.path.join(output_dir, 'trajectories_aligned.png'))

    # 并行导出影像（暗区修复或原样复制）
    def _worker(item):
        gidx, bid, mname, sp, dp = item
        if not enable_enhance:
            shutil.copy2(sp, dp)
            return (gidx, mname, bid, -1.0, -1.0, 0)
        data = np.fromfile(sp, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        out_bgr, enhanced, lb, la = enhance_360_for_at(bgr, luma_thresh=luma_thresh)
        if not enhanced:
            shutil.copy2(sp, dp)
            return (gidx, mname, bid, round(lb, 1), round(lb, 1), 0)
        ok, buf = cv2.imencode('.jpg', out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            raise RuntimeError(f'JPEG 编码失败: {mname}')
        buf.tofile(dp)
        return (gidx, mname, bid, round(lb, 1), round(la, 1), 1)

    t0 = time.time()
    print(f'[Export] 开始处理 {len(tasks)} 张影像 (enhance={enable_enhance}, workers={workers}) ...')
    with ThreadPoolExecutor(max_workers=workers) as ex:
        enh_rows = list(ex.map(_worker, tasks))
    elapsed = time.time() - t0

    enh_rows.sort(key=lambda r: r[0])
    if enable_enhance:
        with open(os.path.join(output_dir, 'enhance_report.csv'), 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['idx', 'filename', 'batch', 'luma_before', 'luma_after', 'enhanced'])
            w.writerows(enh_rows)

    # 全量完整性校验
    out_imgs = sorted([f for f in os.listdir(img_out_dir) if f.lower().endswith('.jpg')])
    assert len(out_imgs) == len(tasks), f'导出影像数异常: {len(out_imgs)} != {len(tasks)}'
    assert len(traj_lines) == len(tasks) and len(pos_xyz_lines) == len(tasks)

    enh_cnt = sum(r[5] for r in enh_rows)
    print(f'[Export] 完成！耗时 {elapsed:.1f}s | 总影像={len(tasks)} | 暗区修复={enh_cnt} | 原图保留={len(tasks) - enh_cnt}')
    print(f'[Export] 输出目录: {output_dir}')
