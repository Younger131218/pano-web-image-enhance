"""
多轨迹 SLAM 全景影像与轨迹一键合并工具（CLI 入口）

用法示例:
    python run_merge.py ^
      --input-dir "\\\\192.168.8.245\\...\\中建科工要素识别及图像优化项目-20261224143601" ^
      --output-dir "\\\\192.168.8.245\\...\\merged_output"
"""

import argparse
import os
import sys

# 确保可直接从任意工作目录运行
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from align import discover_batches, align_all_batches
from export import export_merged_dataset


def parse_args():
    p = argparse.ArgumentParser(
        description='多轨迹 SLAM 全景影像 Sim(3) 对齐合并与 360° 无缝暗区复原工具'
    )
    p.add_argument('--input-dir', required=True, help='包含多个原始影像子目录及对应 frame_trajectory_*.txt 的根目录')
    p.add_argument('--output-dir', required=True, help='合并结果输出目录（自动创建，不修改原始数据）')
    p.add_argument('--ref', default=None, help='可选：指定参考批次 ID（如 B1/B2/B3）；默认自动选择闭环误差最小批次')
    p.add_argument('--sample-step', type=int, default=8, help='跨轨迹 SIFT 匹配抽帧步长（默认 8）')
    p.add_argument('--min-inliers', type=int, default=18, help='单对跨轨迹全景帧最少圆周一致内点数（默认 18）')
    p.add_argument('--no-enhance', action='store_true', help='关闭暗区物理复原（仅原样复制全部影像）')
    p.add_argument('--luma-thresh', type=float, default=68.0, help='触发暗区复原的 ROI 亮度阈值（默认 68.0）')
    p.add_argument('--fix-omega-90', action='store_true', help='可选：在 7 列 pos-404000.txt 中自动修正 Omega -90° 偏移')
    p.add_argument('--workers', type=int, default=8, help='并行导出线程数（默认 8）')
    return p.parse_args()


def main():
    args = parse_args()
    batches = discover_batches(args.input_dir)
    print(f'[Main] 自动发现 {len(batches)} 个有效批次：')
    for b in batches:
        print(f'  - {b.batch_id}: {os.path.basename(b.img_dir)} ({len(b.images)} 帧) <-> {os.path.basename(b.traj_path)}')

    ordered_batches, transforms, report = align_all_batches(
        batches,
        ref_batch_id=args.ref,
        sample_step=args.sample_step,
        min_inliers=args.min_inliers,
    )

    export_merged_dataset(
        ordered_batches=ordered_batches,
        transforms=transforms,
        align_report=report,
        output_dir=args.output_dir,
        enable_enhance=not args.no_enhance,
        luma_thresh=args.luma_thresh,
        fix_omega_90=args.fix_omega_90,
        workers=args.workers,
    )


if __name__ == '__main__':
    main()
