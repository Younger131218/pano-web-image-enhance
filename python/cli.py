"""命令行工具：单图或批量目录执行 360° 全景诊断分流与零幻觉自然模式优化。

示例：
  # 单张图像增强（默认 47e5387 自然微提亮基线）
  python python/cli.py --input path/to/in.jpg --output path/to/out.jpg

  # 批量目录 + IQA 评分 JSON 智能分流（仅优化 enhance_strong，输出分流清单 manifest.json）
  python python/cli.py --input path/to/images_dir --output path/to/out_dir --scores path/to/score_dict.json --route
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

# 允许直接 `python python/cli.py` 运行，无需手动设置 PYTHONPATH
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from pano_enhance import PanoEnhancer, analyze_image, route  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法读取图像: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser(description="施工全景影像零幻觉优化 Python CLI（对齐 47e5387 自然模式基线）")
    ap.add_argument("--input", required=True, help="输入单张图片或目录路径")
    ap.add_argument("--output", required=True, help="输出图片或目录路径")
    ap.add_argument("--model", default=None, help="ONNX 模型路径（默认使用仓库内 demo/models/hvi_cidnet_lolv2_web.onnx）")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="推理后端（默认 auto）")
    ap.add_argument("--mode", default="natural", choices=["natural", "bright"], help="暗部模式：natural(自然微提亮·推荐) | bright(清晰强复原)")
    ap.add_argument("--infer-width", type=int, default=640, help="ONNX 推理宽度（默认 640，与 47e5387 复现口径一致）")
    ap.add_argument("--scores", default=None, help="可选：上游 IQA 评分 JSON 文件（{filename: score}）")
    ap.add_argument("--route", action="store_true", help="启用四档分流：仅对 enhance_strong 执行优化，其余记录到 manifest.json")
    ap.add_argument("--quality", type=int, default=93, help="输出 JPEG 质量（默认 93）")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    score_map: Dict[str, float] = {}
    if args.scores:
        score_map = json.loads(Path(args.scores).read_text(encoding="utf-8"))

    enhancer = PanoEnhancer(model_path=args.model, device=args.device)
    print(f"[PanoEnhancer] 已加载模型: {enhancer.model_path.name} | 后端: {enhancer.active_provider}")

    if in_path.is_file():
        if args.route:
            rgb = load_rgb(in_path)
            m = analyze_image(rgb)
            dec = route(m, iqa_score=score_map.get(in_path.name))
            print(f"[分流] {in_path.name} -> {dec['action']} ({dec['badge']}) | {dec['reason']}")
            if dec["action"] != "enhance_strong":
                return 0
        res = enhancer.enhance_file(
            in_path,
            out_path,
            dark_mode=args.mode,
            infer_width=args.infer_width,
            jpeg_quality=args.quality,
        )
        print(
            f"[完成] {in_path.name} -> {out_path} | 模式={res.dark_mode} 强度={res.applied_strength} "
            f"| 推理 {res.infer_ms}ms / 总计 {res.total_ms}ms"
        )
        return 0

    if not in_path.is_dir():
        print(f"错误：输入路径不存在: {in_path}", file=sys.stderr)
        return 1

    out_path.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    manifest = []
    done = skipped = 0

    for idx, fp in enumerate(files, 1):
        rec = {"file": fp.name}
        if args.route:
            rgb = load_rgb(fp)
            m = analyze_image(rgb)
            dec = route(m, iqa_score=score_map.get(fp.name))
            rec["route"] = {
                "action": dec["action"],
                "badge": dec["badge"],
                "iqaScore": dec["iqaScore"],
                "meanLuma": m["meanLuma"],
                "smearRatio": m["smearRatio"],
                "blurScore": m["blurScore"],
            }
            if dec["action"] != "enhance_strong":
                skipped += 1
                manifest.append(rec)
                print(f"[{idx}/{len(files)}] 跳过 {fp.name} -> {dec['action']} ({dec['badge']})")
                continue

        dst = out_path / fp.name
        res = enhancer.enhance_file(
            fp,
            dst,
            dark_mode=args.mode,
            infer_width=args.infer_width,
            jpeg_quality=args.quality,
        )
        done += 1
        rec["enhanced"] = {
            "mode": res.dark_mode,
            "strength": res.applied_strength,
            "inferMs": res.infer_ms,
            "totalMs": res.total_ms,
        }
        manifest.append(rec)
        print(
            f"[{idx}/{len(files)}] 优化 {fp.name} | 强度={res.applied_strength} "
            f"| 推理 {res.infer_ms}ms / 总计 {res.total_ms}ms"
        )

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"批量处理完成：优化 {done} 张，跳过 {skipped} 张 | 清单已保存: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
