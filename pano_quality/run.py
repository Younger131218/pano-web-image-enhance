"""PanoQuality V2.0 runner (Windows / Ubuntu 22.04). Never modifies input files.

Usage:
  python run.py folder output [--log task.log] [--threshold 2.0] [--config cfg.json]
                              [--workers 4] [--no-html] [--json] [--flat]
"""
import argparse, base64, concurrent.futures as cf, csv, datetime, json, re, time
from pathlib import Path
import numpy as np
import cv2
from config import load_config
from quality import features
from decision import assess


def read_log(path):
    if not path:
        return {}
    records = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        m = re.search(r"([^\s:：/\\]+\.jpe?g)\s*得分[:：]\s*([0-9.]+)", line, re.I)
        if m:
            r = records.setdefault(m[1], {})
            k = "post" if "优化后影像" in line else "pre"
            if k in r and float(m[2]) != r[k]:
                raise ValueError("同一文件有多个评分，请只导入一次任务的日志")
            r[k] = float(m[2])
        elif "正在优化影像" in line:
            records.setdefault(line.split("正在优化影像")[-1].strip(" ：:"), {})["ran"] = True
    return records


def scan(f, make_preview=True):
    try:
        arr = cv2.imdecode(np.fromfile(f, np.uint8), 1)
        if arr is None:
            raise ValueError("无法解码")
        metrics = features(arr)
        preview = b""
        if make_preview:
            small = cv2.resize(arr, (560, 280), interpolation=cv2.INTER_AREA)
            preview = cv2.imencode(".jpg", small, [1, 80])[1].tobytes()
        return dict(name=f.name, **metrics), preview
    except Exception as exc:
        return dict(name=f.name, error=str(exc)), b""


def export(results, out, log, cfg=None, write_html=True, write_json=False):
    out.mkdir(parents=True, exist_ok=True)
    cfg = cfg or load_config()
    rows = []
    for m, pic in results:
        if "error" not in m:
            a = assess(m, cfg)
        else:
            a = dict(
                score=0.0, grade="极差", main_issue="读取失败",
                route="读取失败", platform_action="error", reason=m["error"],
                score_exposure=0.0, score_sharpness=0.0, score_noise=0.0,
                score_artifact=0.0, score_color=0.0,
            )
        r = {**m, **a, **log.get(m["name"], {})}
        if r.get("pre") is not None:
            r["compare"] = "历史优化" if r.get("ran") else "历史跳过"
            new_opt = r["platform_action"] in ("ai_restore", "cidnet_light")
            if bool(r.get("ran")) != new_opt:
                r["compare"] += " · 决策不同"
        if pic:
            r["pic"] = base64.b64encode(pic).decode("ascii")
        rows.append(r)

    cols = (
        "name score grade route platform_action main_issue reason "
        "score_exposure score_sharpness score_noise score_artifact score_color "
        "pre post compare p50 p90 dark hot hot_dirs tint sat_med "
        "noise_luma noise_chroma sharp sharp20 sx sy worst_ax dir_asym seam_tear blockiness"
    ).split()
    headers = (
        "文件名 综合评分(0-5) 等级 处理建议 平台动作 主导问题 判定说明 "
        "曝光分(0-5) 清晰度分(0-5) 噪点分(0-5) 拉花分(0-5) 色彩分(0-5) "
        "历史评分 历史复评分 历史对照 中位亮度 P90 暗部比例 高亮比例 高亮方向比 色偏 饱和度中位 "
        "亮度噪点 彩色噪点 清晰度 清晰度P20 横向清晰度 纵向清晰度 局部最差轴 方向失衡 拼接缝撕裂 块效应"
    ).split()

    with (out / "quality.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in rows:
            vals = [r.get(k) for k in cols]
            writer.writerow(["'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for v in vals])

    (out / "ai-candidates.txt").write_text(
        "\n".join(r["name"] for r in rows if r["platform_action"] == "ai_restore"), "utf8"
    )
    (out / "light-candidates.txt").write_text(
        "\n".join(r["name"] for r in rows if r["platform_action"] == "cidnet_light"), "utf8"
    )
    (out / "rejected-unrecoverable.txt").write_text(
        "\n".join(r["name"] for r in rows if r["platform_action"] == "reject_unrecoverable"), "utf8"
    )

    if write_json:
        clean = [{k: v for k, v in r.items() if k != "pic"} for r in rows]
        (out / "results.json").write_text(json.dumps(clean, ensure_ascii=False, allow_nan=False, indent=2), "utf8")

    if write_html:
        template = Path(__file__).with_name("report.html").read_text("utf8")
        payload = json.dumps(rows, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        (out / "index.html").write_text(template.replace("/*ROWS*/[]", payload), "utf8")
    return rows


def main():
    parser = argparse.ArgumentParser(description="PanoQuality V2.0 全景画质 0-5 多因子评分与分流工具 (Windows / Ubuntu 22.04)")
    parser.add_argument("folder", nargs="?", help="待检测全景图文件夹")
    parser.add_argument("output", nargs="?", help="输出目录")
    parser.add_argument("--log", help="可选：同批次历史平台日志路径")
    parser.add_argument("--config", help="可选：自定义权重与阈值 JSON 配置文件")
    parser.add_argument("--threshold", type=float, help="可选：覆盖优化总分阈值（默认 2.0，范围 0-5）")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数，默认 4")
    parser.add_argument("--no-html", action="store_true", help="跳过缩略图和 HTML 报告（适合 Linux 服务器批处理）")
    parser.add_argument("--json", action="store_true", help="额外输出不含缩略图的 results.json，便于平台接入")
    parser.add_argument("--flat", action="store_true", help="直接输出到 output 目录，不新建时间戳子目录")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.threshold is not None:
        cfg["threshold"] = float(args.threshold)

    gui = not args.folder
    if gui:
        try:
            import tkinter as tk
            from tkinter import filedialog as fd
            root = tk.Tk()
            root.withdraw()
        except Exception as exc:
            parser.print_help()
            raise SystemExit(f"\n无图形界面环境，请使用命令行参数运行（详情：{exc}）")
        args.folder = fd.askdirectory(title="选择全景照片文件夹")
        if not args.folder:
            return
        args.log = fd.askopenfilename(title="可选：打开历史日志，或点取消跳过", filetypes=[("日志", "*.log")])
        args.output = fd.askdirectory(title="选择保存报告的目录")
        if not args.output:
            return

    files = sorted(f for f in Path(args.folder).iterdir() if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"])
    if not files:
        raise SystemExit("目录内未找到照片")

    base_out = Path(args.output or ".")
    out = base_out if args.flat else base_out / datetime.datetime.now().strftime("全景画质V2_%Y%m%d_%H%M%S_%f")
    log = read_log(args.log)
    cv2.setNumThreads(1)
    make_preview = not args.no_html

    def progress(it):
        for i, r in enumerate(it, 1):
            if i % 10 == 0 or i == len(files):
                print(i, "/", len(files), flush=True)
            yield r

    t = time.time()
    workers = max(1, args.workers)
    with cf.ThreadPoolExecutor(workers) as pool:
        rows = export(
            progress(pool.map(lambda f: scan(f, make_preview), files)),
            out, log, cfg=cfg, write_html=make_preview, write_json=args.json,
        )
    print("已输出", out, "用时", round(time.time() - t, 2), "秒，失败", sum("error" in r for r in rows))
    if gui and make_preview:
        import webbrowser
        webbrowser.open((out / "index.html").resolve().as_uri())


if __name__ == "__main__":
    main()
