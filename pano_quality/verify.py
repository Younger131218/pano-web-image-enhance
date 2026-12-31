"""PanoQuality V2.0 controlled perturbation stress test (15 physical degradations including noise & tearing)."""
import sys, csv, concurrent.futures as cf
from pathlib import Path
import cv2
import numpy as np
from quality import features
from decision import assess

cv2.setNumThreads(1)
p = Path(sys.argv[1])


def test(f):
    a = cv2.imdecode(np.fromfile(f, np.uint8), 1)
    rng = np.random.default_rng(abs(hash(f.name)) % (2**32))

    def add_noise(im, std):
        return np.clip(im.astype(np.float32) + rng.normal(0, std, im.shape), 0, 255).astype(np.uint8)

    def add_chroma_noise(im, std):
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:, :, 1] += rng.normal(0, std, lab.shape[:2])
        lab[:, :, 2] += rng.normal(0, std, lab.shape[:2])
        return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    def add_seam_tear(im, shift=35):
        out = im.copy()
        w = out.shape[1]
        out[:, w // 2:] = np.roll(out[:, w // 2:], shift, axis=0)
        return out

    def add_local_smear(im, k=35):
        out = im.copy()
        w = out.shape[1]
        roi = out[:, w // 3:w // 3 + w // 5]
        out[:, w // 3:w // 3 + w // 5] = cv2.filter2D(roi, -1, np.ones((1, k), np.float32) / k)
        return out

    def add_blocky(im, q=8):
        buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1]
        return cv2.imdecode(buf, 1)

    def variants():
        yield a
        yield np.roll(a, 713, axis=1)
        yield np.roll(a, 1440, axis=1)
        b = a.copy(); b[:600] = 255; b[-600:] = 0; yield b
        yield cv2.GaussianBlur(a, (13, 13), 2)
        yield cv2.GaussianBlur(a, (25, 25), 4)
        yield cv2.filter2D(a, -1, np.ones((1, 19), np.float32) / 19)
        yield cv2.filter2D(a, -1, np.ones((19, 1), np.float32) / 19)
        yield add_noise(a, 12)
        yield add_chroma_noise(a, 15)
        yield add_noise(cv2.GaussianBlur(a, (25, 25), 4), 18)
        yield add_seam_tear(a, 35)
        yield add_local_smear(a, 35)
        yield add_blocky(a, 8)
        yield np.clip(a.astype(np.float32) * 1.45 + 75, 0, 255).astype(np.uint8)
        yield cv2.convertScaleAbs(a, alpha=0.30)
        yield cv2.add(a, (0, 0, 55, 0))

    return [f.name, [features(x) for x in variants()]]


labels = [
    "原图", "水平位移713", "水平位移1440", "天空底部替换",
    "轻度模糊s2", "重度模糊s4", "水平拖影19", "垂直拖影19",
    "亮度噪点12", "彩色噪点15", "重度模糊+强噪点",
    "拼接缝拉花", "局部拖影拉花", "重度块效应拉花",
    "全局过亮发灰", "全局欠曝压暗", "明显红偏色",
]

paths = sorted(f for f in p.glob("*.jpg") if f.is_file())
if not paths:
    raise SystemExit("需要 JPG 图片")
if len(sys.argv) > 3:
    paths = [p / name.strip() for name in Path(sys.argv[3]).read_text("utf-8-sig").splitlines() if name.strip()]
else:
    paths = [paths[i] for i in np.linspace(0, len(paths) - 1, min(len(paths), 12), dtype=int)]

with cf.ThreadPoolExecutor(3) as pool, open(sys.argv[2], "w", encoding="utf-8-sig", newline="") as f:
    c = csv.writer(f)
    c.writerow(["文件名", "变化", "总分", "等级", "建议", "主导问题", "曝光分", "清晰度分", "噪点分", "拉花分", "色彩分"])
    for name, items in pool.map(test, paths):
        for label, m in zip(labels, items):
            a = assess(m)
            c.writerow([
                name, label, a["score"], a["grade"], a["route"], a["main_issue"],
                a["score_exposure"], a["score_sharpness"], a["score_noise"], a["score_artifact"], a["score_color"],
            ])
