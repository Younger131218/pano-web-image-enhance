"""PanoQuality V2.0 configuration: 0-5 scoring weights & platform-aligned thresholds."""
import json
from pathlib import Path

DEFAULT_CONFIG = {
    # 兼容现有平台 0-5 分阈值习惯
    "threshold": 2.0,              # 低于此分进入优化队列（对应平台 threshold）
    "threshold_cidnet": 1.0,       # 极低分参考线（对应平台 threshold_CIDNet）
    "unrecoverable_score": 0.85,   # 极暗无有效信号拦截线（避免 AI 幻觉与无效耗时）

    # 5 大评分因子权重（总和为 1.0，各分项均输出 0.00-5.00 分）
    "weights": {
        "exposure": 0.28,          # 曝光与动态范围（欠曝/大面积过曝/动态范围，弱化天空与单一洞口）
        "sharpness": 0.30,         # 清晰度与运动模糊（多尺度锐度/横纵拖影/去噪点干扰）
        "artifact": 0.18,          # 拉花与拼接完好度（局部拖影撕裂/拼接缝错位/块效应）
        "noise": 0.14,             # 噪点控制（亮度颗粒噪点 + 彩色噪点）
        "color": 0.10,             # 色彩自然度（白平衡色偏 + 饱和度异常/发灰雾化）
    },

    # 短板惩罚系数：任一核心维度严重崩坏时按木桶效应拉低总分
    "bottleneck_offset": 0.40,
    "bottleneck_slope": 0.30,
    "bottleneck_ref": 2.50,
}


def load_config(path=None):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        for k, v in user.items():
            if k == "weights" and isinstance(v, dict):
                cfg["weights"].update(v)
            else:
                cfg[k] = v
    w = cfg["weights"]
    total = sum(float(v) for v in w.values())
    if total <= 0:
        raise ValueError("weights 总和必须大于 0")
    cfg["weights"] = {k: float(v) / total for k, v in w.items()}
    return cfg
