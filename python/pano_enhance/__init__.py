"""施工全景影像零幻觉优化 Python SDK（1:1 对齐 47e5387 自然模式基线）

核心能力：
  - PanoEnhancer：基于 4.03MB 离线 HVI-CIDNet ONNX 模型的纯 Python 复原引擎
    （无需 PyTorch，仅需 onnxruntime + numpy + opencv-python）
  - analyze_image / route / detect_is360：360° 球面积加权 + 天底 28% 排除诊断与四档分流器
"""

from .diagnose import (
    DEFAULT_THRESHOLDS,
    analyze_image,
    detect_is360,
    route,
)
from .enhancer import (
    DEFAULT_MODEL_PATH,
    EnhanceResult,
    PanoEnhancer,
    copy_jpeg_app1_metadata,
)

__all__ = [
    "DEFAULT_MODEL_PATH",
    "DEFAULT_THRESHOLDS",
    "EnhanceResult",
    "PanoEnhancer",
    "analyze_image",
    "copy_jpeg_app1_metadata",
    "detect_is360",
    "route",
]
