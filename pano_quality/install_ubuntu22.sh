#!/usr/bin/env bash
set -euo pipefail

# Ubuntu 22.04 LTS 一键环境初始化脚本（纯 CPU，无 GPU/X11 依赖）
# 用法：
#   bash install_ubuntu22.sh
#   bash install_ubuntu22.sh --mirror https://mirrors.aliyun.com/pypi/simple/
#   bash install_ubuntu22.sh --wheel-dir ./wheels   # 内网离线安装

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MIRROR=""
WHEEL_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mirror) MIRROR="$2"; shift 2 ;;
    --wheel-dir) WHEEL_DIR="$2"; shift 2 ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done

PYTHON_BIN="$(command -v python3.10 || command -v python3 || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "未找到 python3，请先执行: sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip"
  exit 1
fi

echo "使用 Python: $("$PYTHON_BIN" --version)"

if [[ ! -d ".venv" ]]; then
  if ! "$PYTHON_BIN" -m venv .venv; then
    echo "创建虚拟环境失败，请先执行: sudo apt-get update && sudo apt-get install -y python3-venv"
    exit 1
  fi
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip >/dev/null 2>&1 || true

if [[ -n "$WHEEL_DIR" ]]; then
  python -m pip install --no-index --find-links "$WHEEL_DIR" -r requirements.txt
elif [[ -n "$MIRROR" ]]; then
  python -m pip install -i "$MIRROR" -r requirements.txt
else
  python -m pip install -r requirements.txt
fi

python - <<'PY'
import sys, numpy as np, cv2
from quality import features
from decision import assess
img = np.full((1024, 2048, 3), 120, dtype=np.uint8)
res = assess(features(img))
print(f"环境自检通过: Python {sys.version.split()[0]}, NumPy {np.__version__}, OpenCV {cv2.__version__}, test={res['route']}")
PY
