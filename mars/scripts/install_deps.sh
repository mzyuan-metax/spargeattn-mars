#!/bin/bash
# 依赖安装脚本（离线感知）。
# 真机（air-gapped）：wheelhouse 离线安装；在线：常规 pip。
# 运行时栈（torch/triton）由真机预装 venv 提供（PYTHONPATH 复用），本脚本
# 只装本包 wheel 的 Python 依赖。
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
REQ="$HERE/../requirements.txt"
PY="${PYTHON:-python3}"
WHEELHOUSE="${WHEELHOUSE:-$HOME/wheelhouse}"

# 仅安装非 mars 栈管理的依赖行（跳过注释与 torch 行——torch 由平台 venv 提供）
DEPS=$(grep -vE '^\s*(#|$)' "$REQ" | grep -viE '^torch\s*$' || true)

if [ -d "$WHEELHOUSE" ] && ls "$WHEELHOUSE"/*.whl >/dev/null 2>&1; then
    echo "[install_deps] offline mode: wheelhouse=$WHEELHOUSE"
    # shellcheck disable=SC2086
    $PY -m pip install --no-index --find-links "$WHEELHOUSE" $DEPS
else
    echo "[install_deps] online mode"
    # shellcheck disable=SC2086
    $PY -m pip install $DEPS
fi
echo "[install_deps] done"