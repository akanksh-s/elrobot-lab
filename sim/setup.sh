#!/usr/bin/env bash
# Create sim/.venv with MuJoCo, PyTorch and norma-core's smolvla package.
#   ./setup.sh          # CPU PyTorch (laptops, AMD GPUs)
#   ./setup.sh cuda     # CUDA PyTorch (NVIDIA, e.g. the FAU cluster)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
NORMA="${NORMA_CORE:-../norma-core}"
[ -d "$NORMA/software/ai/smolvla_py" ] || { echo "norma-core not found at $NORMA (set NORMA_CORE=...)"; exit 1; }

python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
if [ "${1:-cpu}" = "cuda" ]; then
    .venv/bin/pip install -q torch torchvision
else
    .venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -q -r requirements.txt
.venv/bin/pip install -q -e "$NORMA/software/ai/smolvla_py"
.venv/bin/python build_scene.py
.venv/bin/python -c "import torch, mujoco; print('ok: torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| mujoco', mujoco.__version__)"
