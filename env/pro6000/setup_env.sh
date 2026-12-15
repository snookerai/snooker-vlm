#!/usr/bin/env bash
# Rebuild the Pro6000 (RTX PRO 6000 Blackwell, SM120) training/eval environment.
#
#   bash env/pro6000/setup_env.sh            # inside a container with Miniconda at /opt/miniconda3
#
# Recreates what was built on 2026-11-15 (see README_ENVIRONMENT.md, result.json):
#   - conda env  $PREFIX            Python 3.11 + the 250 locked pip packages
#   - conda env  $CUDA_TOOLS        CUDA 12.8 compiler tools (explicit conda list)
#   - flash-attn 2.8.3.post2 and causal-conv1d 1.6.0 compiled from source for SM120
#   - this repo and the vendored verl fork, installed editable without dependencies
# Conda envs live in the container rootfs (/opt/miniconda3/envs) so that
# saving the container image keeps them; caches go to /tmp/conda-pkgs and are cleaned.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_DIR="$ROOT/env/pro6000"
PREFIX="${PREFIX:-/opt/miniconda3/envs/snooker-vlm}"
CUDA_TOOLS="${CUDA_TOOLS:-/opt/miniconda3/envs/cuda128-tools}"
MAX_JOBS="${MAX_JOBS:-16}"
ARCHS="${FLASH_ATTN_CUDA_ARCHS:-120}"

source /opt/miniconda3/etc/profile.d/conda.sh

if [[ ! -x "$CUDA_TOOLS/bin/nvcc" ]]; then
  conda create -y -p "$CUDA_TOOLS" --file "$ENV_DIR/cuda-toolchain-explicit.txt"
fi
if [[ ! -x "$PREFIX/bin/python" ]]; then
  conda create -y -p "$PREFIX" python=3.11 pip
fi
PY="$PREFIX/bin/python"
"$PY" -m pip install --upgrade "pip<26" wheel setuptools ninja packaging

# 1) every locked package except the two built from source, without resolver drift
# (conda's own pip is recorded as a local `@ file://` build path; it is already installed)
grep -vE '^(flash-attn|causal-conv1d)==|@ file://' "$ENV_DIR/requirements.lock.txt" > /tmp/snooker-lock.txt
"$PY" -m pip install --no-deps -r /tmp/snooker-lock.txt

# 2) native kernels from official source, CUDA 12.8, SM120 only (as recorded)
export CUDA_HOME="$CUDA_TOOLS" PATH="$CUDA_TOOLS/bin:$PATH"
export CPATH="$CUDA_TOOLS/targets/x86_64-linux/include" LIBRARY_PATH="$CUDA_TOOLS/targets/x86_64-linux/lib"
export TORCH_CUDA_ARCH_LIST="12.0" FLASH_ATTN_CUDA_ARCHS="$ARCHS" MAX_JOBS="$MAX_JOBS" NVCC_THREADS=2
export FLASH_ATTENTION_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE
"$PY" -m pip install --no-deps --no-build-isolation --no-binary :all: "flash-attn==2.8.3.post2"
"$PY" -m pip install --no-deps --no-build-isolation --no-binary :all: "causal-conv1d==1.6.0"

# 3) vendored verl fork + this repo (dependencies already pinned above)
"$PY" -m pip install --no-deps -e "$ROOT/third_party/verl_pkg" -e "$ROOT"

# 4) activation variables recorded in conda-history.yaml (caches moved off /data)
conda env config vars set -p "$PREFIX" \
  CUDA_HOME="$CUDA_TOOLS" CPATH="$CPATH" LIBRARY_PATH="$LIBRARY_PATH" \
  TORCH_CUDA_ARCH_LIST="12.0" VERL_FSDP_ONLY=1 >/dev/null

# verl's setup.py still declares numpy<2; the recorded environment ran it with numpy 2.2.6
# (vLLM 0.19's OpenCV needs numpy>=2). Any other conflict fails the build.
if ! out=$("$PY" -m pip check); then
  rest=$(grep -v '^verl 0.8.0.dev0 has requirement numpy<2.0.0' <<<"$out" || true)
  [[ -z "$rest" ]] || { echo "$rest" >&2; exit 1; }
fi
"$PY" - <<'EOF'
import importlib, json
mods = ["torch", "torchvision", "transformers", "vllm", "peft", "accelerate", "ray", "tensordict",
        "flash_attn", "causal_conv1d", "fla", "verl", "snooker_vlm"]
out = {}
for m in mods:
    mod = importlib.import_module(m)
    out[m] = getattr(mod, "__version__", "ok")
import torch
out["cuda_build"] = torch.version.cuda
print(json.dumps(out, indent=1))
EOF
conda clean -afy >/dev/null
echo "environment ready: conda activate $PREFIX"
