#!/usr/bin/env bash
# Prepare a fresh Lambda instance (Lambda Stack image) for the Caia PoC.
# infra/lambda/remote.sh runs this at the start of every session. By hand:
#   bash ~/caia/infra/lambda/setup.sh
#
# Lambda Stack already provides the NVIDIA driver, CUDA and cuDNN, the slow and fragile part
# of any GPU setup, so this script installs only what Lambda Stack lacks:
#   serve: vLLM (teacher generation, evaluation generation, load tests)
#   train: PyTorch + Transformers + LLM Compressor (training, on-policy KD, GPTQ)
# Both are separate uv environments. vLLM pins its own PyTorch build, and Lambda Stack's
# system PyTorch is built against Ubuntu's older NumPy, so mixing them is fragile. uv
# installs both in parallel with the model downloads: about 5-10 minutes in all.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENVS="${VENVS:-$HOME/venvs}"
mkdir -p "$REPO/logs" "$REPO/env" "$VENVS"
LOG="$REPO/logs/setup-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
step() { printf '\n== %s  [%s]\n' "$1" "$(date +%H:%M:%S)"; }
START=$(date +%s)

step "1/5 Machine"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "vCPUs: $(nproc) | RAM: $(free -g | awk '/Mem:/{print $2}') GiB | free disk: $(df -BG --output=avail "$HOME" | tail -1 | tr -d ' ')"
if [ "${MEM_MIB:-0}" -lt 39000 ]; then
  echo "WARN: this GPU has ${MEM_MIB} MiB. The plan assumes 40 GB; S4 and the 1.5B student may not fit."
fi
{
  echo "date: $(date -u +%FT%TZ)"
  lsb_release -ds 2>/dev/null || true
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "system python: $(/usr/bin/python3 --version 2>&1)"
  echo "Lambda Stack torch: $(/usr/bin/python3 -c 'import torch; print(torch.__version__, torch.version.cuda)' 2>/dev/null || echo none)"
} > "$REPO/env/machine.txt"

step "2/5 Hold the NVIDIA driver for this session"
# An automatic package upgrade can replace the driver while jobs run; CUDA then fails
# with "Driver/library version mismatch" until a reboot. Pause the daily apt timers.
sudo systemctl disable --now apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1 || true
echo "automatic apt upgrades paused"

step "3/5 uv, then model downloads in the background (~26 GB)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version
[ -x "$VENVS/tools/bin/python" ] || uv venv -q --python 3.12 "$VENVS/tools"
uv pip install -q --python "$VENVS/tools/bin/python" huggingface_hub hf_xet
"$VENVS/tools/bin/python" "$REPO/infra/lambda/fetch_models.py" > "$REPO/logs/fetch_models.log" 2>&1 &
FETCH_PID=$!
echo "downloading (pid $FETCH_PID); progress: tail -f ~/caia/logs/fetch_models.log"

step "4/5 Python environments, built in parallel"
# Pinned CUDA build, found the hard way in session 1 (8 Dec): vLLM 0.33+ ships only CUDA 13
# wheels, which need NVIDIA driver 580+, and Lambda's image had driver 570 (CUDA 12.8), so
# vLLM could not load its kernels. 0.32.0 is the last release with a CUDA 12.9 build. CUDA 12.9
# runs on driver 570 (minor-version compatibility) and on newer drivers, so every session gets
# the same engine and the same PyTorch build whatever driver Lambda hands out.
VLLM_WHEEL="${VLLM_WHEEL:-https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl}"
TORCH_BACKEND="${TORCH_BACKEND:-cu129}"
build_serve() {
  [ -x "$VENVS/serve/bin/python" ] || uv venv -q --python 3.12 --seed "$VENVS/serve"
  uv pip install --python "$VENVS/serve/bin/python" --torch-backend="$TORCH_BACKEND" \
    "vllm @ $VLLM_WHEEL" pandas pyarrow
}
build_train() {
  [ -x "$VENVS/train/bin/python" ] || uv venv -q --python 3.12 --seed "$VENVS/train"
  uv pip install --python "$VENVS/train/bin/python" --torch-backend="$TORCH_BACKEND" \
    torch transformers accelerate datasets llmcompressor \
    numpy pandas pyarrow scipy scikit-learn pyyaml tqdm
}
build_serve > "$REPO/logs/setup-serve.log" 2>&1 &
SERVE_PID=$!
build_train > "$REPO/logs/setup-train.log" 2>&1 &
TRAIN_PID=$!
FAILED=0
wait "$SERVE_PID" || { echo "FAIL: serve environment (vLLM). Last lines:"; tail -n 20 "$REPO/logs/setup-serve.log"; FAILED=1; }
wait "$TRAIN_PID" || { echo "FAIL: train environment. Last lines:"; tail -n 20 "$REPO/logs/setup-train.log"; FAILED=1; }
[ "$FAILED" -eq 0 ] || exit 1
echo "both environments built"

step "5/5 Checks"
"$VENVS/serve/bin/python" - <<'PY'
import torch, vllm
# Resolving the platform loads vLLM's compiled CUDA kernels. "import vllm" alone does not,
# which is how a CUDA 13 build passed this check on 8 Dec and then failed in every job.
from vllm.platforms import current_platform
ok = torch.cuda.is_available() and current_platform.is_cuda()
print(f"serve: vllm {vllm.__version__} | torch {torch.__version__} | CUDA {torch.version.cuda} | "
      f"vLLM platform {current_platform.device_name} | GPU visible: {ok}")
assert ok, "vLLM cannot use CUDA in the serve environment"
PY
"$VENVS/train/bin/python" - <<'PY'
import torch, transformers, llmcompressor
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
(x @ x).sum().item()
print(f"train: torch {torch.__version__} | transformers {transformers.__version__} | "
      f"llmcompressor {getattr(llmcompressor, '__version__', '?')} | {torch.cuda.get_device_name(0)}")
PY
uv pip freeze --python "$VENVS/serve/bin/python" > "$REPO/env/serve.lock.txt"
uv pip freeze --python "$VENVS/train/bin/python" > "$REPO/env/train.lock.txt"
nvidia-smi > "$REPO/env/nvidia-smi.txt"
nvidia-smi -q > "$REPO/env/nvidia-smi-q.txt"
echo "version locks written to ~/caia/env/"

echo
echo "waiting for model downloads to finish..."
if wait "$FETCH_PID"; then
  tail -n 7 "$REPO/logs/fetch_models.log"
else
  echo "FAIL: model download. See ~/caia/logs/fetch_models.log, then re-run this script (it resumes)."
  exit 1
fi

echo
echo "SETUP OK in $(( ($(date +%s) - START) / 60 )) min."
