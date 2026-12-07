#!/usr/bin/env bash
# Launch the 8-GPU SuperMimic body-only SONIC run: 29 policy joints, neck and Revo2 follow the reference.
# Usage: [PRESET=body_v3] [ENVS_PER_GPU=512] [ITERATIONS=20000] start_body.sh [RESUME_RECEIPT]
set -euo pipefail
cd "$(dirname "$0")/.."
data=${TIANGONG_DATA:-data}
run=$data/tracking/body
preset=${PRESET:-body_v3}
iterations=${ITERATIONS:-20000}
envs=${ENVS_PER_GPU:-512}
[[ "$envs" =~ ^[1-9][0-9]*$ ]] || { echo 'ENVS_PER_GPU must be a positive integer' >&2; exit 2; }
out="$run/h20-${preset//_/-}"
if [[ "$envs" != 512 ]]; then
    out="$out-e$envs"
fi
receipt=${1:-}
python_bin=.venv/bin/python
init=()
if [[ -n "$receipt" ]]; then
    read -r checkpoint checkpoint_sha < <(python3 - "$receipt" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_bytes())
print(r["checkpoint_file"], r["checkpoint_sha256"])
PY
)
    init=(--warm-start "$checkpoint" --warm-start-sha256 "$checkpoint_sha")
    out="$out-resumed"
fi
mkdir -p "$out"
exec 9>"$out/launcher.lock"
flock -n 9 || exit 3
test ! -e "$out/training.jsonl"
printf '%s\n' "$$" >"$out/launcher.pid"
trap 'echo "$?" >"$out/exit"' EXIT
export TMPDIR="$PWD/.runtime/tmp" XDG_CACHE_HOME="$PWD/.runtime/cache" CUDA_CACHE_PATH="$PWD/.runtime/cache/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$TORCHINDUCTOR_CACHE_DIR"
"$python_bin" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
    --log-dir "$out/torchrun" --redirects 3 --tee 0:3 -m tiangong_rehearsal.tracking.train --preset "$preset" \
    "${init[@]}" --reward-terms-every 10 \
    --wandb-project "${WANDB_PROJECT:-tiangong-rehearsal}" --wandb-name "$(basename "$out")" \
    --method sm --all-train --development --out "$out" --seed 43 --data-seed 1627 --iterations "$iterations" \
    --envs "$envs" --buffer-steps 512 --sm-steps 6 --policy-batch 512 --wm-width 768 --wm-batch 256 \
    --wm-updates 10 --warmup 40 --save-every 250 --eval-every 500 --eval-per-vendor 2 --eval-steps 125 --eval-repeats 3
