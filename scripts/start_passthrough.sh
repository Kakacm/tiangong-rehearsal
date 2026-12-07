#!/usr/bin/env bash
# Launch the 8-GPU SuperMimic hand-passthrough run after checking the confirmed hand codec.
# Usage: start_passthrough.sh [CONFIRMATION] [CODEC_WEIGHTS] [SPLIT_MANIFEST] [RESUME_RECEIPT]
set -euo pipefail
cd "$(dirname "$0")/.."
data=${TIANGONG_DATA:-data}
run=$data/tracking/hand_passthrough
preflight=$data/tracking/preflight_v1
confirmation=${1:-"$preflight/confirmation.json"}
weights=${2:-"$preflight/codec/weights.pt"}
splits=${3:-"$run/reference_cache/manifest.json"}
out="$run/h20-passthrough-v1"
receipt=${4:-}
preset=passthrough_v1
python_bin=.venv/bin/python
"$python_bin" - "$confirmation" "$weights" "$splits" "$preset" <<'PY'
import hashlib, json, math, sys
from pathlib import Path

from tiangong_rehearsal.tracking.config.presets import run_preset

check, weights, splits = map(Path, sys.argv[1:4])
preset = run_preset(sys.argv[4]).algo
data = json.loads(check.read_bytes())
split = json.loads(splits.read_bytes())
gate = data["check"]["gate"]
if not (data["passed"] and data["threshold"] == .02 and set(gate) == {"robot","human"}
        and all(math.isfinite(x) and 0 <= x <= .02 for x in gate.values())):
    sys.exit("Independent two-encoder reconstruction gate did not pass")
for path, key in ((weights,"weights_sha256"), (splits,"cache_sha256")):
    if hashlib.sha256(path.read_bytes()).hexdigest() != data[key]:
        sys.exit(f"Fingerprint mismatch: {path}")
reserved = {s for s,g in zip(split["sources"],split["groups"]) if g == 2}
if not reserved or set(data["source_ids"]) != reserved:
    sys.exit("Confirmation source IDs differ from split manifest")
if any(data.get(key) != getattr(preset, key) for key in ("context_dim", "hand_geometry", "hand_weight")):
    sys.exit("Confirmed hand codec differs from the training preset")
PY
init=(--codec "$weights")
if [[ -n "$receipt" ]]; then
    read -r checkpoint checkpoint_sha < <(python3 - "$receipt" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_bytes())
print(r["checkpoint_file"], r["checkpoint_sha256"])
PY
)
    init=(--warm-start "$checkpoint" --warm-start-sha256 "$checkpoint_sha")
    out="$run/h20-passthrough-v1-resumed"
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
    "${init[@]}" --codec-splits "$splits" --reward-terms-every 10 \
    --wandb-project "${WANDB_PROJECT:-tiangong-rehearsal}" --wandb-name "$(basename "$out")" \
    --method sm --all-train --development --out "$out" --seed 43 --data-seed 1627 --iterations 30000 \
    --envs 512 --buffer-steps 512 --sm-steps 6 --policy-batch 512 --wm-width 768 --wm-batch 256 \
    --wm-updates 10 --warmup 40 --save-every 250 --eval-every 500 --eval-per-vendor 2 --eval-steps 125 --eval-repeats 3
