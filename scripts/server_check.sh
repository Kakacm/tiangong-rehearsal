#!/usr/bin/env bash
# Report hardware, storage and toolchain, then run the tracking test suite on the selected GPU.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
data_root=${TIANGONG_DATA:-"$root/data"}
data_dir=${TRACKING_DATA_DIR:-"$data_root/m2/human1m_100h"}
log_dir=${TRACKING_LOG_DIR:-"$data_root/tracking"}
python_bin=${TRACKING_PYTHON:-"$root/.venv/bin/python"}
usage="Usage: $0 [--gpu INDEX_OR_UUID] [--data DIR] [--logs DIR]"
while (($#)); do
    case "$1" in
        -h|--help) echo "$usage"; exit 0 ;;
        --gpu) export CUDA_VISIBLE_DEVICES="${2:?GPU index or UUID required}"; shift 2 ;;
        --data) data_dir=${2:?data directory required}; shift 2 ;;
        --logs) log_dir=${2:?log directory required}; shift 2 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done

hostname
uname -srmo
free -h
nvidia-smi --version
nvidia-smi --query-gpu=index,uuid,name,driver_version,compute_cap,memory.total,memory.free,utilization.gpu --format=csv
if command -v nvcc >/dev/null; then nvcc --version; fi
if command -v uv >/dev/null; then uv --version; else echo "uv missing"; fi
df -hT -l -x tmpfs -x devtmpfs -x squashfs
for p in "$root" "$data_dir" "$log_dir"; do
    test -d "$p" || { echo "Missing directory: $p" >&2; exit 1; }
    printf 'Mount for %s\n' "$p"
    findmnt -T "$p" -no TARGET,SOURCE,FSTYPE
    df -hT -- "$p" | tail -1
done
test -x "$python_bin" || { echo "Missing tracking Python: $python_bin (run scripts/setup_env.sh)" >&2; exit 1; }
cache=$(mktemp -d "${TMPDIR:-/tmp}/tracking-probe.XXXXXXXX")
trap 'rm -rf -- "$cache"' EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$cache" CUDA_CACHE_PATH="$cache/cuda"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} TIANGONG_DATA="$data_root"
"$python_bin" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"$python_bin" -m pytest -q -p no:cacheprovider "$root"/tests/test_tracking_*.py
