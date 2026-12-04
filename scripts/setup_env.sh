#!/usr/bin/env bash
# Link the robot assets, pinned IsaacLab/Newton sources and the data root, then create the uv environment.
#   --assets DIR robot models and camera calibration, linked as assets/   (default: $TIANGONG_ASSETS or ../tiangong-rehearsal-assets)
#   --deps DIR   directory with IsaacLab/, newton/ and newton-source.json  (default: $TIANGONG_DEPS or ../tiangong-rehearsal-deps)
#   --data DIR   datasets and run outputs, linked as data/                  (optional; otherwise export TIANGONG_DATA)
#   --core       skip the tracking extra (retarget and WAM only, no IsaacLab)
# Remaining arguments are passed to `uv sync`.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
assets=${TIANGONG_ASSETS:-"$root/../tiangong-rehearsal-assets"}
deps=${TIANGONG_DEPS:-"$root/../tiangong-rehearsal-deps"}
data=""
extras=(--extra tracking)
while (($#)); do
    case "$1" in
        --assets) assets=${2:?}; shift 2 ;;
        --deps) deps=${2:?}; shift 2 ;;
        --data) data=${2:?}; shift 2 ;;
        --core) extras=(); shift ;;
        *) break ;;
    esac
done

for p in robots/tiangong3_revo2_pro_silver/mujoco/robot.xml robots/dex/dex_hands.xml cameras/head_factory.json; do
    test -e "$assets/$p" || { echo "Missing $assets/$p" >&2; exit 1; }
done
if [[ "$(cd -- "$assets" && pwd)" != "$root/assets" ]]; then
    ln -sfn "$(cd -- "$assets" && pwd)" "$root/assets"
    echo "assets -> $(readlink "$root/assets")"
fi
if ((${#extras[@]})); then
    for p in newton-source.json newton/pyproject.toml IsaacLab/source/isaaclab/pyproject.toml; do
        test -e "$deps/$p" || { echo "Missing $deps/$p" >&2; exit 1; }
    done
    ln -sfn "$(cd -- "$deps" && pwd)" "$root/external"
    echo "external -> $(readlink "$root/external")"
fi
if [[ -n "$data" ]]; then
    test -d "$data" || { echo "Missing data directory: $data" >&2; exit 1; }
    ln -sfn "$(cd -- "$data" && pwd)" "$root/data"
    echo "data -> $(readlink "$root/data")"
fi
cd -- "$root"
uv sync "${extras[@]}" "$@"
