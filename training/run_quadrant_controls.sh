#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Joint-fitting control at the primary matrix's original budget.
set -euo pipefail

output=${1:?pass the matrix directory}
topology=${2:?pass materialized or procedural}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
archive=results/materialized-closed-loop
if [[ "$topology" == materialized ]]; then
    quadrant=q3-joint
elif [[ "$topology" == procedural ]]; then
    quadrant=q4-joint
else
    echo "unrecognized topology $topology" >&2
    exit 2
fi
if [[ $# -ge 3 ]]; then
    shift 2
    games=("$@")
else
    games=(pennies rps perturbed kuhn kuhn13 leduc)
fi
for game in "${games[@]}"; do
    for seed in 0 42; do
        path="$output/$quadrant/$game-$seed"
        if [[ "$quadrant" == q3-joint && "$game" == leduc && ! -f "$path/checkpoint.pt.gz" ]]; then
            source="$archive/leduc-joint-$seed"
            mkdir -p "$path"
            cp "$source/checkpoint.pt.gz" "$path/"
            gzip -dc "$source/trace.jsonl.gz" >"$path/trace.jsonl"
        fi
        resume=()
        if [[ -f "$path/checkpoint.pt.gz" ]]; then resume=(--resume); fi
        "$python" training/closed_loop_cfr.py --game "$game" --topology "$topology" \
            --mode joint --seed "$seed" --fits 128 --steps 128 --output "$path" \
            --chart "$output/charts/$game.npz" "${resume[@]}"
    done
done
