#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# A separate 512-step control, upstream states and original experiments are preserved.
set -euo pipefail

output=${1:?pass the matrix directory}
topology=${2:?pass materialized or procedural}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
if [[ "$topology" == materialized ]]; then
    quadrant=q3
elif [[ "$topology" == procedural ]]; then
    quadrant=q4
else
    echo "unrecognized topology $topology" >&2
    exit 2
fi
if [[ $# -ge 3 ]]; then
    shift 2
    games=("$@")
else
    games=(pennies rps perturbed kuhn kuhn13)
fi
for game in "${games[@]}"; do
    for seed in 0 42; do
        source="$output/$quadrant/$game-$seed"
        path="$output/$quadrant-512/$game-$seed"
        if [[ ! -f "$path/checkpoint.pt.gz" ]]; then
            if ! grep -q '^{"rounds": 2176,' "$source/trace.jsonl"; then
                echo "128-step source has not reached 2,176 rounds" >&2
                exit 1
            fi
            mkdir -p "$path"
            cp "$source/checkpoint.pt.gz" "$path/"
            cp "$source/trace.jsonl" "$path/"
        fi
        "$python" training/closed_loop_cfr.py --game "$game" --topology "$topology" \
            --mode sparse --seed "$seed" --fits 176 --steps 512 --output "$path" \
            --chart "$output/charts/$game.npz" --resume --more-steps
    done
done
