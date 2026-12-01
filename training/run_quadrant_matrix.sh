#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
set -euo pipefail

output=${1:?pass an output directory}
track=${2:?pass exact, materialized or procedural}
small_fits=${3:-128}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
archive=results/materialized-closed-loop
mkdir -p "$output"
if [[ ! -s "$output/parity.json" ]]; then
    "$python" training/quadrant_parity.py --archive "$archive" --output "$output/parity.json"
fi
if [[ ! -s "$output/charts/leduc.npz" ]]; then
    "$python" training/quadrant_matrix.py charts "$output/charts"
fi

if [[ "$track" == exact ]]; then
    for topology in materialized procedural; do
        if [[ "$topology" == materialized ]]; then quadrant=q1; else quadrant=q2; fi
        for game in pennies rps perturbed kuhn kuhn13 leduc; do
            path="$output/$quadrant/$game"
            if [[ ! -f "$path/checkpoint.pt.gz" ]]; then
                "$python" training/quadrant_matrix.py exact --game "$game" --topology "$topology" \
                    --chart "$output/charts/$game.npz" --output "$path"
            fi
        done
    done
    exit
fi
if [[ "$track" == materialized ]]; then
    quadrant=q3
elif [[ "$track" == procedural ]]; then
    quadrant=q4
else
    echo "unrecognized track $track" >&2
    exit 2
fi
for game in pennies rps perturbed kuhn kuhn13 leduc; do
    for seed in 0 42; do
        fits=$small_fits
        source="$archive/small/$game-$seed"
        if [[ "$game" == leduc ]]; then
            fits=128
            source="$archive/leduc-sparse-$seed"
        fi
        path="$output/$quadrant/$game-$seed"
        if [[ "$track" == materialized && ! -f "$path/checkpoint.pt.gz" ]]; then
            mkdir -p "$path"
            cp "$source/checkpoint.pt.gz" "$path/"
            gzip -dc "$source/trace.jsonl.gz" >"$path/trace.jsonl"
        fi
        resume=()
        if [[ -f "$path/checkpoint.pt.gz" ]]; then resume=(--resume); fi
        "$python" training/closed_loop_cfr.py --game "$game" --topology "$track" \
            --mode sparse --seed "$seed" --fits "$fits" --steps 128 --output "$path" \
            --chart "$output/charts/$game.npz" "${resume[@]}"
    done
done
