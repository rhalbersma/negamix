#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Run from the repository root.
set -euo pipefail

output=${1:?pass an output directory}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training

run() {
    local path=$1
    shift
    local resume=()
    if [[ -f "$path/checkpoint.pt.gz" ]]; then resume=(--resume); fi
    "$python" training/closed_loop_cfr.py --steps 128 --output "$path" "${resume[@]}" "$@"
}
for seed in 0 42; do
    for mode in joint sparse teacher; do
        run "$output/leduc-$mode-$seed" --game leduc --mode "$mode" --seed "$seed" --fits 128
    done
done
"$python" - "$output" <<'PY'
import json
from pathlib import Path
import sys
for seed in (0, 42):
    path = Path(sys.argv[1]) / f'leduc-sparse-{seed}' / 'trace.jsonl'
    tail = [json.loads(line) for line in path.read_text().splitlines()][-32:]
    if len(tail) != 32 or max(row['deployed'] for row in tail) >= .001:
        raise SystemExit(f'Seed {seed} missed the Leduc gate')
PY
"$python" - "$output/public-leduc.npz" <<'PY'
from belief_bootstrap_game import Benchmark
from closed_loop_graph import write_public_chart
import sys
write_public_chart(Benchmark('leduc'), sys.argv[1])
PY
for seed in 0 42; do
    for topology in materialized procedural; do
        source="$output/leduc-sparse-$seed"
        dest="$output/topology/$topology-$seed"
        if [[ ! -f "$dest/checkpoint.pt.gz" ]]; then
            mkdir -p "$dest"
            cp "$source/checkpoint.pt.gz" "$dest/"
            tail -1 "$source/trace.jsonl" > "$dest/trace.jsonl"
        fi
        args=()
        if [[ "$topology" == procedural ]]; then
            args=(--chart "$output/public-leduc.npz" --switch-topology)
        fi
        run "$dest" --game leduc --mode sparse --seed "$seed" --fits 160 --topology "$topology" "${args[@]}"
    done
    dest="$output/pr56/$seed"
    if [[ ! -f "$dest/checkpoint.pt.gz" ]]; then
        mkdir -p "$dest"
        cp results/public-selfplay/continuation/leduc-512-10880-adam-17-"$seed"/{checkpoint.pt.gz,checkpoint.pt.10880.observer.npy,trace.jsonl.gz,config.json} "$dest/"
    fi
    "$python" training/gradient_selfplay.py --variant public --game leduc --batch 17 --anneal .5 --cosine-fit \
        --checkpoint-every 16 --seed "$seed" --fits 672 --steps 512 --resume --output "$dest"
done
for game in pennies rps perturbed kuhn kuhn13; do
    for seed in 0 42; do
        run "$output/small/$game-$seed" --game "$game" --mode sparse --seed "$seed" --fits 48
    done
done
