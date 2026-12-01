#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Run from the repository root. Resume a directory by passing the same arguments.
set -euo pipefail

root=${1:?pass an output directory}
shift
grad_python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
module=training/gradient_selfplay.py
games=(pennies rps perturbed kuhn kuhn13 leduc)
if (($#)); then games=("$@"); fi

run_case() {
    local path=$1
    shift
    local resume=()
    if [[ -f "$path/checkpoint.pt.gz" ]]; then
        resume=(--resume)
    fi
    "$grad_python" "$module" --output "$path" "${resume[@]}" "$@"
}

gate() {
    "$grad_python" - "$root" "$@" <<'PY'
import json
from pathlib import Path
import sys

root, game, label = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
passing = []
for batch in map(int, sys.argv[4:]):
    checks = []
    for seed in (0, 42):
        trace = root / f'{game}-{label}-{batch}-{seed}' / 'trace.jsonl'
        tail = [json.loads(line) for line in trace.read_text().splitlines()][-32:]
        worst = max(max(row['current'], row['average']) for row in tail)
        print(f'{game} {label} K={batch} seed={seed} tail maximum {worst:.6g}')
        checks.append(len(tail) == 32 and worst <= 1e-3)
    if all(checks):
        passing.append(batch)
print(f'{game} {label} passing batches {passing}')
raise SystemExit(0 if passing else 1)
PY
}

for game in "${games[@]}"; do
    for seed in 0 42; do
        for batch in 1 17; do
            for mode in adam tabular analytic; do
                run_case "$root/$game-$mode-$batch-$seed" --game "$game" --seed "$seed" \
                    --batch "$batch" --mode "$mode" --fits 256
            done
        done
    done
    # Gate either batching configuration, requiring both seeds to pass.
    if gate "$game" adam 1 17; then
        continue
    fi
    if [[ "$game" == kuhn || "$game" == kuhn13 ]]; then
        for seed in 0 42; do
            run_case "$root/$game-precision-17-$seed" --game "$game" --seed "$seed" \
                --batch 17 --fits 128 --steps 128 --anneal .5 --cosine-fit
        done
        if gate "$game" precision 17; then
            continue
        fi
    fi
    printf 'Stopped at the %s convergence gate.\n' "$game"
    break
done
