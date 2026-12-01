#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Run from the repository root.
set -euo pipefail

output=${1:?pass an output directory}
shift
grad_python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
games=(pennies rps perturbed kuhn kuhn13 leduc)
if (($#)); then games=("$@"); fi

"$grad_python" -m unittest -q test_gradient_selfplay.GradientTests.test_public_model_ignores_ranges_and_propagates_exact_belief
for game in "${games[@]}"; do
    for seed in 0 42; do
        for mode in adam tabular analytic; do
            path="$output/$game-$mode-17-$seed"
            resume=()
            if [[ -f "$path/checkpoint.pt.gz" ]]; then
                resume=(--resume)
            fi
            "$grad_python" training/gradient_selfplay.py --variant public --game "$game" --seed "$seed" \
                --mode "$mode" --batch 17 --fits 128 --steps 128 --anneal .5 --cosine-fit \
                --checkpoint-every 64 --output "$path" "${resume[@]}"
        done
    done
    if ! "$grad_python" - "$output" "$game" <<'PY'
import json
from pathlib import Path
import sys

root, game = Path(sys.argv[1]), sys.argv[2]
passed = []
for seed in (0, 42):
    path = root / f'{game}-adam-17-{seed}' / 'trace.jsonl'
    tail = [json.loads(line) for line in path.read_text().splitlines()][-32:]
    current = max(row['current'] for row in tail)
    average = max(row['average'] for row in tail)
    print(f'{game} / {seed}: tail current={current:.7g}, tail deployed={average:.7g}')
    passed.append(len(tail) == 32 and average < 1e-3 and (game == 'leduc' or current < 1e-3))
raise SystemExit(0 if all(passed) else 1)
PY
    then
        printf 'Stopped at the %s convergence gate.\n' "$game"
        break
    fi
done
