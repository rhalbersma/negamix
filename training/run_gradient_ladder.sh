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

for game in "${games[@]}"; do
    for seed in 0 42; do
        for batch in 1 17; do
            for mode in adam tabular analytic; do
                path="$root/$game-$mode-$batch-$seed"
                resume=()
                if [[ -f "$path/checkpoint.pt.gz" ]]; then
                    resume=(--resume)
                fi
                "$grad_python" "$module" --game "$game" --seed "$seed" --batch "$batch" \
                    --mode "$mode" --fits 256 --output "$path" "${resume[@]}"
            done
        done
    done
    # Gate either batching configuration, but require that configuration to pass for both seeds.
    if ! "$grad_python" - "$root" "$game" <<'PY'
import json
from pathlib import Path
import sys

root, game = Path(sys.argv[1]), sys.argv[2]
passing = []
for batch in (1, 17):
    checks = []
    for seed in (0, 42):
        trace = root / f'{game}-adam-{batch}-{seed}' / 'trace.jsonl'
        tail = [json.loads(line) for line in trace.read_text().splitlines()][-32:]
        worst = max(max(row['current'], row['average']) for row in tail)
        print(f'{game} K={batch} seed={seed}: tail max {worst:.6g}')
        checks.append(len(tail) == 32 and worst <= 1e-3)
    if all(checks):
        passing.append(batch)
print(f'{game}: passing batches {passing}')
raise SystemExit(0 if passing else 1)
PY
    then
        printf 'Stopped at the %s convergence gate.\n' "$game"
        break
    fi
done
