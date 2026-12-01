#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
set -euo pipefail

root=${1:?pass a persistent output directory}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training PYTHONDONTWRITEBYTECODE=1
common=(--variant public --game leduc --batch 17 --anneal .5 --cosine-fit --checkpoint-every 16)

for seed in 0 42; do
    path="$root/leduc-more-fit-final-adam-17-$seed"
    if [[ ! -f "$path/checkpoint.pt.gz" ]]; then
        mkdir -p "$path"
        cp results/public-selfplay/leduc-adam-17-"$seed"/{checkpoint.pt.gz,checkpoint.pt.2176.observer.npy,trace.jsonl.gz,config.json} "$path/"
    fi
    "$python" training/gradient_selfplay.py "${common[@]}" --seed "$seed" --fits 512 --steps 256 \
        --resume --more-fit-steps --output "$path"
    printf 'Recovered seed %s at 8,704 strategic rounds.\n' "$seed"
done

for seed in 0 42; do
    for mode in tabular analytic; do
        path="$root/leduc-final-$mode-17-$seed"
        resume=()
        if [[ -f "$path/checkpoint.pt.gz" ]]; then resume=(--resume); fi
        "$python" training/gradient_selfplay.py "${common[@]}" --seed "$seed" --fits 512 --steps 128 \
            --mode "$mode" "${resume[@]}" --output "$path"
    done
done

if "$python" - "$root" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = []
for seed in (0, 42):
    path = root / f'leduc-more-fit-final-adam-17-{seed}' / 'trace.jsonl'
    tail = [json.loads(line) for line in path.read_text().splitlines()][-32:]
    rows.append((tail[-1]['average'], max(row['average'] for row in tail)))
raise SystemExit(0 if max(v[0] for v in rows) < .0025 and max(v[1] for v in rows) >= .001 else 1)
PY
then
    for seed in 0 42; do
        source="$root/leduc-more-fit-final-adam-17-$seed"
        path="$root/leduc-512-fit-adam-17-$seed"
        if [[ ! -f "$path/checkpoint.pt.gz" ]]; then
            cp -r "$source" "$path"
        fi
        "$python" training/gradient_selfplay.py "${common[@]}" --seed "$seed" --fits 608 --steps 512 \
            --resume --more-fit-steps --output "$path"
        gate="$root/leduc-512-10880-adam-17-$seed"
        if [[ ! -f "$gate/checkpoint.pt.gz" ]]; then
            cp -r "$path" "$gate"
        fi
        "$python" training/gradient_selfplay.py "${common[@]}" --seed "$seed" --fits 640 --steps 512 \
            --resume --output "$gate"
        for mode in tabular analytic; do
            control="$root/leduc-control-10880-$mode-17-$seed"
            if [[ ! -f "$control/checkpoint.pt.gz" ]]; then
                cp -r "$root/leduc-final-$mode-17-$seed" "$control"
            fi
            "$python" training/gradient_selfplay.py "${common[@]}" --seed "$seed" --fits 640 --steps 128 \
                --mode "$mode" --resume --output "$control"
        done
    done
fi
