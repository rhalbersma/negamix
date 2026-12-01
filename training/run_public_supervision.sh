#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Run from the repository root with the archived 10,880-round checkpoints.
set -euo pipefail

output=${1:?pass an output directory}
anchors=${2:-results/public-selfplay/continuation}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training PYTHONDONTWRITEBYTECODE=1

"$python" - "$anchors" <<'PY'
import gzip
import json
from pathlib import Path
import sys
for seed in (0, 42):
    path = Path(sys.argv[1]) / f'leduc-512-10880-adam-17-{seed}' / 'trace.jsonl'
    if path.exists():
        trace = path.read_text()
    else:
        with gzip.open(path.with_suffix('.jsonl.gz'), 'rt') as stream:
            trace = stream.read()
    tail = [json.loads(line) for line in trace.splitlines()][-32:]
    if len(tail) != 32 or tail[-1]['iteration'] != 10880 or max(row['average'] for row in tail) >= .001:
        raise SystemExit(f'Seed {seed} has no sustained 10,880-round checkpoint')
PY

for stage in none value value-cfv value-cfv-belief; do
    jobs=()
    for seed in 0 42; do
        source="$anchors/leduc-512-10880-adam-17-$seed"
        dest="$output/leduc-aux-$stage-$seed"
        if [[ ! -f "$dest/checkpoint.pt.gz" ]]; then
            mkdir -p "$dest"
            cp "$source"/{checkpoint.pt.gz,checkpoint.pt.10880.observer.npy} "$dest/"
            if [[ -f "$source/trace.jsonl" ]]; then
                tail -1 "$source/trace.jsonl" > "$dest/trace.jsonl"
            else
                gzip -cd "$source/trace.jsonl.gz" | tail -1 > "$dest/trace.jsonl"
            fi
        fi
        args=(--variant public --game leduc --batch 17 --anneal .5 --cosine-fit
              --checkpoint-every 16 --fits 672 --steps 512 --resume --seed "$seed"
              --public-supervision "$stage" --output "$dest")
        if [[ "$stage" != none ]]; then args+=(--add-public-supervision); fi
        "$python" training/gradient_selfplay.py "${args[@]}" &
        jobs+=("$!")
    done
    for job in "${jobs[@]}"; do wait "$job"; done
    printf 'Completed public supervision stage %s.\n' "$stage"
done
