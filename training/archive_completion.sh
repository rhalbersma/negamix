#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Copy the completion runs (traces gzipped, latest and milestone checkpoints with strategic arrays, network
# weights and persistent Adam moments) from a working directory into results/four-quadrant-completion.
set -euo pipefail
work=${1:?working directory}
dest=results/four-quadrant-completion
mkdir -p "$dest"
for section in q3-persistent q4-persistent q3-512 q4-512 q4 endurance; do
    [[ -d "$work/$section" ]] || continue
    for run in "$work/$section"/*/; do
        name=$(basename "$run")
        # only the cells this PR produced (Codex's archived q3/q4 cells stay in results/four-quadrant-convergence)
        if [[ "$section" == q4 && "$name" != kuhn13-* && "$name" != leduc-* ]]; then continue; fi
        out="$dest/$section/$name"
        mkdir -p "$out"
        [[ -f "$run/trace.jsonl" ]] && gzip -c "$run/trace.jsonl" > "$out/trace.jsonl.gz"
        for ckpt in "$run"/*.pt.gz; do [[ -f "$ckpt" ]] && cp "$ckpt" "$out/"; done
    done
done
for f in fit-diagnostic.json persistent-parity.json; do [[ -f "$work/$f" ]] && cp "$work/$f" "$dest/"; done
du -sh "$dest"
