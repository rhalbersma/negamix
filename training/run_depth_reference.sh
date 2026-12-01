#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
set -euo pipefail

out=${1:?pass an output directory}
track=${2:?pass core, deepening, or frozen}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
mkdir -p "$out/runs"
run() {
    local tag=$1
    shift
    "$python" training/run_recursive_depth.py "$@" --output "$out/runs/$tag.jsonl"
}
case "$track" in
core)
    for game in kuhn kuhn13; do
        for mode in equilibrium profile; do
            for depth in 1 2; do
                run "$game-$mode-d$depth" --game "$game" --mode "$mode" --horizon "$depth"
            done
        done
        run "$game-full" --game "$game" --horizon full --rounds 256
    done
    for mode in equilibrium profile; do
        run "leduc-$mode-round" --game leduc --mode "$mode" --horizon round --rounds 256
    done
    run leduc-full --game leduc --horizon full --rounds 1024
    run leduc-caps-round --game leduc --horizon round --entry-caps
    "$python" training/probe_recursive_leaf.py --output "$out/mechanism.json"
    ;;
deepening)
    for game in kuhn kuhn13; do
        for reuse in cold policy compatible; do
            run "$game-deepen-$reuse" --game "$game" --horizon 1,2,full --reuse "$reuse" --rounds 32 --sample-every 8
        done
    done
    for mode in equilibrium profile; do
        for reuse in cold policy compatible; do
            run "leduc-$mode-deepen-$reuse" --game leduc --mode "$mode" --horizon 2,round,full \
                --reuse "$reuse" --rounds 32 --sample-every 8
        done
    done
    ;;
frozen)
    # Fetch these refs in an isolated checkout before running this track.
    old=2548014b85c2969c17523c2a9facd9c5e3ca583d
    later=d471b8f3477d066e28fedefd3ab665382be6fcee
    archive="$out/archived"
    mkdir -p "$archive"
    git archive "$old" training | tar -x -C "$archive"
    git show "$old:results/local-search-rl/checkpoints/leduc-cfrd-round-T256-s0.pt.gz" >"$archive/older.pt.gz"
    git show "$later:results/four-quadrant-completion/endurance/leduc-42/checkpoint.pt.gz" >"$archive/later.pt.gz"
    export PYTHONPATH="training:$archive/training"
    run leduc-neural-older --game leduc --mode neural --horizon round --blueprint "$archive/older.pt.gz" \
        --neural "$archive/older.pt.gz" --rounds 32 --sample-every 8
    run leduc-neural-later --game leduc --mode neural --horizon round --blueprint "$archive/later.pt.gz" \
        --neural "$archive/older.pt.gz" --rounds 32 --sample-every 8
    for stage in older later; do
        for mode in profile equilibrium; do
            run "leduc-$stage-$mode-round" --game leduc --mode "$mode" --horizon round \
                --blueprint "$archive/$stage.pt.gz" --rounds 64 --sample-every 8
        done
        run "leduc-$stage-profile-full" --game leduc --horizon full \
            --blueprint "$archive/$stage.pt.gz" --rounds 64 --sample-every 8
    done
    ;;
*) echo "Unknown track: $track" >&2; exit 2 ;;
esac
