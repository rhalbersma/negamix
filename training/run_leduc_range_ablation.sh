#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Run from the repository root in the training environment.
set -euo pipefail

output=${1:?pass an output directory}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
checkpoint=results/gradient-selfplay-baseline/leduc-exact-regret-17-0/checkpoint.pt.gz

"$python" -m unittest -q test_gradient_selfplay.GradientTests.test_decoded_strategy_is_invariant_to_both_ranges_in_leduc

for context in live fixed; do
    flags=()
    if [[ "$context" == fixed ]]; then
        flags=(--fixed-strategy-ranges)
    fi
    "$python" training/leduc_stationary_memory.py "$checkpoint" "$output/stationary-$context" "${flags[@]}"
    "$python" training/leduc_stationary_memory.py "$checkpoint" "$output/stationary-$context-both" \
        --both-contexts "${flags[@]}"
done

common=(--game leduc --batch 17 --fits 128 --checkpoint-every 64)
for seed in 0 42; do
    # Reverse the order on seed 42 to balance any run-order effects.
    contexts=(live fixed)
    if [[ "$seed" == 42 ]]; then
        contexts=(fixed live)
    fi
    for context in "${contexts[@]}"; do
        flags=()
        if [[ "$context" == fixed ]]; then
            flags=(--fixed-strategy-ranges)
        fi
        "$python" training/gradient_selfplay.py "${common[@]}" --seed "$seed" \
            --steps 128 --anneal .5 --cosine-fit "${flags[@]}" --output "$output/leduc-$context-$seed"
    done
done

# Match the original seed-0 constant-fit storage factorial already archived in #56.
for arm in none exact-regret exact-average exact-both; do
    "$python" training/gradient_selfplay.py "${common[@]}" --fixed-strategy-ranges \
        --ablation "$arm" --output "$output/leduc-fixed-$arm-0"
done
