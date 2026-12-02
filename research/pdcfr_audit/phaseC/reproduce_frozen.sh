#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Run from the repository root with PYTHONPATH including training/.
set -eu
output=${1:?pass an output directory}
phase="$PWD/research/pdcfr_audit/phaseC"
python=${PYTHON:-python3}
mkdir -p "$output"
output=$(cd "$output" && pwd)
for script in c1_invariant c1_onestep c1_user_mproof c3_fallback_exercise c3_witness_exercise; do
    "$python" "$phase/$script.py" > "$output/$script.txt"
done
for game in pennies rps perturbed kuhn kuhn13 leduc ld6; do
    c2=4000
    c3=2000
    case "$game" in
        leduc) c2=3000; c3=3000 ;;
        ld6) c2=300; c3=300 ;;
    esac
    "$python" "$phase/c2_virtual.py" "$game" "$c2" "$output/c2_$game.npz" > "$output/c2_$game.txt"
    "$python" "$phase/c3_run.py" "$game" "$c3" "$output/c3_$game.json" > "$output/c3_$game.txt"
done
(cd "$output" && "$python" "$phase/c3_clones.py" 20000 > c3_clones.txt)
