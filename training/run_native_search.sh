#!/usr/bin/env bash
# SPDX-License-Identifier: BSL-1.0
# Native search experiments (docs/native-search.md). Every timed run is a separate single-threaded process,
# run one at a time. Usage: bash training/run_native_search.sh OUT TRACK   (TRACK: b, c, deepen, d, all)
set -euo pipefail

out=${1:?pass an output directory}
track=${2:?pass a track name}
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
mkdir -p "$out/raw"
run() {
    local tag=$1
    shift
    if [ -e "$out/raw/$tag.jsonl" ] || [ -e "$out/raw/$tag.jsonl.gz" ]; then return 0; fi
    "$python" training/run_native_search.py "$@" --output "$out/raw/$tag.jsonl.part"
    mv "$out/raw/$tag.jsonl.part" "$out/raw/$tag.jsonl"
    gzip -9 "$out/raw/$tag.jsonl"
}

stage_b() {
    # Leduc search quality: full depth, fixed-profile boundary (diagnostic) and native nested equilibrium
    # boundaries at #67's round cut, plus the nested inner-budget and tolerance sensitivity.
    run leduc-full-materialized --game leduc --horizon full --rounds 1024
    run leduc-profile-round-materialized --game leduc --horizon round --rounds 1024
    for n in 32 128 256 512 2048; do
        run "leduc-nested$n-round-materialized" --game leduc --horizon round --boundary nested --nested-iterations "$n" --rounds 1024
    done
    run leduc-nestedtol1e-4-round-materialized --game leduc --horizon round --boundary nested \
        --nested-iterations 4096 --nested-tolerance 1e-4 --nested-check 16 --rounds 256
}

stage_c() {
    # Depth x iteration matrix (iteration budgets are the power-of-two samples of each run), both topologies.
    for topology in materialized procedural; do
        run "leduc-full-$topology" --game leduc --horizon full --rounds 1024 --topology "$topology"
        run "kuhn13-full-$topology" --game kuhn13 --horizon full --rounds 1024 --topology "$topology"
        for d in d1 d2 d3 d4 d5 d6 round; do
            run "leduc-profile-$d-$topology" --game leduc --horizon "$d" --rounds 1024 --topology "$topology"
            run "leduc-nested256-$d-$topology" --game leduc --horizon "$d" --boundary nested --rounds 1024 --topology "$topology"
        done
        for d in d1 d2; do
            run "kuhn13-profile-$d-$topology" --game kuhn13 --horizon "$d" --rounds 1024 --topology "$topology"
            run "kuhn13-nested256-$d-$topology" --game kuhn13 --horizon "$d" --boundary nested --rounds 1024 --topology "$topology"
        done
    done
}

deepen() {
    # Iterative deepening with explicit state provenance; controls: uninterrupted full depth (same problem).
    run leduc-full-control --game leduc --horizon full --rounds 384 --sample-every 32
    run kuhn13-full-control --game kuhn13 --horizon full --rounds 96 --sample-every 32
    for boundary in profile nested; do
        for reuse in cold policy compatible all; do
            for per in 32 128; do
                run "leduc-$boundary-deepen-d2-d4-full-$reuse-$per" --game leduc --horizon d2,d4,full \
                    --boundary "$boundary" --reuse "$reuse" --rounds "$per" --sample-every 8
                run "leduc-$boundary-deepen-d2-round-full-$reuse-$per" --game leduc --horizon d2,round,full \
                    --boundary "$boundary" --reuse "$reuse" --rounds "$per" --sample-every 8
            done
            run "kuhn13-$boundary-deepen-d1-d2-full-$reuse-32" --game kuhn13 --horizon d1,d2,full \
                --boundary "$boundary" --reuse "$reuse" --rounds 32 --sample-every 8
        done
    done
}

stage_d() {
    # LD6 smoke test: full depth against balanced exact boundaries; obs 2 deterrence regression.
    run ld6-full-materialized --game ld6 --horizon full --rounds 256
    for d in d2 d4 d6; do
        run "ld6-profile-$d-materialized" --game ld6 --horizon "$d" --rounds 256
    done
    for d in d4 d6; do
        run "ld6-nested32-$d-materialized" --game ld6 --horizon "$d" --boundary nested --nested-iterations 32 --rounds 32
    done
    run ld6-nested32-d2-materialized --game ld6 --horizon d2 --boundary nested --nested-iterations 32 --rounds 32
    run ld6-nested128-d6-materialized --game ld6 --horizon d6 --boundary nested --nested-iterations 128 --rounds 16
    run ld6-full-procedural --game ld6 --horizon full --rounds 64 --topology procedural
    run ld6-profile-d4-procedural --game ld6 --horizon d4 --rounds 64 --topology procedural
}

timing() {
    # Interleaved repeated single-core timing of the key configurations (load recorded).
    [ -e "$out/timing.json" ] || "$python" training/time_native_search.py --repeats 3 --output "$out/timing.json"
}

zero() {
    # Zero-range behaviour of the native equilibrium boundary (three-type control, #67's sparse Leduc tests).
    [ -e "$out/zero-range.json" ] || "$python" training/probe_native_zero_range.py --output "$out/zero-range.json"
}

s2() {
    # S2 (docs/native-search.md): deployed complete-strategy average as the primary metric, continuation storage,
    # resume parity, iterative deepening with exact reuse separated from heuristic transfer. Output under s2s3/.
    local base=$out
    out=$base/s2s3
    mkdir -p "$out/raw"
    run leduc-full --game leduc --horizon full --rounds 1024
    run kuhn13-full --game kuhn13 --horizon full --rounds 1024
    for d in d1 d2 d3 d4 d5 d6 round; do
        run "leduc-nested256-$d" --game leduc --horizon "$d" --boundary nested --rounds 1024
    done
    run leduc-nested32-round --game leduc --horizon round --boundary nested --nested-iterations 32 --rounds 1024
    for d in d1 d2; do
        run "kuhn13-nested256-$d" --game kuhn13 --horizon "$d" --boundary nested --rounds 1024
    done
    run ld6-full --game ld6 --horizon full --rounds 256
    for d in d2 d4 d6; do
        run "ld6-nested32-$d" --game ld6 --horizon "$d" --boundary nested --nested-iterations 32 --rounds 32
    done
    # exact reuse of an unchanged problem: checkpoint, fresh object, resume (traces equal the uninterrupted run)
    run leduc-nested256-d4-resumed --game leduc --horizon d4 --boundary nested --rounds 1024 --resume-at 100
    run leduc-nested256-d6-384 --game leduc --horizon d6 --boundary nested --rounds 384 --sample-every 16
    run leduc-full-384 --game leduc --horizon full --rounds 384 --sample-every 16
    run kuhn13-full-96 --game kuhn13 --horizon full --rounds 96 --sample-every 8
    # heuristic transfer across changed horizons (provenance rule)
    for reuse in cold policy compatible all average; do
        run "leduc-nested-ladder-d2-d4-d6-$reuse" --game leduc --horizon d2,d4,d6 --boundary nested --reuse "$reuse" \
            --rounds 128 --sample-every 16
        run "leduc-nested-ladder-d2-round-full-$reuse" --game leduc --horizon d2,round,full --boundary nested \
            --reuse "$reuse" --rounds 128 --sample-every 16
        run "kuhn13-nested-ladder-d1-d2-full-$reuse" --game kuhn13 --horizon d1,d2,full --boundary nested \
            --reuse "$reuse" --rounds 32 --sample-every 8
    done
    [ -e "$out/storage.json" ] || "$python" training/storage_native_search.py --output "$out/storage.json"
    [ -e "$out/decomposition.json" ] || "$python" training/decompose_deployed_loss.py --output "$out/decomposition.json"
    out=$base
}

s3c() {
    # S3c, provisional evaluation before commit: the previous continuation re-evaluated at the new ranges, accepted
    # when its exact conditional gap <= tolerance, otherwise corrected by a fresh solve; then the update commits.
    local base=$out
    out=$base/s2s3/s3c
    mkdir -p "$out/raw"
    for d in round d2 d4; do
        run "leduc-nested256-$d-always" --game leduc --horizon "$d" --boundary nested --rounds 1024
        for tol in 1e-2 1e-3 1e-4; do
            run "leduc-nested256-$d-provisional$tol" --game leduc --horizon "$d" --boundary nested --rounds 1024 \
                --provisional-tolerance "$tol"
        done
        # cheaper first evaluation by iterations: 16-iteration solve continued up to 256 while the gap exceeds 1e-3
        run "leduc-nested256-$d-continue1e-3" --game leduc --horizon "$d" --boundary nested --rounds 1024 \
            --nested-tolerance 1e-3 --nested-check 16
    done
    run ld6-nested32-d4-always --game ld6 --horizon d4 --boundary nested --nested-iterations 32 --rounds 32
    run ld6-nested32-d4-provisional1e-3 --game ld6 --horizon d4 --boundary nested --nested-iterations 32 --rounds 32 \
        --provisional-tolerance 1e-3
    out=$base
}

s5_0() {
    # S5-0: re-run the S4 reference rows with outcome instrumentation (tolerance met vs budget exhausted).
    local base=$out
    out=$base/s5/s5-0
    mkdir -p "$out/raw"
    local leduc=(--game leduc --boundary nested --rounds 1024 --forced)
    for d in round d2 d4; do
        run "leduc-$d-always" --horizon "$d" "${leduc[@]}"
        run "leduc-$d-s3c-reuse1e-2" --horizon "$d" "${leduc[@]}" --provisional-tolerance 1e-2
        run "leduc-$d-s3c-continue1e-3" --horizon "$d" "${leduc[@]}" --nested-tolerance 1e-3 --nested-check 16
        run "leduc-$d-fixed16-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 16, "tolerance": 1e-2}'
    done
    local ld6=(--game ld6 --horizon d4 --boundary nested --nested-iterations 32 --rounds 32 --forced)
    run ld6-d4-always "${ld6[@]}"
    run ld6-d4-s3c-reuse1e-2 "${ld6[@]}" --provisional-tolerance 1e-2
    run ld6-d4-s3c-continue1e-3 "${ld6[@]}" --nested-tolerance 1e-3 --nested-check 4
    run ld6-d4-fixed4-t1e-2 "${ld6[@]}" --adaptive '{"rule": 0, "low": 4, "check": 4, "tolerance": 1e-2}'
    out=$base
}

s5a() {
    # S5a: exact historical replay (log replay, re-run, query-time) storage and time scaling.
    mkdir -p "$out/s5/s5a"
    [ -f "$out/s5/s5a/replay.json" ] || "$python" training/replay_scaling.py --output "$out/s5/s5a/replay.json"
}

s5b() {
    # S5b: compact commitments, exact LP witnesses at the deployed prefix.
    mkdir -p "$out/s5/s5b"
    [ -f "$out/s5/s5b/witnesses.json" ] || "$python" training/commitment_witnesses.py --output "$out/s5/s5b/witnesses.json"
}

s5c() {
    # S5c: asymptotic memory accounting and the always-solve + commitment option.
    mkdir -p "$out/s5/s5c"
    [ -f "$out/s5/s5c/scaling.json" ] || "$python" training/scaling_assessment.py --output "$out/s5/s5c/scaling.json"
}

s4() {
    # S4: adaptive continuation budgets and acceptance (docs/native-search.md S4). Output under s4/.
    local base=$out
    out=$base/s4
    mkdir -p "$out/raw"
    local leduc=(--game leduc --boundary nested --rounds 1024 --forced)
    for d in round d2 d4; do
        run "leduc-$d-always" --horizon "$d" "${leduc[@]}"
        run "leduc-$d-s3c-reuse1e-2" --horizon "$d" "${leduc[@]}" --provisional-tolerance 1e-2
        run "leduc-$d-s3c-continue1e-3" --horizon "$d" "${leduc[@]}" --nested-tolerance 1e-3 --nested-check 16
        run "leduc-$d-fixed16-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 16, "tolerance": 1e-2}'
        run "leduc-$d-fixed16-t1e-3" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 16, "tolerance": 1e-3}'
        run "leduc-$d-fixed64-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 64, "tolerance": 1e-2}'
        run "leduc-$d-fresh16-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 16, "reuse": false, "tolerance": 1e-2}'
        run "leduc-$d-previous-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 1, "low": 16, "tolerance": 1e-2}'
        run "leduc-$d-range-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 2, "low": 16, "high": 64, "threshold": 0.1, "tolerance": 1e-2}'
        run "leduc-$d-surprise-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 3, "low": 16, "high": 64, "threshold": 0.08, "tolerance": 1e-2}'
        run "leduc-$d-suspense-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 4, "low": 16, "high": 64, "threshold": 4.5, "tolerance": 1e-2}'
        run "leduc-$d-fragility-t1e-2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 5, "low": 16, "high": 64, "threshold": 0.1, "tolerance": 1e-2}'
        run "leduc-$d-decreasing" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 16, "tolerance": 0.1, "power": 0.5}'
        run "leduc-$d-budget2" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 16, "tolerance": 1e-2, "budget": 2.0}'
        run "leduc-$d-typed" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 16, "tolerance": 1e-2, "tremble": 0.01, "tremble_tolerance": 1e-3}'
        run "leduc-$d-typed-decreasing" --horizon "$d" "${leduc[@]}" --adaptive '{"rule": 0, "low": 16, "tolerance": 0.1, "power": 0.5, "tremble": 0.01, "tremble_tolerance": 1e-3}'
    done
    run leduc-full --game leduc --horizon full --rounds 1024
    local ld6=(--game ld6 --horizon d4 --boundary nested --nested-iterations 32 --rounds 32 --forced)
    run ld6-d4-always "${ld6[@]}"
    run ld6-d4-s3c-reuse1e-2 "${ld6[@]}" --provisional-tolerance 1e-2
    run ld6-d4-s3c-continue1e-3 "${ld6[@]}" --nested-tolerance 1e-3 --nested-check 4
    run ld6-d4-fixed4-t1e-2 "${ld6[@]}" --adaptive '{"rule": 0, "low": 4, "check": 4, "tolerance": 1e-2}'
    run ld6-d4-fragility-t1e-2 "${ld6[@]}" --adaptive '{"rule": 5, "low": 4, "high": 16, "check": 4, "threshold": 0.1, "tolerance": 1e-2}'
    run ld6-d4-decreasing "${ld6[@]}" --adaptive '{"rule": 0, "low": 4, "check": 4, "tolerance": 0.1, "power": 0.5}'
    run ld6-d4-typed "${ld6[@]}" --adaptive '{"rule": 0, "low": 4, "check": 4, "tolerance": 1e-2, "tremble": 0.01, "tremble_tolerance": 1e-3}'
    run ld6-full --game ld6 --horizon full --rounds 256
    [ -e "$out/typed-errors.json" ] || "$python" training/typed_error_audit.py --output "$out/typed-errors.json"
    out=$base
}

s3() {
    # S3: oracle-guided unbalanced trees (S3a) and corrective re-search with explicit state handling (S3c).
    local dir=$out/s2s3/s3
    mkdir -p "$dir"
    sel() {
        local tag=$1
        shift
        if [ -e "$dir/$tag.jsonl.gz" ]; then return 0; fi
        "$python" training/run_selective_search.py "$@" --output "$dir/$tag.jsonl.part"
        mv "$dir/$tag.jsonl.part" "$dir/$tag.jsonl" && gzip -9 "$dir/$tag.jsonl"
    }
    # S3a, Leduc, fixed-profile (uniform, implicit) boundary: only the prefix is stored.
    for rule in d2 reach uniform; do
        sel "leduc-profile-$rule" --game leduc --start d2 --boundary profile --rule "$rule" --stages 120 --rounds 256
    done
    for seed in 0 1 2; do
        sel "leduc-profile-random$seed" --game leduc --start d2 --boundary profile --rule random --seed "$seed" \
            --stages 120 --rounds 256
    done
    # S3a, Leduc, nested equilibrium boundary (deployment: exact complete-strategy average, oracle storage).
    for rule in d2 reach uniform; do
        sel "leduc-nested-$rule" --game leduc --start d2 --boundary nested --rule "$rule" --stages 10 --rounds 256
    done
    for seed in 0 1 2; do
        sel "leduc-nested-random$seed" --game leduc --start d2 --boundary nested --rule random --seed "$seed" \
            --stages 10 --rounds 256
    done
    # S3a, LD6 smoke tests.
    for rule in d2 reach uniform; do
        sel "ld6-profile-$rule" --game ld6 --start d2 --boundary profile --rule "$rule" --stages 12 --rounds 64
    done
    sel ld6-profile-random0 --game ld6 --start d2 --boundary profile --rule random --seed 0 --stages 12 --rounds 64
    for rule in d2 reach; do
        sel "ld6-nested-$rule" --game ld6 --start d2 --boundary nested --nested-iterations 32 --rule "$rule" \
            --stages 5 --rounds 32
    done
    # S3c, corrective re-search after a provisional reduction: transfer of state across the corrected horizon.
    for transfer in cold policy all discount average; do
        sel "leduc-profile-d2-correct-$transfer" --game leduc --start d2 --boundary profile --rule d2 \
            --transfer "$transfer" --stages 120 --rounds 64
        sel "leduc-nested-d2-correct-$transfer" --game leduc --start d2 --boundary nested --rule d2 \
            --transfer "$transfer" --stages 10 --rounds 128
    done
    [ -e "$out/s2s3/interaction.json" ] || "$python" training/interaction_d2.py --output "$out/s2s3/interaction.json"
}

case "$track" in
b) stage_b ;;
c) stage_c ;;
deepen) deepen ;;
d) stage_d ;;
timing) timing ;;
s2) s2 ;;
s3) s3 ;;
s3c) s3c ;;
s4) s4 ;;
s5-0) s5_0 ;;
s5a) s5a ;;
s5b) s5b ;;
s5c) s5c ;;
zero) zero ;;
all) stage_b; stage_c; deepen; stage_d; timing; zero ;;
*) echo "Unknown track: $track" >&2; exit 2 ;;
esac
