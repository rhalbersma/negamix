# Bounded disposable strategic cache

This milestone stacks on the implicit rule adapter. Each session has a configurable byte budget, LRU or FIFO replacement, and a zero-cache mode. The table jointly accounts for public-forest roots, local prefix layouts, profile leaves, sparse response maps, continuation books, and optional scout approximations. The ordinary and incrementally reconstructed response maps are independently selectable from coordinated proposals. The ordered index uses a per-entry charge and shared immutable game data is charged outside the table. The budget governs retained entries. An in-flight prefix, candidate, or replacement book can require additional scratch space.

## State and certificate

The indispensable state is the incumbent policy, cumulative safety ledger, and the per-scope CFR state and iteration clocks when optimizer persistence is enabled. None of these are stored in the replacement table. Diagnostic tracing has a separate configurable bounded length and can be disabled. These bounds do not establish an overall process memory bound because the current strategic schema, incumbent and optimizer state can grow with the number of visited information sets and scopes.

A structure key includes the public boundary and cutoff, and includes the hero seat for an opponent response map. Scope is relative to the session's immutable game and action ordering. A continuation map reuses coefficients on a fixed-hero-suffix version match. A stale incremental book is removed from the table before rebuilding affected blocks and charging the updated entry. A profile cutoff uses a separate version based on both seats' fixed suffix policies. Caps and absolute own entry realization are read from the current incumbent. Changing ancestor reach leaves coefficients valid and still requires revaluation. If a recomputation is oversized or evicted, the invocation may use it and the next invocation recomputes it.

For a fixed scope and fixed suffix, every leaf adds a deterministic payoff coefficient to the corresponding last hero and opponent sequences. Entry realization weights enter through the local plan, so eviction changes neither the plan nor the exact support over opponent replies. Every proposed replacement passes the same per-opponent-entry cap test on exact coefficients and retains the incumbent as fallback. Cache retention alone cannot change either the feasible set or a local CFR iterate. Arbitrary eviction of regrets or realization averages would define a different optimizer and was excluded.

## Reproduction

Use the checkpoint extraction and environment from the implicit traversal milestone. The paired ladder runs use exact Nash plus the frozen seed 0 and 42 realization-average checkpoints for both optimizers. Compare PRs #30–34 via the archived same-checkpoint references and PR #35's contemporaneous explicit and implicit controls. The 0–256 KiB sweep uses the same incremental mapper for all capacities and disables coordination. The Leduc locality control measures repeated visits to public observation 5, consecutive sampled hands, and complete depth-first passes. On complete passes it also includes 1 MiB and 4 MiB. The first call is archived separately. Every deployed policy is verified by an independent complete two-seat best response.

~~~sh
for game in pennies rps perturbed kuhn leduc; do
  python training/run_negamix_implicit.py --cache --inputs inputs --game "$game" \
    --references results/negamix-incremental-response/raw --output cache-runs
done
python training/probe_negamix_transposition.py --inputs inputs --output cache-runs/locality.jsonl.gz
python training/report_negamix_implicit.py --raw cache-runs --experiment cache --output cache-report
PYTHONPATH=training python -m unittest test_negamix_transposition test_negamix_implicit \
  test_generic_negamix test_generic_neural_ladder test_negamix_nested test_negamix_block_cache \
  test_negamix_directions
~~~

## Results

All cache settings produced identical policies, two-seat best responses, and exploitability over 476 complete-policy records. All 196 exact Nash records passed the 1 micro-BB/hand gate. The worst was 1.42e-9 micro-BB/hand, and the largest per-seat best-response increase across the benchmark was 1.14e-15 payoff units. Four cache-specific tests exercised eviction, stale suffixes, changed ancestor reach, scouting, and exact incumbent fallback. The full suite passed 35 tests. The archive includes another 280 sampled hand records.

The six-policy PR #35 Leduc median and the four-policy cache median refer to different checkpoint samples. The four cache cases ended at a median 1.686 micro-BB/hand in all settings. There was no change in strategic quality from evicting computation. The zero-cache cold and warm complete-policy medians were 360.7 and 362.7 ms, and sampled hands took 51.2 ms. With 256 KiB LRU these were 438.4, 416.4, and 56.1 ms. The same 106,797 successor edges were generated per complete pass at every budget in the ladder sweep. In Kuhn, the working set fit at 256 KiB. Warm complete-policy median time dropped from 8.33 to 2.23 ms and sampled hand time stayed near 4 ms.

| Leduc locality control, warm median | 0 KiB | 16 KiB | 64 KiB | 256 KiB | 1 MiB | 4 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete policy | 360.9 ms | | | 421.2 ms | 426.8 ms | 444.1 ms |
| Sampled hand | 58.14 ms | 60.51 ms | 64.78 ms | 64.19 ms | | |
| Repeated public boundary | 1.64 ms | 2.04 ms | 0.41 ms | 0.44 ms | | |

In the repeated-boundary control, the retained footprint peaked at 34,318 bytes and cached calls generated zero successors. All 70 warm lookups hit at 64 or 256 KiB. Exact certification still ran on every call. Across complete passes there were no warm table hits through 4 MiB. This is consistent with the reuse distance of a repeated full depth-first scan exceeding the available capacity. Sampled hand paths had few hits and no measured edge-count reduction at up to 256 KiB.

Leduc retained 6,912 incumbent array bytes, a median 41,904 optimizer array bytes for these complete passes, and 16,128 strategic schema array bytes plus the Python public/coordinate catalog and rule objects. There were no permanent explicit-history arrays. The loaded frozen width-64 feature weights occupy 58,368 array bytes, and each archived score head occupies another 9,288 bytes when resident during readout. Profile leaves, local layouts, maps, and blocks are included in the disposable table's charged size. Separate traced complete-policy peaks at 0, 64 and 256 KiB LRU were 0.99, 1.26 and 1.45 MB, including the deployed incumbent, optimizer, adapter, in-flight scratch and diagnostics. Tracing is an application allocation measurement after JIT warmup. Process-wide JIT, runtime and native allocator storage are outside the traced figures. All data and both plots are in results/negamix-bounded-transposition.

The result establishes a bounded disposable cache and an eviction-safe incumbent for the tested ladder. It leaves optimizer growth and full-engine memory-bounded convergence open. A local reuse workload demonstrated a speedup, while neither the sampled Leduc hands nor complete depth-first passes demonstrated a matched-compute advantage.

