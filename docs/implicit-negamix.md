# Implicit Negamix traversal

This milestone replaces the permanent explicit history graph on the new search path. The original adapter stays available as an independent differential reference. Neural checkpoints are read-only.

## Representation and certificate

A rule state records the acting seat, the public action/revelation path, private ranks where applicable, and local betting or outcome state. Transitions return immutable successors, so returning from a recursive call restores the previous state. An information-set key is the public observation label and the acting seat's private rank. Each of the two sequence identities is the last own information-set/action pair. The traversal context carries those identities and absolute chance mass, independently of private deal and public observation. Matrix games conceal the first player's action before the second player's decision. Leduc enumerates physical-deck multiplicities in rank space, including every compatible board and excluding impossible boards.

The adapter builds a public decision catalog and discovers the frozen checkpoint's strategic row order in a one-time streaming pass. It stores strategic parent sequences and occurrence counts. It allocates no adjacency table during that pass. For a requested public path, prefix-compatible replay generates its private roots. All members of an information set share that path and the same public action depth in these five games, so a descendant public forest or uniform public cutoff cannot enter only part of an information set. A per-cutoff occurrence check enforces this premise. A future adapter that allows information sets to cross public paths will need a stronger closure algorithm.

The solver builds temporary numerical arrays for the requested depth-limited prefix and streams the continuation. A full-depth root request can still allocate a full-size temporary prefix. The response mapper accumulates exact terminal contributions by the last opponent sequence and the last editable hero sequence. It folds any fixed hero suffix probabilities into those coefficients. Each term includes **absolute** chance mass. Hero entry realization and opponent entry best-response caps remain separate from the coefficients. Certification and fallback are shared with PRs #31–34. Optional PR #34 continuation books retain encoded frontier paths and sparse coefficients. They release the prefix after construction. Coordinated directions and incremental reconstruction can be switched independently.

The whole-policy oracle still needs all relevant sequence coordinates and exhaustive end-of-game strips. It pools each best response over complete information sets before maximizing. Local search does not call that diagnostic. Python successor generation, repeated replay, and the complete readout grid are material costs. The checkpoint loader in the experiment uses the explicit adapter to check the original features. The implicit search consumes the resulting frozen policy array and has no explicit-adapter dependency.

## Reproduction and data

Use the archived PR #29 checkpoint ZIPs and raw evaluation traces already in the stack. PR #30 root search and PRs #31–34 are recorded as archived comparisons in the raw rows. Their clocks are from previous runs. This experiment runs a fresh PR #31–style explicit baseline in the same process, with matching two-ply, four-iteration passes. The seed 0 realization averages additionally test optional coordination. All final checkpoints use both optimizers and both current and realization-average readouts. Exact-Nash fixtures run with both optimizers. The independent random replay includes perfectly observed and signaling games, with zero-reach actions.

The complete time includes application adapter construction, frozen batch readout, session setup, and elapsed search. The warm pass records its incremental runtime. JIT compilation is warmed separately. Online latency is measured on full sampled hands for both seats. First-hand raw records carry adapter/setup and neural readout time separately. Independent exact global best-response verification is reported separately from deployed search. Peak and retained allocation are a separate Python/NumPy tracemalloc run after JIT warmup. These figures do not measure process-wide resident memory or native allocator and JIT overhead.

The results/negamix-implicit-graph/raw directory contains the policy, hand, traced-memory and independent differential streams. The adjacent JSON and plot summarize them.

~~~sh
mkdir -p inputs implicit-runs
for archive in results/generic-neural-ladder/*-checkpoints.zip; do
  unzip -oq "$archive" -d inputs
done
cp results/generic-neural-ladder/*-raw.json.gz inputs/
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for game in pennies rps perturbed kuhn leduc; do
  python training/run_negamix_implicit.py --inputs inputs --game "$game" \
    --references results/negamix-incremental-response/raw --output implicit-runs
done
python training/probe_negamix_implicit.py --output implicit-runs/differential.jsonl.gz
python training/report_negamix_implicit.py --raw implicit-runs \
  --experiment implicit --output implicit-report
PYTHONPATH=training python -m unittest test_negamix_implicit test_generic_negamix \
  test_generic_neural_ladder test_negamix_nested test_negamix_block_cache test_negamix_directions
~~~

## Results

The 1,557-record independent differential includes exact matches in policy, response coefficients, entry reach, entry caps and 2,808 per-seat certificates. The largest CFV difference was 5.56e-17 payoff units. The largest exact best-response difference between adapters was 4.45e-16. Across 540 complete-policy records and 220 sampled hands, the no-coordination implicit policies matched the explicit complete policies with or without incremental reconstruction. All 140 exact Nash records stayed below 1 micro-BB/hand, with a maximum of 1.42e-9 micro-BB/hand in Leduc. The largest per-seat best-response increase in the complete-policy benchmark was 1.14e-15 payoff units.

For the six Leduc final realization averages, the no-coordination median was 0.828 micro-BB/hand after two passes on all three configurations.

| Leduc median | Explicit | Implicit | Implicit with blocks |
| --- | ---: | ---: | ---: |
| Adapter construction | 26.31 ms | 5.86 ms | 5.86 ms |
| Cold complete policy | 162.0 ms | 299.6 ms | 399.0 ms |
| Warm complete-policy pass | 74.5 ms | 279.3 ms | 233.7 ms |
| Sampled decision | 1.37 ms | 3.43 ms | 4.79 ms |
| Sampled hand, both seats | 9.41 ms | 41.86 ms | 46.10 ms |
| Complete-policy traced peak | 4.71 MB | 1.04 MB | 4.07 MB |
| Persistent history adjacency and per-history arrays | 265,600 B | 0 B | 0 B |
| Static strategic arrays | 9,216 B | 16,128 B | 16,128 B |

The no-coordination implicit path generated a median 47,193 successor edges per complete-policy pass and 9,572 per hand in standard Leduc. The cold streaming discovery phase generated 2,175 edges, including the public catalog pass. Optional blocks cut the warm full-pass costs relative to the uncached implicit implementation. They increased cold and sampled hand costs in this replay. The controlled coordination subset reached a median 0.522 micro-BB/hand after the second pass and used more wall time. This establishes topology independence for these rules with the existing certificate. The measured implementation gives up throughput to reduce retained topology and memory.

