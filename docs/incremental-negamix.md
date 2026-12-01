# Incremental response-map reconstruction in Negamix

License: Boost Software License 1.0.

## Scope and implementation

The local security map remains the PR #31 sequence-payoff map. Its row keys are opponent entry or action sequences. Its column keys are absolute resolving-player entry or editable action sequences. Partition the terminal coefficients by the public cutoff observation. A constant block contains terminals reached before the cutoff. Each suffix block has a stable frontier recipe, fixed own policy dependencies and a sparse coefficient contribution.

The map equals the sum of those blocks. Responses from different blocks can use the same opponent information set, so sum the coefficients in compatible sequence coordinates *before* maximizing over opponent continuations. Summing separate block best responses would alter the strategic problem. A dependency index maps changed fixed policy rows to affected blocks. Include dependencies on zero-weight paths that could gain mass later. A canonical balanced addition tree recomputes only ancestors of changed blocks. Repeated changes recombine fresh terms instead of accumulating floating-point subtract-and-add drift.

Four identities matter. The adapter supplies the structural state key and the compatible sequence coordinates. The block cache validates the fixed own continuation. Ancestor reach can change any time and only requires a new contraction. A point certificate also requires the current reach and entry-cap fingerprint and still goes through the original exact acceptance routine. The branch map, profile cache and layouts are disposable. The incumbent, error ledger and valid optimizer state are separate. A capacity-two cache test evicts and rebuilds matrices, checks a previously recorded witness again under its unchanged conditions, and verifies that the incumbent and strategy state survive disposal. It establishes correctness of cache replacement, with no bound on total search memory.

The new assembler receives a successor adapter. Suffix traversal works depth first and retains stable frontier recipes plus compressed coefficients, with no additional permanent successor topology. The compatibility adapter still reads PR #29's compiled arrays. This moves the boundary between the game adapter and cache while leaving the underlying explicit-history representation in place.

## Scope reconstruction

There are 680 paired probes across Kuhn and Leduc, including single and multiple row changes, with CSR addition nodes and compact sorted coefficient nodes. Independent full construction gives the same coefficients to a maximum absolute discrepancy of **5.56 × 10⁻¹⁷**. All entry-vector checks pass. The compact Leduc single-row cohort visits **33.1%** of the histories visited by a full rebuild.

| Leduc map operation | Full rebuild | CSR blocks | Compact blocks |
| --- | ---: | ---: | ---: |
| Cold construction | 239 µs | 524 µs | 347 µs |
| One fixed row changed | 251 µs | 157 µs | 99 µs |
| Reach-only revaluation | — | 15 µs | 15 µs |

The full-rebuild column uses the paired compact cohort as its comparison. Each row reports medians of repeated timed operations. The compact tree speeds arithmetic and avoids per-node CSR materialization. It still stores coefficient arrays at multiple levels, so the accounted Leduc cache arrays were **12.3×** the standalone CSR map at the median versus **11.3×** for the CSR tree in this small-map cohort. These ratios count the arrays stored by the map book. They are distinct from session memory or process RSS.

## Four-way end-to-end ablation

All five ladder games contribute both optimizers and both readouts, with every converged checkpoint from seeds 0, 42 and 43 and seed 0 at the earlier archived stages. Include the exact-Nash cases and the deterministic negamax and signaling fixtures. Each case runs two persistent two-ply passes of four local iterations. Sampled online work instead solves only public boundaries encountered on actual simulated hands. The probe follows both players in the game fixture and selects the realized information-set row only after solving. It uses four successive hands per seed and optimizer with a persistent session.

Of **1,088** complete-policy checkpoints, **112** are exact Nash. The worst Nash score is **1.42 × 10⁻⁹ micro-units**. The largest observed increases in either seat's exact best-response payoff are **1.00 × 10⁻¹⁵** and **1.14 × 10⁻¹⁵** payoff units. All 27 structural tests passed, including negamax, the frozen ladder's structural controls and compositional safety.

| Leduc converged averages | First exploitability (µBB/hand) | Complete first pass | Warm second pass | Sampled decision | Sampled hand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged nested operator | 0.801 | 133.6 ms | 77.3 ms | 1.39 ms | 8.27 ms |
| Coordinated directions | 0.564 | 574.6 ms | 488.2 ms | 9.05 ms | 40.95 ms |
| Compact blocks | 0.801 | 144.1 ms | 65.1 ms | 1.47 ms | 8.87 ms |
| Combined | 0.564 | 619.7 ms | 543.9 ms | 8.68 ms | 45.80 ms |

The blocks-only arm retained the median Leduc quality while reducing warm map setup from **18.3 to 10.9 ms** and the complete warm pass by about **16%**. The cold setup and sampled Leduc hands were slower. In Kuhn blocks reduced sampled hand time from **1.93 to 1.79 ms**. Coordinated directions produced larger quality gains and remained dominated by their own solver cost. The combined arm retained these gains and reduced suffix work but did not reduce overall Leduc latency. Numeric retained buffers for the Leduc warm policy run rose from **1.89 MB to 2.49 MB** in the block-only mode.

![Leduc quality versus complete search time and the rebuild probe](../results/negamix-incremental-response/quality-and-rebuild-cost.png)

The six archived matched Leduc averages are **0.831 µBB/hand in 0.68 ms** for the PR #30 root setting, **0.801 in 200 ms** for PR #31 nested composition and **0.816 in 152 ms** for the PR #32 selective setting. Those clocks come from their original runs. The unchanged and altered arms in the table are timed together on this instance. Matched-compute references use the observed PR #29 and #30 neural and tabular continuations. Their first crossings and censored cases remain in the raw rows. The direction study separately prices gains against the unrestricted local LP. A lower exact score here does not establish a general compute advantage over archived root search or further training.

## Accounting and remaining topology cost

For the fixed Leduc fixture, the adapter load measured **19.5 ms**, of which **4.17 ms** was the explicit indexing call. That call alone does not include creating the earlier explicit objects. The resulting 1,936-history topology consumes **274,816 array bytes**. These are one-time costs alongside the timed search rows, which include branch setup on a loaded game after JIT warmup. Peak process RSS includes compilation and archived traces. Policy timings charge neural decoding, map construction and maintenance, local updates, certification and recurrence through descendants. Independent full-policy best-response scoring is timed separately. Online latency is measured along sampled hands with the already loaded frozen blueprint, with direct single-observation decode and batch preparation reported separately.

This experiment removes repeated explicit suffix walks on unchanged branches, and reports the visits avoided. It does not isolate a causal speedup from removing the entire old topology because the benchmark still uses that topology. A rules-generated adapter and a replacement for the eager layout and sequence indexing are the next steps toward the implicit graph. Use the same coordinate, reach and cap contract and compare complete cost including initialization. The measured cache policy does not prove bounded-memory convergence.

## Reproduce

Use the PR #29 frozen checkpoint ZIPs and training traces. Stage the PR #30 primary matrix and refined poker raw search and control files as `GAME-pr30.jsonl.gz` and `GAME-follows.json.gz`. Stage the PR #31 and #32 raw summary files as `GAME-pr31.jsonl.gz` and `GAME-pr32.jsonl.gz`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python training/test_negamix_block_cache.py -v
python training/probe_negamix_blocks.py --output blocks.jsonl.gz
for game in fixtures pennies rps perturbed kuhn leduc; do
  python training/run_negamix_efficiency.py --inputs inputs --game "$game" --output runs
done
python training/report_negamix_efficiency.py --runs runs --blocks blocks.jsonl.gz --output report
```
