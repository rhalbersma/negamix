# Negamix implicit scaling ladder

The five standard games and frozen readouts remain the correctness ladder in the throughput milestone. This milestone adds 13 parameter settings with exact perfect-recall, two-player, zero-sum rules and exact hidden-state enumeration. No frozen neural weights are changed. All larger-game policies start from the same deterministic 64-step tabular alternating CFR+ realization average in each game. Local search and matched further training branch independently from that state.

## Game dimensions

| Family | Controlled changes | Fixed controls |
| --- | --- | --- |
| Rank Leduc | 3, 4 and 5 ranks at two raises; 2 versus 3 raises at three ranks | Two copies per rank, standard two-round betting sizes, public rank revelation |
| Liar's Dice | 2 versus 3 faces with four bids; 4 versus 6 bids with three faces; 4 faces and eight bids as the top case | One private die per seat, increasing legal bids, exact challenges, no wild faces |
| Private-target board | 4 versus 5 squares at depth 3; depth 3 versus 4 at 5 squares; 2 versus 3 private targets; public-only control | Alternating mark placement on unused squares; terminal payoff is the difference of ownership bonuses |
| Transposition ablation | Ordered-public-action or canonical physical-board key | Identical rules, strategic observability, policy, and 256-entry template limit |

Some rule parameters have natural secondary effects. Raising the Leduc cap or allowing more dice bids changes both maximum strategic depth and legal branching. The board controls vary depth, available squares, and private types one at a time. The board's transposition ablation varies which physical contexts can share a template without changing any game rule.

On the board, different orders can reach equal ownership masks for the two seats. Those masks determine the available marks and their resulting masks. This is a genuine physical transposition. An immutable template holds only legal mark and next-mask pairs. Each caller still attaches the correct public action sequence, hidden target, chance, and two own sequence coordinates. Keying a CFR policy, counterfactual value, or safety constraint only by board masks would conflate perfect-recall information sets. The physical cache never stores those quantities.

The newly parameterized explicit reference compiles the same rule semantics into a complete tree and uses the independent compiled array backend for CFVs, exact best responses and search. This separates representation and algorithm effects. The three-rank, two-raise Leduc is also checked against the previous independent standard game adapter. Its extra histories are the split private deal nodes. The board's physical equivalence and ordinary full-depth negamax have standalone tests. Exact global checks are diagnostic and applied to every deployed search policy.

## Measurement

Measure cold application adapter and session setup, two root-only passes, two complete-policy passes, and two sampled online hands separately. The JIT is warmed outside application timing, including the complete and root-only call paths. For board template variants the physical cache is emptied before each independent timed sequence. Later calls in a sequence retain bounded state. Exact search traverses every compatible private context. Sampling occurs only in the simulated actual hand. Deploy the pooled strategy and select its realized information-set row after resolving.

A full implicit two-seat CFV pass streams the game with one combined visit to each state. The explicit two-seat control uses the existing compiled evaluator for each seat. The raw series preserve each profile and search work counter, visited prefix nodes, generated edges and certificate times. Explicit successors are already materialized, so per-pass generated-edge counts apply to the implicit path only. Prefix nodes per second use summed logged optimization time. Certificate accounting includes entry-map construction and associated response checks. All allocated history arrays, retained search arrays, and tracked application peaks are recorded separately. Peak tracing uses separate executions and excludes process-wide JIT and native storage. Board template entry counts are reported independently of the strategic response cache and are capped at 256.

The tabular comparison is further alternating CFR+ from the same state, with its time allowance set to cumulative online search cost. The first hand charges the application adapter and session setup. The policy in the second hand inherits any certified first-hand updates. Use the actual completed training iterations within budget and measure their exact realization-average exploitability. A 50,000-iteration cap is explicitly marked if reached. This is a tabular compute reference on larger games, with no neural retraining. The two budgets are not extrapolated to a claimed asymptotic speedup.

## Reproduction

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python training/probe_negamix_scaling.py --game all --output scaling
python training/report_negamix_scaling.py --experiment scaling --raw scaling --output scaling-report
PYTHONPATH=training python -m unittest test_negamix_scaling test_negamix_throughput \
  test_negamix_transposition test_negamix_implicit test_generic_negamix \
  test_generic_neural_ladder test_negamix_nested test_negamix_block_cache test_negamix_directions
~~~

The plots and raw JSONL streams are stored under results/negamix-scaling. Ratios compare matching settings within each game. The experiments use a small parameter ladder and a single timed replay per setting. They support workload-specific conclusions about relative scaling, without a fitted asymptotic law.

 
## Results

All 13 settings completed 239 archived records. The tested search policies agree with the explicit reference to within 2e-12 per action probability. Separate regression tests cover standard Leduc's independent game rules, pooled hidden-information best replies, the board transposition, and exact full-depth negamax in the perfect-information control.

| Game | Explicit histories | Adapter explicit / implicit (ms) | Root search explicit / implicit (ms) | Traced peak explicit / implicit (MB) |
| --- | ---: | ---: | ---: | ---: |
| 3-rank Leduc, raise cap 2 | 1,939 | 12.49 / 7.52 | 3.40 / 18.81 | 1.43 / 0.36 |
| 5-rank Leduc, raise cap 2 | 9,381 | 47.93 / 22.67 | 11.46 / 82.13 | 6.81 / 1.23 |
| Liar's Dice, 4 faces and 8 bids | 8,181 | 45.75 / 18.31 | 9.96 / 72.47 | 6.36 / 1.47 |
| Board, 5 squares, depth 4, 3 private types | 1,858 | 9.40 / 5.70 | 3.91 / 24.06 | 1.30 / 0.48 |

The Leduc rank ladder shows a relative startup and allocation advantage as hidden cardinality grows. The implicit share of traced peak declined from 25% to 18%. The root-search runtime ratio grew from 5.5× to 7.2×. In the 5-rank game, the two complete backends both visited 166,628 optimizer prefix nodes per pass and produced the same quality. The implicit pass additionally generated 178,745 edges and the first pass took 887 ms versus 304 ms. The implicit certificate and map work took about 643 ms versus 214 ms. At 256 KiB the implicit first pass recorded 785 lookups and no hits. Exact two-seat full backups in that game took 25.43 ms streaming versus 0.155 ms compiled, so native rule enumeration and terminal coefficient accumulation remain plausible kernel targets. Strategies, certificates and global best responses are held fixed in this comparison.

For the largest hidden board case, canonical masks reduced physical template misses from 86 to 56 in the first root pass. Replay generated the same successor edges and the same strategy. The first root call took 21.73 ms with canonical masks versus 20.22 ms with the history key. A physical cache hit reuses legal moves and resulting masks. It still constructs the caller's strategic context and does not avoid coefficient accumulation or certificate work.

Further CFR+ had lower exact exploitability in 46 of 52 primary backend-by-hand records. The six search wins correspond to three game-by-hand points tested by both backends. Two are on the perfect-information board, and one is the second hand of the two-face Liar's Dice control. No comparison reached the training iteration censor. The measured implicit advantage is in topology storage and application startup. Neither the larger Leduc variants nor the board transposition experiment establishes a general matched-compute search advantage.
