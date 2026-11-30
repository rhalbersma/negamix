# Counterfactual commitments for compositional Negamix

License: Boost Software License 1.0.

## Scope

This milestone extends PR #30's sparse root security map and reuses the established explicit-history tree and strategic update. PR #26 supplies an independent Leduc resolving reference. The PR #29 frozen checkpoints and deployment stay intact. The scalar root optimization and the local certificate have different domains. A child replacement uses a vector over opponent entry sequences.

## The local message

The adapter nominates a public boundary by its observation ID. It represents the forest of all explicit histories with that observation. Its roots are prefix-free and its descendants are closed under both players' information sets. Reject a boundary that fails closure. Chance and forced revelation do not consume strategic depth. A balanced local cutoff retreats if it would split any information set. Observation labels, legal decisions, and chance weights belong to the adapter.

Let `i` resolve a closed forest `H`. Two roots share an incoming coordinate when player `i` has the same last own action sequence at both. Let `x` contain the absolute probability of those ancestor action sequences, excluding chance and the opponent's actions. For each editable own action, the local coordinate in `z` is the action's absolute realization mass, starting from the appropriate `x` and following own perfect-recall parent flow. Order the constant incoming coordinates first. Zero entry reach produces zero descendant flow. Recover behavior by dividing by own action mass and keep the incumbent for zero-mass rows.

The opponent entry coordinates `e` are the distinct last opponent action sequences immediately before the forest. Prior actions by the opponent are excluded from the local value. A rank or private state only needs a separate cap when the opponent can route a different exterior sequence to it. When no opponent action precedes the forest, the dummy empty sequence can pool the entry totals. Hidden distinctions remain in the explicit histories and inside information sets. This differs from collapsing to a scalar when multiple exterior sequences can choose whether to enter.

For each terminal path in the forest, multiply the opponent payoff by absolute chance and the fixed local suffix probabilities of the resolving seat. The resulting coefficient connects the terminal's last editable hero sequence, or incoming coordinate if none, to its last opponent sequence in the forest, or entry row if none. Summing these coefficients gives the sparse matrix `A_H`. Conditioning on a selected entry and maximizing opponent flow within the forest gives

```text
B_e(x, sigma) = max over feasible local opponent continuations at entry e
                of the sum of opponent terminal payoffs times chance
                times absolute hero action reach
```

The implementation contracts `A_H z` and then backs up opponent sequences, taking a maximum only after pooling compatible histories. This is the branch-local analogue of PR #30. No realized private state is sent to the strategic solver. Its maps pool all histories according to the adapter.

The downward message is the pair `(x, b)`, plus a boundary, seat, and version identity. `b_e` is the opponent's permitted counterfactual best-response value at entry e. It either comes from the current incumbent or is an explicitly supplied feasible inherited cap. The upward witness comprises the chosen behavior, exact entry values or certified upper bounds, and the versions to which they apply. Raw local candidate information and diagnostic work counters are separate. Optimizer reach into the forest also tracks the other seat's outside action reach, to form the candidate objective. Certificate messages exclude that opponent reach.

## Composition proposition

Assume a finite two-player zero-sum perfect-recall game, exact chance, legal realization plans, a closed forest, and a one-seat replacement with fixed ancestor reach. For every fixed feasible exterior opponent strategy the old and new global responses can be decomposed as

```text
outside payoff + sum over e of exterior opponent realization(e) * B_e(x, sigma).
```

Closure makes inside choices independently optimizable after the exterior strategy is fixed. Own-action perfect recall makes the exterior opponent realization common across each entry. These factors are nonnegative and at most one. If every entry value under the replacement is at most the incumbent value, the expression cannot increase for any exterior strategy. Maximizing over the same exterior strategy set proves global unilateral safety. Both resolving seats can be updated by separate tests because each opponent best response depends on the other seat alone. For disjoint closed siblings the contribution bounds compose. Overlapping regions require sequential revalidation.

If a cap `b_e` is looser than the incumbent, it guarantees the assigned budget rather than strict improvement over that incumbent. The benchmark allocates tight entry caps from the incumbent and uses an explicit fallback. For a separate approximate update with verified or allowed component error `eps_e`, global opponent BR increase is bounded by the sum of positive component overruns. Summing those overruns across deployments gives a conservative error ledger and half its two-seat total bounds the exploitability increase. The implementation uses FP64 with local roundoff allowance 3 × 10⁻¹⁵ payoff units, records measured positive overruns, and independently tests the full policy after each experimental phase. The statement of exact monotonicity is in exact arithmetic.

Changing only ancestor policy can change `x`, even when `A_H` remains unchanged. Recompute the contraction and bind the new entry caps. A certified ancestor update evaluates its own currently installed descendants before changing reach. Previously optimized descendants are simply part of that fixed continuation. A later descendant resolve receives a fresh message under the new ancestor reach. This makes sequential child–ancestor–child schedules safe even though a previous child's certificate is generally invalid under the new reach.

## Counterexamples and versioning

- In the hidden-type example, parent hero reach changes from `(1/4, 3/4)` to `(3/4, 1/4)`. The same child replacement changes opponent value by −1/4 and +1/4 respectively. Exact fractions are checked. The coefficient map can be reused, while the point certificate is rejected.
- In the competing-entry example, opponent cap changes `(+1/2, -1)` reduce their sum. The opponent selects entry only on the favorable type, raising global payoff by 1/2. Componentwise commitments reject this move.
- Separate tests exercise zero-reach activation, accepted child–parent–child updates, changed caps and suffixes, inconsistent closure, sibling reordering with real updates, and inconclusive scout re-search.

A cache identity covers the structural boundary, seat, editable set and covered fixed own continuation. Changes to sibling policies outside the forest leave it valid. Own reach changes require contraction but no coefficient rebuild. Own covered suffix changes invalidate the whole local map. Other-seat changes can affect candidate profile values even when the certificate map remains valid. A candidate profile cache therefore tracks both players' fixed local suffixes. Partial reconstruction by re-embedding unaffected frontier blocks is possible because terminal coefficients sum, but the prototype rebuilds the affected local forest. It performs no whole-game best response in deployment.

A sufficient region certificate uses convex positive homogeneity in x for a fixed proposed policy. Evaluate the proposal on each unit entry vector, and compare its componentwise values with the corresponding payoff of one feasible incumbent opponent continuation. If every basis inequality holds, subadditivity implies safety relative to the incumbent for every nonnegative reach. This can fail even when there is a good point-specific move. The changed-reach counterexample correctly fails this stronger test. The benchmark uses point certificates and revalidates reach.

## Implementation and accounting

The traversal prepares explicit child messages after its parent is certified, and enters the child before visiting the next branch. The candidate uses the PR #30 backup with multiple roots and absolute entry opponent reach, plus the unchanged CFR+ or signed DCFR update. The full-depth perfect-information path shares its negamax backup. Exact cutoff profile cache misses and local matrix construction can still traverse omitted local histories. Counts and wall clocks charge both. The certificate reuses local sparse maps and searches a realization ray. Supporting slopes constrain the feasible interval, followed by deterministic candidate points inside that interval. Both vector caps and summed local improvement must be checked before deployment.

Construction costs scale with the covered explicit local forest once per changed scope. A reach-only contraction uses sparse multiply and an opponent-information-set backup; it does not traverse those explicit histories. The persistent cache stores branch maps, leaf profiles, layouts, and only the active strategic rows of the local optimizer. The recorded working-set bytes count those arrays and the incumbent. Process RSS also includes runtime, compilation, traces, and static topology. The timings are for the existing Python/Numba infrastructure.

## Reproduce

Stage the per-game unzipped neural checkpoints and raw training traces from PR #29. Also stage the per-game `*-search.jsonl.gz` and `*-controls.json.gz` from PR #30, renaming them to `GAME-root.jsonl.gz` and `GAME-follows.json.gz`. Use the refined PR #30 version for Kuhn/Leduc and the primary version for matrices. Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2`.

```bash
python training/test_negamix_nested.py -v
python training/test_generic_negamix.py -v
python training/test_generic_neural_ladder.py -v
for game in pennies rps perturbed kuhn leduc fixtures; do
  python training/run_negamix_nested.py --inputs inputs --game "$game" \
    --suite composition --output composition
done
```

## Measured composition

The primary evaluation applied two-ply, four-iteration local updates. It covered both optimizers, three seeds, four training stages, and both frozen readouts in every ladder game. The independent scorer evaluated **524** deployed configurations, including **28** exact-Nash cases. Neither seat's global best-response value rose. The largest accumulated local FP64 allowance used was **1.37 × 10⁻¹⁶ payoff units**. The highest exact-Nash exploitability was **3.47 × 10⁻¹⁰ micro-units**. All 192 standard Leduc boundary/seat values matched PR #26 after conversion from chips and aggregation by the predecessor sequence. PR #29's six structural tests, PR #30's eight tests, and ten new nested tests passed.

| Game | Frozen cases | Improved over direct | Improved over this operator's root-only pass |
| --- | ---: | ---: | ---: |
| Matching Pennies | 48 | 29 | 0 |
| RPS | 48 | 36 | 0 |
| Perturbed RPS | 48 | 34 | 0 |
| Kuhn | 48 | 45 | 42 |
| Standard Leduc | 48 | 48 | 48 |

For converged realization averages, median exploitability changed from **0.551 to 0.353 µBB/hand** in Kuhn and from **0.836 to 0.801 µBB/hand** in Leduc. Complete policy construction took **5.72 ms** and **199.80 ms** respectively. The matched archived PR #30 root setting took **0.40 ms** and **0.68 ms**. All 48 Leduc cases improved on its score, with higher deployment cost. No tested converged average beat both measured further-training controls after complete cost was charged. One Leduc case at an earlier stage did beat both. Equal-quality comparisons use actual PR #30 follow-up and archived training data, and retain unobserved crossings as censored.

![Nested composition versus root quality and cost](../results/generic-nested-composition/composition-quality-compute.png)

The reach-change probe independently rebuilt each sampled response matrix after modifying only an ancestor policy. Reuse produced the exact same entry vector in all 253 trials. For Leduc the median charged cache-hit contraction took **50 µs**, versus **297 µs** rebuilding the branch with the same conditioned inputs. The cache reduces revaluation work. Cold complete-policy construction still touches too many independently prepared boundaries. The median numeric search cache was about **1.88 MB** per converged Leduc case. The archived process RSS measurements include libraries, JIT compilation and experiment records.

The immediate composition gate passed. Improvements in computational scaling require incremental branch assembly or a tighter certificate schedule. The negative root comparison supplies a reference for the subsequent anytime, deepening and scout experiments.
