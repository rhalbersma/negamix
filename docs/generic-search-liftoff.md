# Generic recursive search and measured lift-off

License: Boost Software License 1.0.

## Scope

This milestone extends the explicit-history tree, strategic step and frozen readouts in PR #29. PR #24 established the original Leduc cold-start control. PR #25 showed that exact values against a frozen profile can produce unsafe deployed policies. PR #26 supplied the safe nested Leduc reference and its incoming-reach conventions. The PR #27 specification and the PR #28 pilot describe separate zero-lookahead baselines. Their archived results and all strategic network weights remain unchanged.

The candidate-generation kernel uses the same depth-first traversal for finite cutoff and terminal recursion. Calls distinguish strategic depth and iteration count. A legal action consumes one level. Exogenous chance and information-revelation branches participate in the conditional expectation without consuming depth. A cutoff retreats globally to the earliest split information set if its histories straddle the requested depth. The matrix games have two strategic levels in their explicit histories, with the second seat unable to observe the first choice.

Depth-zero inference reads a single frozen public observation and private channel directly. Positive-depth calls back up expanded actions and chance. The perfect-information case selects the maximum of child values in the parent's perspective and negates a child value when the controlling seat changes. A shared subtree fixture checks the semantics on its expanded history graph. The prototype traverses that graph without transposition caching. In imperfect information, counterfactual action values are pooled using absolute chance and the opponent's action reach. At full depth the local update uses PR #29's signed DCFR or CFR+ strategic step. Structural tests match twelve full-depth updates and their realization averages against the canonical kernel for both algorithms on all five games. Certified deployment and raw equilibrium optimization are separate modes. Finite accepted moves have no general convergence theorem.

## Search contract

A profile cutoff reports conditional payoff for each hidden history under a frozen continuation policy. It is exact for backing up the frozen pair, and can score candidate changes confined to the prefix under the same frozen suffix. It carries insufficient information about unrestricted deviations. For example, an opponent guessing a hidden type can earn `max(x0,x1)` at incoming reach `x`. The two entries can vary as an upstream policy changes. A mixed guessing policy reports `(x0+x1)/2`, which agrees at an equal reach and can disagree sharply after a change. The signaling fixture pools both types at each public signal.

The stronger root message for player `i` represents a security function of the player's editable realization plan `x`:

```text
F_i(x) = max over opponent realization plans y of y^T A_i x
```

Construction folds terminal payoffs, exact chance, and the resolving player's unchanged suffix probabilities into a sparse sequence-payoff map `A_i`. Each row is an opponent sequence. Its coefficient contains all compatible histories. Each column is a prefix sequence of the resolving player, plus the constant root unit. Online contraction produces the opponent sequence payoffs. A reverse pass through opponent information sets gives the unrestricted best response. This represents all opponent actions through the suffix, using sequence-level work and avoiding an online explicit history traversal there. Changes to a resolving player's frozen suffix invalidate its map. The code checks the suffix digest and refuses certification for out-of-prefix changes.

A feasible realization segment joins the incumbent and the candidate. Its image under the security function is convex piecewise linear. The line evaluator returns the value and a supporting derivative from the active best reply. It compares with the incumbent and checks the value again after reconstructing legal behavior from realization masses. The binary line search uses a fixed numerical budget. The faster variant intersects active supporting lines with opposite slopes. When they cross at an exact value, their envelope supplies an exact lower bound on the segment minimum. Otherwise the algorithm updates the bracket and retains the best evaluated feasible point. Both variants leave the certified incumbent in place if a replacement would increase the security value. Zero own realization reach uses incumbent completion. Opponent zero profile reach remains subject to unrestricted deviations. Safety assumes one resolving seat at a time, fixed covered suffix, exact chance, perfect recall, and exact arithmetic. Independent exact two-seat evaluation tracks floating-point discrepancies.

Because each opponent best-response payoff depends on the other seat's policy alone, two separately certified root replacements compose for half-NashConv. This result applies at the root. Nested public-state replacement with changing ancestor reach would need inherited counterfactual caps by opponent entry information set and reach-dependent child certificates. Optimizing a conditional profile at each node, or substituting a root average inequality for those entry constraints, can expose deviations. A perfect-information off-path tie also yields this failure at finite depth. Full-depth negamax yields a minimax strategy by its recursive maximizing and minimizing backup.

## Compared mechanisms

- Symmetric CFR+ and DCFR optimize the balanced prefix with exact frozen-profile leaves. A warm start uses 0.1 times the blueprint at each available row as regret pseudomass. The cold control starts uniformly with zero regrets. Deployment uses the pre-update linear or quadratic realization average as a candidate. Current iterates are scored separately.
- The asymmetric diagnostic restricts the resolving player's editable rows and refreshes the opponent's unrestricted response at every iteration. It then obtains a counterfactual update by a full history pass. Those passes and their time are charged.
- The coordinated alternative averages opponent-response coefficients from the incumbent and a pure endpoint, solves a linear realization objective through perfect-recall parent sequences, and certifies the resulting joint direction. Its local improvement can stall when multiple active replies block the generated direction. It uses no LP, persistent optimizer, or frozen-model retraining. The local LP controls minimize the same security function over the editable realization-flow polytope. Their setup and solve times are reported as diagnostic costs.
- Sparse compression drops coefficients below a fixed payoff threshold. A separate linear-head probe fits a rank-constrained two-linear-layer map in coefficient space. For either representation, `e_j=sum_k |A[k,j]-A_approx[k,j]|` gives `|F(x)-F_approx(x)| <= e dot x` because both realizations are nonnegative and opponent sequence reaches are at most one. Accept only if the approximate candidate's upper bound is below the incumbent's lower bound. Construction uses the exact map offline. The linear probe is an offline fitted bottleneck with an explicit residual check for a fixed suffix. Generalizing nonlinear continuation predictors remain open.

## Experimental accounting

The primary grid uses all thirty PR #29 neural runs, their frozen final checkpoints, and deterministic regenerations at the archived evaluation times nearest 0.4%, 8%, and 65% of each run's confirmation length. Both strategic readouts are evaluated. Exact Nash controls include three distinct Kuhn equilibria. Stage-level comparisons retain the incumbent and per-seat best responses. The primary balanced budgets are 1, 4, 16, 64 and 256. Coordinated runs use 1, 4 and 16 for early and final stages. The pilot also tests a sequential non-poker signaling game, a chance revelation, and deterministic perfect-information trees. Search does not train a new strategic network.

Search-only time is candidate computation. Cached online time also charges frozen neural decoding and certification. Complete one-shot time adds construction of the exact profile cutoff and response cache, including explicit eliminated histories. Independent exploitability and LP diagnostics are timed separately. The refined rerun accelerates prefix compilation and sparse payoff assembly with contiguous arrays and uses supporting-line intersections. Both paths record expanded strategic histories, chance outcomes, neural observations, candidate and certification passes, map bytes, and benchmark-process peak RSS. Single-decision direct latency measures one information-set readout. Positive-depth latency measures one complete root-pipeline invocation. The prototype makes no claim about downstream resolving latency. Cached explicit-history arrays remain part of the working set, even when the optimized candidate touches a much smaller prefix.

For each quality target, the training comparison combines actual PR #29 scheduled results with a high-cadence continuation from each starting state. Both arms are measured through 2,048 additional updates, and archive observations later in training provide a further measured window where available. A checkpoint below the target already at zero extra updates has zero incremental cost. A missing crossing is censored. Multipliers use measured training time and preserve current-policy first-passage semantics, which can reflect oscillations. A one-shot win requires a material improvement over the blueprint, a recorded later equal-quality crossing in both training arms, and lower cost than either arm. A configuration that wins for three seeds uses the same algorithm, depth, budget, start type, stage and readout. This verifies repeatability across the sampled runs. It is still a retrospective comparison across configurations.

An approximate reuse break-even compares the additional training cost with the one-time setup plus repeated online search beyond direct inference. More training can be reused independently of search. The report keeps fully charged and cache-reusing wins separate and avoids extrapolating censored trials.

## Results

The original sweep covered 5,806 configurations, including 190 exact-Nash cases. The separate mechanism and compression pilots covered 692 configurations. The independent evaluator found 58 raw candidates that worsened an exact equilibrium. The worst raw score was 235,946 micro-units, while the certified Nash maximum was 3.51 × 10⁻¹⁰ micro-units. The largest increase on any primary certified configuration was 5.55 × 10⁻¹⁷ for seat 0 and 1.11 × 10⁻¹⁶ for seat 1 in game payoff units. The eight-search-test suite includes the perfect-information off-path tie counterexample, direct frozen inference, stale-model rejection, cutoff equivalence, bound checks, and exact full-depth update consistency.

| Game | Frozen configurations | Certified improvements | One-shot wins over both measured training arms |
| --- | ---: | ---: | ---: |
| Matching Pennies | 864 | 581 | 149 |
| RPS | 864 | 620 | 105 |
| Perturbed RPS | 864 | 563 | 134 |
| Kuhn | 1,296 | 829 | 144 |
| Standard Leduc | 1,728 | 1,190 | 44 |

No converged realization average won the fully charged comparison under the original cache construction. This changed in the matched 3,154-configuration poker rerun. The median setup on converged Leduc averages dropped from **15.67 ms to 0.43 ms**. Kuhn dropped from **0.89 ms to 0.27 ms**. Among 234 converged-average configurations in Kuhn, eight refined configurations beat both training arms, six at finite depth. Among 312 in Leduc, nine won, including eight at finite depth.

- On converged Kuhn DCFR, the same cold two-ply, one-iteration configuration won for seeds 0, 42 and 43. It brought roughly **0.455 to 0.437 µBB/hand**. It took **0.36–0.38 ms**. The first observed equal-quality crossing was 128 further updates for both matched training arms.
- On converged Leduc seed 42 DCFR, one-ply coordination at four iterations improved **0.867 to 0.805 µBB/hand** in **1.26 ms**. The observed neural crossing needed **88 updates in 11.1 ms**, about **8.8×** the complete inference cost. Leduc's converged one-shot wins did not repeat under one setting for every seed. The reuse calculation for this example is about **13.5 independent root solves**, after which the training improvement has a lower total cost at the measured rates.
- On earlier Leduc CFR+ current policies, one fixed configuration at full depth and 256 cold symmetric iterations won for all three seeds. It brought **12,319–24,099 to 1,536–1,562 µBB/hand** in **15.3–15.7 ms**. Matching took **2,200–3,200 additional neural updates** or **4,100–4,200 tabular updates** in the measured traces. The corresponding time ranges were **280–437 ms** and **192–200 ms**. This demonstrates the root optimization case with complete accounting. The argument for a generic shallow speedup is supported more narrowly by the poker cases above.
- Coordinated directions gave the best quality on five of six frozen Leduc realization averages in the original sweep. Its best seed-43 CFR+ example reduced **0.559 to 0.419 µBB/hand**. The equal-quality neural crossing was unobserved, so its training-equivalent multiplier is censored. More depth or iterations did not consistently help the separately restarted symmetric solver. Within a coordinated call every accepted move leaves the incumbent security value equal or lower.

![Frozen average exploitability against fully charged one-shot cost](../results/generic-search-liftoff/frozen-average-compute.png)

The supporting-line method reduced **4,158 to 775** response passes across 154 nontrivial matched line searches. Median certificate time fell from **56 to 26 µs**. A first implementation aliased a coefficient vector with a scalar intercept. The exposed RPS case and new structural regression cover the correction. The independent scorer guarded deployment throughout. Sparse pruning at the finest threshold accepted 757 of 1,384 tested candidates, rejected 144 independently safe ones, and had zero observed false accepts. Increasing the threshold reduced accepts further. The bounded linear-head probe is reported separately because it tests representation error and storage against the exact cached certificate.

## Milestone assessment

| Acceptance criterion | Result |
| --- | --- |
| Frozen direct depth zero | Passed against archived neural readouts and the single-information-set API |
| Actual negamax reduction | Passed on deterministic perfect information and the unfolded shared-subtree fixture |
| Consistent full-depth imperfect-information updates | Passed both optimizer comparisons across all five games |
| Meaningful approximate-blueprint improvement | Passed across all five games, with stage and mechanism dependence |
| Precisely scoped equilibrium preservation | Passed for certified root replacement |
| Increasing capability with budget | Certified incumbent retention is monotone. Independent symmetric restarts can regress or stall |
| Measured test-time lift-off | Observed in the fixed early Leduc setting and replicated converged Kuhn setting. Converged Leduc is seed dependent |
| Game-independent strategic machinery | Passed the generic fixtures and five-game adapters |

The leading open problem is nested certification when ancestor changes alter the reach of a child. Extend the cached sequence response representation to branch-local entry caps, bind the leaves to the ancestor's versioned reach message, and repeat complete-policy scoring and per-decision latency measurement. This provides a direct test of the compositional interface before selective expansion.

## Reproduce

Stage the per-game checkpoint ZIPs and raw JSON from PR #29's `results/generic-neural-ladder` in an input directory, then unpack the ZIPs there. Use the existing PR #29 environment with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2`.

```bash
python training/test_generic_neural_ladder.py -v
python training/test_generic_negamix.py -v
for game in pennies rps perturbed kuhn leduc; do
  python training/run_generic_negamix.py --inputs inputs --game "$game" --output primary
done
for game in fixtures pennies kuhn leduc; do
  python training/run_generic_negamix.py --inputs inputs --game "$game" --output pilot --pilot
done
for game in kuhn leduc; do
  python training/run_generic_negamix.py --inputs inputs --game "$game" --output refined --fast
done
python training/negamix_line_probe.py --inputs inputs --output line.jsonl.gz
python training/negamix_factor_probe.py --inputs inputs --output factors.jsonl.gz
python training/report_generic_negamix.py --primary primary --pilot pilot \
  --line-probe line.jsonl.gz --output report
python training/assess_refined.py --original primary --refined refined \
  --factors factors.jsonl.gz --output report/refinement.json
```

The archive contains both timing protocols, exact and approximate certification outcomes, depth and iteration plots, the independent LP ceilings and censored matches.

### Continuation and memory findings

The certified-ray probe also fed known useful proposals to the approximate certificates. In Leduc, coefficient pruning certified **12 of 32** material safe proposals. Linear heads of ranks one and four certified **zero of 32**. Rank 16 certified **17 of 32**, while using about **113 KB** median storage versus **11 KB** for sparse pruning on those single-seat cases. The denser head's small fitted residual still rejected some true gains under the conservative interval comparison. On Kuhn, sparse pruning and rank 16 both certified all 29 material rays, while ranks one and four certified zero. No tested approximation falsely accepted an unsafe proposal. These results favor exact sparse storage for this benchmark regime.

The refined Leduc run stored at most 30,112 bytes across the two sparse response maps, plus 15,488 bytes for the cached profile. Its measured median direct single-information-set latency was about 9 µs. The major temporary candidate arrays have an estimated peak near 100 KiB for this explicit tree. Process peak RSS was about 508 MiB including the language runtime, numerical libraries, archive traces and compilation. Kuhn's direct median was about 7 µs, with 928 bytes for both response maps and 440 bytes for the profile. The milliseconds quoted for search include the whole root pipeline, so this direct latency and the search latency describe distinct actions.
