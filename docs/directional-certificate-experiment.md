<!-- SPDX-License-Identifier: BSL-1.0 -->

# Directional strategic verification on incomplete trees

This study integrates [the #150 recursion and §D.3 interface](https://github.com/rhalbersma/negamix/blob/5f1eff543fad94e0525462aaa5afc1ed7658ff8c/docs/directional-strategic-certification.md) with the #149 perfect-recall sequence graph. It replays the original 37 offers and #150's 19 LD4 fixtures. Production admission and calibration continue to use their existing implementations.

## Interface and arithmetic

A request identifies the game, certified (replaced) seat, hashed anchor and candidate, threshold and optional anchor seat-BR interval. Each expansion supplies exact visited-sequence coefficient additions and new, pooled opponent-information-set intervals. A result reports the native opponent BR **change**, decision and optional influence and priority snapshot. Relative decisions compare the change directly to the threshold. Absolute acceptance adds the anchor upper endpoint and absolute rejection adds its lower endpoint. Equality belongs to acceptance in real arithmetic. The FP64 benchmark uses a conservative threshold exclusion zone. Only one seat changes per request. For two simultaneous replacements, evaluate each target seat separately against the appropriate unilateral opponent strategy change, then sum the two seat-BR changes and divide by two to obtain the change in half-NashConv.

For each endpoint the cached sequence continuation is its accumulated coefficient change plus the sum of child differences. A dirty expanded row returns the maximum action continuation minus the cached anchor gap. A dirty frontier row returns the supplied interval endpoint. Topological reverse propagation updates shared ancestors only when their input changes. Chance-coexistent histories are summed before maximization at the opponent information set. Mutually exclusive opponent actions meet at the maximum. At exact leaves the recurrence gives the exact difference in real arithmetic. The dirty kernel uses the existing sequence graph and owner order. It retains a small Python kernel to support frontier overrides and interval clamps.

Independently justified intervals for the same quantity can be intersected, including with previously retained per-row bounds. This makes tightening monotone even with an inconsistent frontier evaluator. A strictly binding retained bound locally cuts off descendant influence. On the unclamped max-and-sum recursion, active-plan influence is a subgradient. The clamp itself is not convex, so with intersection enabled the influence heuristic only describes the currently active local selection. It is not a global bound on reduction across changes in active paths or clamps. First-max and last-max ties produce valid alternative local selections. The cache memoizes influence along queried ancestors, invalidates the memo when the upper plan changes, and reevaluates every live frontier row. A zero influence can delay but never remove a row. Scores tied at zero fall back to width and stable row order. The cost proxy is the number of immediately generated successors plus one. It deliberately performs no lookahead for priority estimation.

The [§D.3 review question](https://github.com/rhalbersma/negamix/pull/150#issuecomment-7415051321) concerns interval validity and the separate anchor endpoints for absolute decisions. This remains a research API. An interval marked as an evaluator result must enclose the correct counterfactual quantity independently. Intersection cannot repair an unsound bound.

## Frontier information and accounting

The materialized graph is structural setup. After initialization each expansion enumerates histories only through the next opponent decision, carrying realization reach of the replaced seat and exact chance weights. It generates an entire opponent information-set row together, including zero-reach histories. Thus online frontier construction does not traverse a hidden subtree to compute a bound. All allocation methods use identical available information within each evaluator arm.

- **Evaluator-free mass.** At a frontier infoset with candidate counterfactual mass m, candidate BR contribution lies within ±U m, where U is the game's global bound on terminal utility magnitude. Signed arms translate by the exact anchor infoset value. This yields the same real-arithmetic bounds as absolute propagation on identical frontiers. Signed coordinates alone cannot make equivalent inputs tighter.
- **Offline 10% and 50% uncertainty.** The offline evaluator supplies exact candidate infoset BR values with symmetric uncertainty of 0.1 or 0.5 times U m, intersected with the evaluator-free interval. Online plots charge lookup; the raw traces separately record the exhaustive construction costs. This arm isolates allocation under controlled uncertainty. It does not model a deployable approximate evaluator.
- **Movement scan.** Build #150's B4 terminal-movement radii by exhaustive candidate reach propagation and a reverse sum over sequence dependencies. The radii bound local BR change even under active-plan switches. The full construction is charged at every offer before the first expansion. There is no claim of incomplete-tree availability for this arm.

Work charges structural setup, amortized anchor reach and DP, anchor gaps, candidate reach updates, frontier accumulation, dirty propagation, score scans and influence bookkeeping. Amortization is over the actual cohort of repeated anchors per game. Raw results separate structural setup, retained anchor bytes, algorithmic work and measured wall time. Python-visible transient peaks are sampled on the first and last offer of each game, separately from timing. They are not native-process peak RSS. The full and anchor-cached exact BR controls supply exact offline observations, plus uncensored comparisons in the raw results. Restricted budgets select the last completed atomic expansion within the work cap, without using observed exact values to set priorities or decide. They do not measure scheduling or partial-expansion costs when the next atomic expansion cannot fit. Width after a decision freezes at its stopping value. The offline observer checks each reported interval and decision for the entire replay.

Enclosure comparisons and completion parity use an empirical 1e-10 native-unit FP64 tolerance. The evaluator-assisted interval construction also uses that allowance before intersection to handle precision-level disagreement at touching endpoints. The exact dyadic tests cover signed improvement, coexistent margins, maximizing switches, ties, absolute thresholds and strict clamps. The replay exercises both tie policies and both intersection settings through exact completion on the first offer of each game. These are correctness checks, not a rigorous floating-point enclosure guarantee.

## Reproduction

Use the three pinned artifacts listed in the [preceding experiment](selective-strategic-verification.md). Obtain #150's pinned research files in another checkout. From #149 run:

```sh
gzip -dc results/calibration/unified-ae/selective-verification/results.json.gz > /tmp/negamix-prior.json
PYTHONPATH=training python training/test_directional_strategic_certificate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training python training/benchmark_directional_certificate.py ARTIFACTS /tmp/negamix-prior.json PATH_TO_150/research/certification PATH_TO_150/research/certification/results/ld4_certificates.json > /tmp/negamix-directional.json
python training/summarize_directional_certificate.py /tmp/negamix-directional.json > /tmp/negamix-curves.json
python training/plot_directional_certificate.py /tmp/negamix-curves.json /tmp/negamix-curves.png
```

The P2 read-only observer accepts a frozen deployment export in NPZ format containing the exact information-set `groups` order and the full `deployed` policy matrix. It validates normalization and action masks and cross-checks two exact best-response implementations. It does not decode arbitrary neural weights. P1 LD6 uses a repeated private-roll game rather than an extension of #150's fixed-deal LD4 adapter. Mia needs a separate treatment of Markov-local continuations and recall before claiming the same export semantics. This PR does not add either unvalidated exporter.

## Outcomes

The exact observer reproduced all 56 archived offers: 12 KP3, 12 LP3, and 32 LD4, including 19 from #150. Exact decisions were 29 admissions and 27 rejections. Neither the absolute nor signed frontier admitted or rejected an offer against the independent exact decision across 160,011 recorded endpoints. Several budgeted arms left offers unresolved. Exact conditioning and combined changes are preserved in both encodings.

### LD4 at the same work budget

The table reports mean width in native **seat-BR** units and useful admitted improvement in milli-native **half-NashConv** units. Counts refer to 32 offers. The remaining offers at each cap were unresolved.

| Frontier and allocation | Work cap | Mean width | Admit / reject | Useful admitted |
|---|---:|---:|---:|---:|
| Evaluator-free, signed row order | 2× | 1.455 | 0 / 0 | 0 |
| Evaluator-free, width | 2× | 0.532 | 8 / 6 | 73.43 |
| Evaluator-free, influence × width | 2× | 0.756 | 6 / 4 | 49.24 |
| Evaluator-free, influence × width / cost | 2× | 0.749 | 6 / 6 | 49.24 |
| Offline 10%, width | 4× | 0.0466 | 12 / 10 | 110.21 |
| Offline 10%, influence × width | 4× | 0.0438 | 19 / 12 | 110.21 |
| Offline 10%, influence × width / cost | 4× | 0.0435 | 19 / 12 | 110.21 |
| Movement scan, width | 4× | 0.1087 | 14 / 9 | 73.43 |
| Movement scan, influence × width | 4× | 0.1182 | 15 / 11 | 77.29 |

For evaluator-free LD4 at 2×, width-only admitted 1.49 times as much useful improvement as influence × width with less charged work (840k versus 873k). The influence rule used fewer expansions (706 versus 1,186), illustrating why expansion counts are an unreliable proxy. At 8× the width-only rule still admitted more improvement. At 8× on LP3, evaluator-free width-only recovered all 50.58 milli-native available improvement. Neither influence variant admitted a useful LP3 proposal. On KP3 the small game made setup a large fraction of work, and all evaluator-free arms reached the same decisions at 8×. At the 1× cap no evaluator-free arm admitted useful improvement. The ledger contains 0.25× through 8× budgets.

With the offline 10% evaluator at 4×, the LD4 influence × width rule cut work from 1.083M to 0.950M, admitted the same useful improvement, and resolved 31 rather than 22 offers. This is a 14% increase in useful improvement per charged work, excluding offline construction. Influence × width divided by cost was very similar. Under the less accurate offline evaluator the result was weaker. The movement-scan result is intermediate: at 4× and with the exhaustive scan charged, influence admitted about 5% more useful improvement with roughly the same work while leaving a wider mean interval.

Exact BR took 26.3 ms of measured candidate work across the 32 LD4 offers, and anchor-cached exact BR took 12.1 ms before reusable setup. Counting work entries, the cached reference used 872k amortized versus 474k for direct exact candidate BR. The entire offline-10% influence run took 0.505 s, and the evaluator-free influence run 2.379 s, excluding setup for both. The sampled Python allocation peaks were 201 kB and 370 kB respectively. Cold structural costs, persistent anchor arrays and individual movement/evaluator construction timings are in the raw JSON. Wall time is from one single-threaded experimental run and includes per-expansion assertion/logging overhead. These algorithms do not beat full exact BR on the available small games.

The current data support influence-guided allocation when frontier intervals are already informative and close enough to expose the actual binding opponent plan. A broad mass envelope and a single upper-plan subgradient do not reliably identify the expansions needed for a two-sided decision. A future study should measure the value of lower-plan guidance and influence maintenance that avoids scanning every frontier row. The three-game replay and the offline oracle-assisted result do not establish that either extension is beneficial.

![LD4 restricted-work curves](../results/calibration/unified-ae/directional-certificate/ld4-curves.png)
