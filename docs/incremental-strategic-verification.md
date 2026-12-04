<!-- SPDX-License-Identifier: BSL-1.0 -->

# Incremental strategic certificate propagation

This experiment replays the 37 archived KP3, LP3 and LD4 offers from the selective-verification study at 51827fc. Expansion priorities, policies, seats and offer thresholds are unchanged. The production controller and certification gates are outside this experiment.

## Dependency structure

For a fixed unilateral candidate, pool chance-weighted candidate reach and frontier payoff endpoints into coefficients c for each opponent sequence. For each endpoint, let q_s = c_s + sum of M_I over information sets I whose parent sequence is s, and M_I = max over q_a for actions a at I. The root sequence value is the opponent best response. Perfect recall assigns each information set one parent sequence, yielding a reverse topological order even when hidden histories pool into a common information set. The maximum is over actions after pooling. The same fixed feasible opponent realization polytope underlies the unilateral bounds of #150.

Cache coefficients, continuation sums, action values and deterministic first maximizers. Batch all coefficient changes, aggregate dirty information sets in descending topological order, and propagate the difference of the maximum to the parent sequence. A switch between tied actions has no upstream effect. For K dirty information sets, heap scheduling costs O(K log K) in addition to the coefficient updates and the sum of legal-action counts scanned at those sets. One batch visits a dirty information set at most once. Storage scales with the opponent sequence and information-set arrays, plus frontier and coefficient bookkeeping. A batch that dirties most of the graph can make a linear sweep preferable.

The exact anchor reuse control exploits the same fixed opponent polytope but changes the coefficients. Index every occurrence of each changed candidate row and remove nested duplicate subtree roots. Recompute new reach down the union of those subtrees from unchanged incoming reach at each root. Accumulate terminal coefficient differences, including descendants whose rows stayed unchanged and paths whose anchored reach was zero. One variant then sweeps, the other forks the anchor's BR cache and propagates the differences. Forking currently copies the dense arrays. The initialization includes full anchor reach and coefficient passes and is charged.

## Arithmetic and regression checks

The replay checks interval tightening and enclosure against the independent existing best-response evaluator after every frontier batch, and compares incremental endpoints with a full-sweep shadow. The 1e-10 absolute comparison allowance is an empirical FP64 tolerance at these game payoff scales. Exact equality triggers the propagation early stop in the timed backend.

In real arithmetic, each new frontier contribution is a tighter pointwise envelope for every feasible opponent plan. Maximization over the common plan polytope preserves tightening. Perfect recall justifies the pooled DP, including on hidden, chance-coexistent, mutually exclusive and nested fixtures. Signed updates, first-action tie breaking, switches, zero reach and equivalent expansion orders exercise the individual invariants. The fixture audit also runs rational endpoint reduction with outward conversion to FP64.

A rigorous a posteriori alternative is to reconstruct coefficients exactly or with intervals and bound each Bellman residual q_s - c_s - sum_I max_a q_a. The approximate q values become the exact solution for coefficients perturbed by those residuals. Every feasible realization coordinate lies between zero and one, so the sum of absolute residuals bounds root error, plus a coefficient-representation bound if needed. This is a global audit and is separately charged if used in deployment. The cancellation fixture 10^16 + 1 - 10^16 demonstrates why floating-point termination and the empirical tolerance alone are not a rigorous enclosure. The rational audit certifies fixtures only.

## Reproduction and accounting

Use the same artifact bundle and offer JSON as the prior study. From a checkout with the established training dependencies:

```sh
gzip -dc results/calibration/unified-ae/selective-verification/results.json.gz > /tmp/negamix-selective-prior.json
PYTHONPATH=training python training/benchmark_incremental_verification.py PATH_TO_EXISTING_ARTIFACT_BUNDLE /tmp/negamix-selective-prior.json > /tmp/negamix-incremental.json
```

The raw JSON includes setup and per-offer traces, candidate work and timing, Python-visible transient allocation peaks from separate untimed replays, and persistent array sizes. Python allocation peaks do not measure total native RSS. Work is an explicit event count: history visits, coefficient writes, sequence and information-set updates, action comparisons, initialization/copy entries and bookkeeping. The count is a reproducible work proxy, not a weighted hardware cost model. Timings are warm-compiled, one-thread runs. The benchmark charges graph, index and anchor cache setup per offer for cold-cache comparisons and once per reused cohort for amortized comparisons. Common tree and offer generation are separately reported. Correctness shadows and allocation measurement are separate profiling runs. Equal-work frontier comparisons use the last observed prefix affordable under the exact BR's per-offer work budget, with reusable setup excluded but candidate initialization included.

## Results

All 37 uncapped offers had the same decisions as exact BR. KP3, LP3 and LD4 had 4, 6 and 8 admissions and 8, 6 and 5 certified rejections, respectively. All uncapped methods had zero false admissions and zero unresolved offers. The 6,406 audited frontier batches had maximum incremental/full-sweep endpoint disagreement of 6.22e-15 native units. The raw traces retain budget-censored offers.

| Verifier | KP3 work / exact | LP3 work / exact | LD4 work / exact | LD4 time, hot / amortized / cold (ms) |
|---|---:|---:|---:|---:|
| Full exact BR | 1.00 | 1.00 | 1.00 | 8.6 / 8.6 / 8.6 |
| Uniform, global DP | 3.75 | 22.17 | 36.94 | 1250 / 1253 / 1281 |
| Selective, global DP | 3.55 | 19.59 | 19.67 | 668 / 671 / 699 |
| Uniform, incremental DP | 3.78 | 4.03 | 2.60 | 146 / 148 / 176 |
| Selective, incremental DP | 3.50 | 3.64 | 1.60 | 77 / 79 / 107 |
| Anchor delta, global DP | 2.09 | 1.78 | 1.68 | 8.3 / 17 / 115 |
| Anchor delta, incremental DP | 2.48 | 2.00 | 1.87 | 2.6 / 12 / 109 |

Work ratios charge setup once over the cohort. LD4 selective verification used 23,489 history visits with either backend, against 106,301 for exact BR. The cached backend cut information-set updates from 732,160 to 9,157 and registered 2,572 maximizing-action switches. With candidate work capped at full exact work, it admitted one useful LD4 proposal worth 0.016497 native units out of 0.026164 available. Uniform and global selective frontiers admitted zero useful improvement under that cap. Neither KP3 nor LP3 frontier admitted useful improvement at matched work. Uncapped LD4 selective incremental recovered all improvement at 63% of full exact's useful improvement per amortized work.

On the sparse subset with hot caches, anchor delta plus one sweep used 69% and 63% of full exact work on LP3 and LD4. Adding incremental DP used 84% and 78%, respectively. The dense controls traversed virtually all histories in both games and exceeded full exact work with either mode. Across the mixed cohort, the anchor-sweep work model needs about 100 LP3 or 65 LD4 proposals reusing the measured setup to break even. Anchor delta plus incremental DP has no mixed-cohort work break-even. Its measured hot wall time was lower on LP3 and LD4, with a projected wall-time break-even of 19 and 20 proposals respectively under the same cache-reuse and offer-mix assumptions. This is a timing estimate from one run, not a held-out crossover measurement.

Peak traced transient allocation on LD4 was 262,160 bytes for full exact, 129,892 for selective incremental, and 77,512 for the anchor-cached DP. Those peaks exclude persistent setup, which includes 40,912 bytes for the LD4 dependency graphs and 1,033,968 bytes for six anchor array caches, plus the history index. The index size in entries and precomputation time are in the raw results.

Full exact BR remains the best default for this offer mix. Useful sparse reuse depends on changed rows touching small, disjoint reach subtrees and on repeated proposals sharing anchors. For frontiers, repeated maintenance of two endpoints and the cost of obtaining decisive frontier intervals remain after elimination of global sweeps. The work ratios show that a faster language alone would leave the mixed-cohort work disadvantage intact.
