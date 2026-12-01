# Intrinsic repairability of Leduc's natural residuals

This study starts from PR #51 and reuses the actual PR #49 weights and PR #50 optimizers. The two natural Leduc anchors have complete-profile exploitability of 846.0 and 279.5 µBB/hand. Each player owns 144 information-set policy rows. One-sided loss means the difference between the player's game value and the security of their complete policy. Complete-profile exploitability is half the sum of those two losses. None of the offline selection or certification costs is treated as an online speedup.

## What the bounds establish

| Target, complete profile | Seed 0 lower–feasible | Seed 42 lower–feasible |
| --- | ---: | ---: |
| 50% reduction | 2–25 | 2–18 |
| 90% reduction | 9–95 | 8–98 |
| 99% reduction | 51–153 | 55–145 |
| 10 µBB | 41–151 | 25–124 |
| 1 µBB | **131–178** | **88–162** |

The tight-target lower bounds alone exclude sparse full repair in the tested natural checkpoints. They require at least 45% and 31% of all 288 policy rows. The strongest verified repairs use 62% and 56%. The intervals are lower and feasible upper bounds on required edit count, with remaining optimization gaps. At the one-seat 1 µBB target the corresponding intervals are 72–97 and 59–81 rows for seed 0, and 48–89 and 48–73 for seed 42. The combined profile can allocate a different loss to either seat, so the profile intervals are obtained independently by min-convolution, not by adding these one-seat intervals.

All four one-seat best feasible losses at 32 rows are between 66 and 306 µBB. Positive interactions reach 113.3 µBB for a seed-0 seat-0 pair, and negative effects reach −81.6 µBB in that same seat. Across seeds, some gains require coordination and some individually beneficial corrections overlap. Even with this advantage the certified row-count lower bounds remain high. This is distributed repair difficulty with strategic interactions. The injected single-row anchors remain useful positive controls because those same fixed-row LPs recover their deliberately localized losses.

The best of the evaluated affine spaces is the local CFR+ trajectory basis, using 44 dimensions on each of the four seats. It leaves 47.4–108.1 µBB/hand of one-sided loss. The raw spaces also include a 64-dimensional random control, smaller structured spaces, and same- or cross-seed predictive trajectories. None reaches 1 µBB. This supports studying broad strategic updates and better learned directions, without claiming an intrinsic dimension lower bound for all possible bases.

Conditional sparse repair can still help at looser targets. On held-out natural checkpoints, the best simple reach-weighted CFV score captured 35.0% of the top-eight isolated LP gain sum, versus 31.7% for an artificial-only ridge fit. These are isolated gains for ranking evaluation and the sum does not estimate achievable joint repair. The eight-offer hybrid uses an additional 51 tree-equivalent passes and does not reach the 1 µBB gate at an earlier sampled iteration on either natural checkpoint. It can help an injected local control. The evidence supports keeping uniform predictive DCFR+ as the default broad repair reference and leaving risk-head training open until a useful correction basis is demonstrated.

## Computing the frontier

A fixed row with baseline policy p imposes (x_{Ia}=p_{Ia}x_{operatorname{parent}(I)}), where x is the player's sequence realization. Unchanged rows are copied exactly in behavior space, including at zero-probability locations. For each edit set, maximize the security of the remaining policy using the pinned sequence LP, then test the resulting complete profile with an independent exact best-response evaluator. The feasible envelope is the best verified result from any tested subset of at most k rows.

The mixed-integer model attaches one binary (z_I) to each row. Its discrepancy satisfies
[
-p_{Ia}z_I le x_{Ia}-p_{Ia} x_{operatorname{parent}(I)}
le (1-p_{Ia})z_I.
]
At (z_I=0) the row is fixed. At (z_I=1) these inequalities are implied by nonnegative realization flow and parent realization at most one. A global bound on the sum of z gives the loss frontier, while a maximum loss bound gives a minimum-count problem. Loss in the MIP is in micro payoff units so the gap does not scale with the nonzero game value. Each proposed binary support is solved again with the fixed-row LP and checked independently; time-limited losses and gaps remain in the archive. Exhaustive enumeration validates k=1 in Leduc and the mixed-integer construction on Kuhn. At full or proven zero-loss budgets, nonnegativity supplies a separate exact lower bound on exploitability. Numerical lower envelopes allow a 0.05 µBB tolerance for small LP and BR discrepancies.

A second lower-bound method uses **disjoint sets of pinned rows**. If retaining all rows of a set makes the target impossible even after allowing every other row to change, then reaching the target requires editing at least one member of that set. A disjoint family of m sets forces at least m edits. Each final conflict is checked via independent support LPs. The greedy construction trims candidate conflicts without assuming they are smallest, then removes the conflict from the eligible pool. Reported counts are lower bounds and can hit the configured search cap. For two seats, optimize and bound each possible allocation of a single total k. Each one-sided loss depends only on that player's strategy, so this min-convolution is valid for both upper and lower envelopes.

## Selection criteria and interaction

The compared row selectors include four seeded random permutations, exact profile CFV pressure, unweighted instantaneous regret magnitude, own-reach-weighted CFV pressure, reference policy restoration gain, exhaustive single-row optimized gain, greedy addition, block beam selection, iterative L1 reweighting, and bounded mixed-integer selection. Reference restoration swaps probabilities to the sub-µBB policy, while optimal isolated repair optimizes the row against the entire best-response envelope. A nearby equilibrium can differ from the particular frozen sub-µBB reference.

Greedy addition tests every remaining row up to four selected rows. It then uses a fixed union of the leading heuristic and offline shortlists through budget 32. The block beam considers same-public-observation blocks, public subtrees and selected ancestor/type pairs. Reweighted L1 uses a convex realization-coordinate penalty as a selection heuristic. The prefix is trimmed by independent LP feasibility tests. Those tests improve the known upper bound on required edits and do not prove a global minimum.

The pair table measures joint gain minus both isolated gains. Opponent best-response support is rescored for every pair. This captures changes in which response is worst after a repair. Large isolated gains can become redundant, and a pair can improve despite both unilateral row repairs having negligible effect. Public-block metrics and interval censoring are retained rather than summed. Every selected complete-policy point independently reports pinned-root versus continuation loss, changed rows, distinct private ranks, public-subtree roots, row-TV mass, peak row displacement, and own-reach-weighted row TV. The one-seat table also retains realized sequence L1. The profile replay times distinguish observed selection, reconstruction, verification, and overlay time. Repeated replay supports can hit the fixed-LP cache, so these reconstruction times are diagnostic.

## Correction subspaces

Each affine space uses differences of *feasible realization plans* and is anchored at the frozen blueprint. Let (x=x_0+Uz). Linear constraints enforce (xge0), and each direction preserves realization flow. A sequence-form LP maximizes security without restricting z to convex mixtures of the sampled policies. Reconstructed behavior is checked independently. This is a convex optimization over an affine realization space. Affine parameters in behavioral coordinates would generally give a nonconvex problem.

Sources include rank-shared shifts toward uniform legal actions, a public-observation and public-subtree family, random legal plan controls, and leading SVD directions from 256 deterministic CFR+ or predictive DCFR+ updates per sampled origin. The local and cross-seed trajectory modes include current and realization-average differences. The cross-seed origin is the *other* archived 1 mBB checkpoint. Neither includes a near-Nash direction as a privileged column. This construction tests particular accessible bases. Any sufficiently accurate solution trivially defines a successful one-dimensional direction after it is known, so a failed early-trajectory basis is not a theorem about all possible low-dimensional structure.

## Follow-up and evidence

The follow-up localization model uses an inexpensive log-linear ridge fit over CFV pressure, regret and reach. Each fit holds out the tested seed and uses no rows from the tested artificial family. The target is offline isolated LP gain, separate from guard checks and joint gains. The trace audit keeps PR #37's pinned-root residual metric separate from PR #51's whole-strategy metric and distinguishes immediate improvement from later potential. The eight-offer hybrid charges the pilot from budget zero before falling back to uniform alternating updates. A short pilot cannot invalidate the asymptotic convergence of the unchanged fallback schedule.

The adversarial rerun checks representative row-32 policies and the feasible one-micro repairs. It reuses the frozen PR #51 Iveys, checks changed-context and adaptive offensive play, and adds distinct exact-label Ivey refits for the final repair. Ivey performance is always shown alongside independent exact best responses. The labels train the Ivey only.

## Reproduce

~~~sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ck=results/nnue-cfr-recovery/checkpoints
prior=results/selective-residual-repair
out=/tmp/negamix-intrinsic
python training/run_repair_frontier.py --checkpoints "$ck" --output "$out/raw" --overlays "$prior/raw" --extras --skip-mip
python training/run_repair_mip.py --checkpoints "$ck" --output "$out/mip" --seconds 3
python training/run_repair_bounds.py --checkpoints "$ck" --output "$out/bounds"
python training/run_repair_bounds.py --checkpoints "$ck" --output "$out/bounds" --suffix=-absolute --absolute 2e-6 --max-groups 72
python training/run_frontier_followup.py "$out" "$out/followup" --checkpoints "$ck" --overlays "$prior/raw" --iveys "$prior/ivey"
curl -fLsS https://raw.githubusercontent.com/rhalbersma/negamix/929bbc967b473b1c5c6fd430f39b1a1ebb594217/results/residual-refinement/followup/traces-leduc.jsonl.gz -o "$out/pr37-leduc.jsonl.gz"
python training/audit_repair_traces.py --codex "$prior/operation-outcomes.csv" --claude "$out/pr37-leduc.jsonl.gz" --output "$out/trace-audit.csv"
python training/report_repair_frontier.py "$out" "$out/report"
python -m unittest discover -s training -p 'test_repair_frontier.py' -v
~~~

[Whole-profile frontier](../results/intrinsic-residual-repairability/profile-frontier.png) · [Cardinality frontier](../results/intrinsic-residual-repairability/cardinality-frontier.png) · [Affine-subspace frontier](../results/intrinsic-residual-repairability/subspace-frontier.png) · [Repair-size intervals](../results/intrinsic-residual-repairability/repair-size-bounds.csv)

Boost Software License 1.0.
