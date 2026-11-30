# IREG-PRM+: last-iterate convergence and the Leduc stabilization transient

2026-11-30 — independent research line following the MMD retrospective (PR #13).
Status: preliminary, single-seed chat-side experiments; repository reproduction required.

## Motivation

Li and Huang, [Why Last-Iterate Scale-Invariant Regret Matching Converges Linearly?](https://arxiv.org/abs/2609.38162), develop norm saturation and local linear convergence for predictive scale-invariant regret matching in matrix games, with empirical extensive-form diagnostics. See also their [NormCert implementation](https://github.com/lbn187/NormCert). The attraction for Negamix is a local strategic state, endogenous learning scale, exact sparsity, and a potentially usable current policy without realization averaging. The extensive-form extension and robustness to changing trees are not established by the matrix-game theorem.

## Update and direct shift solve

For each information set with nonnegative regrets r, decode p=RM(r). Evaluate predicted counterfactual action payoffs m against p. Choose theta so that ||[r+m-theta]_+||_2=||r||_2. Set h=r+m-theta and q=RM([h]_+). Re-evaluate the exact critic at q, obtaining u. Correct using g=(u-m)-<u-m,q>1, and set r_new=[h+g]_+. Preserve unclipped h until the final correction. One joint iteration uses two joint critic evaluations (four seat-equivalents).

Instead of 48 bisection steps, let d=r+m-max(r+m), sort d descending, and seek shift a such that ||[d+a]_+||_2=||r||_2. For a candidate active prefix of k entries, let S=sum d_i and T=sum d_i^2 on that prefix. The positive root is

    a=(-S+sqrt(S^2+k*(||r||_2^2-T)))/k.

Accept the first prefix whose next entry satisfies d_(k+1)+a<=0 (or the full prefix). At zero norm use the greedy tie convention explicitly and compare against the original algorithm's prescribed initialization. The pilot used positive randomized initial regrets instead. Validate against bisection including ties, very small norms and large offsets; consider cancellation-safe arithmetic.

Reported randomized validation (1,000 cases): max relative norm error 3.98e-16, max policy difference 6.88e-15, about 6x throughput improvement over bisection. This is an implementation improvement, not a change to the theoretical map.

## Tabular pilot

Matching pennies, RPS, perturbed RPS and Kuhn reportedly passed 100 consecutive current-policy micro-unit checks from two starts (roughly 187–199 iterations including persistence). These preliminary results require independent reproduction, particularly native utility units, game definitions and initialization. No neural IREG experiment has yet been completed.

Standard Leduc: rank-isomorphic exact tree, seed 42, initial legal regrets iid uniform times .01, same starting behavioral policy for CFR+/DCFR, alternating comparators. Exact seat-averaged best-response exploitability in micro-BB/hand, 2 chips/BB. IREG current policy only; CFR+/DCFR current and realization averages. One IREG iteration costs four seat traversals, one alternating CFR iteration costs two.

| Seat traversals | IREG current | CFR+ current | CFR+ average | DCFR current | DCFR average |
|---:|---:|---:|---:|---:|---:|
| 40000 | 3673.55 | 514.78 | .966 | 2377.88 | 4.800 |
| 80000 | 1625.13 | 689.59 | .399 | 2747.05 | 2.183 |
| 100000 | 3.219 | 767.93 | .372 | 2175.71 | 1.901 |
| 200000 | .0141 | 710.44 | .395 | 1461.57 | 1.102 |
| 240000 | .002358 | 697.04 | .388841 | 1222.05 | .989688 |

Reported training times excluding scoring and compilation: 10.50s IREG, 1.04s CFR+, .98s DCFR. Thus the last-iterate precision result does not establish wall-clock superiority. CFR+ wins earlier on its average. The final IREG score is about 165x below the CFR+ average at equal traversals. The gate is sampled at intervals of 100 iterations (with additional early logarithmically spaced checks), not every iteration. Single seed; no cross-implementation certification yet.

## The unexpected three-phase curve

1. Long oscillatory plateau, approximately 0–20k IREG iterations, several mbb.
2. Rapid collapse, approximately 20–28k, reaching sub-micro-BB.
3. Slower approximately exponential tail, 28–60k.

From 30k (.491989 micro-BB) to 60k (.002358), the endpoint-implied factor is .999822 per iteration, half-life about 3890 iterations. This is a measured gap decay proxy, not the Jacobian spectral radius; neither the paper's filtered non-unit radius nor our MMD active-face spectral radius is directly interchangeable.

The norm-growth and support-stabilization hypothesis is consistent with the curve, but the causal mechanism is unproved. An important objection: CFR+ already clips cumulative regrets at zero from the first iteration. If merely identifying zero-probability actions were sufficient, CFR+ ought to show similar behavior much sooner. Both use a positive-part projection; IREG's distinctive mechanisms are norm-preserving prediction, extragradient correction and endogenous scale. CFR+ and IREG need not identify the same support at the same time, and exact zeros need not remain zero off equilibrium.

The aggregate regret norm is not enough to establish that each strategically relevant information set has stabilized. Count actual legal decision coordinates only; prior instrumentation also included chance-node entries in some aggregate counts/norms. Do not mix those counts. The saved scale-test baseline norm at 30k is 7.250661 (includes constant nondecision entries), whereas earlier chat-side decision-only diagnostics reported about 7.250555. Confirm masks before interpreting a support change.

## Initial-scale intervention

Hold the random initial behavioral policy fixed and multiply every initial regret vector by c>0. This preserves RM(r) exactly in exact arithmetic but alters the effective strategic step. It is not a payoff-rescaling experiment. The base initialization is random legal entries times .01; seed 42. The scripts use the same direct quadratic solver and exact BR.

| c | gap at 10k (micro-BB) | best observed gap | last checkpoint | last gap | first <=1 |
|---:|---:|---:|---:|---:|---:|
| .1 | 2465.985 | 2260.339 | 10000 | 2465.985 | — |
| 1 | 3673.551 | .391127 | 30000 | .491989 | 26400 |
| 3 | 3971.719 | .050329 | 30000 | .088350 | 18000 |
| 10 | 4130.767 | .049958 | 30000 | .049958 | 27300 |
| 30 | 2982.048 | .055019 | 23500 | .080870 | 18700 |
| 100 | 204.661 | 108.721 | 10000 | 204.661 | — |
| 300 | 933.167 | 933.167 | 10000 | 933.167 | — |
| 1000 | 6466.146 | 5133.417 | 10000 | 6466.146 | — |

The first scale sweep was interrupted during c=30, so its trace ends at 23500; c=.1,100,300,1000 are separate 10k follow-ups, not failed 30k runs. Only c=3 confirms a 100-checkpoint consecutive sub-micro run within these scale sweep horizons (at 28700). Baseline sustained convergence is established by the longer matched pilot. The c=100 run reduces the 10k gap roughly 18x versus baseline, but does not pass the gate. At c=1000 the near-constant large norm coexists with several mbb exploitability. Norm saturation alone is therefore not a sufficient convergence criterion.

The response is nonmonotonic. Increasing the initial norm can reduce excessive steps but overscaling can suppress slow-mode progress. A single global multiplier also ignores reach-dependent local payoff scales. No complete bypass of the oscillatory phase has been demonstrated.

## Next experiments: discriminate hypotheses rather than tune blindly

1. Reproduce the baseline and scale sweep on at least three seeds, same horizon and matched wall/traversal budgets. Preserve complete regret snapshots and per-information-set norms, correction energies, legal active sets and inactive gaps. Log exact current and averaged exploitability for all algorithms. Independently cross-check evaluator, algorithm and payoff units.
2. At 15k, 19k, 20k, 21k, 25k and 30k, differentiate the actual full regret map (including reach, continuation and the norm-preserving shift). Separate radial/neutral, inactive and tangent modes; handle nonsmooth boundaries explicitly. At moving checkpoints a one-step eigenvalue is only a local diagnostic, not fixed-point stability proof. Measure finite-time Jacobian products and gap-carrying modes, and perturb selected directions. Test for a crossing of the unit circle rather than assume a bifurcation.
3. Counterfactual interventions: hold policies fixed and replace local regret norms with earlier/later values; hold norms fixed and change policy/support; compare same-policy uniform scaling against local scaling. Use terminal-state norms only as an oracle diagnostic, not a deployable method. A reversal of the transient under norm swapping would be stronger causal evidence.
4. Isolate clipping: compare CFR+, predictive regret matching without the norm-preserving shift (faithfully specified), strict IREG, and a fixed-radius or controlled-step prediction/correction ablation. Measure support identification dates, reactivations and conditional gaps; distinguish disappearance of actions from damping of coupled modes. Do not attribute a convergence guarantee to ablations.
5. Seek a cheap dimensionless initializer using local counterfactual payoff ranges or other homogeneous scales. Compare to global scaling and early pilot estimates; account for the work spent estimating scales. A preconditioner that uses local counterfactual reach must handle zero/tiny reach and not silently change the target game. Preserve the published baseline.
6. Test CFR+/DCFR warm-start: transfer behavior into r_I=c_I p_I with calibrated norm, not arbitrary signed regrets. Compare total cost including warm start, current-policy quality and robustness after changing continuation values. This may exploit fast average convergence and IREG finishing, but is a hypothesis.
7. Only then test neural projection with frozen architecture. Use zero-lookahead exact BR and distinguish independent online teacher distillation from genuine feedback. Compare float64/float32 and projection interval. Last-iterate convergence could simplify learning, but neural error may excite unstable or weakly damped modes.
8. Test local reset/forgetting and changed continuation values against DCFR/CFR+. Monotone norm growth may hinder adaptation; discount or norm reset changes the theoretical algorithm. Retain the solver-independent safety ledger. No claim of safe resolving based on norm saturation or an empirical gap monitor.

## Decision

Keep CFR+ as the fixed-tree reference and DCFR as the candidate search backend. Add IREG-PRM+ as a separate last-iterate research line. The objective is to bypass or shorten the oscillatory phase without merely moving its cost into initialization, and to establish robust convergence under the changes imposed by selective depth-first search.

Provenance: this note records the interactive pilot and observed CSV summaries, not independently reproduced repository artifacts. Original chat-side scripts/CSV files must be archived with a self-contained reproduction harness in a follow-up implementation PR. No NNUE changes, no merge, no claim of novelty or proof of a stability bifurcation.
