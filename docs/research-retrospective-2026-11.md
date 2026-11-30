# Negamix: from spectral MMD to neural CFR and selective search

Research retrospective and roadmap — 2026-11-30.

## Executive summary

Negamix aims to generalize the depth-first, anytime, selective search architecture of negamax/alpha-beta to two-player zero-sum imperfect-information games. The goal is not merely a fast static equilibrium solver: the solver must survive evolving frontiers, selective reductions, exact information-revelation branches, continual resolving, bounded memory and local forgetting. Neural evaluation should provide policy, belief, value and typewise counterfactual values (CFVs), without decision-time rollouts or determinization.

We temporarily set search aside to establish a trustworthy zero-lookahead blueprint. Requiring sustained one micro-BB/hand exact best-response exploitability exposed problems that a conventional milli-BB threshold would have hidden. The ensuing MMD investigation yielded a useful local spectral theory, strong small-game results and a sequence of informative negative Leduc results. Alternating CFR+ is the measured static reference; alternating DCFR remains the intended candidate for the selective-search architecture, subject to experiments rather than assumed superiority.

The latest chat-side neural CFR results suggest a representational breakthrough using deterministic linear policy fitting. They are provisional until the source, checkpoints and independent evaluator are reproduced and archived in a dedicated PR. They are not equivalent to fully neural self-play.

## 1. Measurement contract

For a two-player zero-sum profile, define NashConv as the sum of both seats' unilateral best-response improvements. Ivey exploitability is half NashConv, converted to BB/hand (standard Leduc: two native chips per BB). Equivalently it is the average of both exact best-response payoffs, in each responder's own utility convention. A fixed equilibrium opponent is not a best response.

- 1 mbb/hand = 1e-3 BB/hand; 1 micro-BB/hand = 1e-6 BB/hand = 0.001 mbb/hand.
- Evaluate the deployed neural policy itself, without hidden tabular corrections or exploration floors that invalidate the target.
- Distinguish current policy, realization-weighted average and transient best checkpoint. Report all where applicable.
- Gate: at least 100 consecutive evaluated checkpoints at or below 1 micro-BB/hand, sustained through the end; disclose checkpoint cadence. For matrix/Kuhn diagnostics explicitly identify native utility conventions and conversions.
- Compare equal wall time and seat-equivalent traversals, charging extra critic/derivative/verification work, documenting scoring, compilation and pilot exclusions.
- Use multiple starts/seeds, exact enumeration, independent BR/sequence-form LP checks, saved configs, source revisions, checkpoints, logs and curves. OpenSpiel source audit is not a binary cross-check; the latter remains outstanding.
- Numerical precision is a research control, not a claim that full Stratego needs micro-BB accuracy to play well.

## 2. Why MMD became a research project

The initial capped 8-BB Leduc neural experiments stalled at high exploitability. We first suspected our own hyperparameters, then adopted published magnetic mirror descent (MMD) settings, then discovered that those settings were extremely slow even in small games. This led to a separation of exact strategic updates from neural projection.

The [Negamix B MMD milestone (PR #6)](https://github.com/rhalbersma/negamix/pull/6) and its diagnostics found that exact MMD targets improved the policy, while subsequent neural fitting repeatedly surrendered much of the gain. In the reported 88 early target updates, joint training returned roughly 60% of the average improvement (93.87 mbb gain, 55.82 mbb lost). A sparse direct policy residual reduced projection damage in a short matched test, but did not establish long-run convergence. Supervised capped Leduc fitting reached single-digit mbb transiently, not the required micro-BB gate.

The existing architecture is public-state NNUE: two sparse 256-wide accumulators, 64-wide shared layers, nine joint rank-belief outputs, scalar value, six private-type CFVs and legal-action logits for all private ranks, plus an optional sparse policy residual. Actual private cards are not public inputs. Feature vocabulary and parameter count depend on the game/encoder. A history-only predicted belief is insufficient for arbitrary re-solving ranges; future leaf evaluation must accept explicit ranges or an equivalent sufficient public belief representation.

## 3. Spectral MMD: positive results

For centered policy logits z and magnet logits m, the moving-magnet update is

```text
z' = (z + eta Q_centered + eta alpha m)/(1 + eta alpha)
m' = (1 - gamma)m + gamma z'
```

For a strategic Jacobian eigenmode i omega, let a=(1+i eta omega)/(1+eta alpha) and b=eta alpha/(1+eta alpha). The coupled update matrix is

```text
M = [[a, b], [gamma a, 1-gamma+gamma b]]
```

The eta -> infinity limit with alpha=omega and gamma=1/2 has a coalescing eigenvalue (1+i)/2 and local spectral infimum 1/sqrt(2) for the single-frequency family analyzed. The defective transient is proportional to t rho^t; it is not pure geometric decay. The largest linearized asymptotic Lyapunov exponent is log(rho) on the relevant transverse subspace. This is local analysis, not a global Lyapunov convergence proof. A spectral radius is not a one-step norm bound.

| Experiment | Published settings | Spectral settings |
|---|---:|---:|
| Perturbed RPS, gate updates | 25,070–26,165 | 52–55 |
| Kuhn, four starts, gate updates | 3,656–4,119 | 80–88 |

The approximately 480x and 46x update accelerations are not wall-clock speedups. Perturbed RPS published radius was 0.999515811; tuned eta=1000 radius 0.707109260, measured local factor about 0.70801 after accounting for the transient. Raw RPS parameters failed in Kuhn; frequency scaling transferred successfully. Kuhn's reported cross-face frequency ratio 1.336 gave active minimax 0.86206, or 0.88981 including inactive-action decay. A particular face has different transverse factors; do not conflate these diagnostics.

Dimensional analysis: eta has inverse utility units, alpha and omega have utility units, gamma is dimensionless. Natural groups are eta omega, alpha/omega and gamma. Under global utility rescaling by c, eta becomes eta/c and alpha becomes c alpha. This should have been an initial design requirement.

Sources: [PR #8](https://github.com/rhalbersma/negamix/pull/8), [PR #9](https://github.com/rhalbersma/negamix/pull/9), [spectral report](https://github.com/rhalbersma/negamix/blob/experiments/neural-kuhn-projection/docs/standard-leduc-spectral.md).

## 4. Standard Leduc: the conditioning barrier

Standard two-player Leduc uses six physical cards (three ranks twice), one-chip ante, fixed raise increments of two/four chips, at most two raises per round and seat 0 opening both rounds. The independent rank-isomorphic enumerator was source-audited against OpenSpiel and checked against sequence-form LP (value approximately -0.085606424078 native chips).

On the epsilon=1e-4 trembled equilibrium active face, conditional-Q logit frequencies were 0.0189936–3.00802, ratio 158.37. The ratio fell to about 61 at epsilon=0.001, demonstrating support dependence. The directional derivative check agreed to 6.95e-11. An arbitrary LP behavioral completion off path is not a valid indifference reference.

| Global conditional-Q parameters | Predicted local factor | Measured local factor |
|---|---:|---:|
| Published | .999995123 | .999995124 |
| Raw Kuhn transfer | 5.626875 | 5.626869 |
| Frequency-scaled Kuhn | .999994132 | .999994130 |
| Leduc face minimax | .999990386 | .999990387 |

The minimax dimensionless triple (eta omega_max, alpha/omega_max, gamma) was (.68181,.34243,.10389). The 10k-update cold starts oscillated; no reliable common asymptotic rate was inferred. The best minimax final score was 2.89 mbb, with other starts much worse. Online fast-mode Arnoldi did not solve the slow-mode problem.

The local half-life of the optimized slow mode is about 72k updates. This is conditioning of a particular strategic operator, geometry and active face, not an intrinsic condition number of the game or its LP. LP solvers use coupled linear algebra and face/inequality handling; CFR+ demonstrates that Leduc itself is tractable.

## 5. Attempts to fix MMD

| Intervention | Observed outcome |
|---|---|
| Anderson (complete policy+magnet, histories 2–32) | Some small-game update savings, overhead and verification erased benefits; no sustained Leduc gate |
| Dense active-face whitening | Frequency ratio 158.37 -> 1.0; full one-step derivative radius 1.817 at trembling reference; near-Nash runs lost ground |
| Block/diagonal whitening and online estimates | No sustained Leduc gate |
| Weight-one dilated sequence entropy | Frequency ratio worsened to 627.27; tuned predicted/measured local factors .999999281/.999999280 |
| Fixed-penalty sequence MMD, alpha=.1 | Regularized QRE gap reached numerical precision; unregularized exploitability 695.425 mbb |
| Moving-magnet sequence MMD | Best transients 3.46–4.68 mbb; final 19.77–23.88 mbb |
| Locally normalized MMD | Invariance passed; limited conditioning gains, no Leduc gate |
| Alternating and decoded-policy throughput controls | Still no Leduc gate |

The whitening result distinguishes active indifference equations from inactive-action inequalities and neutral equilibrium directions. A derivative at a moving trembled reference is not itself a fixed-point stability proof. Near-boundary instability and cold-run rebound were observed separately.

The sequence-form result tests one particular geometry, not all dilated regularizers. Fixed-magnet QRE convergence is a positive implementation control, not a Nash result. Global first-order convergence theory and local spectral conditioning are different criteria.

In the final matched 2.5-second Leduc experiment, CFR+ alone sustained the gate on its realization average from all three starts, ending at 0.141–0.379 micro-BB/hand. It also led at 256 seat-equivalent traversals. The best normalized MMD current-policy transient in the throughput recheck was 5.66 mbb (5,660 micro-BB). Some MMD averages were better than their current policies, but none sustained the gate either. Do not equate transient minima, final scores or different time budgets.

Sources: [PR #10](https://github.com/rhalbersma/negamix/pull/10), [PR #11](https://github.com/rhalbersma/negamix/pull/11), [PR #12](https://github.com/rhalbersma/negamix/pull/12).

## 6. Dimensionless local MMD and forgetting

A local characteristic utility scale s_I gives dimensionless controls u=eta_I s_I, v=eta_I alpha_I, gamma:

```text
g_I = center(Q_I)
z_I' = (z_I + u g_I/s_I + v m_I)/(1+v)
m_I' = m_I + gamma(z_I' - m_I)
```

Tested scales: conservative continuation range, RMS force with homogeneous floor, AdaGrad, exact susceptibility block-row norms, one/four Rademacher derivative probes. The susceptibility estimates use exact game enumeration, not sampled game outcomes. All methods passed utility rescaling (.01,1,100) and common offsets (largest discrepancy 5.82e-11). Local update invariance is not invariance to arbitrary local payoff changes in the game.

Leduc fixed RMS snapshot ratio 90.08 returned to static-range ratio 111.82 at steady active-face RMS. Exact susceptibility ratio 115.75; one/four-probe snapshots 94.56/94.05. Full augmented derivatives and inactive-action rebound remained problematic. Local diagonal rescaling cannot necessarily remove collective couplings.

Small-game statistic/magnet resets were benign; full Kuhn local resets needed 316–408 updates and approximate continuation replacements 258–638 after restoration. These are recovery experiments, not safe resolving proofs. Leduc did not qualify for disruption testing. A solver with cheap local state is preferable to a persistent global Krylov basis for a tree that changes continually. Newton-Krylov, implicit/proximal point, active-set Newton and multigrid remain untested ideas, not failed experiments.

## 7. Neural projection: the actual bottleneck

Kuhn exact residual correction passed at update 84 across three seeds, including joint auxiliary training. The residual was independently parameterized per information set: an oracle capacity control, not scalable generalization. Adam and forward/reverse KL or logit L-BFGS failed the sustained gate despite occasional sub-micro checkpoints. A forced linear model matched local nonlinear perturbations; a tested transverse radius .85490 coexisted with peak power amplification 3.32x. Projection error can excite slow modes. The correct linear forcing model is a sum of Jacobian powers applied to disturbances, not a naive one-step spectral-radius bound.

For binary softmax cross-entropy, output curvature p(1-p) vanishes near deterministic actions. Gauge-fixed logit regression removes this specific curvature problem but does not cure ill-conditioned features or unbounded boundary logits. Deterministic fitting of a frozen linear policy head is a natural alternative to repeated gradient steps.

### Provisional chat-side follow-up (not yet repository-reproduced)

The following values were reported in the subsequent interactive experiments; do not treat them as equivalent in provenance to PRs #8–12. Archive/reproduce the source, CSVs and checkpoints before making publication claims. No independently verified full neural training result exists in the archived MMD PR chain.

- Optimized tabular 2.5 s comparison: CFR+ final averages .0764/.0993/.1959 micro-BB; DCFR(1.5,.5,2) .3056/.5471/.7762 across uniform, 42, 7. Sampled sustained gate counts 32,800/18,100/64,500 versus 85,600/82,700/205,700. CFR+ wins this fixed-tree test; scoring time excluded, gate sampled every 100 iterations.
- Standard Leduc adapted four-head NNUE: reported 206,078 parameters, 606 public features, 96 public decision states. Sparse residual feature rank 90; joint dense+residual design rank 96. Joint deterministic least squares reproduced CFR+ and DCFR teachers at .0712/.2922 micro-BB float64 and .1794/.4807 float32. Adam, L-BFGS and residual-only fitting did not match this. Full row rank means interpolation of this tiny tree, not evidence of generalization.
- Random-init block-projected training, seed 42, 1,000 alternating tabular updates per neural projection, persistent tabular regrets and realization averages, no precomputed Nash teacher: reported final neural average .3402/.5221 micro-BB float64 after 174k/226k CFR+/DCFR iterations, last 100 neural checkpoints maxima .9979/.9858, runtimes 16.1/19.9 s. Float32 final 18.5808/30.3150 micro-BB: failed. Auxiliary heads not yet adequate. This is hybrid online distillation, not fully neural self-play; whether the projected policy actually feeds subsequent strategic updates must be audited. A tabular solver generating targets independently of the network is online distillation, not a closed neural self-play loop.
- The reported experiment bundle and CSVs were chat attachments, not committed artifacts. Verify exact best-response code, BB units, checkpoint precision, target clipping, feature rank and singular values, training/teacher feedback, auxiliary errors and independent seeds.

## 8. Architecture decision: CFR+ reference, DCFR candidate

CFR+ is the strongest measured fixed-tree reference. DCFR is the intended strategic search candidate because signed regrets and explicit temporal discounting may better support pruning and stale-information handling. Its static advantage is not established (the provisional comparison favors CFR+). Use alternating DCFR(1.5,.5,2) as starting point, with exact ordering of discount/update/averaging documented. Retain CFR+ as a first-class backend and let dynamic-tree tests decide.

Regret matching is homogeneous under a consistent positive rescaling of an information set's regret history, unlike fixed-step MMD. This does not prove that CFR is immune to conditioning. DCFR discounting is not a proof of convergence under arbitrary forgetting or changed continuation values.

Separate three layers:

1. Solver-independent safety/error ledger: inherited opponent typewise outside options, reach, best-response bounds, root policy commitment certificates.
2. Spatial search controller: depth-first traversal, iterative deepening, move ordering, information-driven reductions, researches, exact reveal outcomes.
3. Strategic backend: greedy max for perfect information, CFR+/DCFR for mixed policies, optional MMD on fixed/shallow trees.

CFR-specific regret pruning cannot simply be transplanted into MMD. Safe resolving gadgets and counterfactual propagation are game-theoretic constructions and can in principle use different solvers, provided the resulting unregularized safety requirements are certified. Maintain separate durable safety obligations and disposable optimization caches.

## 9. Roadmap and acceptance gates

### A. Reproduce the neural milestone first

- Port/audit the standard Leduc NNUE experiments in a standalone PR. Reproduce exact BR against the deployed neural policy, cross-check OpenSpiel binary and sequence LP; test at least three seeds.
- Match CFR+ and DCFR wall/traversal budgets and report current and average policies; separately measure teacher gap, fit-induced gap, policy KL/TV, logit errors, value/CFV RMSE and belief calibration.
- Stabilize float32 using better-conditioned feature solves (QR/SVD, scaling, coefficient norms, mixed-precision accumulation), avoiding hidden tabular correction. Compare FP64 oracle, FP32 and eventual quantization only after accuracy is established.
- Train all four heads from consistent exact targets. Verify legal and physically feasible masks, own/opponent reach and CFV normalization, scalar/CFV consistency, and off-path posterior conventions.
- Reproduce fixed-teacher capacity control, then reduce projection interval (1000 -> 100 -> 10 -> 1), explicitly close the neural feedback loop, track tabular state used in training and separate neural inference from fully neural learning. Preserve sustained micro-BB gate and report failures, not just best checkpoints.
- Test capped 8-BB Leduc only after the standard game controls. No architecture inflation or hidden full-state lookup as a claimed scalable solution. Keep baseline frozen and version changes explicitly.

### B. Fixed-tree and balanced depth-limited search

- Establish an exact tabular DCFR/CFR+ benchmark for standard and capped Leduc.
- Define Negamax-DCFR traversal on public states with private-type vectors and reach factors; counterfactual values omit own reach, zero-sum holds after correct reach weighting.
- Prove the balanced fixed-tree specialization before selective variants. With full revelation and exact leaves, recover ordinary negamax; with imperfect information, recover the specified fixed-tree strategic update.
- Start with exact continuation oracle (including range dependence), then replace with NNUE. Test zero lookahead, one ply and deeper uniform trees at matched compute, measuring actual root commitment regret and best-response exploitability, not just critic error.
- Require positive test-time scaling before introducing sophisticated selective search. Previous neural search pilots did not establish it.

### C. Iterative deepening and changing continuation values

- Compare retain/reset/discount/correct/bound strategies for old regrets when a leaf estimate changes. Include separate realization-average handling.
- Develop explicit error bounds for approximate counterfactual regrets, weighted averaging, restarts and selective updates. Treat historical regret errors as historical errors, not simply as current leaf error.
- For a fixed complete policy and frontier F, separate spatial and strategic gaps: sum_i(BR_i - BR_i^F) + sum_i(BR_i^F - u_i) = NashConv under consistent exact definitions. Expansion need not monotonically improve internal estimates. Keep external certificates conservative; avoid double counting or spending the same safety slack twice.
- Establish controlled disruption tests, with known approximate continuations restored to exact, on standard and capped Leduc. Measure transient regret, recovery and time to target, compare uninterrupted and reset baselines.

### D. Selectivity, pruning, forgetting and continual resolving

- Develop regret-based pruning for the actual discounted recurrence, respecting future discounting and bounded instantaneous regret. Do not inherit a CFR pruning proof unchanged.
- Start with late-move reductions and researches on fixed public branches. Use policy ordering, information gain/surprise and ex-ante suspense as candidate budget features; reveal branches enumerate all compatible outcomes exactly.
- Prove or bound errors from unbalanced depth and selective strategic refinement. Separate spatial expansion from iterations spent solving the current approximation.
- Bounded-memory experiments: evict local regret/policy/average caches, reconstruct from NNUE, and measure degradation. Never discard inherited safety obligations without a conservative replacement or reconstruction. Forgetting should cost computation, not soundness; this is a design target, not a theorem.
- Implement safe subgame and continual resolving with opponent typewise outside options, compatible reach normalization and explicit error budgets. Certify the selected root strategy via exact or bounded best responses; test repeated resolving and opponent deviations.
- Compare with full uniform search and existing safe resolving baselines at equal time/memory. Report negative scaling as a failure.

### E. Scale towards Stratego

Use the broader small-game ladder (Kuhn/Leduc, Liar's Dice/Mia, Battleship, then reduced Stratego) to isolate different information structures. Full Stratego remains the long-term target. Belief marginals alone lose hidden rank correlations; compare pairwise/higher-order and autoregressive representations with explicit feasibility constraints. Stratego may have widely separated strategic modes across tactical actions and global deployment/flag/bomb structure, but neither its spectrum nor a mapping from eigenvectors to human concepts has been established. Analyze eigenvectors/invariant subspaces in Leduc first; PCA of beliefs, dynamic modes and semantic latent variables are distinct. Hierarchical representations/multigrid are future hypotheses, not current priorities.

## 10. Literature and scope

Relevant foundations (not a novelty search): Sokota et al., [A Unified Approach to Reinforcement Learning, Quantal Response Equilibria, and Two-Player Zero-Sum Games](https://github.com/ssokota/mmd); Perolat et al., [From Poincare Recurrence to Convergence](https://proceedings.mlr.press/v139/perolat21a.html) and [DeepNash](https://arxiv.org/abs/2206.15378); Azizian et al., [Accelerating Smooth Games by Manipulating Spectral Shapes](https://proceedings.mlr.press/v108/azizian20a.html); Kroer et al., [Theoretical and Practical Advances on Smoothing](https://arxiv.org/abs/1702.04849); Farina et al., [Optimistic Regret Minimization via Dilated Distance-Generating Functions](https://arxiv.org/abs/1910.10906); Lee et al., [Last-iterate Convergence in Extensive-Form Games](https://arxiv.org/abs/2106.14326); Fan et al., [On the Optimality of Dilated Entropy](https://arxiv.org/abs/2410.23398); Brown and Sandholm, [Solving Imperfect-Information Games via Discounted Regret Minimization](https://arxiv.org/abs/1809.04040). Spectral acceleration, mirror geometry, Krylov methods and Lyapunov analysis are established fields. Specific moving-magnet results and measured Leduc spectra may be interesting, but novelty is not established; defer contacting authors until stronger reproducible evidence exists.

## 11. Working rules

Boost Software License; PR-only changes, no direct pushes to main. Keep experiments isolated and negative results archived. No claim of background work or completed experiment without actual evidence. Keep MMD milestone frozen; reopen only for a specific hypothesis that serves selective, forgetful search. The immediate work is reproducing neural CFR+/DCFR, not another static MMD optimization.

The central lesson: demanding numerical precision forced us to distinguish strategic optimization, representation, fitting, numerical precision and search error. We need a solver for a continually changing approximation of a game, not simply the fastest solver of a static game. The ultimate goal is boundedly sound anytime depth-first imperfect-information search with learnable evaluation and control.
