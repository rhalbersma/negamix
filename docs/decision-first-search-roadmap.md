# Negamix: decision-first search and recursive computational economics

Status: proposed research direction, 2026-12-01. Boost Software License 1.0.
This roadmap supplements, rather than replaces, the existing manuscript and experimental reports. It does not claim that selective search already beats uniform solving.

## Motivation and evidence

The objective is a strong playing engine under a finite game-wide clock, with an exact-equilibrium limit, not merely an equilibrium solver with a search interface. Strong moves found quickly are more useful than marginally better moves found slowly; reserve computation for critical decisions. Practical pressure may come from presenting a secure but computationally difficult dilemma to a bounded opponent, not simply from forcing replies. Keep this secondary to security and distinguish opponent-model exploitation from equilibrium improvement.

Prior evidence (reported experiments, not independently reproduced for this roadmap):
- PR #37: certified relative root replacement prevents actual pinned-loss degradation; uniform CFR can severely degrade strong blueprints initially. Certification often lags, and Leduc threshold cutoffs saved only about 0.5% work. Split slack is necessary for interacting errors.
- PR #39: tabular CFR+ won 46/52 equal-time comparisons on larger test settings for global exploitability, not the new root objective.
- PRs #40–42: pinned loss and global exploitability can move in opposite directions; game-value, decision and continuation-witness errors must be separated. Fixed incoming realization masses give a concave polyhedral pinned security value.
- PR #43: root-projected MMD amplification can be far smaller than global amplification on a restricted face; singular descendant blocks, support changes and weak but ill-conditioned coupling invalidate naive elimination or pruning.
- PR #44: charged LP-dual bundle establishes root/global separation constructively, but no matched-compute advantage (seeded Leduc: 33 paid pinned LPs and 317 ms to 1 micro-BB/hand). Supporting planes are optimistic, not improvement certificates.

Do not infer that 80% root-relevant histories require 80% of all strategic computation at full accuracy. That is an open question, not a result.

## Objective and safety

Use hero payoff convention: v*=max_x min_y u(x,y); v(p)=max_{x in X(p)} min_y u(x,y); D(p)=v*-v(p). Pin all current private-type first decisions under fixed incoming realization masses; later play remains free. Distinguish D(p) from the security of an actual completion and from full-profile exploitability. Track the exact decomposition U-L_p=(U-v*)+D(p)+(v(p)-L_p).

An incumbent is immediately playable. Relative replacement L_new >= U_old certifies no increase of intrinsic pinned loss (strict inequality certifies improvement). A relaxed L_new >= U_old-epsilon certifies at most epsilon additional pinned loss. Absolute tolerances U-L_p <= epsilon answer whether a candidate is good enough without proving an infinitesimal improvement. Relaxed switches must not silently accumulate loss: anchor to a certified incumbent or charge a monotone, explicit slack ledger; derive a valid composition rule before deploying across hands or decisions. A vanishing per-switch tolerance alone does not prove convergence. Preserve a strict-certified incumbent and a persistent convergent full-depth/pinned fallback; establish convergence separately for any relaxed deployed policy.

Pinned loss assumes optimal future play. Keep safe continuation contracts and entry-sequence vector caps as a separate requirement. No claim of per-type or realized whole-game safety from an average pinned-loss bound. Measure rare-type errors separately; define counterfactual conditioning and distinguish average, worst-case and tail risk. Risk tolerance is in meaningful payoff units, not an arbitrary demand for numerical zero.

## Search as correction, not relearning

Initialize from frozen neural policy and counterfactual values. Explore local corrections that preserve the blueprint's knowledge, active-set/trust-region methods, and blueprint-relative augmented-game resolving (Burch et al.; Brown and Sandholm, Safe and Nested Subgame Solving, 2017). Classical safe resolving protects complete-strategy security under its assumptions, not automatically intrinsic pinned-root loss or every finite iterate. Compare both objectives. Distinguish fixed-magnet regularization bias from moving-magnet Nash convergence. Test whether optimizer warm-start statistics or residual/defect correction avoid destructive transients. Reuse valid witnesses, cuts and continuation summaries across compatible contexts; no stale certificates.

## Recursive marginal value of computation

At each invocation the parent specifies a strategic request (caps, threshold, relevance and tolerance) and a computational price/deadline. For candidate operation a estimate expected decision-relevant improvement G and cost C, choose a maximizing G-lambda*C or return. Distinguish policy improvement, witness improvement and certificate improvement. Operations include spatial expansion, strategic iterations, verification, reduced-branch re-search and later belief refinement. A scalar local relevance w gives lambda_local=lambda_root/w only under a justified local linear approximation; vector sensitivities, interacting constraints, threshold crossings and delayed breakthroughs require more care. Predict finite-block returns and uncertainty; do not assume monotonically diminishing returns. Exact cutoffs remain exact; learned skips are heuristic unless certified. Maintain independent convergence work or prove an alternative fairness/error schedule.

The game-wide clock sets the scarcity price (opportunity cost of saving time); the recursive controller estimates the supply of useful computation. They are distinct. Later evaluate clock allocation across a game and secure opponent computational pressure, not now at the expense of core search research.

## Four shared incremental NNUE heads

1. Value: scalar in perfect information, counterfactual continuation values/ranges in imperfect information.
2. Policy: immediately playable mixed policy and initialization; move ordering/cutoff ordering in perfect information.
3. Sensitivity: strategic context response and active supporting directions, or distributions of score changes with depth/window in alpha-beta.
4. Control: conditional distribution of useful gains and cost for candidate operations at a given search context. Shadow price is an input to decisions, not a fixed learned reduction table.

Belief inference is an additional imperfect-information representation module (possibly shared learned features), not a requirement for alpha-beta. Do not equate exact hidden-state inference with factored approximations. Predictions are not certificates. Cheap incremental shared features, lazy heads, measured inference overhead. No new training in the immediate milestones: establish useful teachers and cheap observable features on frozen weights first.

Later self-play distills search-improved secure mixed policies and counterfactual values; record correction and cost targets at multiple budgets, including deliberately explored reduced/skipped branches to address selection bias. Compare total training plus inference/search cost and test-time scaling separately. Better networks should reduce search required at a fixed quality, while search improves the next network. Do not use exact evaluation or hidden truth as an online feature.

## Complementary immediate tracks

Claude (build on #37): safety integrated into candidate generation, tolerant threshold decisions, strong-blueprint residual refinement. Compare ordinary augmented resolving, feasible/capped updates, trust regions and initialized CFR/MMD, strict post-hoc replacement, anchored tolerance and absolute acceptance. Derive and test conditions and counterexamples. Keep local and whole-policy safety separate. Demonstrate early useful corrections and blunder prevention rather than only refusing all changes.

Codex (build on #42–44): cheap root-relevant continuation/sensitivity operators and recursive economic scheduling. Approximate the expensive bundle planes with feasible opponent witnesses and exact or conservatively bounded own BR when certification is needed; test cheap approximate critics separately as proposals. Matrix-free directional/adjoint/residual experiments only with charged costs and singular/support-change diagnostics. Compare finite-block gains and costs, fit simple offline predictors with held-out tests, then test recursive allocation against uniform and existing adaptive controllers. No claim that small coupling or root projection alone justifies pruning.

Both: frozen MP, RPS, perturbed RPS, Kuhn, Leduc checkpoints; deliberately weak, strong and near-Nash blueprints, rare severe errors and controlled games varying root relevance, coupling, conditioning, depth and branching. Include larger existing parameterized games where feasible. Deterministic enumeration, no sampling search. No premature C++ port or Stratego full solver. Separate branches and PRs, no direct pushes to main, Boost license. Coordinate through this roadmap; do not rewrite each other's branches.

## Evaluation and gates

Primary: pinned decision loss versus actual charged wall time and work, at logarithmic budgets including zero and tiny budgets; paired distributions over seeds/positions, fraction improved/degraded/unchanged, absolute and relative change, time to target, tail loss (quantiles/CVaR with adequate sample sizes), blunder rate at predeclared meaningful thresholds. Separate oracle evaluation from online work; charge all online LPs, BRs, model fitting/inference, certificate checks, reconstruction, and orchestration. Report peak memory and retained state, not just numeric arrays. Report both raw candidate and deployed policy. Secondary: actual continuation security, certificate width, full exploitability and asymptotic convergence. Record spatial and strategic effort independently. Include no-search, uniform CFR+/DCFR, MMD warm-start, prior controllers and equal-time/equal-memory comparisons. Avoid ratios dominated by near-zero denominators. Separate realistic policy/value errors from numerical near-Nash stress tests.

Gate A: safety and counterexamples validated, no regression, measurable early candidate improvement without destructive transients. Gate B: useful early deployed improvement/blunders prevented per unit time versus blueprint and uniform baseline, including certification cost; no claimed win from freezing incumbent alone. Gate C: repeatable matched-compute selective advantage in controlled and larger games, with sound limit. Gate D (later): train four-head shared network and demonstrate learning-search feedback under matched total compute. Negative results are valid outcomes; no threshold tuning on test cases.

## Longer horizon

Perfect-information specialization should reduce to negamax/alpha-beta with valid scalar windows, not substitute a generic equilibrium solver. Scan/draughts offers a future controlled laboratory for policy ordering, score-correction distributions, learned reductions/extensions and recursive computation pricing; retain exact cutoffs, tablebases and legal moves. MCTS and proof-number search are useful comparative backup algebras. No claim of novelty or Elo advantage without evidence. Stratego remains the ultimate imperfect-information target, with exact versus approximate belief representation explicitly distinguished.

References in repository: PR #37 docs/pinned-root.md and docs/nested-composition.md; PR #42 docs/root-security-geometry.md; PR #43 docs/root-observable-dynamics.md; PR #44 docs/root-sensitive-trials.md; manuscript paper/negamix.tex on docs/research-handoff. See their cited literature and reproduction commands.
