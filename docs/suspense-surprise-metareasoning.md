# Suspense and surprise: a unified allocation principle for search and learning

License: Boost Software License 1.0 (see repository LICENSE).

## Purpose

Extend the decision-first roadmap (PR #45) with a common vocabulary and experimental design for allocating computation in Negamix. This is a research note, not a new algorithm or a claim of demonstrated speedup. The current priorities remain gradient NNUE recovery and fixed-budget learning–search scaling.

**Today's surprise becomes tomorrow's learned suspense.** Search exposes errors in learned predictions; learning absorbs the corrections and learns where subsequent computation is likely to pay off.

## 1. Separate anticipation, observation and utility

At a public belief state s, let z denote the currently available prediction and strategic memory, and let T_a(z) denote the result of a computational operation a (e.g. another strategic sweep, deeper expansion, or a more accurate belief calculation).

For a discrepancy measure d_j associated with head j:

    surprise_j(s,a) = d_j(z, T_a(z))
    suspense_j(s,a) = E[surprise_j(s,a) | available information]

The expectation describes uncertainty in our current estimates, not a requirement to sample chance outcomes in search. Operations may be deterministic; predictions are learned across contexts.

The ultimate criterion is decision utility, not discrepancy:

    G(s,a) = E[R(z) - R(T_a(z)) | available information]
    net_value(s,a) = G(s,a) - lambda * E[cost(a)]

Here R is root decision risk in the chosen loss convention, not necessarily global exploitability. At a descendant, its local correction must be assessed by its expected impact on the root, taking account of strategic coupling and boundary contracts. A gain/cost ratio is a useful ranking heuristic for positive costs; net value is the stopping criterion at a fixed resource price. Myopic stopping can miss complementary operations and delayed benefits; retain a convergent fallback where required.

Distinguish:
- Raw prediction discrepancy (surprise).
- Expected discrepancy (suspense).
- Strategic consequence (value of correcting the discrepancy).
- Expected risk reduction per unit computation.

Large surprises may be irrelevant to the actual decision, and small surprises can flip a nearly tied decision.

## 2. Three complementary channels

| Channel | Suspense (ex ante) | Surprise (ex post) |
| --- | --- | --- |
| Epistemic | Expected information revelation or belief correction | Posterior change |
| Tactical | Expected value/CFV correction | Observed value/CFV change |
| Strategic | Expected policy or optimizer-state correction | Observed policy/strategic change |

Keep revelation and computation distinct: an opponent piece being revealed changes the public state, whereas refining a belief estimate at an unchanged public state changes our computational approximation. Both may be informative, but only the latter is directly a computational action.

Candidate diagnostics:
- Belief: KL or Jensen–Shannon divergence between legal normalized joint posteriors; report conditional private-type errors as well.
- Value: absolute change in consistent payoff units.
- CFV: changes in conditional action advantages and reach-weighted CFVs, with separate reach-scale accounting.
- Policy: per-type KL or total variation; report both reach-weighted and rare-type conditional diagnostics. Use smoothing or a finite divergence when supports differ.
- Strategic risk: measured reduction in pinned-root loss or complete-strategy security loss, with exact offline evaluation on small games.

A change in policy or value is not by itself an improvement. Record signed gains, including deterioration. Certificate width and actual risk are different quantities.

## 3. Search: anticipation followed by reaction

1. NNUE supplies belief, value, CFV and policy; available warm strategic memory supplies additional context.
2. Estimate suspense, expected root risk reduction and cost for candidate operations.
3. Allocate cheap initial computation.
4. Measure surprise and actual or estimated strategic consequences.
5. Resume, deepen, widen, verify, or stop according to the updated resource price and risk budget.
6. Retain useful warm state in bounded, disposable local memory; preserve appropriate safety contracts.

Analogy with alpha-beta:
- Move ordering and late-move reductions anticipate importance.
- Fail-high re-search reacts to unexpected results.
- Iterative deepening and warm TT entries carry knowledge forward; even shallow TT entries improve ordering without providing a cutoff.
- Negamix can use analogous learned strategic guidance without forcing equilibrium mixtures into deterministic move preferences.

Spatial selection and strategic selection are independent. PRs #51–52 and Claude's PR #37 provide negative evidence for sparse repair of natural Leduc residuals. Broad predictive DCFR+ remains the reference strategic operation even inside selectively expanded spatial trees. Do not equate high surprise with a single-row repair.

## 4. Learning: selective supervision

KataGo's variable playout caps, policy-surprise weighting and re-search of informative examples suggest a training analogue:
- Generate many cheap search targets and a minority of more expensive ones.
- Measure realized belief, value, CFV and policy corrections.
- Revisit selected difficult contexts using warm optimizer state.
- Weight neural fitting towards informative, consequential errors while retaining broad coverage.
- Train on diverse range vectors at identical public histories, including search-generated queries and historical/opponent-policy variants.
- Refresh stale targets when appropriate.

A useful initial comparison is uniform fitting versus a mixture of uniform and surprise-weighted fitting, versus consequence-weighted fitting. Keep nonzero coverage and monitor rare private types. Do not alter CFR regret accumulation, opponent reach weighting or realization averaging merely because a training example receives a different fitting weight. Any importance correction or change in strategic update semantics must be explicitly specified.

Training targets must preserve the information structure. No hidden opponent cards as inputs. Analytic finite-chart fitting is a numerical control, not evidence of generalization to changing beliefs.

## 5. Shared learning–search feedback

    NNUE + warm state
        -> predicted suspense and cost
        -> allocate computation
        -> observe surprise and signed gain
        -> optionally resume search
        -> fit improved targets
        -> improved NNUE and suspense predictions

For each operation record the initial context, operation and budget, pre/post predictions, actual cost, candidate/deployed policy identity, signed risk gain, certificate interval and downstream retained learning gain. Record rejected operations as well. Exact LP/BR labels are offline diagnostics unless their cost is charged to the algorithm using them.

Existing four playing heads remain unchanged. Future risk/sensitivity/control heads can learn from these traces once sufficient data exist; no new heads are required for the initial experiment.

## 6. Experimental sequence (after current milestones)

1. Establish healthy Adam training and fixed-budget training/search baselines on MP, RPS, RPS*, KP-3, KP-13 and LP.
2. Compare equal-cost fixed training budgets against variable budgets. A variable-budget mixture must be charged by actual computation, not nominal search count alone.
3. Compare uniform, surprise-weighted and consequence-weighted fitting at matched gradient work and total cost.
4. Compare uniform re-search, surprise-guided warm re-search and consequence-guided re-search at matched work. Include an offline oracle over the same operation repertoire as a diagnostic, not a deployable baseline.
5. Predict suspense and gain from available features on held-out contexts; measure calibration, ranking, cost prediction and realized decision utility. Keep training and evaluation distributions separated.
6. Compare online allocation and stopping with uniform broad refinement, including larger spatial trees when feasible.
7. Evaluate exact exploitability and root/continuation losses separately; include both seats, historical Iveys and adaptive equally equipped Iveys.

Report full cost (search, neural fitting, initialization, verification, orchestration), first and sustained accuracy crossings, retained learning gain, tail deterioration and negative results. Test whether gains compound across generations rather than assuming they do. A useful teacher need not eliminate all residual error in one call.

## 7. Literature and scope

Inspiration, not claims of direct algorithmic equivalence:
- David J. Wu, [Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565), 2019: variable search effort and auxiliary supervision.
- [KataGo repository](https://github.com/lightvector/KataGo): subsequent policy-surprise weighting and re-search ideas.
- [ReBeL](https://arxiv.org/abs/2007.13544), 2020: public-belief-state learning and search.
- [Student of Games](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/), 2023: learning from search-generated belief queries.
- [Deep (Predictive) Discounted Counterfactual Regret Minimization](https://arxiv.org/abs/2511.08174), 2025: strategic-memory bootstrapping and advantage conditioning.
- [Ataraxos](https://www.nature.com/articles/s41586-026-11036-y), 2026: advantage-based filtering as motivation for consequence-aware training.

These adaptations are hypotheses, not established convergence results. No MMD revival, no new sparse-repair oracle campaign, and no interruption of the current Claude/Codex assignments. The aim is a common principle for future selective depth-first search, selective neural learning and recursive metareasoning.
