<!-- SPDX-License-Identifier: BSL-1.0 -->
# Negamix: research synthesis and architectural direction

**Snapshot: 2 December 2026.** This is a cross-branch research synthesis, not a claim that the referenced branches have been merged. T = mathematical result under stated assumptions; E = reported experiment; H = hypothesis/design proposal; O = open problem. Numerical results below are taken from the pinned milestone reports and are not new benchmark runs.

## 1. The original objective, sharpened

Develop the imperfect-information analogue of a modern depth-first negamax engine: recursive strategic backups, a shallow incremental NNUE evaluator, policy-guided ordering, selective depth and local optimization budgets, and corrective re-search. Enumerate information-revealing outcomes rather than sampling them in the reference algorithm. Scale test-time work independently of training. Preserve mixed strategies and counterfactual incentives, including at off-path states. In the perfect-information limit, aim for a specialization to ordinary negamax/alpha-beta, not an expensive generic equilibrium solver. That specialization and the unbalanced-search convergence theorem remain objectives, not delivered results.

DeepStack/Student of Games are the conceptual contrast: learn an evaluator and shape a search tree through computation. Our experiment is whether depth-first recursive CFR can achieve comparable strength at comparable wall time, with less strategic storage and a smaller evaluator. Matching full-depth tabular CFR on small games is a correctness test, not the eventual performance target. A comparison with SoG must match training compute, test-time work/wall time, evaluation units and memory; no competitive end-to-end result is claimed yet. Stratego is the long-term target; mini-Stratego follows Mia. Battleship remains a useful complementary inference benchmark, not a substitute for adversarial hidden-information play.

The important conceptual change is that we are no longer treating this as simply "negamax plus a neural CFR leaf". There are distinct contracts for strategic optimization, beliefs, boundary evaluation, certification, continuation deployment and selective computation. Improving one does not automatically improve the others.

## 2. Pinned milestones

| Track | Reference | Status / role |
| --- | --- | --- |
| Exact games / neural baseline | [#64](https://github.com/rhalbersma/negamix/pull/64), [#68](https://github.com/rhalbersma/negamix/pull/68), [#71](https://github.com/rhalbersma/negamix/pull/71) | Three-headed target parity, LD6 exact reference and neural training |
| Beliefs | [#86](https://github.com/rhalbersma/negamix/pull/86) | Incremental reach/belief reference and numerical sensitivity |
| C0–C3 | [#88](https://github.com/rhalbersma/negamix/pull/88), 88f0697 | Exact feedback safeguard proofs and audits |
| N0–N2 | [#91](https://github.com/rhalbersma/negamix/pull/91), f09a5cd | Native B/BH implementation |
| S1–S5 | [#83](https://github.com/rhalbersma/negamix/pull/83), [#89](https://github.com/rhalbersma/negamix/pull/89), [#90](https://github.com/rhalbersma/negamix/pull/90), 70fc715 | Recursive reference, adaptive iteration work, commitments |
| S6 | [#92](https://github.com/rhalbersma/negamix/pull/92), 8329b13 | Frozen NNUE inside native search |
| G1 | [#93](https://github.com/rhalbersma/negamix/pull/93), 7af504e | Exact cash-game Mia LP and six optimizer controls |
| N3 | [#94](https://github.com/rhalbersma/negamix/pull/94), fb06d57 | Frozen neural budget observer, native hardening |
| C4 | [#95](https://github.com/rhalbersma/negamix/pull/95), 1f562d8 | Approximate feedback bound; qualifications below |
| Historical G1 regression | [#96](https://github.com/rhalbersma/negamix/pull/96), d12cd78 | Uniform stakes reproduce July Mia value |
| S7 | [#99](https://github.com/rhalbersma/negamix/pull/99), 78c19ed | Search-conditioned dataset, negative imitation result, warm starts, window prototype |

These are research reference points; G2, N4, S8 and C5/C6 are planned work in this snapshot, not asserted completed. No branch dependency between those tracks is required.

## 3. Strategic optimization: safeguard the predictor, not every row

**T.** In a fixed finite two-player zero-sum perfect-recall game, with synchronized discount/averaging clocks, zero accumulators, exact centered feedback and the predicted strategies actually played, the audited B/BH schedules yield the weighted average NashConv bound O(T^{-1/2}). B prefers full prediction; BH prefers half prediction; fallback can use the alternate rule and the monotone projection M. Standalone H and unrestricted raw predictive DCFR+ do not acquire an unconditional theorem from these results.

Let g_t be the centered counterfactual action advantages, R_t the clipped regret accumulator, Z_t the policy-generating prediction vector, b_t=d_{t-1}R_{t-1}. The projection onto the nonnegative cone intersected with the halfspace z·g_t >= 0 controls the distance between predicted and base regret vectors, even when the correction multiplier is large. The proof uses a feasible comparator, not just distance to a halfspace. The correction need only guarantee cumulative seat improvement, not pointwise monotonicity at each row.

The key performance-difference identity uses the *new* own reach. For alternating updates (x_t,y_t) -> (x_{t+1},y_t) -> (x_{t+1},y_{t+1}), define J_t=u(x_{t+1},y_t)-u(x_t,y_t). With W_T=sum w_t, the ledger gives
    W_T NC(bar x^+,bar y)=Reg_x+Reg_y-sum w_t J_t.
A one-seat nonnegative cumulative improvement account suffices. B stores a scalar account, DB can include unavoidable regret debt at additional storage cost, and M is a fallback rather than a desirable default. RB is a distinct deficit-based alternative.

**E.** B/BH did not intervene in the reported 122k native benchmark rounds; each also accepted its preferred prediction in 499,712 local Mia rounds. This is transparency evidence, not proof that the raw rules always converge. M alone can be invasive (Leduc 1,735 of 3,000 rounds in the audit). BH is the leading average-policy candidate, not an established universal winner. On Mia after 8,192 iterations per local game, average exploitability (half NashConv, cash units) is CFR+ 6.61e-6, DCFR+ 7.37e-6, P/B 1.29e-6, H/BH 4.17e-7. Current policy is much worse than average even with BH (4.37e-4). Neural targets must distinguish the two.

**Engineering.** #94 adds transactional guarded updates, roundoff telemetry, independent-clock checkpoint parity and fair unguarded reach-reuse controls. Three materialized history passes are available to P/H as well as B/BH. Independent-clock checkpoint parity is not a convergence theorem. Near-zero centered advantages can amplify roundoff through M's root; a tolerance must be justified in account units, with any permitted deficit tracked rather than silently claiming exact monotonicity.

## 4. Approximate feedback: two separate error channels

C4 separates true action values Q from observed Qhat=Q+delta, with both centered against the same played policy p. Thus e=ghat-g=delta-<p,delta>1. A row-constant delta cancels for regret and improvement, not necessarily for absolute continuation commitments.

**T (core C4).** The exact-feedback invariant applied to observed centered feedback bounds observed regret (for the ordinary raw/H/M switching rules). True comparator regret differs by
    epsilon_reg^i = max_{z in X_i} -sum_t w_t <z,e_t^i>.
Here z is a fixed realization plan. The exact improvement discrepancy is
    Jhat_t-J_t = sum_I r^+_t(I) <p^+_t(I)-p_t(I),delta_t(I)>.
Consequently a symmetric error envelope is
    |Jhat_t-J_t| <= sum_I r^+_t(I) TV(p^+_t(I),p_t(I)) span(delta_t(I)).
With estimated budget nonnegative, the main bound is
    NC <= optimization term
          + (epsilon_reg^x+epsilon_reg^y)/W_T
          + max(0,sum_t w_t (Jhat_t-J_t))/W_T.
This is a fixed-game, bounded-observed-feedback result, not a theorem for arbitrary neural policy overwrites or horizon transfers. Vanishing weighted comparator and budget errors suffice for convergence. Conditional action-unbiased noise admits a martingale comparator bound; the candidate depends on the noise, so that argument cannot simply be reused for the improvement budget.

**Qualifications / audit tasks (O).** In C4's asymmetric interval formula, a supremum of signed error bounds the optimistic error, not its absolute value; use both signs for a two-sided bound. The box comparator must use the sign consistent with -e. A zero *own* range is not a zero counterfactual opponent/chance reach; learned errors need not automatically inherit exact reach factors unless the evaluator contract enforces them. An observed positive bias is not a theorem that every adaptive prediction has positive expected bias. The CB row-freeze fallback certifies nonnegative true improvement if prospective intervals are valid, but the stated freeze-run invariant requires repair: M contracts an existing tracking discrepancy by d_t, not necessarily resetting it to G after a freeze. Track a scalar envelope recursively (raw/H reset, M contracts, freeze grows) or prove a stronger reset property. For example E_{t+1}<=d_t(E_t+G) on a freeze, E_{t+1}<=d_t E_t on M, E_{t+1}<=G on raw/H; then the regret norm bound uses sum_t E_t G, not just lengths of consecutive freezes. This is a proposed repair to audit, not a certified CB rate. M is monotone in estimated feedback only; it is not a true-improvement fallback under arbitrary error. No learned guard should be activated yet.

**E (N3).** In frozen Leduc override replays, learned-range evaluation disagreed on 492/1,088 one-step signs yet made no cumulative admission mistakes; exact-range evaluation falsely rejected 80. No-override controls had 591 and 175 false rejects (exact and learned range estimators). No false accept was observed, but unsafe proposals were poorly represented. The observed errors are retrospective, not prospective certificates. Movement was much more explanatory than rare types on these trajectories; do not generalize this to forced-entry safety. Exact-range inputs still feed an approximate value network. Keep exact decisions in control and learned accounts in shadow.

**H.** Use candidate-reach times policy-movement times action-error-span as a search-control signal. Allocate work where reducing uncertainty most affects the update, perhaps per unit estimated cost. This is not a certificate until bounds are prospective and include downstream effects; a branch that does not affect the present update can still be essential to a comparator or an off-path deviation.

## 5. Recursive search: separate depth from precision

S1–S5 established exact full-depth parity, but depth-limited local solving and stitching are not trivial. Exact leaf values alone do not eliminate continuation-selection, zero-range and deployment issues. Changing a horizon invalidates naive transfer of regrets. Iterative deepening with reset is a control; unqualified state reuse is not known sound. Storing the average of actual continuations works but has essentially full-game storage cost.

**E.** S4 fixed early stopping/reuse saved large fractions of nested history work; earlier surprise/suspense/fragility and D2 signals did not consistently beat the fixed rule. Local ranged residual <= tau can coexist with large typed errors, and exhaustion at a maximum budget is explicitly recorded, not acceptance. Full depth still dominates the small games at equal outer rounds. The aim is scaling on larger games, not claiming these small-game timings are wins.

**H: two independent controls.** At each public state allocate depth d and local CFR iterations k separately. Depth governs truncation error; k governs equilibrium optimization error *in the chosen truncated problem*. More iterations do not repair a wrong boundary. More depth need not monotonically improve a deployed policy when the selected continuation changes. Use provisional feedback, check it, then commit a regret update; do not repeatedly count discarded proposals as played iterations.

For a fixed truncated game with a uniform payoff perturbation bound epsilon over *all* strategy profiles, NC in the true game is at most NC in the surrogate plus 2 epsilon. This elementary comparison motivates separating optimization and leaf errors; it does not by itself apply to changing ranges, typed off-support values or nested strategy-dependent evaluators. C5 must derive the actual contract, including what happens when the horizon moves. Seek convergence as test-time budget increases, rather than a claim of monotonic improvement of every raw candidate.

LMR analogy: order plausible actions first, search less consequential branches at reduced depth, and re-search when uncertainty/strategic sensitivity warrants. Every legal action and every possible information-reveal outcome remains represented in the reference. Reductions allocate depth/iterations; they do not delete possible hidden types. Use ex-ante suspense (expected information), realized surprise, fragility of the strategy/value, and the C4 movement-weighted error as separate candidate controls. Evaluate against fixed budgets before learning a controller. Safe pruning and perfect-information alpha-beta specialization are separate proof obligations. A boundedly sound anytime incumbent requires an explicit certificate or full-depth fallback, not an assertion that the heuristic is safe.

## 6. Strategic deployment is a separate problem

**T/E (S5).** For fixed trunk strategy, opponent typed BR commitments include defender and chance reach, not the opponent's own reach. A continuation respecting all commitments cannot increase the corresponding trunk BR bound. Running commitment bounds can be accumulated from actual realization-weighted continuations using convexity; they may be loose. Resolving once at averaged ranges is not generally equivalent to deploying the realization-weighted average continuation and can be unsafe. Compact commitments can replace stored full continuation tables *for certification/deployment*, not automatically for solving.

Root typed guarantees need not preserve interior deterrence under repeated re-solving. Leduc obs 50/53 and LD6 obs 2 are explicit controls. Normalize tiny masses carefully; zero opponent own reach can still require pricing a deviation. A scalar ranged gap is insufficient for individual type safety. Exact LP correction in S6/S7 repaired root violations but often replaced virtually the entire network continuation. Its observed quality is not evidence that the network alone was safe.

C6: derive propagation of certified typed intervals and commitments under recursive approximation, including interior deviations, rare/zero types and repeated re-solving. Distinguish an estimated BR regression target from an actual upper bound. A learned uncertainty head or empirical quantile may prioritize work, but cannot certify unseen worst-case errors without additional assumptions.

## 7. Learning: playing well is not evaluating search well

The three-headed NNUE learns belief, value and policy with explicit belief inputs; factorized independent chance avoids dense joint input in LD6. Prior Phase A–E teacher/self-play experiments reached strong equilibrium-conditioned policies (quantal tremble avoided the uniform rounding leak in Leduc). Incremental belief propagation needs separate numerical validation; conditioning can amplify small errors near zero support.

**E (S6).** Frozen NNUE integration matches training forward/target conventions at floating-point tolerance. On teacher ranges, all Leduc round-cut and reached LD6 continuations pass tau=0.01; moving search ranges fail much more often. Neural check recovered 57–118% of stored reuse savings on Kuhn, 15–72% on Leduc, 0–9% on LD6. The largest LD6 subtree (obs 2, descendant obs 4) dominates work but is never accepted. Value head rarely passes. Uncorrected neural deployment is up to 5.8x as exploitable as stored deployment in Leduc. Exact LP correction makes it safe relative to the commitment certificate, mainly by replacing neural rows.

**E (S7).** 34,780 contexts with low-residual local targets, trajectory-separated splits, equilibrium/search/rare/forced contexts. Distribution shift is real but fixing the data distribution alone fails: Leduc KL 1.42 -> 0.29 yet held-out acceptance 0.169 -> roughly 0.02; equilibrium play degrades sharply. Memorizing 40 contexts at KL 0.007 still produces median gap 0.20 BB, only 7.5% acceptance. LD6 value errors halve but expensive states never pass. Even the LD6 equilibrium-only retraining control degrades play, so do not ascribe all failure to search data. BR and on-policy target values are nearly identical at near-equilibrium targets; 38–60% of predictions fall below true BR values. The reported recipe counts differ between S7's two docs and should be reconciled before replication.

**H: three learning targets must be separated.**
1. Playing policy: exact global BR exploitability, not only teacher imitation.
2. Search evaluator: typed values and relative action advantages at moving beliefs; optimize strategically meaningful error, including off-support deviations.
3. Optimizer initialization: a state which preserves a useful policy prior while allowing corrections. Regret/innovation/clock are trajectory dependent, not necessarily a function of public beliefs alone.

Diagnose the 40-context fixture by comparing teacher-propagated vs network-propagated beliefs, per-row vs work-weighted errors, and direct independent-logit BR optimization vs imitation. Direct optimization with exact BR gradients/subgradients is an experimental control, not a proposed production solver. If the oracle is expensive, account for it. Train separately for search and playing tasks initially; a shared representation can be revisited once both contracts work. No large sweep before diagnosing failure.

## 8. Warm starts: prior strength is an independent variable

Policy-only initialization is forgotten after the first update with d(0)=0; a near-equilibrium policy can even be worse than cold because the next iterate follows tiny residual advantages. S7 initializes compatible nonnegative regrets k G(I) pi(I), advances the clock by k, and leaves average/innovation zero. An accurate policy with a compatible regret prior can save work, but an inaccurate one with a strong prior is costly.

**E.** Mixed LD6 d4 with k=16 costs 0.36x cold and recovers 70% of stored reuse advantage; d2 k=4 costs 0.59x cold and recovers 44%, but deployment exploitability is 7.86 milli vs 4.5–5.0 for other modes. These are single-seed work figures, not matched-strength speedups. Test seed 42, budget caps, and typed errors. No universal warm-start advantage.

**O/H.** Current compatible initialization is outside the existing proof. A possible extension is to treat arbitrary finite R_0,Z_1 and synchronized positive clock offset as initial potential/debt, not as fictitious past observations. Re-derive the weighted ledger including the initial term, the tracking recurrence and the regret norm bound. Verify average starts empty and improvement budget starts at zero over actual updates. A finite initial potential may wash out asymptotically; that does not certify short warm runs or repeated resets. Do not claim theorem coverage until audited. This is complementary to C4/C5 and should not block S8.

## 9. Memory: distinguish the tree from its representation

S6 LD6 d2 accounted minimal persistent search state 2.9 KiB vs stored 154 KiB and full-depth strategic tables 633 KiB. Largest live boundary solver 537 KiB; the network alone 2.6 MiB. The implementation retained all solver allocations. These are component/accounted figures, not measured end-to-end RSS reductions. S7 window solver storage fell 1.7–30x, but none of the LD6 windows passed, Leduc cost 3–6x exact work, and full reconstruction/check buffers and inference workspace defeated total memory savings.

**O.** Seek persistent O(P+T+K), where P is prefix strategy, T boundary typed commitments and K network storage, with peak addition for simultaneously live windows, private-type/reach workspace and inference. Do not assume K constant: feature vocabulary, joint belief and output type/action dimensions grow. Streaming exact verification must aggregate information sets across hidden histories, preserve best-response consistency and count recomputation. Merely traversing depth-first does not prove path-sized memory. Parameter sharing across types/actions and structured beliefs are essential scaling directions. Compact incremental inference and quantization are engineering follow-ups only after the evaluator contract is useful.

## 10. Mia: a bridge from trees to DAGs

The ladder is MP, RPS, RPS*, KP3, KP13, Leduc, LD6, Mia (eight named benchmarks including variants). LD6 exact value 11/30; 352,945 histories, 3,240 information sets. Cash Mia uses private free looking, independent replacement throws, strictly increasing claims, inherited throw budget, mandatory challenge of Mia, ordinary +/-0.5 and Mia +/-1. Free private looking dominates ignorance; earlier discarded dice are irrelevant to the reduced continuation. There are 61 turn-entry keys, 1,569 public states, 3,906 role-relative information rows, 31,608 legal strategic action entries (including forced rows). State counting conventions differ from LD6.

The LP uses occupation flow f: initial mass q_x, subsequent mass q_x times previous reroll mass. Each signal's security variable is bounded by the challenge payoff and, when legal, the negative next-turn value times signal mass. Accept swaps roles. The exact reduction follows from independent fresh chance and lack of relevant retained observations, not arbitrary imperfect-recall merging. Global independent Bellman/signal-mass BR recurrences alternate at role swaps and rationally certify the full assembled policy.

Opening cash value 0.2224503725673593, outward bracket [0.222450372567359257,0.222450372567359411]. Uniform +/-1 stakes yield 0.39585008608017813, bracket [0.395850086080177965,0.395850086080178375], matching the July rounded reference and 69.7925043% opening win probability. No change of other current rules required; numerical matching does not prove all historical rules identical. Opening LP 1,428 variables, 63 equalities, 123 inequalities; all 61 LPs ~0.3 s solver time. G1 optimizer results pin LP continuation values; global BR scoring is independent of those constants.

**G2.** Remove LP oracle from learning (retain it for evaluation), compare bottom-up learned local solves, simultaneous value updates and depth-first shared-DAG updates. Factor policy/value approximation. Parameter-share claim rank, budget, throw index, dice type and role. Use exact global BR, not local loss. Mia is a controlled strategic-transposition experiment before persistent hidden information in mini-Stratego. Do not force this special DAG into a redundant tree merely for interface uniformity; identify the eventual common C++ concepts from both backends.

## 11. Next milestones and coordination

| Owner | Work | Gate |
| --- | --- | --- |
| Claude Code S8 | Balanced recursive correction with exact oracle, controlled typed errors and NNUE; factorial depth x iterations; streaming verification; then selective reductions | Full-depth limit/parity, matched-strength/work comparisons, honest allocated peak memory |
| Claude Code S7 diagnostics | Teacher vs network beliefs, direct-logit control, replicate LD6 warm starts, reconcile recipe | Explain loss/acceptance discrepancy without blocking S8 |
| Codex G2 | Autonomous tabular then neural Mia, structured parameter sharing, DAG propagation | Exact independent global exploitability, no LP feedback in autonomous arms |
| Codex N4 | P/B/BH matched neural teacher comparison on Leduc/LD6 then Mia | Teacher/current/average and learned-policy metrics; learned budget remains shadow |
| Claude Chat C4–C6 | Audit C4 qualifications, horizon/precision error theorem, approximate typed commitments | Distinguish theorem, conditional, empirical and conjecture |
| Independent synthesis | Warm initialization potential, adversarial audits, interface contracts and cross-track integration | No unreviewed theorem claims |

S8 must not wait for NNUE success: use exact continuation oracles first, with oracle cost explicitly isolated, then controlled perturbations, then the actual network. Oracle performance is a feasibility study, not a practical speedup. If exact boundary information still does not make selective search useful, address the algorithm before retraining. If it does, isolate the accuracy requirements. Use PDCFR+ as S-series control until coordinated optimizer integration; BH preferred candidate in N/G tracks. PRs only, frozen milestones, separate stacked branches and sub-stage commits, Boost Software License 1.0. No direct pushes to main or modifications of others' active branches.

## 12. What would constitute success?

- Exact balanced recursion and perfect-information specialization.
- A provable or explicitly conditional anytime/test-time scaling result for selective depth and iteration schedules, with an incumbent certificate.
- Typed evaluation good enough that corrective work rarely collapses to solving the full remaining game.
- Strategic deployment without full continuation tables or routinely materialized full-subtree checks.
- End-to-end memory accounting that beats full-depth storage at meaningful scale, and matched-strength wall time competitive with SoG.
- Transfer from exact games to Mia and mini-Stratego, then larger persistent-hidden-information games.

The optimizer is no longer the primary bottleneck. The hard part is making evaluation, search and certification work together without full-tree computation. The most significant advances are the cumulative safeguard, exact error decomposition, compact typed commitments, and the recognition that depth, precision, evaluator accuracy and deployment are separate dimensions. The negative neural results are informative, not evidence that the whole architecture has succeeded or failed. The next research question is whether genuinely selective depth-first equilibrium search can exploit these contracts.

## Primary detailed reports

- [Phase C proof audit](https://github.com/rhalbersma/negamix/blob/88f0697/docs/pdcfr-proof-audit.md)
- [Native prediction budget audit](https://github.com/rhalbersma/negamix/blob/fb06d57/docs/native-budget-audit.md)
- [C4 approximate feedback](https://github.com/rhalbersma/negamix/blob/1f562d8/docs/c4-approximate-feedback.md)
- [N3 C4 handoff](https://github.com/rhalbersma/negamix/blob/fb06d57/docs/c4-neural-budget-handoff.md)
- [Native search through S7](https://github.com/rhalbersma/negamix/blob/78c19ed/docs/native-search.md)
- [S7 interfaces](https://github.com/rhalbersma/negamix/blob/78c19ed/docs/search-conditioned-nnue.md)
- [Mia cash game](https://github.com/rhalbersma/negamix/blob/7af504e/docs/mia-cash-game.md)
- [July regression](https://github.com/rhalbersma/negamix/blob/d12cd78/docs/mia-july-regression.md)
