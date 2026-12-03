<!-- SPDX-License-Identifier: BSL-1.0 -->
# Procedural multi-valued frontier search: augmented game, incremental generation and the S9 contract

On #95, continuing from `e06d741`.
* Coordination: C6 (ChatGPT) owns transport and repair; #115 (Claude Code) is the native implementation; #112 holds
  H1 and the harness.
* Labels: **[P]** published, **[O]** ours; T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executables.**
* `research/c_series/c5/c5_proc.py`: the augmented game, procedural CFR+ / PDCFR+ / R-PDCFR+ solvers, oracles, the
  incremental loop and experiments A–E.
* `c5_proc_out.txt`: the output of that run (about 8 min in the Python reference engine).
* Timings are *not* performance evidence; the work counters are.

**Preserved:**
* H1: zero improvements in 512 native Kuhn rows.
* The LD6 recipe, frozen.
* All certification gates.
* #115's negative cross-round envelope-reuse results.
* This note claims nothing about native neural blueprints.

## 0. Answer

**Yes for correctness and for tabular improvement; the efficiency question is reduced to one explicit bottleneck.**

The restricted multi-valued problem is an ordinary finite perfect-recall extensive-form game, the *augmented game*.
Existing depth-first CFR machinery solves it unchanged.

**Parity with the exact LP (fixtures A).** PDCFR+ and R-PDCFR+ average strategies reach the exact restricted optimum:

| Rival witnesses | Error after 100–1000 iterations |
|---|---|
| single (`{bp}`) | 1e‑12 or better |
| complete | 2e‑5 to 1e‑13 (the hard case is KP3: 2e‑5 at 1000 iterations; KP13: 1.5e‑4 at 100) |

* R-PDCFR+'s realized guard applies unmodified and never fell back.
* CFR+'s current iterate fails to converge on several instances.

**One objective, used at every layer.** Strategic optimization, continuation generation (rival and searcher) and
certification all use the same functional: the rival's best-response value against the deployed strategy.
* The *restricted* game evaluates it with witnesses: L-side, R(x).
* The *oracle* evaluates it exactly or with envelopes: U-side, E(x) or U(x).
* The searcher's generation signal is its **reduced cost** against the restricted rival mixture: the dual signal.

**Results on strong blueprints, at matched work.**

| Game | Opponent-only generation | Pluribus-style bias portfolio | Pricing-driven searcher generation |
|---|---|---|---|
| KP13 strong | 46% | 97% | **100%** |
| KP13 moderate | 64% | 99% | **100%** |
| Leduc strong | 42% | 89% | **92%** (not yet converged; LP ceiling with the bias portfolio: 93%) |

Percentages are the fraction of the full-depth gain recovered.

* A static relevance rule stalls (AB game: 0.9 against the optimum 0). Iterative pricing reaches 0.
* On Leduc, a static on-path rule reaches 78% against 92% for pricing.

**The bottleneck, stated plainly.** Two operations still need a traversal of the *continuation*:
* the opponent oracle, which also serves as the certificate;
* the searcher oracle.

Each costs one continuation pass **per generation round, not per CFR iteration**. That is the whole saving over
full-depth CFR in the exact regime: 2–12 rounds against hundreds of iterations.

Making it scale requires replacing the exact continuation pass with a **recursive** depth-limited search plus envelopes.
Nothing here proves that cheaper than the pass; §6 states the structural assumption needed.

## 1. From sequence-form LP to procedural PDCFR+ (Track 1)

### 1a. The augmented game

Fix the searcher s, the rival o, and a frontier: a set of public states F, the first frontier public state on each path.
A **type** is a player's frontier information:
* J_s = (s's private state, its own prefix sequence, frontier public state);
* J_o likewise.

**Erratum, applying to `e06d741` and fixed here.** Types previously omitted the private state when the player had not
acted before the frontier, which merged Kuhn's rival cards.
* Unchanged: exact results and the optima reached by constraint generation.
* Changed:
  * the bias-portfolio rows;
  * the CG round and witness counts: Kuhn now needs 2–3 rounds, so the range is 2–6 rather than 2–7;
  * Kuhn witness counts are now 3–11 (KP3) and 13–45 (KP13);
  * the degenerate single-valued-equilibrium rows, whose LP vertex selection moved.

| Element | Specification |
|---|---|
| Public states | those of the original game above F; at each frontier history h, two artificial decision nodes followed by a terminal |
| Private states | unchanged |
| Entry ranges | implicit: the prefix is traversed, so the counterfactual weights at h are chance × prefix reaches. No range vector is passed in |
| Searcher continuation choice | at the searcher's frontier infoset **(s, J_s)**, choose k ∈ P(J_s), the portfolio. **Private**: in the infoset key of nobody else |
| Rival continuation choice | at the rival's frontier infoset **(o, J_o)**, choose j ∈ W(J_o), the witnesses. The infoset key **excludes k**, so the rival is blind to the searcher's choice and vice versa |
| Perfect recall | holds: each new infoset refines its owner's original information (private state + own sequence + public state) and adds only the owner's own past choice |
| Terminal payoff | v(h; k, j) = expected original payoff of the continuation from h under (π_k for s, τ_j for o), **chance enumerated** |
| Counterfactual weights | at (s, J_s): chance × o's prefix reach; at (o, J_o): chance × s's prefix reach × λ(k \| J_s), where λ is the searcher's frontier choice |
| Regret updates | ordinary, per infoset, including the two frontier infosets per type |
| Averages | ordinary realization-weighted averages; the frontier choice averages to λ̄(k \| J_s) |
| Mapping back | prefix: the averaged behaviour. Continuation: the **realization-weighted mixture** of §2a. Witness choices are discarded |

* **No unavailable information is introduced.** The rival never observes k. The searcher never observes j.
* Later continuation play reveals only what the original game reveals: k and j are *plans*, functions of the original
  information.
* **Choosing a plan once at J_s** (here) differs from choosing actions independently at every descendant infoset. The
  latter is XDO's action-union restricted game [P], which lets a player recombine actions across plans: a larger
  strategy set for the same witnesses. Plan-level choice is Brown et al.'s 2018 multi-valued model [P]. We use it so
  that witness payoff vectors and certificates refer to whole plans.

### 1b. Procedural traversal

**Recursion** (alternating updates; i is the updating player). Let u(x) be the value at node x, and π_s, π_o, π_c the
reaches.
* At original nodes: as in the existing engine.
* At (s, J_s):
  * u = Σ_k σ(k) u(x·k);
  * if i = s: r(k) += π_o π_c (u(x·k) − u).
* At (o, J_o), the same with roles swapped. The counterfactual weight is π_s π_c, which contains λ.
* At the frontier terminal: u = v(h; k, j), via the **continuation evaluator** (cached).

**Which parts are unchanged.** The traversal skeleton, regret updates, PDCFR+ discounting, averaging, and the R-PDCFR+
guard are untouched: the augmented game is a finite perfect-recall extensive-form game. The only new interfaces are:
1. `frontier(h) → (J_s, J_o)`: from the public state and the two private states.
2. `portfolio(J_s) → list of plan handles`, and `witnesses(J_o) → list of plan handles`.
3. `continuation_value(h, k, j) → float`: one evaluation of the original continuation under two fixed plans, cached by
   (h, k, j).
4. `oracle_rival(x) → (U(x), BR plan per J_o)` and `oracle_searcher(ȳ) → (BR plan per J_s, reduced costs)`: one
   continuation pass each.
5. `deploy(prefix σ̄, λ̄) → original strategy` (§2a).

There is no sequence-form matrix and no production LP. The LP is an oracle only.

### 1c. Parity (E, `c5_proc` A)

R − V_R* is reported for the average strategy, then the current iterate, at T = 10 / 100 / 1000 (KP13: 10 / 100).

| Instance | CFR+ | PDCFR+ | R-PDCFR+ |
|---|---|---|---|
| RPS*, witnesses {bp} | 1.3e‑7 / 0 | 0 / 0 | 0 / 0 |
| RPS*, complete | 1.2e‑4 / **1.9e‑2** | 3.2e‑14 / 1e‑16 | 2.1e‑14 / 1e‑16 |
| KP3 s=0 strong, complete | 2.4e‑4 / 5.8e‑6 | 1.8e‑5 / 1.0e‑4 | 1.7e‑5 / 1.0e‑4 |
| KP3 s=1 strong, complete | 5.2e‑5 / **7.4e‑3** | 6.5e‑14 / 6e‑17 | 6.5e‑14 / 6e‑17 |
| KP13 s=0 strong, complete | 2.3e‑4 / 9.8e‑5 | 1.5e‑4 / 1.5e‑4 | 1.5e‑4 / 1.5e‑4 |
| KP13 s=1 moderate, complete | 1.7e‑4 / **4.0e‑3** | 9.5e‑8 / 3e‑14 | 9.5e‑8 / 3e‑14 |

* The restricted optimum V_R* comes from the LP on the augmented game. The independent check:
  * V_R* equals the earlier restricted-frontier LP when the portfolio is {blueprint};
  * V_R* equals the own-portfolio LP with an exact rival when witnesses are complete.
* Deployed strategies are reconstructed (§2a) and scored by an exact best response in the **original** game.
* R-PDCFR+ needed **no fallback rounds** in any instance.

**Error ledger — T (exact identity), E (closes to 1e‑16 on every instance).** Define:
* E(x): actual rival best response in the original game;
* R(x): rival best response in the restricted game;
* V_R*: restricted optimum;
* V_P*: portfolio optimum against an exact rival;
* V*: full-depth optimum;
* U(x) ≥ E(x): the certificate.

Then

  U(x) − V* = [U − E]  certification looseness (≥ 0)
            + [E − R]  missing-continuation error (≥ 0 at the optimum; any sign elsewhere)
            + [R − V_R*]  restricted optimization error (≥ 0)
            − [V_P* − V_R*]  rival-restriction optimism (≥ 0)
            + [V_P* − V*]  portfolio limitation (≥ 0).

**An augmented-game regret bound bounds only [R − V_R*].** Witness: KP13 s=0 with witnesses {bp}.
* The restricted error is 5e‑13, while the missing-continuation error is **+0.104**.
* The deployed strategy is at 0.158, against the blueprint's 0.071.

This is H1's mechanism, visible in one ledger line.

## 2. Portfolio realizability (Track 2)

### 2a. Realization-weighted mixtures — T, E

Let λ_k = λ(k \| J) and let π_k be member k's behaviour on J's continuation. For a searcher continuation infoset I
below J, with ρ_k(I) = the product of π_k's own action probabilities from J to I (own reach), the deployed behaviour is

  b(a \| I) = Σ_k λ_k ρ_k(I) π_k(a \| I) / Σ_k λ_k ρ_k(I),

defined when the denominator is positive.

**Theorem.** This is the behavioural strategy whose sequence-form realization is Σ_k λ_k r_k. So it attains exactly
the mixture's value against every rival (linearity), and it is a strategy of the **original** game: it uses only the
player's own information at I.

*Proof:* perfect recall and Kuhn's theorem. The ratio is the posterior over "which member am I playing" given the
own actions taken so far. ∎

**Comparison.**

| Method | Realizes the mixture? | Extra memory |
|---|---|---|
| sample k once at J and retain it | yes, in distribution: the rival cannot observe k | k per frontier visit; legitimate private randomization |
| realization weighting | yes, exactly | none beyond carrying ρ_k down the own path (\|P\| numbers per node) |
| naive per-infoset averaging, Σ_k λ_k π_k(a \| I) | **no** | — |

*E (B):*
* Minimal counterexample: plan 1 = (a, then c); plan 2 = b, unreached at I₂. The mixture value is 0.75;
  realization weighting gives P(c \| a) = 1 and 0.75; naive averaging gives P(c \| a) = 0.5 and **0.50**.
* With shared support (P(a) = 0.9 / 0.1): 0.70 against 0.50.
* Leduc, four-member uniform mixture: realization weighting matches the mixture value to 2.2e‑16 against 20 random
  rivals; naive averaging is off by 6.6e‑3 and deploys a *different* strategy, whose certificate is not the one
  computed.

**Zero-reach descendants.** If Σ_k λ_k ρ_k(I) = 0, any completion leaves value and exploitability unchanged: own reach
is 0. A **valid completion is still required** for later re-search after an opponent mistake (subgame perfection,
`c5-safe-blueprint-improvement.md` §4.4).
* *Recommendation (R):* complete with the blueprint, or with the λ-weighted plans *without* the ρ factor.
* State which completion is used in the deployment record.

### 2b. Procedural representation (R)

| Representation | Memory | Evaluation cost per visited continuation node |
|---|---|---|
| reference to a frozen policy (network + version) | O(1) | one network evaluation (shared with the blueprint's accumulator) |
| sparse overlay on the blueprint (generated best-response plans differ only on their support) | O(\|support\|) | a hash lookup, then the blueprint |
| realization mixture | O(\|types\| · \|P\|) λ values | O(\|P\|): carry ρ_k down the own path |
| local search-generated continuation | the search's tables, transient | as the representation above |
| shared NNUE blueprint + overlays | one network + Σ overlays | the recommended combination |

* Generated best-response plans are **pure and sparse**: they are defined on the rival's (or searcher's) infosets
  *reached under the opposing strategy*.
* Store them as overlays keyed by (infoset, plan id). The overlay of a witness is its principal contingent strategy
  (§5a).
* No dense per-member policy table is needed.

### 2c. Nested portfolios — T

* A member that is itself a mixture over sub-members flattens to weights λ_k·μ_{k,m}. Realization weighting composes,
  because the posterior factorizes along the own path. So nested mixtures can be evaluated **recursively**, carrying a
  posterior per level, or **flattened**, without changing the realized strategy.
* **Compression** is exact only if it preserves Σ λ_k r_k on every reached own sequence. Merging members that agree on
  J's reachable own sequences is exact; merging by behaviour similarity is not.
* **Certificates reference members by handle**, as (policy version, overlay id). Nothing is duplicated.

**Invalidation:**

| Changed | Effect |
|---|---|
| frozen policy version | invalidates every payoff value v(h; k, j) and every witness vector involving it, and every envelope below. The witness *plans* stay feasible |
| overlay | invalidates its own values only |
| tree expansion below J | requires completing plans on the new infosets (blueprint completion) and invalidates the cached values of the affected h |

## 3. Incremental constraint generation (Track 3)

### 3a. Inexact restricted optimization — T

Let x̄ be the searcher's average and ȳ the rival's, in the augmented game.

| Quantity | Meaning |
|---|---|
| R(x̄) | restricted best response; an *upper* bound on V_R* |
| LB(ȳ) = min_x u(x, ȳ) | a *lower* bound on V_R*, and therefore on V_P* (V_P* ≥ V_R*) |
| U(x̄) | certified upper bound on the candidate's actual exploitability |
| L_W(inc) | witness value against the incumbent; a lower bound on the **incumbent's** exploitability |

**Do not confuse them.** L_W(inc) bounds one strategy. LB(ȳ) bounds the optimum over the portfolio.

**Stopping and acceptance rules.**
* **Candidate is ε-optimal within the portfolio:** U(x̄) − LB(ȳ) ≤ ε.
* **Accept (genuine improvement):** U(x̄) ≤ L_W(inc).
* **Which work is worthwhile (error decomposition):**
  * if [U − R] > [R − LB]: missing continuations dominate. Generate witnesses, or tighten U (§5).
  * else: optimization error dominates. Iterate CFR.
  * if the searcher's total positive reduced cost exceeds [R − LB]: the searcher portfolio dominates. Generate searcher
    plans (§4).

**Theorem (inexact constraint generation, finite games) — T.** Suppose:
1. CFR runs on each restricted game until R − LB ≤ ε_t, with ε_t → 0;
2. witnesses are added whenever U − R > ε_t;
3. the oracles are exact.

Then the witness set stabilizes after finitely many additions (finitely many pure plans), and U(x̄_t) → V_P*.

*Proof:*
* After stabilization, every round has U − R ≤ ε_t.
* So U(x̄_t) ≤ R(x̄_t) + ε_t ≤ V_R* + 2ε_t ≤ V_P* + 2ε_t.
* And U ≥ E ≥ V_P*. ∎

If searcher generation by pricing is added, the limit becomes V* (§4b).

### 3b. Warm starts after adding a witness — T, E

| State | After adding a column at (o, J_o) |
|---|---|
| existing cumulative regrets | valid statistics of the *old* action set; carried state with a finite penalty (unified Thm 1.1) |
| predictive gradient | stale for one step |
| discount clocks | keep. PDCFR+ discounts are per-iteration, not per-action |
| average accumulators | still realizations of past iterates. Carrying them is *safe for the deployed candidate*, since candidates are certified, but they are biased towards the old set |
| current strategy | extends with σ(new) = 0 under regret-matching |
| incumbent | unaffected: it changes only by acceptance |

**Reconstructing a new action's historical regret.**
* For vanilla or linear CFR it is **exact** from a sufficient statistic: per (h, k), the discounted cumulative
  counterfactual weight M_{J}(h, k), plus the discounted cumulative realized value. Then
  r(τ) = Σ_{h,k} M_J(h,k)·v(h; k, τ) − V_J.
* For CFR+ and PDCFR+ it is **not** exact: clipping and sign-dependent discounting make the true path history-dependent.
  The reconstruction gives the *unclipped* discounted regret, an approximation.

*E (C, matched work, error-decomposition schedule):*

| Warm start | KP13 strong | Leduc strong |
|---|---|---|
| cold | 99% | 97% |
| carry | 99% | 97% |
| reset averages | 99% | 97% |
| partial (frontier infosets) | 99% | 97% |
| **reconstructed** | **86%** | 97% |

* *R:* carry regrets and averages. Do not initialize from reconstructed CFR+ regrets.
* Note that cold restarts after every round are cheap *here* only because rounds are few. Their cost grows with the
  number of rounds.
* *Trajectory equivalence is not claimed* for any option.

### 3c. Generation frequency — E

Matched work: 0.4M units in KP13, 3M in Leduc. Strong blueprints, searcher continuation fixed. Percentages are the
fraction of the fixed-continuation gain recovered.

| Schedule | KP13 | Leduc | Leduc certificate work |
|---|---|---|---|
| fully solve, then generate | 98% | **57%** (1 round) | 0.55M |
| every 10 iterations | 99% | 98% | 0.44M |
| on stall | 98% | **52%** | 0.50M |
| **error decomposition** (larger term decides) | 99% | 97% | 0.44M |
| every iteration (XODO-like) | 99% | 98% | **1.37M** |

**Rule (R):** the error-decomposition rule. It is parameter-light (the only threshold is the comparison itself),
matches the best schedules, and spends a third of the interleave-every-iteration certificate work.

The same comparison allocates every kind of work:
* optimize: [R − LB];
* enlarge rival witnesses: [U − R], from the witness oracle;
* tighten certificates: [U − E], where envelopes are used;
* enlarge the searcher portfolio: the total reduced cost;
* expand the physical tree: when an oracle's answer is itself loose (§5c).

## 4. Generic searcher-side generation (Track 4)

### 4a. Double oracle, column generation, PSRO

| Mechanism | Established? | Our use |
|---|---|---|
| double oracle (normal form) | [P] McMahan, Gordon, Blum 2003 | — |
| sequence-form double oracle | [P] Bošanský et al. 2014: restrict sequences, add best responses | the theory of termination |
| XDO / regret-minimizing double oracle | [P] McAleer et al. 2021; Tang et al. 2023: CFR on restricted games, best responses at infostates | the closest precedent for interleaving CFR and generation |
| column generation / reduced costs | [P] Dantzig–Wolfe | the searcher's pricing |
| PSRO | [P] Lanctot et al. 2017 | root-level mixing; plans here mix **per frontier type** |
| depth-limited multi-valued frontiers | [P] Brown et al. 2018; Pluribus | the restricted game's leaf model |

**Ours [O], conservatively stated.**
* The double oracle is applied *at a depth-limited frontier with types*.
* It starts from the blueprint's continuation.
* It is solved procedurally by PDCFR+.
* It is gated by transaction acceptance.

**The searcher oracle** best-responds (per own type) to the **restricted rival mixture ȳ**. ȳ is the rival's
equilibrium of the restricted game, i.e. its dual solution, not an arbitrary witness. This is the strategically
relevant objective: it prices how much a new continuation could lower the restricted value.

### 4b. Portfolio certificates — T

* **Restricted solve accuracy:** U(x̄) − LB(ȳ) ≤ ε (§3a).
* **Reduced cost** of type J_s:

  ρ(J_s) = max_π v_{J_s}(π; ȳ) − Σ_k λ̄_k v_{J_s}(π_k; ȳ) ≥ 0,

  in the searcher's counterfactual payoff, i.e. chance × rival reach under ȳ.

**Theorem (double-oracle optimality; [P] in substance, Bošanský et al. 2014).** If, at an exact restricted equilibrium
(x̄, ȳ):
* (i) U(x̄) = R(x̄): no missing rival continuation; and
* (ii) ρ(J_s) = 0 for every J_s: no improving searcher continuation;

then x̄ is a **full-depth optimum**: E(x̄) = V*.

*Proof:*
* (i) makes ȳ a best response to x̄ in the full rival space.
* (ii) makes x̄ a best response to ȳ in the full searcher space, the prefix being already optimal in the restricted
  game.
* So (x̄, ȳ) is a saddle point of the full game. ∎

The full-depth optimum is relative to the frontier region; at the root frontier, it is the game.

**So yes:** the restricted dual identifies where the searcher's portfolio is insufficient. The set {J_s : ρ(J_s) > 0} is
exactly the set of continuation regions where a new plan can lower the restricted value. This is the rigorous link
between optimization and selective expansion.

### 4c. Generic continuation proposals

| Proposal | Generic? | Status |
|---|---|---|
| blueprint continuation | yes | always a member (safety at the exact optimum) |
| **exact local best response to ȳ** | yes | the pricing oracle; KP13 100%, Leduc 92% |
| local CFR-improved continuation (nested search) | yes | the scalable form of the pricing oracle (§6) |
| policy perturbations (Pluribus biases) | no: needs action semantics | control only; KP13 97–99%, Leduc 89% |
| neural policy proposals | yes | candidates; price them before adding |
| continuations inherited from earlier searches | yes | valid members while their policy version is current |

Every member is a plan of the original game, realized by §2a. It is certified through the rival oracle like any other
strategy.

## 5. Relevance-driven expansion (Track 5)

### 5a. The principal contingent strategy

The imperfect-information analogue of a principal variation is a **contingent strategy**: the rival's chosen action at
each of its infosets reached under (candidate, witness), together with *all* searcher and chance branches below them.
In AND/OR terms, it is a proof tree that chooses at the rival's nodes and expands everything else.

* **Sparse representation:** an overlay over its support.
* **Traversal:** evaluate it against the current candidate. This gives a lower bound L.
* **Update:** after the candidate changes, its *value* changes but it stays *feasible*. Re-optimize locally where the
  candidate changed.
* **Invalidation:** on tree expansion, complete it at the new infosets.

| Object | Proves | Guides |
|---|---|---|
| witness (feasible original-game rival strategy) | L(x) ≤ E(x) | rule (B) acceptance; incumbent lower bounds |
| maximizing plan under upper envelopes | where T(Û) is attained | certification re-search (argmax-plan rule) |
| restricted rival mixture ȳ (dual) | LB(ȳ) ≤ V_R* | searcher pricing: improvement re-search |
| absence certificate (envelopes / dual-feasible z) | U(x) ≥ E(x) | acceptance |

**A witness must be feasible in the original game** (audit item 4). Independently maximized regional plans across a cut
best-responder infoset (`c5-safe-blueprint-improvement.md` §4.1) are *not* feasible strategies, so they are not lower
bounds. Their value is an upper relaxation.

### 5b. Selective expansion from dual information — T, E, J

**Static rules fail (E, fixture E: AB game).** The blueprint plays x in both regions; the rival plays A 0.99.

| Rule | E_inc |
|---|---|
| static: "regions on the current rival best-response plan" | **0.9** |
| iterative pricing | **0.0** (the optimum) |

*Mechanism:* after A is fixed, the rival's mixture moves to B. B had zero sensitivity and zero reduced cost at the start.

On Leduc strong, a static on-path rule reaches 78% against 92% for pricing at matched work (D). Any rule computed once
from the initial profile admits this counterexample.

**Theorem (two-sided relevance-fair convergence, finite games) — T.** Suppose:
* each round solves the restricted game exactly, or to ε_t → 0;
* rival witnesses are added when U − R exceeds the optimization error;
* searcher plans are added exactly at types with ρ > the optimization error;
* the oracles are exact.

Then the process terminates (exactly), or converges (inexactly), to a full-depth optimum.

Searcher types whose reduced cost is zero at every restricted equilibrium visited receive **no** new plans. Rival types
never violated receive no witnesses.

*Proof:* finite plan sets plus the double-oracle optimality theorem of §4b. ∎

This proves relevance-driven convergence **for portfolio enlargement with exact continuation oracles**.

**Conjecture R′ (J): physical expansion with nested oracles.**
* *Setting:* the continuation oracle is itself a depth-limited search, with envelopes (U) and witnesses (L).
* *Claim:* if physical expansion is triggered only when an oracle's decision is ambiguous within its own looseness
  (|ρ| or U − R within the oracle's U − L), the process converges without expanding regions whose oracle answers are
  never ambiguous.
* *Fallback (T):* eventual full expansion with fair exact certification (Theorem B of the previous note).

### 5c. Generalized late-move reductions (R)

* **Every action and chance outcome remains represented.** Each region carries an interface: exact, envelope, or a
  trivial cap. Chance is enumerated, never sampled.
* **NNUE policy** orders actions and initializes plans. **Suspense and surprise** order work within the allocation
  rule. None of them is ever a safety argument.

**Two kinds of re-search, kept apart:**
* *Certification re-search:* the argmax-plan rule. A region is re-searched iff it is loose and lies on a maximizing plan
  of T(Û).
* *Improvement re-search:* a region is deepened or re-solved iff its type has positive reduced cost against ȳ that
  exceeds the oracle's looseness.

**Exact cutoff against heuristic postponement.**
* An *exact cutoff* holds when the region is off every maximizing plan **and** has zero reduced cost, with exact
  interfaces at the current incumbent. It is a proof.
* Anything else, such as small reach or a low prior, is *postponement*: an allocation decision that must be revisited
  by the fairness conditions.
* No pruning on small on-policy reach alone; no safety claim from network confidence.

## 6. Work accounting and the bottleneck (Track 6)

### 6a. Work per search transaction

Notation:
* N_pre: prefix histories;
* n_F: frontier histories;
* P, W: portfolio and witness sizes per type;
* C: continuation histories per frontier history (the subtree size);
* \|T\|: number of types.

| Component | Work | When |
|---|---|---|
| augmented traversal | 2 · (N_pre + n_F · (1 + P + P·W)) visits per iteration | per strategic iteration |
| continuation values v(h; k, j) | the support of (π_k, τ_j) below h, ≤ C | **once per new (h, k, j)**, cached |
| NNUE inference | one per visited prefix node, plus one per continuation node in cache fills (blueprint members) | per iteration (prefix) / per fill |
| rival oracle = certificate | one continuation pass, ≈ n_F · C, plus the prefix | per generation round; **credited once**, the same pass |
| searcher oracle | one continuation pass against ȳ | per generation round that needs pricing |
| re-search | an oracle pass restricted to argmax-plan or priced regions | per round |
| deployment reconstruction | O(\|P\|) per visited own continuation node, on demand | per deployment decision |

*Peak memory:*
* regrets and averages for the prefix plus 2·\|T\| frontier infosets;
* the cache: n_F · P · W floats;
* overlays: Σ \|support\|.

*E* (counters in C and D; Leduc strong, decomposition schedule, 3M units):

| Item | Units |
|---|---|
| total | 3.0M |
| strategic traversal (470 iterations) | ≈ 2.5M |
| certificate / oracle | 0.44M |
| cache fills | 0.019M continuation visits |

For comparison, full-depth Leduc PDCFR+ traverses 9.5k histories per iteration and per player. The search's advantage
is that the continuation is traversed **per round, not per iteration**.

### 6b. Which operations need a full continuation traversal

| Operation | Cheaper replacement | Status |
|---|---|---|
| rival oracle (new witnesses) | lower side: stored witnesses re-evaluated (support only); neural proposals verified on their support | **bottleneck** for *finding* the best response |
| certificate U(x) | stored envelopes (unchanged regions); trivial caps; selective refinement on the argmax plan | removable where the policy below is unchanged; #115 shows cross-round reuse is invalid when it changes |
| searcher oracle (pricing) | nested depth-limited search with its own envelopes; neural proposal then pricing | **bottleneck**; reduced to a recursive search, not removed |
| continuation values v(h; k, j) | evaluation on the plan pair's support only | exact; support size is the cost. No cheaper exact method known |
| incumbent lower bound | stored witnesses | removable |

**What the architecture genuinely removes.** Per-iteration continuation traversal is replaced by per-round
traversal.

**What it does not remove.** At least one continuation pass per round in the exact regime.
* Scaling to Stratego requires the structural assumption that **nested** depth-limited oracles, with interface
  looseness ≤ the decision margin, cost less than full passes.
* That assumption is not proved here.

### 6c. Matrix-free evaluation (R)

* Store v(h; k, j) as per-public-state blocks over (searcher private state × rival private state × member pair).
  The memory is \|P\|·\|W\|·\|priv_s\|·\|priv_o\| per frontier public state.
  * Feasible for LD6.
  * Infeasible for Stratego, which needs factored private-state representations; not solved here.
* **Cache when** the expected number of reuse iterations × per-evaluation cost exceeds the memory budget. In the
  fixtures, cache fills were < 1% of the work.
* **Stream** (re-evaluate) when the plan pairs' supports are small and the NNUE accumulators along the path can be
  reused incrementally. The policy head is evaluated once per continuation node per member, so blueprint-based members
  share one accumulator path.
* Certificate tightness is unaffected by the caching choice. It depends only on which interfaces are exact.

## 7. Experiments A–G (Track 7)

| Track-7 variant | Fixture | Result |
|---|---|---|
| A exact restricted LP | A | reference V_R*, V_P*, V* |
| B procedural CFR+ | A | converges on average; the current iterate fails on several instances |
| C procedural PDCFR+ (and R-PDCFR+) | A | ≤ 2e‑5 (KP3, 1000 iterations) and ≤ 1.5e‑4 (KP13, 100 iterations); no guard fallbacks |
| D incremental opponent generation | C | 97–99% of the fixed-continuation gain (error-decomposition schedule) |
| E incremental with state reuse | C | carry ≈ cold ≈ reset averages; reconstruction worse |
| F both-player generation | D | **100%** of full depth (KP13), 92% (Leduc, budget-limited) |
| G selective expansion | D, E | pricing reached the same result as expanding every type, for KP13 and Leduc; static rules: 0.9 (AB), 78% (Leduc) |

* *Note on G:* in KP13 and Leduc, every type with a new best-response plan had positive reduced cost. So pricing and
  "all" coincided there.
* Selectivity is shown only in the AB fixture, and in the static rule's failure.
* A non-trivial selectivity gain is **not yet demonstrated**.

## 8. S9 implementation contract (Track 8, for Claude Code)

These are implementation stages. The preregistered variants S9.0–S9.9 are unchanged, apart from the audit
corrections of §9.

**S9a — independent exact fixture reproduction.**
* Inputs: game rules (RPS*, KP3, KP13), tabular blueprints (ε ∈ {1, 0.3, 0.03}, fixed seeds).
* Outputs:
  * V_R*, V_P*, V*;
  * E for every method in `c5_safe` 4 and `c5_proc` A–E;
  * the ledger terms.
* Invariants:
  * the ledger closes to 1e‑12;
  * exact multi-valued ≤ blueprint;
  * own portfolio ≤ fixed continuation.
* Oracle: an independent LP or best response, not shared code.
* Acceptance: reproduce F52–F67 and F68–F80 within 1e‑9 (LP) or as stated.
* Work counters: none required.
* Failure: any sign flip in a ledger term.

**S9b — procedural tabular CFR+/PDCFR+ parity.**
* Inputs: S9a games; the augmented-game construction of §1a.
* Output: per checkpoint, R − V_R* for average and current iterates; reconstructed E.
* Invariants:
  * k is never in the rival's infoset key;
  * frontier types include the private state;
  * the average strategy reconstructs by §2a.
* Oracle: the S9a LP.
* Acceptance: PDCFR+ average R − V_R* ≤ 1e‑4 within 1000 iterations on F68 instances.
* Counters: history visits, regret rows, continuation evaluations.
* Failure: reconstructed E ≠ the mixture value (F71).

**S9c — realizable portfolios and incremental generation.**
* Inputs: S9b + both oracles; the error-decomposition schedule; warm start = carry.
* Output: the incumbent sequence; candidates; witnesses and plans; rule (B) acceptances.
* Invariants:
  * the incumbent is never worse (rule B);
  * deployed behaviour equals the realization-weighted mixture;
  * zero-reach completion is recorded.
* Oracle: an exact best response per candidate.
* Acceptance: F74–F77.
* Counters: rounds, certificate passes, oracle passes.
* Failure: an accepted candidate worse than the incumbent.

**S9d — frozen native NNUE blueprint improvement with exact opponent oracles.**
* Inputs:
  * the certified 128/32 and weaker checkpoints (KP3, KP13);
  * policy head = blueprint member;
  * **exact** continuation oracles;
  * **no** reductions;
  * no new heads;
  * PDCFR+ unchanged.
* Output: relative improvement (E_bp − E_inc)/(E_bp − E_full) with a positive denominator (§9, item 7); per row.
* Invariants: as S9c; the H1 configuration stays as the negative control S9.1 (**not rerun**).
* Oracle: exact best response.
* Acceptance: the strict-improvement fraction > 0, and no accepted worsening.
* Counters: all of §6a, plus NNUE inferences.
* Failure: zero improvements with zero accepted worsening means "safe but useless": report it as a negative result.

**S9e — selective witness generation, envelope refinement, re-search.**
* Inputs: S9d + envelopes for unchanged regions; the argmax-plan rule; pricing-triggered deepening.
* Output: the same, plus expansions and re-searches.
* Invariants:
  * U ≥ E on every certificate (checked against the exact oracle);
  * no reuse across policy versions (#115).
* Oracle: exact best response.
* Acceptance: the S9d improvement retained at lower certificate work.
* Failure: any U < E.

**S9f — matched-cost comparisons.**
* Inputs: S9c–S9e vs full-depth PDCFR+ and the H1 configuration, at matched strategic and certificate work.
* Output: work to reach 25%, 50% and 90% of the full-depth gain.
* Oracle: exact.
* Acceptance: preregistered in `c5-safe-blueprint-improvement.md` §6.

**Discipline.** The first native experiment (S9d) isolates strategic correctness and actual improvement. It does not
combine with approximate opponents, new heads, information-driven reductions or new optimizers.

## 9. Audit of `e06d741`

| # | Claim | Verdict and correction |
|---|---|---|
| 1 | one-player replacements commute | **holds for fixed replacements**; *adaptive* generators need not commute, since a proposal for one player can depend on the other's current strategy (ranges, witnesses). Corrected in §1.5 / §3b of the earlier note |
| 2 | exact optimization over a portfolio containing the blueprint is safe | **holds only at the exact optimum.** Intermediate CG and CFR iterates can be worse: E, C: 2–6 of 16–48 candidates were worse than the blueprint. Hence acceptance |
| 3 | portfolio choices preserve information structure | **holds by construction (§1a)**; requires k ∉ rival keys and types that include the private state (erratum) |
| 4 | witness lower bounds | **require feasible original-game rival strategies** (§5a); relaxed regional plans are not witnesses |
| 5 | L(candidate) against lower bounds on the restricted optimum | **distinct** (§3a) |
| 6 | approximate envelopes and non-increasing actual exploitability | **only via U(cand) ≤ L(inc)**, with L from a feasible witness |
| 7 | relative improvement | sign corrected: **(E_bp − E_search)/(E_bp − E_full)**. Report only when E_bp − E_full > 10·(numerical tolerance + certificate looseness); otherwise report absolute Δ |
| 8 | novelty | narrowed: two-sided (upper/lower) acceptance is branch-and-bound practice; double oracle, column generation and XDO are established. Ours is the integration (§4a) |
| 9 | Maxmargin merged | **reverted**: Maxmargin remains S9.4 as a *diagnostic control*, reported separately from Reach-Maxmargin, because its degeneracy is a finding |
| 10 | H1 explanation | **plausible mechanism, not a demonstrated causal repair** of the native implementation. S9d tests it |

## 10. Fixtures (F68–F80)

| ID | Fixture |
|---|---|
| F68 | augmented game: the rival infoset key excludes k; the searcher key excludes j; perfect recall assertion |
| F69 | parity: PDCFR+ average R − V_R* ≤ 1e‑4 at 1000 iterations (RPS*, KP3) or 100 iterations (KP13, single witness) |
| F70 | ledger identity closes to 1e‑12; with witnesses {bp} (KP13 s=0 strong), missing gap > 0.1 while the restricted error < 1e‑9 |
| F71 | mixtures: realization weighting equals the mixture value (≤ 1e‑12) on 20 rivals; naive counterexample 0.75 against 0.50 |
| F72 | zero-reach completion: value invariant under any completion; the completion is recorded |
| F73 | frontier types contain the private state (regression for the erratum) |
| F74 | inexact constraint generation: U − LB → 0; witnesses stabilize |
| F75 | warm starts: carry ≈ cold ≈ reset averages; reconstruction for CFR+ is not exact |
| F76 | schedules: error decomposition ≥ 95% of the fixed-continuation gain at matched work; solve-then-generate and on-stall < 60% on Leduc |
| F77 | rule (B): no accepted candidate is worse than the incumbent |
| F78 | pricing: double-oracle termination gives E = V* (KP13); reduced costs ≥ 0 |
| F79 | static relevance counterexample (AB): static 0.9; pricing 0 |
| F80 | Leduc both-player generation ≥ 90% of the full-depth gain at 6M units; static on-path rule < pricing |

## 11. Status

| Result | Label |
|---|---|
| Augmented-game construction; information preservation; procedural recursion | T, E |
| Parity of PDCFR+ and R-PDCFR+ with the LP; CFR+ current-iterate failures | E |
| Additive error ledger; augmented regret ≠ full-game bound | T, E |
| Realization-weighted mixture theorem; naive counterexample; nested flattening | T, E |
| Inexact constraint-generation convergence | T |
| Warm starts: carry is sound (carried state); CFR+ reconstruction inexact | T, E |
| Error-decomposition schedule | R, E |
| Searcher pricing; double-oracle optimality | T [P in substance], E |
| Two-sided relevance-fair convergence (portfolio level) | T |
| Physical expansion with nested oracles | J (R′) |
| Selectivity gain beyond the AB fixture | not yet demonstrated |
| Exact continuation oracle as the remaining bottleneck | stated (§6b) |
| Native neural blueprint improvement | untested (S9d) |
