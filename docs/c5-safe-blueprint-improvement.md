<!-- SPDX-License-Identifier: BSL-1.0 -->
# Safe blueprint improvement: the literature, multi-valued frontiers and one aligned search algorithm

> **Audit and erratum** (`docs/c5-procedural-frontier.md` §9 and §1a):
> * **Frontier types and counts.** Frontier types omitted the private state when the rival had not yet acted, which
>   merged Kuhn's rival cards. Fixed; exact and constraint-generation optima are unchanged.
>   * Constraint generation now needs 2–6 rounds (Kuhn 2–3).
>   * Kuhn witness counts are 3–11 (KP3) and 13–45 (KP13).
>   * The bias-portfolio rows changed.
> * **Commutation** holds for *fixed* one-player replacements, not for adaptive generators.
> * **Safety** of the portfolio optimum holds at the *exact* optimum only. Intermediate iterates can be worse.
> * **Relative improvement** is (E_bp − E_search)/(E_bp − E_full), with a separated positive denominator.
> * **Novelty** is narrowed: double oracle, column generation, XDO and two-sided acceptance are established.
> * **Maxmargin** stays as a separate diagnostic control (S9.4).
> * **H1:** these fixtures give a plausible mechanism, not a demonstrated repair.

This note is on #95. It continues from `0bdabc4`.

**Coordination.**
* C6 (ChatGPT): frontier transport and repair.
* #115 (Claude Code): native implementation.
* #112: matched-cost harness and the H1 results.

**Labels.**
* **[P]** published result. **[O]** our extension.
* T theorem, C conditional, J conjecture, E executed check, R recommendation.

**Executables** (all exact, under 15 s):
* `research/c_series/c5/c5_efg.py`: sequence-form engine for RPS+, RPS*, Kuhn with n cards, Leduc, with exact best responses and LPs.
* `c5_safe.py` → `c5_safe_out.txt`: Tracks 1–3.
* `c5_audit2.py` → `c5_audit2_out.txt`: Track 4.

**Discipline.**
* The negative H1 results stand as recorded on #112.
* Nothing here reruns H1 or claims to repair the native runs.
* The LD6 supervision recipe stays frozen.

## 0. Answer in one page

**The H1 failure has a published name and a published cure.**
* *Diagnosis.* Depth-limited search with **single-valued** leaves solves the wrong game. The rival's continuation is frozen, so the searcher's prefix best-responds to it and becomes exploitable. [P] Brown, Sandholm, Amos 2018, §2.
* *Reproduction in exact small games* (`c5_safe` part 4, mean ΔNC against the blueprint):

  | Blueprint | Single-valued, frozen continuation (S9.2) | Exact-equilibrium continuation, single-valued (the "exact-payoff frontier control") |
  |---|---|---|
  | strong KP3 | +0.419 | +0.414 |
  | strong KP13 | +0.161 | +0.136 |
  | strong Leduc | +0.623 | +1.077 |

  * Every strong single-valued candidate (18/18) is worse than its blueprint.
  * This matches H1 qualitatively: the stronger the blueprint, the more search destroys it.
  * Exact equilibrium leaf values do not help, because they are still single-valued.
* *Cure.* Let the rival **choose among continuation plans** at the frontier, a multi-valued frontier ([P] 2018, Appendix C). Then the searcher's prefix minimizes the rival's true best-response value given its own continuation.
  * With the full plan set, or with constraint generation (§3), **no candidate is ever worse than the blueprint**: the blueprint is feasible.
  * Every blueprint and game improves: strong Leduc −0.060, KP13 −0.014, KP3 −0.023.
  * Constraint generation reaches the exact optimum in 2–6 iterations (erratum: 2–7 before the type fix), with 72–95 witness plans in Leduc.

**Fixed own continuations stagnate; a portfolio fixes most of it.**
* With the searcher's continuation fixed, improvement stops at the prefix optimum. Strong Leduc reaches only 26% of the full-depth gain.
* Pluribus-style own continuations recover **92%** of the full-depth gain (strong Leduc −0.210 against −0.227), while remaining *safe*:
  * the searcher mixes over {blueprint, three biased variants} per own type;
  * the rival's continuation stays exact.

  ([P] Pluribus supplement; our addition is the exact rival, [O].)

**Above the search root, Brown's gadgets are needed, and our interfaces supply their inputs exactly.**
* The Resolve alternative payoffs are exactly our opponent-typed best-response interfaces at the current entry weights.
* Maxmargin degenerates in every Kuhn instance (164/164): the minimum margin is pinned at 0 by unimprovable roots.
* **The absolute trunk constraint allocates "gifts" jointly and exactly** [O]. It gives 1.3–1.8× the improvement of the best per-root method, and up to 5× that of Resolve's arbitrary selection, and it is never unsafe.
* The unsplit-gift shortcut is unsafe (2/300), as Brown & Sandholm warn.

**Two-player composition is free.**
* NashConv = BR₁(σ₀) + BR₀(σ₁). Each term depends on one player's strategy only.
* So independently safe one-player improvements **commute and add**. Alternating and simultaneous replacement give the same exploitability [O; elementary].

**Answer to the central question — yes, as a specification (§5), with the following status.**

| Component | Status |
|---|---|
| Objective: minimize the rival's best response through a trunk with multi-valued frontier interfaces | **T, E** |
| Frontier representation: L ≤ B ≤ U, i.e. witnesses, exact interface, envelopes | **T, E** |
| Acceptance: the absolute transaction certificate | **T, E** |
| Alignment: objective and certificate are the same functional, evaluated with L and with U | **T** |
| Relevance-driven convergence that avoids irrelevant regions | **J** |
| Improving a strong *neural* blueprint in the native engine | **untested**; S9 is preregistered for that |

**Our contribution is the integration** (narrowed by audit; double oracle, column generation, XDO and two-sided bounds are established):
1. The absolute compositional certificate with exact joint gift allocation, replacing per-root safety constraints.
2. Range-indexed sublinear interfaces as the single object behind Resolve caps, multi-valued leaves (lower side) and certificates (upper side).
3. Exact-rival plus own-portfolio search as a *safe* version of Pluribus's leaf model.
4. The anytime rule U(candidate) ≤ L(incumbent) for genuine improvement.
5. Depth-first constraint generation with transaction acceptance.

Everything else here is published.

## 1. Literature audit (Track 1)

The sources were read from the arXiv and author PDFs:
* Burch et al. 2014 (arXiv 1303.4441);
* Brown & Sandholm 2017 (arXiv 1705.02955);
* Brown, Sandholm, Amos 2018 (arXiv 1805.08195);
* Moravčík et al. 2017 (arXiv 1701.01724);
* Brown et al. 2020 (arXiv 2007.13544);
* the Libratus Science paper (2018) and the Pluribus supplement (2019).

Theorem numbers follow those versions.

### 1.1 Result table

**Burch, Johanson, Bowling 2014 (CFR-D, safe re-solving)**

* **Thm 1 (safe re-solving):** if the opponent's counterfactual best-response (CBR) value at every root infoset of S does not increase, the opponent's CBR utility does not increase.

  | Field | Value |
  |---|---|
  | Assumptions | perfect recall; a subgame closed under all players' augmented infosets (Def. 1) |
  | Protects | the re-solved player's strategy |
  | Guarantee | non-increase of that player's exploitability |
  | Exact solve | the condition must hold exactly |
  | Approximate values | not covered (Thm 3 covers solve error) |
  | Zero reach | CBR needed where π_p(I) = 0; post-processing |
  | Nested / simultaneous | single subgame; repeated application by induction |
  | Full-depth continuation | yes (subgame to the end) |
  | Cost | gadget = subgame + one choice per root |

* **Thm 3:** the exploitability increase is at most (\|I^R\|−1)ε_S + ε_R.

  | Field | Value |
  |---|---|
  | Assumptions | re-solve strategy ε_R-exploitable in the gadget; root regret ≤ ε_S |
  | Protects | one player; both if both are re-solved (count both root sets) |
  | Guarantee | bounded deterioration |
  | Exact solve | no; it is approximate |
  | Approximate values | values assumed exact |
  | Zero reach | as Thm 1 |
  | Nested / simultaneous | both players: same form |
  | Full-depth continuation | yes |
  | Cost | — |

* **Thm 2 (CFR-D):** R_p^T ≤ Δ\|I_TR\|√(AT) + T·N_S·ε_S.

  | Field | Value |
  |---|---|
  | Assumptions | subgames solved to regret ε_S each iteration |
  | Protects | the profile (offline solving) |
  | Guarantee | convergence |
  | Exact solve | no |
  | Approximate values | subgame regret enters additively |
  | Zero reach | — |
  | Nested / simultaneous | — |
  | Full-depth continuation | yes |
  | Cost | memory O(√S); O(1/ε⁴) work with CFR subgames |

**Brown & Sandholm 2017 (safe and nested subgame solving)**

* **Resolve (§4.2):** gadget with alternative payoff CBV^{σ₂}(I₁).

  | Field | Value |
  |---|---|
  | Assumptions | blueprint CBVs exact |
  | Protects | P2 (the re-solver) only |
  | Guarantee | non-increase; no improvement guarantee (equilibrium selection is arbitrary) |
  | Exact solve | yes, for the guarantee |
  | Approximate values | loses safety |
  | Zero reach | the constraint is vacuous at zero weight |
  | Nested / simultaneous | disjoint subgames |
  | Full-depth continuation | yes |
  | Cost | gadget solve |

* **Maxmargin (§4.2, App. A–B):** max_{σ₂^S} min_{I₁} M(I₁), with M = CBV^{σ₂} − CBV^{σ₂^S} (Eq. 2).

  | Field | Value |
  |---|---|
  | Assumptions | as Resolve |
  | Protects | P2 |
  | Guarantee | non-increase; **strict** decrease if every BR reaches S through a positive-margin infoset |
  | Exact solve | yes |
  | Approximate values | see Thm 2 |
  | Zero reach | normalized margin undefined; handled by gifts / induction |
  | Nested / simultaneous | disjoint subgames |
  | Full-depth continuation | yes |
  | Cost | LP or CFR on the gadget (App. B) |

* **Thm 1 (Reach-Maxmargin):** if π₁^{BR(σ₂′)}(I₁) > 0 for some root I₁, then exp(σ₂′) ≤ exp(σ₂^{−S}) − Σ_{h∈I₁}π_{−1}^{σ₂}(h)·M_r(I₁), with M_r = M + lower-bound gifts (Eq. 1).

  | Field | Value |
  |---|---|
  | Assumptions | disjoint subgames; *lower-bound* gifts (terminal alternatives only); the proof assumes M_r ≥ 0 |
  | Protects | P2 |
  | Guarantee | **improvement proportional to the margin at a reached infoset** |
  | Exact solve | yes |
  | Approximate values | — |
  | Zero reach | handled in the induction |
  | Nested / simultaneous | several disjoint subgames at once (gifts must be **split**) |
  | Full-depth continuation | yes |
  | Cost | as Maxmargin |

* **Thm 2 (estimates):** exp ≤ exp(σ₂*) + 2Δ.

  | Field | Value |
  |---|---|
  | Assumptions | no private actions; σ₂* differs from the blueprint only in the subgames; Δ = max \|CBV^{σ₂*} − CBV^{σ₂}\| (estimate error) |
  | Protects | P2 |
  | Guarantee | bounded deterioration relative to the *best* replacement |
  | Exact solve | yes |
  | Approximate values | **this is the approximate-value theorem** |
  | Zero reach | — |
  | Nested / simultaneous | disjoint subgames; extends to Reach |
  | Full-depth continuation | yes |
  | Cost | — |

* **Thm 3 (distributional):** CFR on the gadget with random alternative payoffs gives an equilibrium of the distributional gadget.

  | Field | Value |
  |---|---|
  | Assumptions | X_I distributed; P1 observes it |
  | Protects | P2 |
  | Guarantee | solution concept only, no exploitability bound |
  | Exact solve | — |
  | Approximate values | heuristic s from estimate gaps |
  | Zero reach | — |
  | Nested / simultaneous | — |
  | Full-depth continuation | yes |
  | Cost | Hedge gadget |

* **Nested (§7)**
  * The *inexpensive* variant solves after the off-tree action, with estimates. This only gives the estimate guarantee.
  * The *expensive* variant re-solves from the parent with the action added.
  * No separate theorem; it inherits Thm 2.

**Libratus (Science 2018)**
* The blueprint is used in rounds 1–2. Libratus solves from round 3, to the end of the game, with nested safe solving for every off-tree bet.
* Alternative payoffs are blueprint estimates raised by the cost of earlier mistakes (gifts).
* The paper cites the 2Δ guarantee.
* Protects Libratus's own strategy; guarantee type as Thm 2.

**Brown, Sandholm, Amos 2018 (depth-limited)**
* **Prop. 1:** sufficient information is v^{⟨σ₁*,BR(σ₁*)⟩}₂(I) at the root P2 infosets plus v^{⟨σ₁*,σ₂⟩}₁(h) for every pure P2 σ₂ and leaf h.

  | Field | Value |
  |---|---|
  | Assumptions | **the searcher P1 plays σ₁* (an equilibrium) beyond the depth limit** |
  | Protects | P1's depth-limited strategy |
  | Guarantee | the solution is part of a Nash equilibrium (App. C, with *all* pure P2 continuations) |
  | Exact solve | yes |
  | Approximate values | σ̂₁* is in practice a blueprint, so there is no guarantee |
  | Zero reach | an "alt" action at root P2 nodes (App. C) for non-root subgames |
  | Nested / simultaneous | nested unsafe (Modicum) |
  | Full-depth continuation | **no**: depth-limited |
  | Cost | one value query per leaf × plan; ≤ 10 plans in practice; 4-core CPU, 16 GB |

* **Generation.**
  * *Bias:* blueprint, then fold / call / raise biased ×10.
  * *Self-generative:* iterated best responses, weakened.
  * Heuristic: no theorem with fewer than all pure plans.

**Pluribus (Science 2019, supplement)**
* **Both** the searcher and the opponents choose among 4 continuations: blueprint plus ×5 biases.
* Search is **unsafe**, re-solved from the start of the round; the **final iterate** is played.
* Multiplayer; "sound in theory" only for two-player zero-sum with safe use.
* Protects: none.
* Guarantee: none stated.
* Approximate values: compressed sampled continuations.
* Nested: re-solves from the round start, with the searcher's own past actions frozen.
* Full-depth continuation: no.
* Cost: four continuation strategies × 1 sampled action per abstract infoset.

**DeepStack (2017)**
* **Thm 1 / Thm 2 (continual re-solving):** exploitability ≤ k₁ + k₂/√T for one re-solve; after d re-solves ≤ (d+1)k/√T + (2d+1)jE.

  | Field | Value |
  |---|---|
  | Assumptions | value-function error E at the depth limit; T CFR iterations |
  | Protects | DeepStack's strategy |
  | Guarantee | bounded deterioration, **linear in d** |
  | Exact solve | no |
  | Approximate values | **error enters linearly** |
  | Zero reach | carried opponent CFV vector (upper bounds) |
  | Nested / simultaneous | **continual** along the trajectory |
  | Full-depth continuation | no (value network) |
  | Cost | ranges → CFV network; one re-solve per action |

* **Lemma 7:** replacing the subtree strategy under constraints w_I = max_a BV_{I·a} does not increase exploitability. This lets the carried values use the best action, not the observed one.

**ReBeL (2020)**
* **Thm 1:** infostate values equal V(β) plus a supergradient of the extended V.

  | Field | Value |
  |---|---|
  | Assumptions | 2p0s; public belief states (PBS); policies common knowledge |
  | Protects | — (a structural result) |
  | Guarantee | — |
  | Exact solve | — |
  | Approximate values | — |
  | Zero reach | — |
  | Nested / simultaneous | — |
  | Full-depth continuation | — |
  | Cost | — |

* **Thm 2:** training gives value error √(C/T) for reachable PBS.

  | Field | Value |
  |---|---|
  | Assumptions | idealized approximator; exploration ε |
  | Protects | the profile |
  | Guarantee | convergence |
  | Exact solve | no |
  | Approximate values | assumed accurate |
  | Zero reach | exploration |
  | Nested / simultaneous | recursive subgames |
  | Full-depth continuation | no |
  | Cost | CFR-D per subgame |

* **Thm 3 (test-time search):** a (δC₁ + δC₂/√T)-Nash equilibrium when playing a **random iteration**.

  | Field | Value |
  |---|---|
  | Assumptions | value-network error δ; no exploration at test time; beliefs passed from that iteration |
  | Protects | the deployed policy *in expectation* |
  | Guarantee | bounded |
  | Exact solve | no |
  | Approximate values | linear in δ |
  | Zero reach | — |
  | Nested / simultaneous | continual |
  | Full-depth continuation | no |
  | Cost | CFR-AVG is unproven for depth-limited search (open) |

**Notes on the sources.**
* In Brown & Sandholm 2017 Thm 1, the statement's bound and the proof's concluding factor (½, with ε = M_r(I₁*)) are not reconciled in the text we read.
* The same proof assumes M_r ≥ 0, which the statement omits.
* We rely only on the safety direction.

### 1.2 What the table establishes

1. **Every published safety guarantee protects one player's strategy**, measured by that player's exploitability.
   * None protects a *profile*.
   * In two-player zero-sum play this is no loss: NashConv separates (§3b).
2. **Improvement is guaranteed in only two cases.**
   * Maxmargin and Reach-Maxmargin: conditionally, at infosets the best response actually reaches.
   * Depth-limited solving with an equilibrium continuation (Prop. 1).
   * All other guarantees are non-increase or bounded deterioration.
3. **Every safe-resolving guarantee assumes a continuation to the end of the game, or an equilibrium continuation.**
   * Depth-limited safety exists only in two forms: Prop. 1 with σ₁*, or DeepStack and ReBeL with value-error terms.
   * A *fixed, non-equilibrium* own continuation (the blueprint) is not covered by any published theorem. §3 covers it [O].
4. **Approximate values enter linearly** (2Δ, (2d+1)jE, δC₁) and destroy strict safety. Our certificates replace this with **post-hoc verification** [O].

### 1.3 Safe Resolve, reconstructed (1a)

**The gadget** ([P] Burch et al. 2014, "re-solving gadget"; Brown & Sandholm 2017, §4.2).
1. For each root history r, chance moves to a new opponent node r̃ with probability π_{−o}^σ(r)/k, where k = Σ_r π_{−o}^σ(r).
2. At r̃ the opponent chooses **T** (terminate, receiving k·v_o^R(I(r))/Σ_{h∈I(r)}π_{−o}^σ(h)) or **F** (follow into the subgame, whose utilities are scaled by k).
3. The searcher re-solves. The opponent's gadget strategy is discarded.

| Question | Answer |
|---|---|
| Which values? | The **opponent's counterfactual best-response values** against the incumbent's strategy: v_o^{⟨σ_s, CBR(σ_s)⟩}(I) = CBV. These are **not** on-policy CFVs; the opponent's own policy never enters. |
| Entry chance? | Proportional to π_{−o}: chance × *searcher* reach. The opponent's own reach is excluded. |
| Ranges | The **searcher's** range enters through the chance weights. The **opponent's** range does not enter: the T/F choice reconstructs it (DeepStack's remark). |
| Normalization | A positive rescaling by k leaves every constraint unchanged. In unnormalized form the constraint is **q_σ(y) ≤ q_σ^{inc}**, where q_σ is the opponent's counterfactual value of the root sequence (our LP rows). Normalization matters only for **Maxmargin's objective** (min of per-infoset normalized margins) and is undefined at zero searcher reach, where the unnormalized constraint is vacuous and correctly so. |
| Why terminate/enter preserves incentives | Thm 1 (Burch): induction over the opponent's infosets. If no root CBV rises, no ancestor's max rises. |
| Approximate gadget solving | Thm 3 (Burch): (\|I^R\| − 1)ε_S + ε_R. |

**Relation to our interfaces — T, E [O].**
* For the opponent o and root type J of region K, Resolve's alternative payoff (unnormalized) is exactly our **o-typed best-response interface**, evaluated at the **current** entry weights:

  cap_J = B^o_{K,J}(w_K^{inc}).

* The entry weights are counterfactual (chance × searcher reach), the same as the gadget's chance weights.
* So the gadget needs nothing beyond the interface contract of `c5-search-transactions.md` §1a:
  * **exact** interfaces (provenance *exact*), available from the last trunk pass, reproduce Resolve exactly, without another full traversal;
  * **envelopes** (provenance *envelope*, Û ≥ B) give a **relaxed Resolve**: the opponent's best response can rise by at most T(Û) − T(B) (Theorem 2 of the transactions note). Global acceptance then decides.
* *E:* `c5_safe` part 2 builds every gadget from the incumbent's q-vector (one best-response pass) and the region's own nodes.

### 1.4 Maxmargin, Reach-Maxmargin and joint gifts (1b)

**Exact programs** (the searcher's variables y_K in region K; q_σ(y) linear through the dual variables z).

| Method | Program |
|---|---|
| **Resolve** | find y with q_σ(y) ≤ cap_σ for all roots σ (feasibility; selection arbitrary) |
| **Maxmargin** | max t subject to q_σ(y) ≤ cap_σ − t·π_{−o}(σ) |
| **Reach-Maxmargin** | the same, with cap_σ + Σ_{ancestors} ⌊g⌋. The gift ⌊g(I′,a′)⌋ = max_{a∈A_z(I′)∪{a′}} CBV(I′,a) − CBV(I′,a′) uses **terminal** alternatives only, and is split across chance branches |
| **Joint (absolute) [O]** | min_y T_o(y): the opponent's full best-response max–sum through the trunk, other regions held at their interfaces |

**Joint gift allocation — T [O].**
1. The safe set of a region change is {y : T_o(y) ≤ T_o(y^{inc})}. For fixed other regions, T_o is exactly the opponent's best-response value, so this is the **largest** set of region changes that does not increase the searcher's exploitability.
2. Resolve's constraints imply membership. Reach-Maxmargin's do too, given correctly split gifts.
3. The reverse fails: the joint set can raise a root's value up to its trunk slack. This is the gift, *computed jointly*: shared ancestors, chance splits, and siblings that change at the same time are all accounted for exactly.
4. min T_o over this set is an LP (T_o is convex piecewise linear in y), and it is the best region-restricted improvement.

**Relations.**
* Brown's gifts are the opponent's **upward margins** at its ancestors (trunk slack).
* "Joint region budgets" are the single constraint T_o ≤ target.
* The parent max–sum pass evaluates it.

**E** (`c5_safe` parts 2–3; searcher P1, regions after P0's first action).

Mean ΔE over 20 seeds, worst case in brackets:

| Game / blueprint | Unsafe | Resolve | Maxmargin | best point inside Resolve | **joint** |
|---|---|---|---|---|---|
| KP3 moderate, both regions | −0.033 [**+0.072**] | −0.031 | −0.088 | −0.108 | **−0.156** |
| KP3 strong, both regions | **+0.109** [+0.157] | −0.001 | −0.007 | −0.011 | **−0.014** |
| KP13 moderate, both regions | −0.070 | −0.113 | −0.092 | −0.113 | **−0.157** |
| KP13 strong, both regions | **+0.057** [+0.116] | −0.007 | −0.006 | −0.010 | **−0.012** |

* **Unsafe re-solving worsens strong blueprints**: Brown's warning, reproduced.
* **Maxmargin's optimum is t\* = 0 in every instance (164/164).** Some root types cannot be improved: their value is fixed by the region (for example the strongest card). That pins the minimum margin, and Maxmargin reduces to Resolve with an LP-vertex selection.
* Gift splitting, on 300 random games where the alternative is terminal and two regions follow a chance split:

  | Method | Safety violations | Mean ΔE |
  |---|---|---|
  | split | 0 | −0.048 |
  | unsplit (each branch receives the whole gift) | **2/300** | −0.051 |
  | joint | 0 | **−0.061** |

**When maximizing the minimum margin helps and when it is too conservative (T + E).**
* *Helps:*
  * every root type is improvable and lies on the opponent's best-response support;
  * values are **estimates**, so the margin buys robustness. This is the mechanism behind Thm 2's 2Δ.
* *Too conservative:*
  * one unimprovable root pins t\* = 0;
  * roots off the best-response plan count as much as roots on it;
  * the min-normalization ignores mass.
* A positive local margin reduces exploitability only by its reach-weighted value at infosets that the *new* best response reaches (Thm 1's hypothesis). It never reduces it by the margin itself.

### 1.5 Nested and continual solving, and both players changing (1c)

| Scheme | What is re-solved | Safety of the sequence |
|---|---|---|
| one-shot root search | the searcher's strategy below the root | one application of the gadget |
| nested replacement (Libratus) | a new subgame after every off-tree action | by induction, **if each gadget uses the current incumbent's CBVs**; with blueprint estimates, 2Δ per step |
| continual re-solving (DeepStack) | every own decision | carried opponent CFV vector (Lemma 7); (2d+1)jE accumulates |
| simultaneous prefix and continuation (ours, X1) | any set of regions | one absolute certificate; no induction needed |
| complete-profile transaction (ours) | both players | sum of two one-player certificates |

**E** (`c5_safe` part 6, Leduc, nested two-step re-solving).
* With caps from the **current** incumbent, the second step never undoes the first (0/8).
* With **stale** blueprint caps, it does in 1/8 instances. It remains safe relative to the blueprint (0/8), but **not relative to the incumbent**.

**Is a sequence of individually safe one-player replacements sufficient for two-player self-play? — T [O].**
* Yes, provided each is safe relative to *that player's current incumbent*.
* NashConv is a sum of per-player terms, each a function of one player's strategy (§3b).
* The *proposals* may use the other player's strategy, for example as ranges. The *certificates* never need it.

## 2. Multi-valued frontiers (Track 2)

### 2.1 RPS+ against RPS* (2a, E)

| | RPS+ (Brown et al. 2018, §2) | RPS* (Negamix `perturbed`, `games/matrix.hpp`) |
|---|---|---|
| P0 payoff matrix (rows R, P, S) | [[0, −1, 2], [1, 0, −2], [−2, 2, 0]] | ([[0, −3, 3], [3, 0, −1], [−3, 1, 0]] + 3)/6 |
| Structure | antisymmetric; P0's move hidden, then P1 moves | same |
| Equilibrium | (0.4, 0.4, 0.2), value 0 | **(1/7, 3/7, 3/7)**, value ½ ([0,1] units) |
| Single-valued leaves (equilibrium continuation) | all 0: every mixture "solves" | all ½: every mixture "solves" |
| Exploitability of the LP vertex (pure R) | 1.0 | 0.5 |
| Multi-valued (3 pure continuations) | exact equilibrium, exploitability 6e‑17 | exact, 0 |
| Constraint generation from {uniform} | 2 additions; exploitability 1 → 0.8 → 0 | 2 additions; **0.167 → 0.179 → 0** (not monotone) |

* **Why exact equilibrium leaf values fail.**
  * At equilibrium the rival is indifferent, so every leaf carries the same value. The leaf game then has no information about *how the rival would respond* to a deviation.
  * The rival's continuation is a function of the prefix, and a single-valued leaf freezes it.
* **The two games are not identical.** The matrix, the equilibrium and the units differ. The *mechanism* is the same, because both are antisymmetric hidden-move games.

### 2.2 Continuation strategies against our interfaces (2b)

Fix a frontier region K, a rival type J and entry weights w. Let q_τ^c be the vector of rival payoffs of plan τ against the defender's continuation c.

| Object | Definition | Role |
|---|---|---|
| fixed defender continuation c | a behavioural policy below the frontier | defines the exact interface B_c(w) = max_τ ⟨w, q_τ^c⟩ |
| defender continuation being optimized | c variable | the leaf becomes a bilinear game; it stays tractable when c is a convex combination of portfolio plans (own portfolio, below) |
| restricted rival strategy class T | a set of plans | **L_T(w) = max_{τ∈T} ⟨w, q_τ^c⟩ ≤ B_c(w)**: Brown's multi-valued leaf |
| restricted set of payoff vectors | {q_τ^c} | valid only for the c it was computed against |
| equilibrium value over public beliefs | V(β) (ReBeL, DeepStack) | equals B_{c*} at the evaluation point (ReBeL Thm 1), and only for an **equilibrium** continuation c* |
| certified envelope | U(w) ≥ B_c(w) | `c5-search-transactions.md` |

**Theorem (two-sided frontier) — T, E [O].**
1. With c fixed, L_T(w) ≤ B_c(w) ≤ U(w) for every w and every T.
2. Brown's depth-limited solve with plan set T minimizes the trunk with leaves L_T. Its optimal value is a **lower bound** on the rival's best-response value of the searcher's resulting strategy.
3. The trunk with leaves U is an **upper bound** on that value.
4. If T is closed under the rival's best response to the solution, then L = B at the solution, and the solve is exact.
5. Brown's Prop. 1 is the special case c = σ*. *E:* "exact_eq" equals full depth in every game (part 4).

**Validity of stored payoff vectors — T, E.**
* If c changes to c′, every plan τ remains *feasible*, but its vector q_τ^c is invalid. L can then exceed B_{c′}.
* *Repair:* re-evaluate q_τ^{c′} for each stored τ, at one evaluation pass per plan over K.
* *Reuse after a range change:* q_τ^c is per-history and w enters linearly, so stored vectors stay valid lower-bound witnesses at **any** new entry weights.

### 2.3 Constraint generation (2c)

**Algorithm (depth-first double oracle).**
1. T_J ← {witness plans} (the blueprint continuation by default).
2. Solve the restricted prefix problem: x_k = argmin_x T_L(x).
3. Compute the rival's exact best response to x_k ∘ c (or the upper envelope).
4. Add each type's best-response plan that is not yet in T_J.
5. Stop when L_k = U(x_k).
6. Accept only by the certificate.

**Theorem (finite convergence) — T, E [O; double oracle / cutting plane].** In a finite game with c fixed:
1. L_k is non-decreasing.
2. L_k ≤ OPT_c ≤ U(x_k) at every k.
3. The algorithm terminates after at most Σ_J \|pure plans of J\| additions, with x_k optimal for c.
4. The deployed sequence U(x_k) need not be monotone (RPS*: 0.167 → 0.179). Acceptance is therefore mandatory.

**Restricted game against deployed profile.**
* Termination certifies optimality *of the prefix given c*.
* Full-game convergence additionally needs c to improve (§4.3).

**E** (part 4): the full mixed-plan optimum is reached in 2–7 iterations.

| Game | Witness plans added |
|---|---|
| KP3 | 3–6 |
| KP13 | 6–13 |
| Leduc | 72–95 |

For comparison, Leduc has astronomically many pure continuation plans.

**Is the restricted solution a useful lower bound?**
* Yes. L_k is a lower bound on what any searcher prefix (with c) can achieve, so U(x_k) − L_k bounds the suboptimality of x_k.
* But L_k is **not** a lower bound on the incumbent's exploitability. That needs witnesses evaluated against the *incumbent* (§3d).

### 2.4 Neural frontier representation (2d — R)

| Representation | Supports multi-valued frontiers? | Certificate? |
|---|---|---|
| scalar or typed value head (current NNUE) | no: single-valued (RPS) | no |
| range-conditioned values (DeepStack, ReBeL) | values of the **equilibrium** continuation only; sound only with value-error terms | no |
| explicit continuation policy (**our policy head**) | yes, as the defender continuation c | gives B_c exactly once traversed |
| small portfolio of rival continuations | gives L | lower-bound witnesses |
| best-response payoff vectors q_τ | the **data** of L | valid for a fixed c |
| neural proposals for missing plans | candidate witnesses | must be checked by evaluation |
| certified upper envelopes | gives U | yes |

**Recommendation.** No new heads.
* Use the **existing policy head** as the defender continuation c.
* Its biased variants form the own portfolio.
* Generate rival witnesses **procedurally**: an exact local best response in the continuation, with nested frontier caps.
* Use the value head only as an estimate: for ordering, and as initial witness values to be verified.

A future "plan-proposal" head is optional. Its outputs are candidates, never certificates.

## 3. One aligned algorithm (Track 3)

### 3a. Optimization against certification

| Candidate objective | Generates certificate-compatible candidates? | Evidence |
|---|---|---|
| local equilibrium solving (single-valued leaves) | **no**: worsens strong blueprints | part 4: 18/18 strong candidates worse |
| maximum safety margin | safe, but degenerate when one root is unimprovable | part 2: t\* = 0 in 164/164 |
| reduction of the rival's best-response value | **yes**: the certificate's own functional | parts 2 and 4 |
| reduction of the NashConv upper bound | the same, summed over players | §3b |
| improvement under a restricted portfolio | yes, if followed by generation; L is an optimistic surrogate | part 4 |
| coordinated prefix and continuation | yes, through the own portfolio | part 4: 92% of full depth on strong Leduc |

**Recommended objective.** For searcher s:

  min over (prefix y, own-continuation mixture λ ∈ portfolio) of T_o^{L}(y, λ),

where T^L is the rival's max–sum through the trunk with leaves L_T.
* The certificate is the **same** expression with U replacing L.
* They coincide when the witnesses are complete.
* Objective and acceptance are therefore aligned by construction.

### 3b. One-player improvement first

**Separability — T [O; elementary].** NashConv(σ₀, σ₁) = BR₁(σ₀) + BR₀(σ₁), and BR_o depends on σ_s only. Hence:
1. Reducing the rival's best-response value against player s reduces NashConv by **exactly** that amount.
2. One-player improvements of different players **commute**, at the level of exploitability:
   * whether alternating or simultaneous, the result is E₀′ + E₁′;
   * this holds whatever order the optimizer trajectories take.
3. A profile certificate is the sum of two one-player certificates. No coupling term arises.

**Simultaneous transactional replacement** therefore buys nothing over alternation in *exploitability*. Its value is computational: one trunk pass serves both players. It may also differ in *proposals*, when ranges come from the co-evolving opponent.

### 3c. Three uses of the blueprint

| Notion | Recommendation |
|---|---|
| initial behavioural strategy of the local optimizer | allowed. R-PDCFR+ may start its first iterate anywhere; it matters only transiently |
| initial regrets or optimizer state | **not justified** from a neural policy. ReBeL's ×15 instantaneous-regret warm start is a heuristic. Our carried-state term (unified Thm 1.1) charges it; with nothing gained in guarantees, prefer a cold start |
| incumbent deployment | **always**: the zero-search fallback, with its certificate |
| **also:** own continuation and portfolio member | this is where the blueprint does its strategic work (part 4) |
| **also:** initial rival witnesses | the blueprint's continuation (cheap; refined by generation) |
| **also:** the zero point of the constraints | Resolve caps and the trunk target |

The blueprint enters mainly **through constraints, continuation and witnesses**, not through optimizer state.

### 3d. Anytime improvement

| Guarantee | Acceptance rule | Theorem |
|---|---|---|
| (A) the accepted *certified upper bound* never increases | U(cand) ≤ U(inc) | T (`c5-search-transactions.md` §2a) |
| (B) the *actual exploitability* never increases | **U(cand) ≤ L(inc)**, where L(inc) is the rival's value of a witness strategy against the incumbent (trunk with witness leaves) | **T [O]**: E(cand) ≤ U(cand) ≤ L(inc) ≤ E(inc) |

**E** (part 5, Leduc, 18 candidates; incumbent certified with trivial caps on half its frontier).

| Rule | Accepted | Truly worse among accepted |
|---|---|---|
| (A) | 18 | **1** |
| (B) with the blueprint's own continuation as witness | **0** (misses 17 true improvements) | 0 |
| (B) with witnesses refined by two rounds of generation | **15** | 0 |

**Closing the gap.**
* Refining the incumbent's lower bound (best-response witnesses) and the candidate's upper bound (exact interfaces) shrinks U(cand) − L(inc) towards E(cand) − E(inc).
* With exact both, rule (B) is the exact comparison.
* Both refinements are frontier work, so the §4.2 rule applies to both sides.

## 4. Audit of the transaction and convergence theorems (Track 4)

### 4.1 Information closure (4a — correction to Theorem 1 of `c5-search-transactions.md`)

**Corrected statement — T.**
* *(i) Soundness.* NC(σ′) ≤ T₀(Û) + T₁(Û) needs closure only for the **changed** player (well-definedness).
* *(ii) Equality*, with tight envelopes, also needs closure for each **best responder**, or shared plan variables. Without it, independent regional maximization is an **information relaxation**: the best responder conditions on the region.
* *(iii)* Public-state hierarchies satisfy both conditions.

*E* (`c5_audit2` 4a):
* with private-chance regions, per-region best responses are strictly loose in 439/500 cases (mean gap 0.151; matching pennies: 1.0 against 0.5);
* a **shared sequence-form variable** for the cut infoset (one LP over the best responder's shared sequences, policy regions unmerged) recovers the exact value in 500/500.

### 4.2 Selective sufficiency (4b — withdrawn and replaced)

**Withdrawn.** "Expanding every region with looseness above its margin gives exact certification" (§2b of the transactions note) is false.
* *E:* not exact in 76/400 random trunks.
* *Witnesses:*
  * *ties:* T = 1 versus exact 0.5;
  * *late relevance:* after tightening A, region C becomes the argmax with T = 0.8 versus exact 0.7.
* Margins move **jointly**.
* The earlier priority s·λ also multiplied an already mass-weighted gap by mass a second time. Use λ alone.

**Theorem (iterative argmax-plan rule) — T, E.**
1. Let p be any maximizing plan of T(Û). If every region on p is exact, then T(Û) = T(B).
   *Proof:* T(B) ≥ Σ_p B = Σ_p Û = T(Û) ≥ T(B).
2. *Algorithm:* repeat { pick a Û-argmax plan; expand its loose regions }.
   * It terminates after at most #regions rounds.
   * It never expands a region off every argmax plan of every intermediate Û.
3. *E:* exact in 400/400 trunks, with fewer expansions than the static rule (1489 against 1565).

This is the imperfect-information analogue of best-first proof search: SSS\*, B\*. The LMR re-search trigger becomes: **re-search K iff K is loose and lies on the current argmax plan of T(Û)**, evaluated after every tightening.

**Sensitivity against finite reduction.** Lowering one region's interface by Δ lowers T by at most Δ·(its plan weight), and only until another plan ties.
* *E witness:* A on the plan at 1, B at 0.9 off it. Improving A alone gains 0.1; improving A and B gains 1.0.
* **Zero current sensitivity does not mean zero potential.**
* So **optimization** must target the joint objective min T, which accounts for this automatically. *Certification* needs only the argmax-plan rule.

### 4.3 Convergence and safe stagnation (4c)

**Counterexample to the earlier Theorem 3 (vacuous fairness) — E.**
* Strong Leduc, single-valued generator. The incumbent is at 0.2152, and every round proposes the same candidate at 0.2183, which is rejected.
* No transaction is ever accepted, so "fair over accepted transactions" holds vacuously while the bound never moves.
* *A second form:* the exact multi-valued generator with a fixed own continuation is accepted once (0.1598) and then stagnates above E\* = 0.0856. It is prefix-optimal: the continuation must change.

**Theorem B (baseline convergence) — T.** Assume:
* (i) a finite game;
* (ii) the expanded set eventually equals the whole game;
* (iii) from then on, the generator proposes candidates whose exact exploitability term → its minimum (for example R-PDCFR+ run to ε_k → 0, or the LP);
* (iv) exact certification;
* (v) rule (A) or (B).

Then the accepted exploitability terms converge to their minima, so deployed NashConv → 0.

*Proof:*
1. Once fully expanded, U = E exactly.
2. A candidate is accepted whenever E(cand) ≤ E(inc).
3. The generator eventually produces E(cand) ≤ E(inc) − ζ, or the incumbent is already within ε_k of the minimum.

**Fairness must cover the following** (the strengthened assumptions):
* speculative and rejected candidates: progress is measured on *proposals*, not acceptances;
* persistent looseness: the argmax-plan rule of §4.2 applied to the incumbent's certificate;
* stalled incumbents: when the prefix optimum is reached (L = U and no gain), deepen or re-solve the continuation;
* local optimizer progress: ε_k → 0 on the expanded game;
* coordinated improvements: the generator optimizes the joint objective, with prefix and own portfolio together.

**Conjecture R (relevance-driven) — J.** Suppose a generator:
* optimizes the joint objective min T^L;
* uses constraint generation;
* expands continuation regions only when they lie on an argmax plan of T at a stalled proposal, or are needed by the argmax-plan rule.

Then it converges in finite games without expanding regions that stay off every argmax plan of every accepted and proposed profile.

*Obstacle:* the zero-sensitivity, high-potential example of §4.2. Regions off the current plan may hold the improvement that becomes visible only after another region improves. A proof needs to show that the joint objective exposes such regions through stalled proposals. **Not established.**

### 4.4 Perfect information (4d — correction)

Five objects must be kept apart:
1. bounds on the game value;
2. bounds induced by a particular policy;
3. a policy completion attaining a bound;
4. a search proof of a minimax action;
5. a certificate that the complete deployed policy is unexploitable.

**Corrected claims — T, E.**
* *Exact terminal values, pure deployed policies (argmax child on the searched tree).* Alpha-beta's searched tree is the union of a max-player and a min-player proof tree (Knuth–Moore). The policy-induced interval [L, U] equals [mm, mm] **for any completion off the proof trees**.
  * *E:* 200/200 trees.
  * This certifies (5) **ex ante at the root** only.
  * *E:* the completion is suboptimal inside some unvisited subtree in 200/200 trees. So the policy is **root-unexploitable but not subgame-perfect**, which matters when play reaches those nodes after an opponent's mistake.
* *Heuristic leaf evaluations.* Alpha-beta bounds bound the **heuristic** minimax, which is neither (1) nor (2).
  * *E:* the returned value differs from the true minimax value in 200/200 noisy depth-4 searches, above in 98 and below in 102.
* *PVS.* A null-window search proves a proof-tree bound for one child (zero sensitivity). Fail-high is the re-search trigger. This is semantically the argmax-plan rule of §4.2, specialized to pure policies.
* *Transposition tables.* A stored [L, U] is valid for another path iff the subtree value is **path-independent**: no graph-history interaction, and depth-tagged for heuristic searches. The imperfect-information analogue is an envelope keyed by (public state, version of the policy under the region), evaluated at the new entry weights.
* *Semantics against efficiency.* Unchanged: semantics are recovered under the conditions above; efficiency depends on ordering.

### 4.5 The VOI correction (4e — qualified)

**Corrected theorem — T, E.** VOI ≤ U·m·√(2I) holds when the revealed game is the hidden game with **only the rival's information refined** by o:
* identical action sets;
* identical later observations (apart from o);
* identical defender behaviour;

so that the revealed plans are o-measurable selections from the hidden plan class with the **same payoff vectors**.

*E:* no violation in 2000 cases under these conditions; the maximum of VOI − U√(2I) is −0.043.

**Counterexamples when the conditions fail (E).**
* (i) A reveal that is uninformative (I = 0) but **unlocks an action** worth U: VOI = 1.0 > 0.
* (ii) The **defender's continuation conditions on the reveal**: VOI = 1.0 with I = 0.

**General form.** Split the revealed game's interface into:
* an *information part*, bounded by U·m·√(2I);
* a *structural part*: new actions, different defender behaviour, different later information.

The structural part has no information-theoretic bound. It must be evaluated exactly, or capped trivially. **Surprise and suspense remain allocation signals there.**

## 5. Unified specification: safe blueprint improvement (deliverable 2)

**Layers** (for one searcher s; run it for both players and add the certificates, §3b).

**Above the root.**
* If the search root is not the game root, use Resolve with caps from **exact incumbent interfaces**, or better the **joint trunk constraint** T_o ≤ T_o(inc).
* Inputs: the opponent-typed interfaces at the root types and the trunk structure. Both come from the last certified pass.
* The ancestors' alternatives are the trunk; there are no separate gifts.

**Within the tree.**
* Depth-first R-PDCFR+ on the restricted zero-sum game, with exact chance enumeration.
* The searcher controls the prefix and the own-continuation mixture λ over the portfolio.
* The rival controls its prefix and its leaf choice among witnesses.
* The solution approximates min T^L.

**Below the frontier.**
* The defender continuation is a mixture over the portfolio: the network policy plus biased variants.
* The rival chooses among witness plans with payoff vectors q_τ against each portfolio member.
* Constraint generation runs an exact local best response in the continuation, with nested frontier caps when the continuation is itself depth-limited.

**Global acceptance.**
* The absolute transaction certificate, applied with rule (A) or rule (B).
* Loose regions are refined by the argmax-plan rule.

**Loop.**
1. Generate.
2. Certify.
3. If the proposal stalls: add witnesses (L < U), then refine certificates (on the argmax plan), then enlarge the own portfolio or deepen the frontier (prefix-optimal stall).
4. Repeat until the budget runs out.
5. Deploy the incumbent.

## 6. S9 — Safe Blueprint Improvement: preregistered design (deliverable 5)

**Scope.**
* Mathematical validation in RPS*, KP3 and KP13 with exact oracles.
* **No new expensive experiments** are requested by this note. The design is for #112 when the harness gates open.

**Blueprints.**

| Kind | Instances | Notes |
|---|---|---|
| Tabular | the equilibrium mixed with Dirichlet noise at ε ∈ {1 (weak), 0.3 (moderate), 0.03 (strong)}, 6 seeds | — |
| Frozen neural | a deliberately weak early checkpoint; a moderately exploitable one; certified 128/32; near-equilibrium 256/64 | 256/64 is **exploratory**: little room for measurable gain |

**Variants after the audit.**

| ID | Variant | Status |
|---|---|---|
| S9.0 | direct blueprint, zero search | baseline |
| S9.1 | cold depth-limited PDCFR+, single-valued network leaves | the existing negative control (H1 configuration, **not rerun**) |
| S9.2 | blueprint-initialized PDCFR+, single-valued | control |
| S9.3 | Resolve (exact caps) | only when the root ≠ the game root |
| S9.4 | Maxmargin (**diagnostic control**, kept separate) and Reach-Maxmargin (lower-bound gifts) | Maxmargin is degenerate in Kuhn (t\* = 0); its degeneracy is itself a finding |
| S9.5 | **replaced:** joint trunk constraint (absolute gifts) | [O] |
| S9.6 | exact multi-valued frontier, own continuation fixed | — |
| S9.7 | constraint generation from blueprint witnesses | the same optimum as S9.6, at less cost |
| S9.7b | **added:** own portfolio (network plus 3 biases), rival exact or generated | Pluribus leaf, safe form |
| S9.8 | S9.5 + S9.7b + transaction acceptance (rule B) | the proposed algorithm |
| S9.9 | full-depth PDCFR+ | exact reference |

**Primary measurement.**
* Δ_search(B) = expl(σ_B) − expl(σ_blueprint), reported per player and summed. Negative is better.
* Also the **relative** improvement (expl_bp − expl_B)/(expl_bp − expl_full), using S9.9. Report it only when the denominator exceeds 10× (numerical tolerance + certificate looseness).

**Also report:**
* exact exploitability of every proposal and of the accepted incumbent;
* certified U and L;
* acceptance and rejection counts, split into rejected, accepted-and-better, and accepted-and-worse;
* best-response values by player;
* number of witnesses;
* frontier expansions and re-searches;
* work split into strategic / certification / neural inference;
* wall time and peak memory;
* time and work to reach 25%, 50% and 90% of the full-depth reduction.

**Preregistered hypotheses.**

| ID | Hypothesis | Decision rule |
|---|---|---|
| H9a | S9.1 and S9.2 worsen strong blueprints (replicating H1 in the exact setting) | confirmed if mean Δ > 0 on strong blueprints in all three games |
| H9b | S9.6, S9.7, S9.7b and S9.8 are **never** worse than S9.0 | any exact violation **falsifies** the implementation |
| H9c | S9.7b and S9.8 reach ≥ 50% relative improvement on strong tabular blueprints | the exact-game evidence here is 92–99% |
| H9d | constraint generation needs ≤ 10 iterations in KP3 and KP13 | — |
| H9e | rule (B) accepts no worse candidate; rule (A) may | report the counts |

**Separating improvement from retention.**
* Report the fraction of rows where the accepted strategy is strictly better than the blueprint.
* An algorithm that rejects every proposal scores 0 on improvement, whatever its safety.
* The 1 mBB gate is **not** a search-quality metric.

## 7. Fixtures (F52–F67)

| ID | Fixture | Source |
|---|---|---|
| F52 | RPS+ and RPS*: equilibria (0.4, 0.4, 0.2) and (1/7, 3/7, 3/7); single-valued leaves constant; pure-R vertex exploitability 1.0 / 0.5 | `c5_safe` 1 |
| F53 | multi-valued frontier recovers both equilibria; constraint generation converges in ≤ 2 additions; RPS* iterate exploitability non-monotone | 1 |
| F54 | gadget caps = incumbent interfaces: Resolve LP feasible at the blueprint; every Resolve or Maxmargin solution has ΔE ≤ 0 | 2 |
| F55 | Unsafe worsens strong KP3 (both regions, worst +0.157) | 2 |
| F56 | Maxmargin t\* = 0 on all Kuhn instances (degeneracy) | 2 |
| F57 | joint ≤ best point inside Resolve ≤ Resolve, in ΔE, on every instance | 2 |
| F58 | gift splitting: unsplit violates in ≥ 1 of 300; split and joint never | 3 |
| F59 | single-valued depth-limited candidates worse on all strong blueprints (KP3, KP13, Leduc) | 4 |
| F60 | exact multi-valued frontier never worse; constraint generation = exact | 4 |
| F61 | equilibrium continuation + exact rival = full depth (Prop. 1) | 4 |
| F62 | own portfolio ≥ 90% of the full-depth gain on strong Leduc | 4 |
| F63 | anytime rules: (A) accepts a worse candidate; (B) never | 5 |
| F64 | nested re-solving: current caps never undo; stale caps may | 6 |
| F65 | closure: relaxation loose; shared variable exact | `c5_audit2` 4a |
| F66 | static selective rule fails; argmax-plan rule exact | 4b |
| F67 | stagnation: identical rejected proposals; prefix-optimal stall; PI and VOI counterexamples | 4c–4e |

## 8. Status

| Result | Label |
|---|---|
| Literature table; gadget reconstruction | P (reading of the cited versions) |
| Resolve caps = opponent-typed interfaces at current weights | T, E [O] |
| Joint gift allocation (absolute trunk constraint) | T, E [O] |
| Maxmargin degeneracy with an unimprovable root | E (Kuhn), T (mechanism) |
| Separability; commuting one-player improvements | T [O; elementary] |
| Two-sided frontier L ≤ B ≤ U; Prop. 1 as a special case | T, E [O] |
| Finite constraint generation; non-monotone iterates | T, E |
| Own portfolio with an exact rival is safe | T (blueprint feasible), E |
| Anytime rule (B) | T, E [O] |
| Corrected closure statement; argmax-plan rule; baseline convergence | T, E |
| Relevance-driven convergence | J |
| Corrected perfect-information and VOI statements | T, E |
| Improvement of neural blueprints in the native engine | untested (S9) |
