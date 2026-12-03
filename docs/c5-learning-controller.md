<!-- SPDX-License-Identifier: BSL-1.0 -->
# End-to-end certified learning controller: model, compositional bound, safety versus convergence

This note is on #95 (Track 4). It synthesizes four notes:
* `c5-unified-optimizer.md` (strategic improvement);
* `c5-anytime-fitting.md` (neural projection);
* `c5-procedural-spd.md` (verification);
* `c5-constrained-supervision.md` (budgets).

**Labels.** T theorem, C conditional, J conjecture, R recommendation.

## 1. Formal model

**Authoritative objects.** Each object is written only by its owner.

| Object | Owner | Content |
|---|---|---|
| 𝒪 strategic optimizer state | optimizer | accumulators, predictions, clocks, realized budget B_t, proposal ledger |
| 𝒯 teacher | optimizer (read-only elsewhere) | seat-1-faced averaged trunk, accumulated continuations, solve gaps γ, frontier certificates |
| 𝒩_acc accepted network | controller | parameters, optimizer moments, **declared bound** D_fit, the teacher version it was certified against |
| 𝒩_cand candidate | fitter | parameters and moments; never deployed |
| ℬ beliefs | explicit (from 𝒯's reach) / learned (network head) | ranges used for evaluation and play |
| ε budgets | controller | ε_opt (optimizer certificate target), ε_fit (deployment), ε_prop (proposal ledger), ε_front (frontier caps) |

**Deployed policy.** π_dep = Play(𝒩_acc, ℬ_learned, frontier values, depth d). Without search, the
network's policy is evaluated at learned beliefs.

## 2. Compositional deployment bound

**Theorem 2.1 (telescoping deployment bound) — T.** For the deployed profile π_dep, any profile π′
(for example the network evaluated at the teacher's ranges), and the teacher 𝒯:

  NC(π_dep) ≤ NC(𝒯) + [BR(π′) − BR(𝒯)] + [BR(π_dep) − BR(π′)],

* the first bracket is the **fit** term, bounded by S_pd(π′; 𝒯);
* the second is the **deployment** term, covering beliefs, search and frontier: S_pd(π_dep; π′),
  or followups-style frontier bumps.

The proof is telescoping of best-response values, with each difference bounded by a sound
certificate (constrained Theorem 1.1). ∎

**Optimizer term.** NC(𝒯) ≤ C_opt := (R̃_0 + R̃_1 + Σ_t w_t γ_t)/W, by unified Theorem 1.1
with B_T ≥ 0. This term includes the proposal-insertion and carried-state penalties.

**Where each error source enters, counted once.**

| Source | Term | Notes |
|---|---|---|
| strategic solver error (regret, alternation) | C_opt | online; no best response needed |
| inexact subgame solves | Σ w γ / W inside C_opt | γ = the solver's ranged gap |
| proposal insertion | R̃_0 inside C_opt (angle term) | **not** a deployment term |
| neural fitting error | S_pd(π′; 𝒯) | gate at acceptance |
| belief-induced deployment error | S_pd(π_dep; π′), where π_dep uses learned beliefs and π′ teacher ranges | policy TV per row at learned versus teacher inputs |
| search truncation and approximate frontier values | frontier bumps in the deployment term's max–sum (procedural composition 1) | sound only with sound caps (C6) |
| range and frontier changes | re-certification, or transported caps with drift (followups Proposition 2.6) | invalidates D_fit until re-certified |

**No double counting — T.**
1. If an *exact* deployment certificate S(π_dep; 𝒯) is computed directly, it **replaces** both
   brackets of Theorem 2.1 and every row below "neural fitting error" in the table.
2. Proposal insertions appear only in C_opt, because they change what the optimizer plays, not
   what is deployed.
3. Belief error appears only if π′ ≠ π_dep. If the gate certifies π_dep itself, belief error is
   already inside it.

## 3. Safety versus convergence

**Theorem 3.1 (safety) — T.** Suppose:
* every deployment is preceded by a gate that computes sound C_opt and D bounds under declared
  assumptions (measured γ, sound frontier caps, unchanged teacher version);
* every teacher, range or frontier change triggers re-certification before further deployment.

Then every deployed policy satisfies NC(π_dep) ≤ C_opt + D_declared at every time t. This is a
**finite-time, per-deployment** statement, independent of learning dynamics, optimizer choice,
Adam state and network capacity.

**Proposition 3.2 (optimizer convergence despite rejected proposals) — T.** Rejected neural
proposals are not inserted, so they leave 𝒪 untouched. With the realized guard and a proposal
ledger enforcing Σ_{s∈S} sin φ_s = o(T) on comparator-reachable rows, and Σ w γ = o(W):

  C_opt(T) → 0 at O(T^{−1/2})

plus the ledger rate. Neural admission and rejection decisions do not affect it.

**Proposition 3.3 (accepted budget can decrease) — C.** Let F_t be the floor
min_{θ ∈ capacity class} S_pd(π_θ; 𝒯_t). If ε_fit is decreased only while restoration succeeds
(feasibility witnessed), then the accepted budget decreases monotonically to approximately F_t.

This rests on two conditions:
* the fitting procedure reaches feasible points of slack δ in finite time. This is a local
  constraint qualification plus step-size adaptation (`c5-anytime-fitting.md` P2). It is **not**
  provable for nonconvex NNUE fitting;
* teacher drift is slower than fitting: the S_pd drift per teacher update is smaller than the
  fitting progress per proposal.

**Proposition 3.4 (no permanent stall) — C.** Fitting does not stall if:
1. after k consecutive rejections, the controller changes state (step size, duals or moments;
   anytime F24 shows that it must);
2. it relaxes ε_fit or escalates whenever restoration fails.

Point 2 is a design rule, not a theorem about progress.

**Conjecture 3.5 (end-to-end) — J, with its necessary conditions stated.** NC(π_dep,t) → 0 requires
all of:
* C_opt → 0 (Proposition 3.2);
* **realizability:** F_t → 0, i.e. the capacity class approximates the teacher strategically;
* **optimization:** the fitter reaches F_t + o(1);
* deployment terms → 0, i.e. beliefs and frontier caps converge.

Only the first is a theorem here. With finite capacity:

  liminf NC(π_dep) ≤ lim C_opt + liminf F_t + (deployment floor),

the **residual floor**.

**Capacity-escalation evidence — R.**
* *Sufficient for escalation:* restoration fails repeatedly at the current ε_fit while the gate
  is exact or S_pd is tight (as on W5/W6). With a loose gate, escalate verification first.
* *Not available:* a **certificate** that F_t > ε. The floor is a nonconvex minimum, and
  optimization failure is not proof of infeasibility.
* *Exception:* convex surrogate classes (tied or linear heads, as in W5/W6) have exact floors.
* Escalation is therefore a heuristic decision backed by measurable evidence, not a theorem.

## 4. Generic controller (game-independent)

The controller watches the *largest term* of the declared bound C_opt + D_fit + D_dep and acts on
it.

| Condition (all measured online) | Action |
|---|---|
| C_opt dominant | continue strategic optimization (cheap; no best response) |
| D_fit dominant and the last restoration succeeded | fit: propose constrained updates (primal-dual or augmented Lagrangian, smoothed S_pd), then decrease ε_fit geometrically while feasible |
| fit stalls; gate is loose (S_str or screen) | **increase verification effort**: escalate the hierarchy |
| fit stalls; gate is tight; restoration fails | **retain the previous network**; relax ε_fit; log capacity evidence; escalate capacity after N episodes |
| proposal ledger near budget, or insertion angles not decreasing | **reduce proposal admission** (mixing β ↓, or stop) |
| active rows of the S_pd subgradient concentrate on a region | **change supervision priorities**: active-set training there |
| frontier bumps dominate D_dep | **expand the search frontier** there |
| teacher, range or frontier change | re-certify (screen, then incremental); restore, or retain and flag |
| any failure or uncertainty | **keep the last certified network** (anytime safety) |

**What replaces exact full-game best responses in the scalable version.**

| Component | Scalable replacement | Status |
|---|---|---|
| teacher certificate | C_opt from optimizer data | online, T |
| alternation | realized guard (local quantities) | T |
| fit certificate on the explicit region | augmented-pass S_pd with cached teacher tables, screens, incremental repair | T; pays only for local changes |
| frontier | sound caps on augmented rival values | **open**: neural intervals are not certificates (supervision §5.1) |
| global NNUE updates | Θ(rows) verification per accepted fit (Theorem 4 of `c5-procedural-spd.md`) | lower bound; can only be amortized over many proposals per verification |
| capacity sufficiency | none | **no certificate exists** in general |

**Unresolved scalability obstacles.**
1. Sound frontier caps without exhaustive traversal (C6).
2. Θ(rows) verification of every global neural update.
3. Capacity escalation without a certificate.

## 5. The central question

*Can we construct a computationally efficient, strategically certified learning controller that
combines the speed of alternating predictive regret minimization with the flexibility of neural
approximation, without sacrificing convergence or requiring game-specific manual intervention?*

**What is now proved.**
* The **strategic optimizer** keeps alternation's speed where alternation helps. In bilinear games
  this is free, with a certificate (unified Theorem 1.1). In subgame trunks the gain is
  game-dependent and the cost is about one pass per fallback.
* The certificate holds without the open Γ condition. Rejected neural proposals cannot harm it.
* **Neural projection** is certified at every acceptance (anytime safety), with game-independent
  gates and budgets.

**What is conditional.**
* Progress of constrained fitting (local constraint qualification, step control).
* Optimality within convex classes.
* Decreasing budgets (drift slower than fitting).

**What is a conjecture.** End-to-end convergence. It needs realizability, an optimization
assumption and sound frontier caps.

**Negative results.**
1. No zero-pass alternation guard (zero-range selection).
2. B cannot certify subgame alternation (curvature).
3. Adam cancels the scale of strategic weights; only the deployed-policy gate is sound.
4. A loose sound certificate stalls learning; the surrogate must match the gate.
5. Full S_pd is never cheaper than exact verification, and global neural updates force Θ(rows)
   verification.
6. Capacity insufficiency cannot be certified by optimization failure.

**What still requires judgment.** Budget schedules and escalation thresholds are heuristics (R).
They are game-independent rules, not game-specific recipes.

## 6. Coordination requests (to be relayed; nothing is run here)

* **Codex (LD6 mass-weighting and gradient isolation).** Add, as diagnostic controls:
  * SGD;
  * Adam with ε ∈ {1e‑5, 1e‑3};
  * effective-update diagnostics: per-coordinate √v̂ quantiles, the fraction of update norm on
    coordinates with √v̂ below the layer median/100, and the CReLU linear-region training-mass share
    per unit.

  These separate Adam's exclusive-coordinate channel (`c5-adam-sensitivity.md` Proposition 2.1)
  from uniform-supervision effects. No calibration is requested.
* **#112 (matched-cost harness).** Add R-PDCFR+ (`c5-unified-optimizer.md`, default) as a variant,
  with the transactional contract and work accounting of §1b and §1c there.
* **#115 / C6.** Use Theorem 1 of `c5-procedural-spd.md` (the augmented pass) as the procedural
  certificate. Gate screens on change locality, and treat frontier caps as the open soundness
  dependency.

## 7. Fixture

**F28 (end-to-end toy controller).** W6 with the default optimizer on G2-style trunk data replaced
by W6's teacher sequence r1 → r2 → r1. Assert, at every deployment:
* C_opt + D_declared ≥ exact NC(π_dep);
* a retained network is never replaced by an uncertified one.

This is a specification only; composing the scripts is a lightweight follow-up.
