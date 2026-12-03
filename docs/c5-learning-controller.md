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

Only the first is a theorem here.

**Corrected residual-floor statement (supersedes the earlier "liminf" formula, which mixed lower
and upper bounds).** Four quantities must be kept apart:

| Symbol | Meaning | Computable? |
|---|---|---|
| F*_t = inf_{θ∈Θ} [BR(π_θ) − BR(𝒯_t)] | best achievable strategic error relative to the teacher in the network class | no (nonconvex infimum) |
| F^S_t = inf_θ S(π_θ; 𝒯_t) ≥ F*_t | infimum of the conservative certificate | no in general; yes in convex surrogate classes |
| r_t = S(π_acc,t; 𝒯_t) − F^S_t ≥ 0 | optimization residual of the accepted network (in certificate terms) | no |
| D_t = S(π_acc,t; 𝒯_t) | certified upper bound actually declared | **yes** |

The correct asymptotic statements are:
* **upper bound (T):** limsup_t NC(π_dep,t) ≤ limsup_t C_opt,t + limsup_t D_t + limsup_t (deployment
  terms). With C_opt → 0: limsup NC ≤ limsup (D_t + deployment terms);
* **certificate floor (T):** D_t ≥ F^S_t ≥ F*_t for every t. So limsup D_t ≥ liminf F^S_t: the
  certified bound can never drop below the certificate's infimum, whatever the fitter does;
* **lower bound on achievable NC (T):** NC(π_dep,t) ≥ inf_{θ∈Θ} NC(π_θ) =: F*_NC for every
  deployed network in the class. This is a property of the class, not of the controller.

**Capacity insufficiency cannot be inferred from failed restoration or repeated rejection — T.**
A failure to find θ with S ≤ ε is consistent with three different causes:
1. optimizer failure (F^S < ε, but not reached);
2. certificate looseness (F* ≤ ε < F^S);
3. genuine capacity limits (F* > ε).

The observations do not identify which. Only a **lower bound** on F* would, and none is available
for nonconvex classes. (Convex surrogate classes, such as the tied or linear heads of W5/W6, are
the exception: there F^S is computable.)

**R.** Capacity escalation is a resource decision under uncertainty. Take it only after
optimizer-side remedies (step control, restarts, duals) and verification-side remedies (a tighter
gate) have been tried, and never as a deduction.

## 4. Generic controller (game-independent)

The controller watches the *largest term* of the declared bound C_opt + D_fit + D_dep and acts on
it.

| Condition (all measured online) | Action |
|---|---|
| C_opt dominant | continue strategic optimization (cheap; no best response) |
| D_fit dominant and the last restoration succeeded | fit: propose constrained updates (primal-dual or augmented Lagrangian, smoothed S_pd), then decrease ε_fit geometrically while feasible |
| fit stalls; gate is loose (S_str or screen) | **increase verification effort**: escalate the hierarchy |
| fit stalls; gate is tight; restoration fails | **retain the previous network**; relax ε_fit; try optimizer remedies (step control, restarts, duals). Capacity escalation is a resource decision, not a deduction (§3) |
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


---

## 8. Round after `eb59e6f`: progress without excessive certification

### 8a. Certification frequency and amortized verification

**Two kinds of network.**
* **Speculative candidates** may be temporarily infeasible. They are never deployed.
* **Deployed snapshots** must carry a certificate.

**Theorem 8.1 (drift-composed certificate) — T.** Let π_c be the last network certified against
teacher 𝒯, with D_c ≥ BR(π_c) − BR(𝒯). For any later network π_n:

  BR(π_n) − BR(𝒯) ≤ D_c + 2U·Σ_I π_c(I)·X^{π_c}(I)·TV(π_c(I), π_n(I))   (per fitted seat).

The second term is Lemma 1 with reference π_c and the rival maximum relaxed (max_τ π^τ ≤ 1). It
costs **one pass over rows**: π_c's own × chance reach (cached) and the TV to π_n. No best-response
pass.

*Audit qualifications.*
1. **Θ(changed rows), not O(1).** When a global neural update changes every row, the row pass needs
   the network at every row: Θ(rows), the same order as a best-response traversal
   (`c5-procedural-spd.md` Theorem 4). The saving is the rival maximization and tree bookkeeping:
   a constant factor, not an asymptotic one.
2. **Deployed behaviour.** Both endpoints must be the *deployed* behavioural strategies. A
   learned-belief policy is a behavioural strategy iff its belief input is a function of the
   player's own information, so certify π_c and π_n *with* their learned beliefs.
3. **Zero reach.** Zero-own-reach rows under π_c are covered by their ancestors' TV (Lemma 1's
   decoupling). Zero rival reach is covered by the rival-agnostic max.
4. **Simultaneous teacher and candidate changes** compose additively. Add |BR(𝒯) − BR(𝒯′)|
   (Lemma 1 between teachers, both directions) or re-certify. D_c must refer to the same teacher
   version as C_opt. Its square-root form is U√(2d·D_ψ(X^{π_c}, Y^{π_n})) (Pinsker-dilated,
`c5-realization-projection.md` Theorem 2).

*Proof.* Telescope BR(π_n) − BR(𝒯) = [BR(π_n) − BR(π_c)] + [BR(π_c) − BR(𝒯)], then apply Lemma 1
to the first bracket. ∎

**Amortization rule (R, sound).**
* Deploy π_n on the drift certificate while D_c + drift(π_c → π_n) ≤ ε_fit.
* Re-certify exactly (min(S_pd, S_str), or exact best response) only when the slack is exhausted.
  This resets π_c.
* On a teacher change, add the teacher drift BR(𝒯) − BR(𝒯′), bounded the same way (Lemma 1
  between teachers), or re-certify.

The number of fitting blocks per exact certification is about slack / (per-block drift bound),
since the drift bound is subadditive along the chain only through π_c. All of this is **anytime
safe**.

**Frequency options (conceptual comparison).**

| Option | Cost | Safety | Progress risk |
|---|---|---|---|
| exact admission after every Adam step | 1 best-response pass per step | safe | **high**: per-step feasibility with tight budgets and Adam's O(η) sign steps leads to rejection loops. Consistent with the LD6 exact-admission controller that rejected every proposal |
| admission after a fitting block | 1 pass per block | safe | moderate (the block can overshoot) |
| periodic certification | 1 pass per period | safe only if non-certified networks are not deployed | low |
| **adaptive, drift-triggered** (Theorem 8.1) | 1 row pass per block, plus an exact pass when the slack is exhausted | safe | low. **Recommended** |
| local repair followed by global certification | a transaction (`c5-frontier-certificates.md` §3c) | safe | needed for coordinated changes |

**Why the LD6 exact-admission controller stalled (C: candidate explanations, not diagnosed).**
* An infeasible starting budget (every candidate is rejected without restoration).
* A deterministic rejection loop (rollback with identical moments; anytime F24).
* Per-step admission against a budget tighter than the fit's natural drift.

The drift-composed rule avoids the third by construction.

### 8b. Progress under moving teachers

**Proposition 8.2 (averaged teachers drift slowly in realization space) — T.** For the CFR average
X̄_t = Σ_{s≤t} w_s X_s / W_t,

  X̄_{t+1} − X̄_t = (w_{t+1}/W_{t+1})·(X_{t+1} − X̄_t),

so every coordinate satisfies |X̄_{t+1}(Ia) − X̄_t(Ia)| ≤ (γ+1)/(t+1) = O(1/t) (ℓ∞; also
per infoset in ℓ1, since Σ_a |·| ≤ 2(γ+1)/(t+1)). A realization plan is not a probability vector
across infosets, so a global ℓ1 bound would scale with the number of infosets.

**Proposition 8.3 (tracking the realization-weighted projection) — T under local strong convexity;
C for NNUE.**
* Assume:
  * the projection loss L(θ; X̄) = D_ψ(X̄, Y_θ) + const is linear in X̄ (proper score), with
    ‖∂_X̄ ∇_θ L‖ ≤ 2G_Φ;
  * L is locally μ-strongly convex;
  * each fitting block contracts the distance to the minimizer by ρ < 1.
* Then the tracking error e_t = ‖θ_t − θ*(X̄_t)‖ satisfies e_{t+1} ≤ ρ e_t + 2G_Φ·O(1/t)/μ, hence
  e_t = O(1/t).
* With Theorem 2 of `c5-realization-projection.md`:

    limsup_t [BR(π_θt) − BR(𝒯_t)] ≤ U√(2d·F_D),   F_D = limsup_t inf_θ D_ψ(X̄_t, Y_θ),

  the divergence floor of the class.
* **The argument needs both ingredients.**
  * Averaged teachers: a *current-iterate* teacher drifts O(1) per round (Phase E's target).
  * Unnormalized, mass-weighted targets: normalized conditional targets drift by O(1/mass) at low
    mass (supervision Lemma 1.1).
* Neither the drift bound nor the linearity holds for uniform conditional supervision. This is the
  stronger starting point the LD6 recipe provides.

### 8c. Minimal generic controller

See `docs/c5-default-architecture.md`. The classification:

| Component | Class |
|---|---|
| R-PDCFR+ with the transactional contract and seat-1-faced accumulation | **mathematically necessary** (for the optimizer certificate) |
| deploy only certified snapshots; re-certify on teacher, range or frontier change | **mathematically necessary** (for safety) |
| drift-composed certification (Theorem 8.1), with exact re-certification when the slack is exhausted | **necessary in form** (some sound certificate); the drift form is the cheapest known |
| own-realization-weighted policy KL against the **averaged** teacher; mass-weighted belief CE | **empirically supported default** (LD6), with theory (D_ψ geometry, Proposition 8.3) |
| counterfactual-mass-weighted value MSE | theory-supported; **pending** LD6 certification (no recipe change now) |
| H prediction; incremental and screened verification; constrained fitting (smoothed S_pd); transactions with nested repair; proposal insertions with ledger | **optional efficiency improvements**, activated by measured failure |
| Pinsker-dilated drift monitor; √v̂ quantiles; CReLU saturation; flip counts; fallback rate; certificate gap | **diagnostics** |
| random-insertion rate preservation; fallback rate → 0; LD6 residual channel; frontier caps at scale; capacity triggers | **unresolved research hypotheses** |

## 9. Fixtures for `claude/native-adversarial` (specifications)

* **F39 (drift-composed certificate).** On random Kuhn chains π_c → π_1 → … → π_k, assert
  BR(π_k) − BR(𝒯) ≤ D_c + drift(π_c → π_k) at every k, with D_c exact.
* **F40 (averaged-teacher drift).** Under PDCFR+ on Kuhn, assert
  max_{Ia} |X̄_{t+1}(Ia) − X̄_t(Ia)| ≤ (γ+1)/(t+1). The current-iterate drift has no such bound (report the max).
