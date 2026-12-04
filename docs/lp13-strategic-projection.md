# LP13 Phase B: equilibrium selection and strategic neural projection

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This is a narrowly scoped mathematical support note for LP13 calibration (PR #105 at `42fe014`,
`results/calibration/leduc-priority/report.md`).
* It does not reopen C5/S10 or S11.
* No neural fitting, no search experiments, no changes to #88, and no change to any calibration checkpoint.
* All fixtures are exact and tabular, built on the archived LP13 references (`results/leduc-ranks/*`).

**Executables** (`research/c_series/lp13/`; run with `PYTHONPATH=<#105 checkout>/training`):
* `lp13_projection.py` — equilibrium geometry, ranges, splices and interpolations. Output in
  `lp13_projection_out.txt`; about 4 min.
* `lp13_transit.py` — tabular gradient transit between equilibria. Output in `transit_lp3.txt` and
  `transit_lp13.txt`.
* `lp13_geodesic.py` — coherent paths. Output in `geodesic_lp13.txt` and `geodesic_lp3.txt`.

Units: mBB/hand. **Labels:** T theorem, C conditional or proof candidate, E exact fixture, R recommendation.

## 0. Findings

1. **LP13 has a strongly degenerate equilibrium set, and the Phase A target sits at a vertex far from the Phase B
   teacher's family (E).**
   * Phase A imitated the LP equilibrium (`equilibrium.npz`, an extreme point returned by the sequence-form LP).
   * Phase B's teacher is PDCFR+ from cold. Its family is represented here by the archived 4096-round PDCFR+ and CFR+
     averages. The actual B teacher at 544 rounds is an earlier point of the same PDCFR+ trajectory.
   * LP vs PDCFR+: reach-weighted policy TV **0.059**; unweighted KL **0.835**. The report measured 0.682 between
     the A student and the B teacher.
   * CFR+ vs PDCFR+: TV **0.010**, KL **0.184**.
   * LP3, where B passed: LP vs PDCFR+ TV **0.005**. LP13's selection gap is 12× LP3's.
2. **The equilibrium set is convex in realization plans, not in behavioural strategies (T).** The cost of moving
   between the two LP13 equilibria depends entirely on the path:

   | Path from LP to PDCFR+ | LP13 peak NC | LP3 peak NC |
   |---|---|---|
   | realization interpolation | **0.009** | 0.03 |
   | behavioural interpolation | **14.8** | 0.42 |
   | logit-geometric interpolation (softmax-coherent) | **47.6** | 0.85 |
   | splice by betting round | **45.3 / 8.9** | 0.07 / 0.12 |
   | random half-splice of public states | **47.6** | 22.5 |

   Splices are not the LP3/LP13 discriminator: random splices are large in both games.

   The observed LP13 B scores sit inside the band spanned by the coherent paths:
   * 46/48 at cold entry (fit 16);
   * 34–39 at delayed entry;
   * 17–25 at fit 64;
   * 12–17 at fit 80.

   LP3's coherent paths stay below the 1 mBB gate. This explains, in magnitude, why LP3 B passed and LP13 B does
   not (E; consistent with, not a proof of, the mechanism).
3. **A tabular learner crosses the same gap quickly (E).**
   * Row-independent softmax gradient descent from LP to PDCFR+ peaks at 3–6 mBB for about 100–200 steps, then falls
     to 0.03–0.09.
   * The LP → LP control stays at 0.003.
   * So selection mismatch alone is not a persistent obstacle. It becomes one when the learner moves **coherently**
     (shared parameters move all rows at a similar rate), because the coherent paths pass through 15–48 mBB.
   * The diagnosis is therefore **selection mismatch × shared-representation coherence**. Capacity is not implicated
     by these fixtures: the same 128/64 network represented the LP equilibrium at 0.5 mBB.
4. **Frozen and moving teachers are equivalent because the target set is fixed, not because projection is
   infeasible (T/E).** Removing teacher drift leaves the selection distance unchanged.
   * Delayed admission enters with the teacher already near its final equilibrium (less wandering). This explains
     38.9 vs 46.3 mBB, but it does not shorten the LP → PDCFR+ distance.
5. **The 34.404/25.752 teacher-range score at delayed entry is a separate effect: range extrapolation (T + C).**
   * Phase A supervised the network at essentially one range point per public state, its own. That leaves the range
     dependence of the policy function unidentified (Prop. P4).
   * A range-insensitive exact equilibrium would score ≈ 0 in *every* context (Prop. P5). The 34 mBB therefore
     measures extrapolation to the teacher's ranges, not strategic weakness.
6. **Remedy candidates exist that keep the targets inside the equilibrium set (T):**
   * the realization-anchored transit (Theorem P3);
   * same-selection A targets;
   * equilibrium-set projection.

   *Qualification (E, L6):* in the tabular transit the anchored loss does **not** lower the brief peak (LP13 4.9 vs
   4.7 mBB). The learner lags the moving targets row by row. Its expected benefit is specific to coherent learners
   and is a hypothesis that D2 tests.

   §5 gives a ranked list; §4 gives discriminating diagnostics for Claude Code.

## 1. Objects

* **Behavioural strategy** σ_i(·|I) per infoset. **Realization plan** X_i(Ia) = own reach × σ_i(a|I) (sequence
  form).
* **Ranges** r_s = (r_s^0, r_s^1) at public state s: posteriors over each seat's private state given s. They are
  produced from a profile by Bayes: r = R(σ). R depends on **both** seats' plans and on chance, and is undefined at
  zero-mass public states.
* **Belief-conditioned policy function** f(s, r, private) → action distribution (the SoG PV policy head).
* **Deployment context** c: a rule assigning ranges r_c(s). It yields the deployed profile
  σ_{f,c}(I) = f(s(I), r_c(s(I)), private(I)). The contexts are:
  * *own Bayesian* — the fixed point r = R(σ_{f,own});
  * *teacher-conditioned* — r = R(σ_T);
  * *learned* — the belief head.

The gate requires NC(σ_{f,c}) < 1 in every applicable context, for 32 fits.

## 2. Equilibrium compatibility

**P1 (T, standard).**
* In two-player zero-sum games the equilibrium set is a product X* × Y* of convex polytopes in realization-plan
  space, and equilibria are interchangeable.
* *E:* splicing LP's seat-0 plan with PDCFR+'s seat-1 plan gives NC 0.005 (both orders), i.e. the PDCFR+ NC
  (0.010) and no worse.
* Distinct equilibria induce distinct ranges wherever they differ on the path.
  * LP13 LP vs PDCFR+: 304/396 (public state, seat) ranges differ by TV > 0.1; mean TV 0.32.
  * The public-mass-weighted TV is small (0.017), because the differences sit at low-mass public states.
* Off the path, ranges are undefined and every convention is admissible.

**P2 (T). X* is convex in realization plans and not convex in behavioural strategies.**
* NC is convex in (X, Y) as a maximum of bilinear functions. Hence the realization mixture
  X_t = (1−t)X_A + tX_B of equilibria is an equilibrium.
* The behavioural mixture (1−t)σ_A + tσ_B equals the behavioural strategy of X_t only at rows where
  X_A(I) = X_B(I).

*C1 — minimal counterexample (off-path contamination).*
* **Game.** P1 chooses R (payoff 0) or L. After L, matching pennies against P2, who has not observed P1's coin.
  Payoff ±1, value 0.
* **Two equilibria.** σ_A = (L; H/T ½–½). σ_B = (R; H w.p. 1 at the unreached I_L). σ_B is an equilibrium because
  P1 already secures 0 and I_L is off its path.
* **Behavioural midpoint:** L w.p. ½ and H w.p. ¾ at I_L. P2 plays T and P1 loses ½·½ = ¼: NC = ¼.
* **Realization midpoint:** X(L) = ½, X(L,H) = X(L,T) = ¼, i.e. H w.p. ½: an equilibrium.
* **Mechanism.** The teacher's off-path row (arbitrary in X*) contaminates a row on the student's path.
* **Weighting consequences.**
  * Teacher-reach weighting gives I_L zero weight and is safe here.
  * Unweighted, or student-reach-weighted, supervision pulls I_L to H and is not.

*E (LP13):* behavioural midpoint 14.8 mBB vs realization midpoint 0.005 (§0 table).

**Degeneracy and cross-context distillation.**
* In a degenerate game X* has positive dimension, so the "teacher" is one point chosen by an algorithm's
  selection rule.
  * LP solvers return vertices: LP13 LP has 70% pure reached infosets vs 53% for PDCFR+.
  * CFR-family averages return near-barycentric points.
* Policy distillation is a **point** target. Distilling across contexts with targets from different selections asks
  for a function equal to σ_A on one input set and σ_B on another. Its cost is set by the selection distance and the
  path, not by the game's difficulty.

## 3. Strategic projection

### 3.1 Mixed M-projection (builds on `c5-realization-projection.md` Theorem 1)

**Theorem P3 (T).** Let D_ψ be the dilated-entropy Bregman divergence, so own-realization-weighted policy KL equals
D_ψ(X, Y) (Theorem 1). For plans X_A, X_B and t ∈ [0, 1], the following holds for all Y:

  (1−t)·D_ψ(X_A, Y) + t·D_ψ(X_B, Y) = D_ψ(X_t, Y) + [(1−t)ψ(X_A) + tψ(X_B) − ψ(X_t)],

with X_t = (1−t)X_A + tX_B. The bracket does not depend on Y.

*Proof.*
1. D_ψ(X, Y) = ψ(X) − ψ(Y) − ⟨∇ψ(Y), X − Y⟩ is affine in X apart from ψ(X).
2. Take the (1−t, t) combination. ∎

*Corollaries.*
1. **Fitting a mixture of two own-realization-weighted CE losses is exactly the M-projection of the realization
   mixture.**
   * Tabular minimizer: per row, the weights are ((1−t)X_A(I), tX_B(I)) and the target is the behavioural strategy
     of X_t.
   * The ratio of the two terms' weights **must** be X_A(I) : X_B(I). A common per-row factor, such as chance, is
     allowed.
2. If X_A and X_B are ε-equilibria, so is X_t (P2). With `c5-realization-projection.md` Theorem 2:

   NC(fit) ≤ (1−t)NC_A + tNC_B + U·Σ_j √(2 d_j D_j).

   Hence a **realization-anchored transit**, A = the student's own frozen plan and B = the teacher with t ramped
   0 → 1, keeps every target inside the ε-equilibrium set. The deployed error is then the fit error alone.
3. Abrupt target replacement (t jumps to 1 at B entry, the current Phase B) leaves the *path* to the learner's
   dynamics. A coherent learner follows something between the behavioural and logit-geometric paths of §0.
4. *Limit of Corollary 2.* It bounds NC by the fit divergence D to the current target. During a ramp D need not be
   small: in the tabular fixture (L6) rows lag the target, and the anchored peak equals the unanchored one. The
   corollary removes the *target-side* valley, not the learner's lag (PO1).

### 3.2 Teacher-range and own-range supervision

**P4 (T). Identifiability.**
* Phase A supervises f only at (s, r_own(s)), one range point per public state.
* Any f′ = f + h with h(s, r_own(s)) = 0 has identical Phase A loss and identical own-context score.
* Its teacher-context score is unconstrained, and can be anything up to the game's maximum (C3, the trivial
  construction).
* **Own-context evidence never certifies another context.**

**P5 (T). Compatibility.**
1. **No imitation is needed to pass all contexts.** A range-insensitive f equal to any exact equilibrium σ* gives
   σ_{f,c} = σ* in every context, so NC = 0 everywhere.
2. **Conflicting selections at nearby inputs force a large Lipschitz constant.** Let f be L-Lipschitz in r (TV → TV)
   and supervised to σ_A at r_A(s) and to σ_B at r_B(s). Then

   max(error_A, error_B) ≥ ½·(TV(σ_A(s), σ_B(s)) − L·TV(r_A(s), r_B(s))).

   *E (LP13 LP vs PDCFR+):*
   * first betting round: range TV 0.001 against policy TV 0.032, so L ≳ 30 is needed for both;
   * second round: 0.038 against 0.094.
   * CFR+ vs PDCFR+: 0.000 against 0.007.
3. **Sufficient condition for compatibility:** at every public state, the two targets come from one selection
   (identical, as in B3R where teacher and own inputs share the teacher target), or the targets differ by at most
   L·TV(ranges).

### 3.3 When does policy KL control deployed exploitability?

**P6.**
* **(a) Context-matched — T.** If the realization-weighted KL is measured **at the deployed context's inputs**,
  `c5-realization-projection.md` Theorem 2 applies directly:

  NC(σ_{f,c}) ≤ NC(σ_T) + U·Σ_j √(2 d_j D_{j,c}).

  For the teacher-conditioned context, this is exactly the B training loss evaluated with teacher weights.
* **(b) Own-Bayesian context — C (proof obligation PO2).**
  * The inputs r_own = R(σ_{f,own}) are endogenous. Let e_c be the plan-weighted policy TV at context c.
  * Suppose f is L-Lipschitz in ranges, and the Bayes map is K-Lipschitz from upstream plan TV to range TV on the
    public states that carry mass. K grows like 1/(minimum public mass).
  * Then e_own ≤ e_T + L·K·e_own, so **e_own ≤ e_T/(1 − LK) if LK < 1**.
  * Without contraction, own-context error can amplify. This is where low-mass public states (large range TV, §2)
    matter.
* **(c) Otherwise** — no control. KL at one context says nothing about another (P4).

### 3.4 Alternative supervision objectives

| Objective | What it reproduces | Exploitability control | Selection-specific? | Main risk |
|---|---|---|---|---|
| Realization-weighted policy KL (teacher reach) = M-projection | the teacher's plan | Thm 2 (context-matched) | **yes** | transit valley when the start is another equilibrium (§0) |
| Counterfactual-regret-weighted supervision: Σ_I π_{−i}π_c(I)·[max_a q_T(I,a) − ⟨b(I), q_T(I)⟩] | best response to the teacher's opponent with the teacher's continuation | **none for exploitability** | no (set-valued) | *C2:* in matching pennies q_T ≡ 0, so pure H has zero loss and NC 1. Supported on BR(y_T) ⊋ X*: it misses the indifference (opponent-incentive) constraints. Useful only as a regularizer. |
| Direct realization-plan projection: min ‖X_θ − X_T‖ (ℓ1 or ℓ2, chance-weighted) | the teacher's plan | NC is U-Lipschitz in chance-weighted plan ℓ1 | yes | same selection issue, but its interpolations are convex (realization paths) |
| Exact exploitability-aware fitting: min NC(σ_{f,c}), or KL + μ·NC (Lagrangian, `c5-anytime-fitting.md`) | strength | exact (the gate itself) | **no** | non-smooth, one BR pass per evaluation; non-convex in θ |
| Equilibrium-set projection: target = argmin_{X ∈ X*_ε} D_ψ(X, Y_θ) | strength, nearest to the current student | Thm 2 to an ε-equilibrium | **no** | needs X*_ε: a convex program over the sequence-form polytope with the dual value constraint (PinnedOracle LP; PO3) |

**Reproducing a teacher vs reproducing its strength.**
* KL/M-projection and plan projection reproduce a **particular** equilibrium. Their loss is selection-specific even
  though the gate (NC in each context) is selection-invariant.
* Exploitability-aware fitting and equilibrium-set projection reproduce **strength**.
* Realization-anchored transit (P3) is the cheapest member of the second class: it uses only teacher and student
  plans and the existing loss.

## 4. Discriminating diagnostics for Claude Code

All use the archived A3R and B checkpoints and exact evaluators. Fitting is limited to 16 fits per arm.

| # | Hypothesis | Experiment | Outcome → conclusion |
|---|---|---|---|
| **D1** | **equilibrium-selection mismatch** | (a) No fitting: for A3R fit 96 and B fits 16/32/64/80, compute reach-weighted TV/KL of the student's teacher-context policy to LP13 LP and to the B teacher. Fit t̂ on the logit-geometric LP→teacher path and compare the student's NC with the path NC at t̂ (`lp13_geodesic.py`). (b) **Same-selection control:** from A3R, run the exact B machinery for 16 fits with the target frozen at the **LP equilibrium**, inputs at LP ranges. | (a) Student near LP at entry and moving monotonically toward the teacher, with NC tracking the coherent-path NC → selection transit confirmed. Student already close to the teacher (TV < 0.01) yet NC ≥ 10 → not selection; go to D2/D3. (b) Stays < 1 mBB → the B machinery is sound and the LP13 failure is the target selection. Degrades to ≥ 10 → selection is not the cause. |
| **D2** | loss inadequacy | From B fit 64 with the frozen teacher, 16 fits each: current B3R loss; teacher-realization-weighted only; **realization-anchored transit** (P3 with A = the student's own plan at fit 64, t = 1 by fit 16); plan-ℓ1 projection. Matched Adam work. Also log the Pinsker-dilated bound vs actual NC per fit. | Anchored transit ≪ the others → the loss path (not the target) is the problem; adopt P3 as a versioned recipe. All equal → the loss is not the bottleneck. Bound small but NC large → the KL is measured at inputs other than the deployed ones (go to D3). |
| **D3** | endogenous range sensitivity | No fitting, at A3R fit 96 and B fit 80: deployed NC with inputs (i) own fixed point, (ii) LP-equilibrium ranges, (iii) teacher ranges, (iv) Bayes ranges of the realization mixture X_t for t = 0.25, 0.5, 0.75. Estimate L by finite differences of outputs vs inputs on high- and low-mass public states, and K from the Bayes map; check LK < 1. Use the existing per-public-state substitution script. | A3R: NC(ii) ≈ NC(i) ≈ 0.5 but NC(iii) ≈ 34, rising smoothly with t → range extrapolation (P4) explains the entry score. Recommend range-invariance regularization or range-augmented A data before B. B fit 80: teacher ≈ own (already 17.7 vs 17.4 at fit 64) → range sensitivity is **not** the B bottleneck. LK ≥ 1 at low-mass states → own-context amplification (P6b). |
| **D4** | shared-representation interference | From B fit 64 with the frozen teacher, 16 fits: (a) policy loss only (value and belief coefficients 0); (b) the policy head with the trunk frozen; (c) **coherence probe** — after each fit, measure the spread of per-public-state progress toward the teacher (fraction of the LP→teacher TV covered, per public state). | (a) or (b) ≫ full → head interference. A narrow coherence spread with NC on the coherent-path curve → the valley is a coherence effect (finding 3); anchored transit (D2) is the remedy. A wide spread (some states done, others stuck) → splice regime (round-splice NC 45/9); consider per-round targets. |
| **D5** | insufficient capacity | No new training: A3R already proves that 128/64 represents an LP13 equilibrium at 0.5 mBB. A capacity failure for **this** teacher would require the teacher's selection to be harder. Cheap check: the PDCFR+ teacher has *more* mixed rows; compare the per-row entropy and support of the LP and teacher targets. Only if D1–D4 are all negative: one 64-fit frozen-teacher continuation from B fit 80 at the same width, testing whether NC keeps falling geometrically or plateaus. | Geometric decrease → no capacity limit (transit). Plateau ≥ 5 mBB with D1–D4 negative → capacity; only then try one larger width. |

**Reading the existing evidence through these diagnostics.**
* The frozen ≈ moving result rules out target drift, but not selection transit.
* The improving sequence 46 → 17 → 12 favours transit over a hard floor.
* D1(b) and D4(c) are the decisive cheap tests.

## 5. Ranked recommendations (R)

1. **Run D1(a), D1(b) and D3 first.** No fitting except D1(b), which is 16 fits; one CPU-hour scale. They separate
   selection, range extrapolation and the B machinery.
2. **If selection is confirmed: realization-anchored B entry (Theorem P3).**
   * Policy loss = (1−t)·[own-realization-weighted CE to the frozen A3R student's own plan, at own ranges]
     + t·[teacher-realization-weighted CE to the moving teacher, at teacher inputs], with t ramped 0 → 1 over the
     first K fits (e.g. 32).
   * Every target is then an ε-equilibrium (realization path peak 0.009 mBB on LP13). This is a separately
     versioned recipe, as with B3R. Phase B semantics are kept: the teacher still moves independently from cold.
   * Expected to help a coherent learner. The tabular fixture shows no gain for a row-independent learner (L6), so
     adopt it only on a positive D2.
3. **Alternatively, remove the selection gap at the source: same-selection A targets.**
   * Certify a new A lane whose fixed target is the PDCFR+ (or CFR+) average instead of the LP vertex.
   * CFR+ → PDCFR+ coherent paths peak at 0.3 (behavioural) and 2.6 (logit) mBB, against 15/48 from LP.
   * This costs an A recertification. Existing checkpoints are kept.
4. **Range robustness for the teacher context.** If D3 confirms extrapolation, add teacher-range (or mixture-range)
   inputs **with the student's own targets** during A, so the policy is locally range-insensitive (P5.1). This is
   compatible by P5.3 because the targets share one selection.
5. **Equilibrium-set projection or exploitability-aware fitting** only if 2–4 fail. Heavier: one convex program per
   target refresh, or one BR pass per loss evaluation.
6. **Report the gate's teacher-conditioned context as selection-sensitive.** Do not change the gate. A
   selection-different strong student can legitimately score high there before it has learned the teacher's
   selection (P4, P5).

## 6. Proof obligations

| # | Obligation | Status |
|---|---|---|
| PO1 | Tracking for the anchored ramp: if each fit reduces D_ψ(X_t, Y) by a fixed factor and t advances slowly enough, sup_t NC(Y_θ(t)) ≤ max NC + O(fit error) | C (via `c5-learning-controller.md` Prop. 8.3, under local strong convexity) |
| PO2 | Own-context contraction e_own ≤ e_T/(1−LK); explicit K from public masses | C |
| PO3 | Equilibrium-set projection: argmin_{X∈X*_ε} D_ψ(X, Y) exists, is unique for ε > 0 on the relative interior, and is computable via the sequence-form LP dual | C (convex program; uniqueness by strict convexity of D_ψ in its first argument on the interior) |
| PO4 | A general lower bound on coherent-path NC from endpoint geometry (degenerate directions × payoff sensitivity) | open; E only |
| PO5 | Gradient flow of a shared network ≈ a coherent path | heuristic; tested by D4(c) |

## 7. Fixtures (exact, tabular)

| # | Fixture | Result |
|---|---|---|
| L1 | LP13 LP vs PDCFR+/CFR+: TV, KL, support, range TV by round | reach-TV 0.059/0.061, KL 0.835/0.779 |
| L2 | CFR+ vs PDCFR+ (same family) | reach-TV 0.010, KL 0.184 |
| L3 | LP3 LP vs PDCFR+ | reach-TV 0.005 |
| L4 | splices (by round, by seat, random public-state halves) | LP13: 45.3/8.9; seat splices ≤ 0.01 (P1); random up to 47.6 |
| L5 | interpolations: behavioural / logit / realization | LP13 peaks 14.8 / 47.6 / 0.009; LP3 0.42 / 0.85 / 0.03 |
| L6 | tabular transit, four losses, lr 2 | LP13 LP→PDCFR+ peak 2.9–6.1 (anchored 4.9), then 0.03–0.12; LP→LP flat 0.003; LP3 peak ≤ 0.31 |
| L7 | C1 (off-path contamination), C2 (cf-regret insufficiency), C3 (range identifiability) | analytic |

*Caveats.*
* The B teacher is represented by the 4096-round archived averages, not the 544-round state in the B checkpoints.
  D1(a) measures the actual teacher.
* Tabular transit with lr 5 diverges for every pair, including LP → LP (above the CE stability limit). That run
  is discarded as a harness artefact.
