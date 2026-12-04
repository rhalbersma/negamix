<!-- SPDX-License-Identifier: BSL-1.0 -->
# C5 theorem ledger, inherited-assumption audit, and fixture index

This is the consolidated ledger for the C5 notes on #95 (state after the commit adding this file).
#88 is unchanged.

**Labels.**
* **T**: theorem with proof in the cited note.
* **T|L1**: theorem given #88's audited Lemma 1.
* **C**: conditional or imported.
* **J**: conjecture.
* **E**: executed exact check.
* **R**: recommendation.

## 1. Ledger

### Optimizer convergence (strategic improvement)

| # | Result | Label | Cost | Controller entry | Note |
|---|---|---|---|---|---|
| O1 | Cross and shared-cross accumulation exactly consistent; certificate with exact mismatch Δ | T, E | Δ: one trunk pass | log Δ when using own-pairing | followups §1 |
| O2 | Played insertion: accumulator bound with a per-insertion angle term; counterfactual-weighted regret penalty | T, E | free (angle from state) | proposal-ledger input | alternation §1 |
| O3 | Collapse-cost bound with insertion terms | T\|L1, E | one pass of bookkeeping | diagnostic | alternation §1 |
| O4 | B-guarded a-priori insertion admission | T | free | proposal admission | alternation Theorem 1.5 |
| O5 | Trunk alternation decomposition Ω ≤ −Σ w(J0 − κ) + O(U w_T), κ ≥ 0 | T, E | free | diagnostic | alternation §2 |
| O6 | Mixed-schedule identity: W·NC = R_x + R_y − Σ_Alt w r (bilinear); "≤" in the subgame trunk | T, E | — | accumulation convention | realized §1 |
| **O7** | **Realized guard: alternating PDCFR+ certified, NC ≤ (R̃_0 + R̃_1)/W, with no Γ, κ or selection-continuity assumption** | **T, E** | bilinear 0; subgame +1 BR pass per fallback | **default schedule** | realized §2 |
| O8 | No seat-0-side certificate of realized improvement (zero-range selection) | T | — | requires seat 1's pass | realized Theorem 3.2 |
| O9 | Damping, partial steps and rollback are dominated by the simultaneous fallback | T | — | do not implement | realized Proposition 3.3 |
| O10 | Simultaneous shared solve: Ω ≡ 0, certified reference | T | reference | fallback | alternation §2, realized §1 |
| O11 | Unrestricted Γ = o(W) for alternating PDCFR+ | open (#88) | — | not needed under O7 | — |
| O12 | Σ w κ = o(W) for LP selections | J | — | not needed under O7 | alternation §2 |
| O13 | Proposal shadow identity; ledger guard; mixing | T, E | free | proposal ledger | proposal note |

### Supervision and fitting (neural projection)

| # | Result | Label | Cost | Controller entry | Note |
|---|---|---|---|---|---|
| S1 | Inverse-mass sensitivity of normalized targets (tight) | T, E | — | prefer unnormalized targets | supervision §1 |
| S2 | Mass-weighted proper scores are linear in N; gradient Lipschitz in N (fixed inputs, bounded Jacobians) | T, E | free | loss design | supervision §2 |
| S3 | On-policy and counterfactual weighting strategically blind | T, E | — | do not rely on them | supervision §3 |
| S4 | Adam finite-step continuity (no convexity) | T | — | — | Adam Theorem 1.1 |
| **S5** | **Adam undoes mass weighting on exclusive coordinates; CReLU saturation channel** | **T, E** | free diagnostic from Adam state | **flag + per-coordinate v̂ floor (R)** | Adam Propositions 2.1–2.2 |
| S6 | Clipping nonexpansive; shared-head interference bounds | T, E | — | — | Adam §2 |
| S7 | Rigorous recursion bounds vacuous; tangent accurate; twin exact | E, T | tangent ≈ 1 HVP/step; twin 2× | attribution only | Adam §3 |
| S8 | S_pd and S_str both sound; use min(S_pd, S_str). The earlier claim "S_pd ≤ S_str" is **withdrawn**: 3/500 counterexamples, `c5_spd_audit.py` | T, E | one rival BR pass | **fit admission (ε_fit)** | constrained §1 |
| S9 | Margin-local inactivity; active sets = subgradient support | T | one rival pass per refresh | active-set training | constrained §2 |
| S10 | No reach/mass/target/margin-only weighting is capacity-optimal | T, E | — | use constrained fitting | constrained Proposition 3.1 |
| S11 | A sound certificate is not an optimal objective (S_str-constrained ≠ optimum) | T, E | — | use the tightest certificate | constrained Proposition 3.2 |
| S12 | Composable budgets ε_opt + ε_fit | T | — | **controller architecture** | constrained §6 |
| S13 | Dual convergence; local sensitivity under a fixed active set | C (imported) | — | — | constrained §2, §4 |
| S14 | Primal–dual with Adam inner loops | J | — | — | constrained §8 |
| S15 | LD6 deployment exploitability via the uniform-supervision or Adam-exclusive channel | C (hypothesis); **external E supports the uniform-supervision channel for the isolated C belief labels** (#95 comment 7391110715): fixed-denominator mass weighting cut worst deployment from 37.4/15.7 to 0.72/0.60 milli-native, and the lowest-reach-quartile trunk gradient from 0.86/0.40 to ~1e‑11. Not resolved for the full label set (7.25/5.56 residual; seed 0 rebounds in the moving check), and not yet separated from the Adam-exclusive channel | — | Codex factorial; Adam controls requested (controller §6) | supervision §4, Adam §2 |

## 2. Negative results: minimal mechanism and weakest repair

| Negative result | Minimal failure mechanism | Weakest additional condition that repairs it |
|---|---|---|
| Linearized alternation guard insufficient (O8, realized Proposition 3.1) | concavity (curvature) and stale zero-range selections | seat 1's best-response pass at the new range (already computed): realized guard |
| Own-pairing certificates non-decaying (followups §1.6) | equilibrium-selection jumps between the two solves | cross pairing (rule (C)) |
| Normalized targets unstable (S1) | division by a vanishing mass | unnormalized or mass-weighted proper scores |
| Mass weighting fails under Adam (S5) | per-coordinate normalization on coordinates fed only by low-mass rows | v̂ floor ε_eff ≳ M_min·|γ| on flagged coordinates, or row masking below a mass floor |
| CReLU saturation channel (S5) | heavy rows give zero gradient to a saturated unit | count saturated-unit mass share; regularize the unit's drift, or include heavy rows in the unit's gradient support (a margin loss) |
| Reach weighting blind (S3) | deterrence rows have zero on-policy rival reach | rival-agnostic (max over τ) weights or certificate constraints |
| Static cap filter fragile (S10) | margins evaluated at the teacher, not at the fit | active set recomputed at the fit (S9) |
| S_str loose (S11) | span(h) overestimates the rival's action-value swing at nested rows | first-order performance difference plus coupling (S_pd) |
| Warm-started duals mislead after range changes (constrained §4) | the active set changes when a margin crosses zero | recompute the certificate; reset λ on changed rows |
| Asymptotic basin switching (S4 limit) | nonconvexity at convergence | finite-step continuity only; admit post-fit by S_pd |
| Adam sign response at symmetric points (Adam Proposition 2.5) | normalized step ±η whatever the gradient size | none at the optimizer level; deployment admission by S_pd |

## 3. Audit of assumptions inherited from #88

#88's recurrence and notation are used unchanged.

**3.1 Weight indexing.** Four valid conventions are in use. Each is correct **only together with
its matching accumulation.**

| Certificate | Deployed seat-0 average | Seat-1 weights | Boundary term |
|---|---|---|---|
| #88 §2 | X⁺ = avg_w x_{t+1} | w_t | none (exact identity) |
| followups Theorem 1.1 | p_0^t paired with y^{B_{t−1}}, weight w_t | w_{t+1} | U·w_1 |
| alternation Theorem 2.2 | as followups | w_{t+1} | 2U·w_T + U·w_1 |
| realized Theorems 1.1/1.2 | p_0^{s(t)} paired with y^{A_t}, weight w_t | w_t | none |

The error to avoid is pairing one convention's accumulation with another's certificate. They differ
by O(U w_T/W) = O(1/T) in value, but the certificate becomes invalid, not merely loose.

**3.2 Zero mass — audit finding.**
* #88 §3a sets ω_t = 0 when s_{t+1} = 0. This is justified by Lemma 2: with zero initialization,
  zero mass occurs only before the first activation, where g_t = 0 and hence J_t = 0.
* With **arbitrary carried state** or **played insertions**, Lemma 2's premise (b_t ≥ κ_t Z_t,
  inherited from the recurrence) can fail at the carried round t_0 or at an insertion round s.
  Then s_{t+1} = 0 is possible with g_t ≠ 0, and J_t = mean(g_t) can be negative. **The
  ω = 0 convention silently drops it.**
* *Minimal case:* a carried b_{t_0} = 0 on the support of Z_{t_0}, with g_{t_0} ≤ 0 off one
  zero-gain coordinate.
* *Repair (T):* add Σ_{t ∈ {t_0} ∪ S, s_{t+1}=0} w_t [−J_t]_+ to Γ (resp. Γ̂ in alternation
  Theorem 1.3). After one recurrence step b ≥ κZ holds again, so this is a finite or
  insertion-indexed sum. Under the realized guard (O7) the term is irrelevant, because Γ is not
  used.

**3.3 Arbitrary finite carried state — T.**
* With a carried step counter: ‖R_t‖² ≤ ‖R_{t_0}‖² + 3G²(t − t_0). The regret bound gains
  w_T‖R_{t_0}‖, which is o(W).
* ‖Z_{t_0} − b_{t_0}‖ ≤ G may fail once, giving a one-time Γ term β ω ‖V_{t_0}‖², plus §3.2's
  term.
* With a **reset** counter, d_0 = 0 discards the carried R in the first update. That is safe, but it
  discards information. For Adam the analogous reset only damps (Adam §2).

**3.4 Precise conditions for simultaneous convergence — T.** NC(σ̄) ≤ (R_x + R_y)/W = O(T^{−1/2})
holds if:
* **(a)** both seats' values are computed against the same round-t profile;
* **(b)** each seat runs #88's PDCFR+ recurrence with ‖g‖ ≤ G per row (counterfactual units);
* **(c)** w_{t+1} d_t ≥ w_t, which holds for α ≥ 1 and γ ≥ 1: (1+1/t)^γ ≥ 1 + γ/t ≥ 1 + 1/t^α,
  i.e. γt^α ≥ t;
* **(d)** the deployed averages are the realization-weighted averages, with weights w_t, of exactly
  the evaluated iterates;
* **(e)** for subgames, exact solves at the round's ranges, typed best-response CFVs passed up, and
  own parts accumulated; otherwise add Σ w γ_t/W.

Played insertions add only the O2 regret penalty. Carried state adds §3.3's finite terms.

## 4. Fixture index for `claude/native-adversarial` (specifications)

| ID | Fixture | Note |
|---|---|---|
| F41–F48 | decomposition exactness; joint transaction; omitted assumptions; additive composition; deepening and margins; perfect-information reduction; safe stagnation; closure | search transactions |
| F49–F51 | range-change bound; VOI bound; allocation | information allocation |
| F105–F112 | weighted deadlines; excess split; budgets; incremental completion; plan addition; signed-DCFR family | pruning budgets |
| F95–F104 | Brown retention parity; pruning divergence; weighted-bound failures; catch-up; stale state; rollback; matched-work loss | predictive regret pruning |
| F81–F94 | warm starts; transport ledger; BRP; clipping/prediction; portfolio exclusion; deadlines | warm start, transport, pruning |
| F68–F80 | augmented game; parity; ledger; mixtures; warm starts; schedules; pricing; static relevance | procedural frontier |
| F52–F67 | RPS+/RPS*; gadgets; gifts; multi-valued frontiers; constraint generation; own portfolio; anytime rules; nested re-solving; audit counterexamples | safe blueprint improvement |
| F29–F32 | dilated identity; Pinsker-dilated bound; projection success and failure; weighting geometry | realization projection |
| F33–F34 | rate audit; zero-mass charge | unified optimizer, Audit |
| F35–F38 | augmented = enumeration; ordering counterexample; single-layer exactness; joint improvement | frontier certificates |
| F39–F40 | drift-composed certificate; averaged-teacher drift | learning controller §9 |
| F17–F19 | joint decomposition; B in the trunk; transactional fallback | unified optimizer |
| F20–F24 | W6 safety; loose-gate stagnation; surrogate mismatch; Adam dual cancellation; deterministic rejection loop | anytime fitting §4 |
| F25–F27 | augmented-pass S_pd; incremental family A; global family B | procedural S_pd |
| F28 | end-to-end toy controller | learning controller §7 |
| F1–F4 | cross accumulation; trunk caps; nested caps; proposal mechanisms | followups §4, proposal §7 |
| F5–F7 | W4; gradient perturbation; double well | supervision §6 |
| F8–F10 | Adam exclusive channel; Adam sign response; tangent tightness | Adam §4 |
| F11–F13 | mixed-schedule identity; G2 realized guard; zero-range selection pair | realized §6 |
| F14–F16 | W4(a) family; W5 nested; range change | constrained §7 |

All are deterministic. Seeds and expected values are in the cited notes and in each script's
`*_out.txt`.

## 5. Division of labour

* **ChatGPT (C6):** certificate transport, invalidation and selective repair. This ledger supplies
  the drift bounds (followups Proposition 2.6), the envelope caps (followups §3), and the local
  inactivity condition (S9), but no transport policy.
* **Codex:** the empirical LD6 target-head factorial, which decides S15.
* **Claude Code:** gap-aware fitting experiments. S8–S11 give the certificate side, and
  constrained §2's active-set method is a specification, not an experiment.

## 6. Tracks 1–4: additions to the ledger

| # | Result | Label | Note |
|---|---|---|---|
| U1 | Joint decomposition (all prediction rules, schedules, insertions, carried state, solve gaps) | T | unified Theorem 1.1 |
| U2 | Certification table: sim, B (bilinear) and R certified; B (trunk) not; alternating only given Γ | T | unified Corollary 1.2 |
| U3 | B and R control the same (alternation) channel; redundant in bilinear games; B inactive or wrong in the trunk | T, E | unified Proposition 1.3 |
| U4 | Transactional contract; algebraically versus computationally free fallback | T | unified §1b |
| U5 | Default R-PDCFR+ | T (certificate), R (choice) | unified, "Recommended default" |
| A1 | Anytime safety of constrained fitting | T | anytime Theorem 1.1 |
| A2 | Smoothed certificate is an upper bound (restoration and penalties) | T | anytime Theorem 1.2 |
| A3 | Adam cancels dual scale; ε cutoff; only the deployed-policy gate is sound | T, E | anytime §2 |
| A4 | Loose gate stalls; surrogate must match the gate; nonsmooth stall; rejection loop | E (negative) | anytime §3 |
| P1 | S_pd as one augmented best-response pass; dependency table; composition rules | T | procedural Theorem 1 |
| P2 | Full S_pd not cheaper than exact verification | T | procedural Theorem 2 |
| P3 | Incremental cost; family A pays (10⁴× at T(8)) | T, E | procedural Theorem 3 |
| P4 | Global changes need Θ(rows) (lower bound); family B cannot pay | T, E | procedural Theorem 4 |
| P5 | Anytime monotone verification hierarchy | T | procedural Theorem 5 |
| L1 | Telescoping deployment bound; no-double-counting rules | T | controller Theorem 2.1 |
| L2 | Safety of every deployment | T | controller Theorem 3.1 |
| L3 | Optimizer convergence despite rejected proposals | T | controller Proposition 3.2 |
| L4 | Decreasing budgets; no permanent stall | C | controller Propositions 3.3–3.4 |
| L5 | End-to-end convergence | J (with necessary conditions) | controller Conjecture 3.5 |

## 7. Theorem audit (assumptions, quantifiers, guarantees, oracles, cost, failure, implications)

| Result | Exact assumptions | Quantifiers and domain | Finite-time or asymptotic | Oracle needed | Cost | Minimal counterexample when an assumption fails | Implementation implication |
|---|---|---|---|---|---|---|---|
| **U1 / U5** (R certificate) | two-player zero-sum, perfect recall; per-row gains ≤ G; admissible predictions (‖Ẑ − b‖ ≤ G except at insertions and carried rounds); pairing convention; typed best-response CFVs (trunk); w_{t+1}d_t ≥ w_t (α, γ ≥ 1) | for **every** T ≥ 1, every game in the domain, every schedule chosen by the guard | **finite-time** bound at every T; the O(T^{−1/2}) rate is asymptotic | exact r_t (bilinear: J; trunk: seat 1's best-response pass at the candidate range); solve gaps γ_t | 0 extra (bilinear); +1 pass per fallback (trunk, unless the solver exposes duals) | mixed accumulation conventions → certificate invalid (followups own-mode Δ ≈ 0.15·W); selected-equilibrium values → "≤" fails (parent part 1, Game D); non-vanishing insertion angles → linear regret (proposal §2) | enforce the transactional contract; log γ; budget the insertions |
| **"unconditional"** | as U1 | no Γ, no Lemma 2, no curvature or selection continuity, no game restriction | — | — | — | it is **not** assumption-free: exact r_t, the pairing rule and bounded gains are required | do not advertise as assumption-free |
| **Zero mass and carried state** | carried R, Z finite; the clock either carried or reset | for every admissible carried state | finite one-time terms ‖R_{t_0}‖ and √(2G V̄) | — | — | #88 §3a's ω = 0 drops a negative J at zero-mass rounds after carried or inserted states (ledger §3.2); irrelevant under U1 | prefer U1 certificates; if Γ is used, add the zero-mass charge |
| **Adam Theorem 1.1** (finite-step continuity) | ε > 0; piecewise C² loss; bounded gradients; fixed masks | fixed K; continuity holds **off** the set of data at which some pre-activation or mask crosses a region boundary along the trajectory | finite K only; constants grow like Π(1 + ηH/ε) | — | — | **across activation-region changes:** a CReLU pre-activation exactly at a boundary; an arbitrarily small target change decides the side and causes an O(η(1−β_1)F/ε) jump per step. Also mask changes (support switch) | treat flip counts as the discontinuity diagnostic; guard by the post-fit gate, not by continuity |
| **Constrained Theorem 1.1** (S_pd soundness), general domain | finite two-player zero-sum, perfect recall (performance difference); only the fitted seat changes, per application (apply per seat and sum for two-seat fits, since NC = BR_0 + BR_1); spans over the explicit region; frontier subtrees only through sound caps | every candidate in the same game and information structure as the teacher | exact inequality (no rate) | teacher reaches; the rival's continuation values below each P row; candidate TV | one augmented pass (procedural Theorem 1) | imperfect recall (no performance difference); rival information structure changed by learned beliefs (different game); unsound frontier caps (supervision §5.1: intervals are not certificates) | certify each seat separately; never use network value intervals as frontier caps |
| **Feasibility under changing teacher or ranges** | — | an acceptance is valid only for the teacher version it was certified against | — | re-certification | one pass (screen first if the change is local) | W6 r1 → r2: the accepted network becomes infeasible (flagged in every controller); W5: an r1 fit violates the r2 budget (constrained §4) | store the teacher version with D_fit; re-certify on every change; restore or retain |
| **Compositional bounds: useful versus merely sound** | — | "useful" means the certificate gap < budget slack on the candidates the fitter produces | measured, not proved | — | — | S_str: sound, gap up to 0.9 on W5, **0 of 60 acceptances** (anytime F21); envelope or per-type caps: sound but 0/400 acceptances (followups §3) | report the certificate gap with every gate decision; escalate verification when gap > slack |
| **A1** (anytime safety) | the gate is a sound certificate; re-certification on change | every acceptance, any optimizer | finite-time | the gate's oracle | one gate pass per proposal, plus interpolation trials | gate on a surrogate (smoothed S_β) instead of S: still sound (A2), but looser | gate on S_pd (or exact), never on the training surrogate's value minus slack |
| **A3** (Adam dual cancellation) | Adam with |λ g_j| ≫ ε | coordinates dominated by the penalty | per step | — | — | SGD scales with λ (the cancellation is optimizer-specific) | control magnitude by step size or the gate, not by λ |
| **P2 / P4** (cost) | full evaluation; global changes | every verifier that may accept (adversary argument) | — | — | Θ(N) | family B: the hierarchy costs 1.42× full | gate screens on change locality |
| **L2** (safety) | sound C_opt (measured γ) and sound D (incl. frontier caps); re-certification on change | every deployment | finite-time | as above | as above | unsound frontier caps → the bound fails silently | frontier caps are the critical dependency (C6) |
| **L5** (end-to-end) | realizability, optimization, sound caps, drift slower than fitting | asymptotic | — | — | — | finite capacity → residual floor (W6: 0.053 at ε = 0.03 is infeasible) | escalation is heuristic; log the evidence |

## 8. Round after `eb59e6f` (projection, audit, frontier certificates, minimal controller)

**Corrections made this round.**
1. "S_pd ≤ S_str" is withdrawn (3/500 counterexamples). Use min(S_pd, S_str); both are sound.
2. The incremental screen is an S_str-type (decoupling) bound, not first-order S_pd.
3. The residual-floor formula in the controller note is replaced by the
   F* / F^S / r_t / D_t limsup statements.
4. Capacity insufficiency is no longer inferred from restoration failure.
5. The insertion penalty is restated in signed form, with separate convergence and
   rate-preservation conditions.

| # | Result | Label | Assumptions and domain | Guarantee | Oracle | Cost | Counterexample when assumptions fail | Implementation |
|---|---|---|---|---|---|---|---|---|
| R1 | Own-realization-weighted KL = dilated-entropy Bregman divergence D_ψ(X̄, Y) | T, E | perfect recall; unit dilation weights | identity | teacher realization plan | — | — | supervision is an M-projection; weights fixed |
| R2 | Teacher-reach forward KL (fixed weights) vs candidate-reach variants (I-projection must differentiate the weights; stop-gradient is no objective) | T, E | — | — | — | — | W5: candidate-weighted variants ΔNC 0.15–0.22 vs 0.088 | use teacher reach, never differentiate |
| R3 | Pinsker-dilated bound NC(σ′) − NC(σ) ≤ U Σ_j √(2 d_j D_j) | T, E | finite two-player zero-sum, perfect recall; d_j own depth; D_j teacher-weighted forward KL (own or own × chance) | finite, exact inequality | teacher reach; row KLs | one row pass (the loss) | looseness: median 6% tightness on Kuhn | drift monitor and amortized certificate, not a tight gate |
| R4 | Common unnormalized representation (public, own and counterfactual masses); value-head conditioning | T, E | proper scores; mass > 0 or weight 0 | Lipschitz in numerators | — | — | uniform conditional value MSE: O(1) gradient from a 1e‑8-mass change | value objective change deferred until LD6 certification |
| R5 | Projection succeeds without binding capacity kinks; must fail at kinks and for learned-belief deployment | T, E | capacity-limited classes | — | — | — | W4(a ≥ 2), W5 r1; part 1 Game D | strategic correction only on measured stall |
| U6 | Rederived ledger in signed form; baseline separated from every additional term | T | as U1 | finite-time; convergence and rate conditions per term | as U1 | — | adversarial insertions give a floor (proposal note); carried zero mass: the uncharged inequality fails 346/1000 | log ξ_t (insertion excess), γ_t, e_t |
| U7 | Rate preservation needs Σ ξ_s = O(T); sufficient: Σ sin φ_s = O(√T) | T (sufficient), C (random-direction martingale), E | — | O(T^{−1/2}) | — | — | E: random insertions at κ = 0 still at rate (not covered by the theorem) | prefer decaying insertion size; budget the angles |
| U8 | B/BH disabled under R; BH exists only in this research | T, E | #88 Phase C definitions | — | — | — | — | do not implement B or BH budgets with R |
| F1 | Exact remainder bound; augmented single pass = enumeration; single-layer exactness | T, E | perfect recall; binary or multi-action rows; boundary and tiny weights | exact | teacher and candidate rows; rival values | one augmented pass | two-layer changes: S_pd − exact up to 1.79 | use layered certification for coordinated changes |
| F2 | Three certificate kinds; minimum region interface; envelopes valid only for fixed internal policy | T, R | — | — | — | certification pass per region | kind (ii) used as a cap (class (c) discontinuity) | frontier contract for #115 and C6 |
| F3 | Region-wise acceptance rejects jointly improving changes; transactional acceptance with layered certificate; nested repair | T, E | — | exact (layered) | — | one pass per layer plus repair | joint S_pd +0.54 vs exact −0.30 | deepening transactions |
| L6 | Drift-composed certificate (Theorem 8.1) | T | Lemma 1 with reference π_c | finite, per deployment | π_c's reach (cached) | one row pass | — | default deployment certification |
| L7 | Averaged teachers drift O(1/t) per coordinate | T | CFR averaging with w = t^γ | — | — | — | current-iterate teachers: O(1) drift | supervise the average |
| L8 | Tracking the projection; limsup ΔBR ≤ U√(2d F_D) | T (local strong convexity, contraction), C (NNUE) | — | asymptotic | — | — | uniform conditional targets drift O(1/mass) | the LD6 recipe is the right starting point |
| L9 | Corrected floor and capacity statements | T | — | limsup upper, pointwise lower | — | — | restoration failure is consistent with three causes | escalation is a resource decision |

## 9. Search foundations (round after `d143f60`)

**Audit corrections (Track 5).**
1. **R1 (dilated identity)** holds on the relative interior. At the boundary it holds with the
   conventions (0 for zero-reach rows, +∞ for support mismatch). The gradient form is undefined
   there. F29 was interior-only and has been restated.
2. **R3 (Pinsker-dilated bound)** is valid. D_own sums sequence-form coordinates, which overcount
   by observation branching; d is pathwise. D_c is tighter.
3. **Monotone hierarchy** exact ≤ min(S_pd, S_str) ≤ S_str ≤ 2UΩ ≤ Pinsker: each step holds; the
   withdrawn S_pd ≤ S_str is not used.
4. **L6 (drift-composed certificate)** is valid for *deployed behavioural* strategies (learned
   beliefs as functions of own information). Zero reach is covered. Teacher drift adds a two-sided
   Lemma-1 term. The cost is **Θ(changed rows)**: it amortizes the rival maximization, not row
   evaluation.
5. **"One fitting budget" was an understatement.** The hidden choices are the verification stage,
   stall patience, block length and snapshot cadence. Corrected in the default architecture.

| # | Result | Label | Assumptions and domain | Guarantee | Oracle | Cost | Counterexample if an assumption fails | Implementation |
|---|---|---|---|---|---|---|---|---|
| X1 | **Compositional transaction certificate** NC(σ′) ≤ T_0(Û) + T_1(Û) | T, E | finite zero-sum, perfect recall; region hierarchy of public subtrees; closure for the *changed* player; envelopes only for −i-unchanged regions, evaluated at the **new** weights | exact inequality (equality with tight envelopes), finite | interfaces: exact passes for changed regions, stored envelopes otherwise | trunk + own nodes of changed regions + O(#types·#points) per envelope | (a) envelope after an internal change: 554/2000 unsound; (d) stale weights: 986/2000; selected-equilibrium interfaces (Game D) | the acceptance check for every search transaction (#115, C6) |
| X2 | Closure needed for the changed player (well-definedness), not for the best responder (tightness only) | T | — | — | — | — | a cut through a changed-player infoset gives an ill-defined strategy | choose region boundaries at public actions |
| X3 | Additive composition: excess ≤ max-plan Σ x(J)δ_J ≤ L·η_max | T, E (tight) | δ per unit mass | finite | — | — | — | per-level looseness budgets |
| X4 | Layered telescoping is no computational saving | T | — | — | — | ≥ the X1 traversal | — | use X1 for coordinated changes |
| X5 | Iterative-deepening specification; survival table; accepted bound monotone, internal estimates not | T, E | — | — | — | — | — | warm starts are not certificates |
| X6 | Reasons 1/2/3; selective sufficiency; LMR rule; re-search trigger T > target ∧ s > 0 ∧ λ > 0 | T, R, E | — | — | parent pass | — | — | deterrence and zero reach handled by caps versus margins |
| X7 | Relevance-fair anytime convergence | T (sketch) | finite game; permanent expansions; optimizer convergence on expanded games; fairness on s·λ | asymptotic | — | — | without fairness: safe stagnation (certified 1.821 vs exact 0.561) | fairness = reason-2 expansions |
| X8 | Perfect-information reduction: interval negamax; cutoffs = zero sensitivity; PVS fail-high = re-search; TT = interfaces | T, E | singleton ranges | exact | — | — | — | semantics recovered; efficiency needs ordering (not supplied) |
| I1 | Range change ≤ U(\|Δm\| + m√(2KL)) | T, E | fixed continuation | finite | — | — | pure mass changes invisible to KL | mass and posterior tracked separately |
| I2 | VOI of a hidden reveal ≤ U m √(2I) (suspense); a sound correction for coarse frontiers | T, E | fixed continuation; exact chance model | finite | I from the enumerated chance model | O(#outcomes·#types) | re-solved regions (class (c)) | the only certificate use of information |
| I3 | Allocation rule: correctness, then s·λ/c, then s·β/c | R, E | — | — | — | — | E1–E3: information and significance decoupled | suspense is a predictor, not a certificate |

## 10. Safe blueprint improvement (round after `0bdabc4`)

**Corrections to §9.**
* X1 is split: soundness needs closure for the changed player; equality also needs closure for the best responder,
  or shared plan variables.
* X6's static selective sufficiency is **withdrawn**. The replacement is the argmax-plan rule (S4).
* X7 is **withdrawn as stated**; it was vacuous under rejection. The replacements are Theorem B (S5) and Conjecture R.
* X8 is qualified: exact leaves only; root-ex-ante certification, not subgame perfection.
* I2 is qualified: shared structure is required.

| # | Result | Label | Assumptions and domain | Guarantee | Oracle | Cost | Counterexample if an assumption fails | Implementation |
|---|---|---|---|---|---|---|---|---|
| S1 | Resolve caps = the opponent-typed interfaces B^o_{K,J}(w_inc) | T, E [O] | exact incumbent interfaces | exact gadget; with envelopes, relaxed by T(Û) − T(B) | trunk pass | none beyond the certified pass | stale caps undo earlier gains (1/8) | build gadgets from the interface store |
| S2 | Joint gift allocation: min T_o over region changes; safe set {T_o ≤ T_o(inc)} is the largest region-restricted safe set | T, E [O] | other regions at interfaces | non-increase, and the best region-restricted improvement | LP or R-PDCFR+ on trunk + region | region + trunk | unsplit gifts unsafe 2/300; Maxmargin degenerate 164/164 | replaces per-root Resolve, Maxmargin and Reach constraints |
| S3 | Separability: NC = BR₁(σ₀) + BR₀(σ₁); one-player improvements commute and add | T | 2p0s | exact | — | — | — | certify per player |
| S4 | Argmax-plan rule: exact certification after finitely many expansions | T, E | finite trunk | exact | interfaces | ≤ #regions rounds | static rule fails 76/400 | the re-search trigger |
| S5 | Theorem B (baseline convergence) | T | finite; eventual full expansion; generator ε_k → 0; exact certification; rule A or B | asymptotic | — | — | vacuous fairness under rejection (Leduc); prefix-optimal stall | progress measured on proposals |
| S6 | Two-sided frontier L_T ≤ B_c ≤ U; Brown Prop. 1 as c = σ* | T, E [O] | fixed defender continuation c | exact when T is BR-closed | local BR in the continuation | one pass per witness | vectors stale after c changes | witnesses are reusable across range changes |
| S7 | Finite constraint generation; L_k non-decreasing; deployed iterates not monotone | T, E | finite | optimal for c | local BR | 2–7 iterations | RPS* 0.167 → 0.179 | accept only certified |
| S8 | Own portfolio + exact rival is safe and recovers 92–99% of full depth on strong blueprints | T, E [O] | the blueprint is a portfolio member | non-increase | exact rival BR | LP / R-PDCFR+ | fixed continuation stalls at 26% | Pluribus leaf, safe form |
| S9 | Anytime rule (B): U(cand) ≤ L(inc) certifies a true non-increase | T, E [O] | witnesses evaluated against the incumbent | non-increase of actual exploitability | witnesses | trunk passes | rule (A) accepted a worse candidate (1/18) | default for genuine-improvement claims |
| S10 | Single-valued depth-limited search worsens strong blueprints | E [P mechanism] | — | — | — | — | 18/18 strong candidates worse | negative control S9.1 and S9.2 |

## 11. Procedural frontier search (round after `e06d741`)

**Erratum.** Frontier types must include the private state. With that fixed:
* S7 counts: 2–6 rounds;
* the bias rows change;
* the exact results are unchanged.

**Audit.**
* S3 is restricted to fixed replacements.
* S8 holds at the exact optimum only.
* Relative-improvement sign corrected; novelty narrowed; Maxmargin kept as a control.

| # | Result | Label | Assumptions and domain | Guarantee | Oracle | Cost | Counterexample / caveat | Implementation |
|---|---|---|---|---|---|---|---|---|
| Q1 | Augmented game = restricted multi-valued problem; perfect recall; no added information | T, E | k ∉ rival keys; types include the private state | the same optimum as the LP | — | prefix + n_F·P·W per iteration | merged types (erratum) | S9b |
| Q2 | PDCFR+ / R-PDCFR+ parity; CFR+ current iterate fails | E | finite | ≤ 2e‑5 (1000 iterations), ≤ 1.5e‑4 (KP13, 100) | LP | — | — | F69 |
| Q3 | Ledger U − V* = looseness + missing + optimization − optimism + portfolio | T, E | — | exact identity | exact BR | — | augmented regret bounds the optimization term only | F70 |
| Q4 | Realization-weighted mixture = the mixture's realization; an original-game strategy | T, E | perfect recall | exact | — | O(\|P\|) per own node | naive averaging: 0.75 against 0.50 | F71 |
| Q5 | Inexact constraint generation converges to V_P* | T | finite; ε_t → 0; exact oracles | asymptotic | rival BR | one continuation pass per round | — | S9c |
| Q6 | Warm starts: carrying is sound (carried state); CFR+ regret reconstruction inexact | T, E | — | — | sufficient statistic M_J | — | reconstruction 86% vs 99% (KP13) | F75 |
| Q7 | Error-decomposition schedule | R, E | — | — | both | a third of the certificate work of interleaving every iteration | solve-then-generate 57%, on-stall 52% (Leduc) | F76 |
| Q8 | Pricing + witnesses ⇒ full-depth optimum (double oracle) | T [P in substance], E | exact restricted equilibrium; exact oracles | E = V* | searcher BR vs ȳ | one continuation pass per round | static rules: 0.9 (AB), 78% (Leduc) | F78–F80 |
| Q9 | Physical expansion with nested oracles | J | — | — | — | — | — | open |
| Q10 | Remaining bottleneck: exact continuation pass per round (rival and searcher oracles) | stated | — | — | — | — | needs the nested-oracle assumption to scale | §6b |

## 12. Warm starting, regret transport and pruning (S10, round after `c9ae489`)

| # | Result | Label | Assumptions and domain | Guarantee | Oracle | Cost | Counterexample / caveat | Implementation |
|---|---|---|---|---|---|---|---|---|
| W1 | Warm-start validity: NC ≤ Σ_I [√(‖R₀⁺‖² + Tπ²L²\|A\|) + ‖e₀⁺‖] / (W₀+T) | T | CFR / RM+, uniform averaging; e₀ measured in the current game | finite | — | one traversal per player | theoretical maximum weight: worse than cold (F83) | S10b |
| W2 | Brown regrets ∝ r(σ) ⇒ prediction redundant | T, E | Brown construction | exact | — | — | — | F82 |
| W3 | Strategy does not determine state (scale, negatives, prediction, clock) | T, E | regret-matching family | — | — | — | F81 | — |
| T1 | Transport ledger: true regret ≤ internal + e₀; composes with the C5 ledger (/W_tot; rival optimism negative) | T | uniform averaging; weighted variants C via exact embedding | finite | replay or statistics | O(1) for affine or linear-in-weights changes | naive transport invalid (F85) | S10c |
| T2 | Exact completions: BR (added action), fixed-continuation (expansion) | T, E | uniform weights | e₀ = 0 | BR pass / one traversal | one pass | zero completion invalid | F87–F88 |
| T3 | Down-weighted exact transport beats restart | E | KP13 A, B | — | — | — | full weight slower than restart | F86 |
| P1 | BRP reproduction; savings on KP13, harmful with linear averaging | E [P-consistent] | CFR, RM+ uniform | bound preserved | BR catch-up | Thm 3 [P] | Leduc CFR+ 2.8× worse | F89–F90 |
| P2 | Deadlines: CFR ⌊\|R\|/Δ⌋; DCFR(β=0) logarithmic; signed + prediction one step shorter; clipped Q: 0 | T | \|r\| ≤ Δ | exact non-play | — | — | C(a)–(b); negative result C(c) | S10d |
| P3 | Signed side ledger is insufficient for clipped optimizers; dominance windows are exact cutoffs | T | — | — | upper/lower envelopes | — | C(a) | — |
| P4 | BRP's ψ = typed interface; catch-up = transport completion; one pass gives witness and certificate | T [O] | — | — | — | — | — | — |
| P5 | Portfolio exclusion with drift budget; invalidation list | T, E | Lipschitz prices | temporary | prices | — | stale after witness addition (F93) | S10e |
| D1 | Deadline fairness ⇒ convergence of the selective controller | T | finite; exact oracles; bounded deadlines | asymptotic | — | — | permanent pruning: RPS* 0.488 (F94) | S10f |
| D2 | Relevance-driven deadlines without fixed bounds | J | — | — | — | — | drift not bounded a priori | — |

## 13. Negative-regret retention and predictive pruning (round after `2006e42`)

**Corrections to §12.**
* P2's clipped "deadline 0" applies to storage A and side ledger B, not to Brown's C.
* DCFR deadline: ⌊log₂(|R|/(2Δ) + 1)⌋.

| # | Result | Label | Assumptions and domain | Guarantee | Oracle | Cost | Counterexample / caveat | Implementation |
|---|---|---|---|---|---|---|---|---|
| N1 | [R̃]₊ = Q for retention with reset (any d ≥ 0, ν ≥ 0); floating-point exact | T, E | — | exact | — | none | — | F95 |
| N2 | the whole #88 / R-PDCFR+ trajectory (prediction, fallback, averages, guard) is identical | T, E | Corollary 1 | exact | — | — | — | F96 |
| N3 | R̃ ≤ 0 ⇒ Z_{t+1} = 0 under #88; unplayed also needs Σ_{b≠a} Z > 0 | T | #88 recurrence | — | — | — | uniform fallback plays a | F98 |
| N4 | pruned C diverges exactly at the first positive in-window regret; catch-up reconstructs the history "a absent, D = BR" | T, E | — | — | BR pass | one pass per window | events 2 / 3 / 6 / 11 | F97 |
| N5 | uniform averaging: CFR rate survives pruning | T | RM+, uniform | O(1/√T) | — | — | — | — |
| N6 | weighted: Σ w g ≤ w_T Q_T + Σ_windows Σ w [g]₊ (local excess) | T | nondecreasing w | finite | — | — | the excess need not vanish with t⁵ | F99 |
| N7 | exact weighted ledger with BR completion certifies any pruned run (R-PDCFR+) | T, E | weighted faced sums | finite | BR pass | 2 accumulators per player | unweighted catch-up invalid (F100) | S10d′ |
| N8 | pruning excess enters inside the normalized ledger with transport | T | — | — | — | — | — | — |
| N9 | guard evaluable on the pruned traversal; transactional rollback exact | T, E | — | exact | — | fallback re-traversal | — | F103 |
| N10 | retained regrets and deadlines are versioned history statistics | T, E | — | — | replay | — | range change / continuation replaced (F101–F102) | S10d′ |
| N11 | pruning gain per work: KP13 −19% to −21% with an identical trajectory; Leduc 200 iterations: none or negative | E | short horizons | — | — | — | F104 | — |
| N12 | rate for pruned C-PDCFR+ with t⁵ averaging without a budget | J (open) | — | — | — | — | — | — |

## 14. Weighted pruning budgets (round after `d07e319`)

| # | Result | Label | Assumptions and domain | Guarantee | Oracle | Cost | Counterexample / caveat | Implementation |
|---|---|---|---|---|---|---|---|---|
| U1 | weighted deadline max{m : L + Δ Σ w ≤ 0}; ≈ (γ+1)× shorter than unweighted, linear in t | T, E | \|g\| ≤ Δ_I | L(a) ≤ 0 at window end | — | O(1) | measured ratio 0.05–0.08 | S10d′.4 |
| U2 | L_T(a) ≤ w_T Q_T(a) + Σ_k [L_{τ_k}]₊ (interval telescoping) | T | RM+ / CFR+, nondecreasing weights | finite | — | — | E_pp may be Θ(W) and is irrelevant | — |
| U3 | weighted deadlines preserve the unpruned rate exactly | T / C | U2; for PDCFR+ an interval bound (assumed) | rate | ledger | — | unweighted: L ends at +84.5 (F99) | S10d′.4 |
| U4 | convergence iff E/W → 0; rate iff E/W = O(B/W); θ-budget gives C ≤ (B/W)/(1−θ) | T | U2 | rate up to 1/(1−θ) | ledger | — | Leduc unweighted +44% work | S10d′.4 |
| U5 | incremental exact completion on closed windows; exact reactivation | T | opponent infosets inside D; chance fixed | exact for a; D lags | stored c(h) | O(\|hist(I)\|) per step | worse than catch-up for leaf actions (KP13) | S10d′.3 |
| U6 | opponent-plan addition: existing coordinates exact in every representation; new coordinate needs completion | T | partitions and strategy spaces of existing coordinates unchanged | exact | — | — | merged or split infosets | — |
| U7 | R-PDCFR+ guard on pruned iterates = full-game guard; certifies W NC ≤ R_x + R_y; completions enter only the decomposition | T | — | exact | — | none extra | — | — |
| U8 | signed predictive DCFR: modest Leduc gain; removing the #88 prediction is 3× better on Leduc at 800 iterations, 10³–10¹⁰× worse on KP13 | E | ≤ 2000 iterations | — | — | — | — | #88 investigation (not here) |
| U9 | PDCFR+ interval bound from an arbitrary nonnegative start | J | — | — | — | — | — | open |

## 15. Initialization and prediction (consolidation round after `d48b987`)

Details: `c5-initialization-and-prediction.md`. Executable: `c5/c5_adapt.py`.

| # | Result | Label | Assumptions and domain | Guarantee | Counterexample / caveat |
|---|---|---|---|---|---|
| V1 | Lemma A1: Σ_{(t₀,T]} w g(a) ≤ w_T Q_T(a) − w_{t₀+1} d_{t₀} Q₀(a) | T | exact #88 recurrence; any Q₀ ≥ 0, any policy rule; w_{t+1}d_t ≥ w_t (holds for α ≥ 1, γ = 5) | interval bound | F107(ii) |
| V2 | Lemma A2: ‖Q_t‖² ≤ d²‖Q_{t−1}‖² + ‖g‖² + ½‖g − m‖²; unrolled with c_T(t₀)‖Q₀‖² | T | ⟨x_t, g_t⟩ = 0; any past-measurable m | potential | F107(iii) |
| V3 | the initialization penalty is erased by a clock reset (d₀ = 0), not by discounting: c(t₀) = 0.92 at t₀ = 10 | T, E | — | O(‖Q₀‖/T) extra NC | KP13: 7 orders at 200 iterations (F115) |
| V4 | U9 → T; U3 → T for R-PDCFR+ (the guard is blind to Q₀); plain alternation as #88 | T | V1 | rate | — |
| V5 | noncircular θ-budget: M_T ≤ A_T/(1−θ), charges at creation | T | A_T nondecreasing | C_T ≤ A_T/((1−θ)W_T) | old step circular (erratum) |
| V6 | U5 erratum: public actions do not close D; exact only without opponent decisions in D | T, E | — | exact for leaf windows | Leduc 0.28 (F110) |
| V7 | prediction mechanism: Kuhn accuracy (λ* = 1); matrix games alternation stabilization (λ* < 0 yet λ > 0 wins by 10¹⁰); Leduc support and reach churn | E | ≤ 1000 iterations | — | — |
| V8 | LS-adaptive λ: undiscounted bound T; comparator O(G² log T) C; #88 C | T / C | ridge/VAW for the comparator | — | F121: error-optimal adaptation picks the worst λ on MP/RPS/RPS* |
| V9 | S11 adaptive prediction stage proposed (stability-aware criterion, λ_min > 0, depth bands, ≥ 10⁴ iterations) | R | — | — | no adoption from short horizons |

U9 in §14 is superseded by V1/V4; U3, U4 and U5 are amended by V4, V5 and V6.

## 16. Closure of C5 / S10 at `f40bd78`

* **Stage closed.** See `c5-s10-closure.md`. No further broad rounds, no changes to #88, calibration or S9, and no
  optimizer adoption. All negative results are retained.
* **General warning (F110, T + counterexample).** Public-tree closure does not imply information-set closure.
  * Incremental, cached or skipped computation over a public subtree is reusable only if every straddling infoset is
    inside it, or is versioned in the cache key.
  * Applies to pruning completion, selective deepening, continuation and price caches, and transposition-style reuse.
* **Contract amendments** (S10b, S10c, S10d′.3–.4, S10e, S10f), from Theorem A:
  * a clock reset makes reused regrets a no-op after one update;
  * a continuing clock pays c(t₀)‖Q₀‖², not removed by discounting;
  * certificates stay sound under any reuse;
  * average reuse is the cheap channel.
* **S11 adaptive prediction: deferred.** Specification in `s11-adaptive-prediction.md`. It separates prediction
  accuracy from alternation stabilization; preserves results V7–V8 and F118–F122; lists obligations O1–O7.
* **Project priority.** Experiments A–E on LP3 and LP13. Mathematical work supports that milestone only.

## 17. Depth-limited certificate and transport under exact #88 (G1, #124 stage 1)

Details: `g1-depth-limited-certificate.md`. Executable: `g1/g1_depth_limited.py`.

| # | Result | Label | Notes |
|---|---|---|---|
| G1 | W·NC(x̄^f, ȳ) ≤ Σ_I [max L]⁺ + Σ w_tΓ_t + Σ w_tD_t for any per-round public cuts, leaves and played admission; Γ = the seat updates' root values (contains the alternation term exactly), D = the domination deficit | T, E | 0 violations in 48 fixed-frontier runs, every round; supersedes O1.2 |
| G1-Q | ledger ≤ w_T Σ_I max_a Q_T(I,a), with rows entering, leaving and re-entering | T, E | Lemma A1 across gaps |
| G1-P | played average: + Σ K\|x̄ − x̄^f\|; a priori ≤ 2(w_T/W)ΣK for a fixed continuation without admission | T, E | the O(Uw_T/W) shift of Thm 6.1 belongs to the played average only |
| G2 | frontier changes: continuing clock, no transport term; reset with fictitious weight λW_τ, concatenated ledger; ledger-free transport by convexity with NC measured in the current game | T, E | 0 violations in 36 runs; supersedes O2.1 |
| G2d | final-continuation deployment needs v^t ≥ B(ρ_final) | C | counterexample: KP13 200/200, LP3 8/100 rounds |

## 18. Interface reuse and closure (G4, #124 stage 4)

| id | statement | label | evidence |
|---|---|---|---|
| G4-T1 | typed per-rival-type caps Σ_o m′_o t_J(o) bound B_J at every entry range (one history per (J, o)); exact zero at zero mass | T, E | 0 violations under range changes on KP13/LP3/LD4; 741/741 exact zeros |
| G4-T2 | scalar caps need repair after range changes; typed caps only after continuation replacement or cut change; witnesses are lower bounds always | T, E | scalar 60–100% violated; typed violated only under replacement |
| G4-T3 | contraction caps are exact by composition through the trunk best response | T, E | max slack 0.0 |
| G4-T4 | information-set-closed regions keep their interface; public-closed regions need not (F110) | T, E | drift 0.0 vs 0.35–0.87 |
| G4-N1 | continuation-policy / inner-state transport across deepening does not accelerate | E (negative) | KP13 +6–15% work; LD4 final bound 0.205 vs 0.156; state transport floors KP13 at 7.5e-3 |
