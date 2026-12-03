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
| S8 | S_pd ≤ S_str, both sound deployment certificates | T, E | one rival BR pass | **fit admission (ε_fit)** | constrained §1 |
| S9 | Margin-local inactivity; active sets = subgradient support | T | one rival pass per refresh | active-set training | constrained §2 |
| S10 | No reach/mass/target/margin-only weighting is capacity-optimal | T, E | — | use constrained fitting | constrained Proposition 3.1 |
| S11 | A sound certificate is not an optimal objective (S_str-constrained ≠ optimum) | T, E | — | use the tightest certificate | constrained Proposition 3.2 |
| S12 | Composable budgets ε_opt + ε_fit | T | — | **controller architecture** | constrained §6 |
| S13 | Dual convergence; local sensitivity under a fixed active set | C (imported) | — | — | constrained §2, §4 |
| S14 | Primal–dual with Adam inner loops | J | — | — | constrained §8 |
| S15 | LD6 deployment exploitability via the uniform-supervision or Adam-exclusive channel | C (hypothesis) | — | Codex factorial | supervision §4, Adam §2 |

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
