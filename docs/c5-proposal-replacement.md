<!-- SPDX-License-Identifier: BSL-1.0 -->
# C5 addendum: external replacement of the current policy in PDCFR+

This note is stacked on `docs/c5-followups.md` (#95).
* #88 is untouched, no production code is changed, and no calibration is run.
* Proposal *training* is Codex's track, and C6 certificate construction is ChatGPT's. This note
  addresses only the convergence question: what PDCFR+'s guarantee says when its current policy is
  replaced from outside.

**Labels.** As in the parent notes:
* **T**: theorem with proof.
* **C**: conditional result, or relies on an imported bound.
* **J**: conjecture.
* **E**: executed check.
* **R**: recommendation.

**Executable:** `research/c_series/c5/c5_proposal.py` (numpy and scipy, about 5 s). Output is in
`c5_proposal_out.txt`.

**Trigger: Codex, LD6 Phase C.**
* Replacing the certified teacher's current policy by a dormant proposal network (reach-weighted
  TV ≈ 0.378) gave immediate current-policy exploitability ≈ 0.6 native units on both seeds.
* Subsequent playing-network fitting propagated the disturbance.
* An exact-first-proposal control reproduced Phase B bitwise.

## 1. The question is ill-posed until one says where the proposal enters

Write x_t for the iterate PDCFR+ would produce, and x̃_t for the policy actually used. A replacement
can enter at three places, and they have different mathematics:

| Mechanism | Rival faces x̃ and average accumulates x̃ | Regret baseline | Accumulator R |
|---|---|---|---|
| **shadow** | yes | ⟨g, x_t⟩ (internal) | untouched |
| **played** | yes | ⟨g, x̃_t⟩ (played) | updated with the shifted regrets only |
| **state** | yes | ⟨g, x̃_t⟩ | **overwritten** so that the internal iterate equals x̃, i.e. the cumulative regrets (or predictive innovations) are rewritten from the proposal |

**Representing a policy is not overwriting an accumulator (correction, after Codex's code-path
audit at `abeadc66`).**
* Classification by *source* is wrong: a neural network supplying the current policy does not by
  itself make a mechanism state. The classification is by **write target**.
* A proposal written into the **current-policy buffer**, with cumulative regrets, innovations and
  realization averages untouched, is **played**. This holds even if the network that produced it
  was fitted to earlier iterates, and even if the next proposal again comes from a network.
* **State** means the proposal (or a network's output) is written into R or into the predictive
  innovation, so that PDCFR+'s own future reconstruction follows the proposal.
* Codex's audit shows that every implemented phase (C, D and E) is **played**: one insertion into
  `state[0]` per 17-round batch, centering on the played row, the accumulators untouched, and a
  revert to the kernel's reconstruction at the seat's next update.
* State is kept here as a **theoretical negative control**: it is the mechanism that would turn
  per-batch insertions into compounding error. It does not describe the code.

When x̃ = x, all three coincide with plain PDCFR+. That is exactly why the exact-first-proposal
control reproduced Phase B bitwise. The disturbance is the proposal error, not the replacement code
path.

**Error measure.** Use the own-reach-weighted TV, Ω_t = Σ_I π_i^{x̃_t}(I) · TV(x_t(I), x̃_t(I)).

**Lemma 1.1 (per-round cost) — T.** For any rival profile and payoffs in [−U, U]:

  |ε_t| ≤ 2U·Ω_t,   where ε_t := ⟨g_t, x_t − x̃_t⟩.

*Proof.*
1. Performance difference, top-down over own infosets:
   ⟨g, x − x̃⟩ = Σ_I π_i^{x̃}(I) Σ_{h∈I} π_{−i}(h)·⟨v^x(h, ·), x(I) − x̃(I)⟩.
2. Each inner product is ≤ 2U·TV_I.
3. Σ_{h∈I} π_{−i}(h) ≤ 1.

Ω_t is computable **before** the rival's next iterate is known. ∎

**Current iterate.** Regret guarantees say nothing about the current iterate. Parent part 1,
Lemma 1 gives NC(x̃, y) ≤ NC(x, y) + 2U·Ω (with Ω the reach-weighted TV that lemma uses).
* With a certified teacher, NC(x, y) ≈ 0. The reported 0.6 at Ω = 0.378 is therefore consistent
  iff U ≥ 0.79 native units.
* If LD6's payoff bound is smaller, the TV normalization or reach weighting used for 0.378 differs
  from Lemma 1's. That is worth a one-line check on Codex's side; it is not a contradiction of
  this note.

## 2. Does the guarantee survive arbitrary replacement?

**No, for arbitrary persistent replacement (T, E).**
* *Counterexample.* Propose x̃_t = (1 − D)·x_t + D·e_worst every round, where e_worst is the worst
  action against the rival's current iterate. The played sequence then has linear regret, and
  NC(average) stalls.
* *E (6×6, seed 11).* D = 0.378 constant gives NC flat at:
  * shadow: 0.239;
  * played: 0.414;
  * state: 1.05 → 1.39, **growing**.

**Yes, for a finite disturbance (T, E).** Details are in §4.

## 3. Proposal replacement as an inexact step with an explicit penalty

**Theorem 3.1 (shadow: exact additive penalty) — T, E.** For any regret minimizer, any weights
w_t, and any proposals:

  Reg_w(x̃_{1:T}) = Reg_w(x_{1:T}) + Σ_t w_t·ε_t ≤ Reg_w(x_{1:T}) + 2U Σ_t w_t Ω_t .

*Proof.* Regret is max_z Σ w⟨g, z⟩ − Σ w⟨g, x̃⟩. Add and subtract Σ w⟨g, x⟩. ∎

The internal minimizer's guarantee is untouched because its state never sees x̃.

*E.* The identity holds to 1.4·10⁻¹⁶·W across 8 runs.

**Proposition 3.2 (played = inexact predictive step) — T (representation), C (bound imported).**

*Representation.*
* PDCFR+ plays x_t ∝ [d_t R_{t−1} + m_t]_+ with prediction m_t (the last instantaneous regret).
* For any x̃ in the simplex and any λ > 0, the prediction m̃_t := λ x̃ − d_t R_{t−1} gives
  [d_t R_{t−1} + m̃_t]_+ ∝ x̃.
* With the played baseline, the accumulator update R_t = [d R_{t−1} + r_t]_+ is exactly PDCFR+'s
  update with prediction m̃.
* So "played" replacement **is** predictive PDCFR+ with a different prediction. No state is
  corrupted.

*Bound.* The predictive regret-matching+ bound (Farina, Kroer and Sandholm, AAAI 2021; with
discounting and weights, Xu et al., IJCAI 2024) is O(√(Σ_t ‖r_t − m_t‖²)). It holds for **every**
prediction sequence, so the penalty is explicit:

  Σ_t ‖r_t − m̃_t‖² with min_λ ‖r_t − m̃_t‖ = dist(d R_{t−1} + r_t, ray(x̃_t)) ≈ ‖R_{t−1}‖·sin∠(R_{t−1}, x̃_t).

Since ‖R_t‖ = O(U√t), the penalty is O(Σ_t t·θ_t²), where θ_t is the angular error. The regret
is O(√(Σ_t t θ_t²)), which is o(T) iff the t-weighted mean of θ_t² → 0.

*Caveat.* The imported bound's exact constants and discount form are not re-proved here, hence C.

**Proposition 3.3 (state: accumulator corruption is *not* a predictive step) — T for RM+, C for PDCFR+.**
* A rewrite R′_t = R_t + Δ_t changes the accumulator itself, and no prediction does that.
* For RM+ with a norm-preserving rewrite (‖R′‖₂ = ‖R‖₂), the cross term vanishes, so
  ‖R_T‖² ≤ Σ‖r_t‖².
* Then Σ_t r_t = R_T − Σ_t Δ_t − (clipping, ≥ 0) gives

  Reg_T ≤ ‖R_T‖_∞ + Σ_t ‖Δ_t‖_∞ ≤ 2U√(nT) + c_n Σ_t ‖R_t‖·Ω_t = O(U√(nT) + U Σ_t √t·Ω_t).

* *Sufficient condition:* Σ_t √t·Ω_t = o(T), for example Ω_t = O(t^{−k}) with k > 1/2.
* *Why it compounds:* the error is multiplied by the accumulator's size, and the next proposal is
  made relative to an already-corrupted iterate. This is how an *accumulator-writing* design would
  propagate a disturbance. The implemented LD6 path does not write accumulators (§4, corrected).
* The weighted and discounted extension to PDCFR+ is C; it is supported by E below.

## 4. Finite initialization disturbance versus persistent error

**Theorem 4.1 (finite disturbance) — T (shadow), T for RM+ / C for PDCFR+ (state).** Suppose
proposals differ from x only at finitely many rounds S. Then:
* **Shadow:** the extra term in W·NC(average) is ≤ 2U Σ_{t∈S} w_t Ω_t, which is O(w_{t_0}/W_T) → 0.
  With w = t⁵ and t_0 = θT, its share is ≈ 12U Ω θ⁵/T.
* **Played:** one round's regrets are shifted by ε_t·𝟙, which perturbs the state by ≤ √n·2UΩ.
  Thereafter the run is genuine PDCFR+ from a perturbed state, at cost O(w_T·UΩ)/W_T → 0.
* **State:** one rewrite of size ‖Δ‖ ≤ c‖R_{t_0}‖Ω costs O(w_T·U√t_0·Ω)/W_T → 0. It is larger by
  a √t_0 factor, and the current iterate remains disturbed until the regrets re-accumulate.

*E.*
* Early (t_0 = 50): all three modes reach NC ≈ 10⁻¹³ at T = 4000, against a 10⁻¹⁵ baseline.
* Late (t_0 = T/2): NC decays like 1/T (shadow 1.6e‑4 → 7.4e‑6, state 3.9e‑4 → 1.6e‑5). This is
  within Theorem 4.1's 12UΩθ⁵/T ≈ 1.4e‑1/T.

**Theorem 4.2 (persistent error) — T (shadow), C (played, state).**
* **Shadow:** NC(average) ≤ (native terms) + 2U·Σ_i Ω̄_{i,T}, where the sum is over the seats that
  receive proposals and Ω̄_{i,T} = Σ_t w_t Ω_{i,t} / W_T is the w-weighted Cesàro mean. Convergence iff Ω̄_T → 0, which is sufficient whatever the error's
  direction.
  * With w = t⁵, the weights concentrate on the last ≈ T/6 rounds, so effectively Ω̄ is the
    **recent** error.
  * Constant Ω leaves a floor of ≈ 2UΩ (E: 0.239 ≤ 0.756).
* **Played:** the t-weighted mean of θ_t² → 0 (Proposition 3.2).
* **State:** Σ √t·Ω_t = o(T), i.e. faster than t^{−1/2} (Proposition 3.3). Constant error can
  exceed the per-round Lipschitz budget through compounding (E: 1.39 > 2U·0.378).

| Ω_t = 0.378·t^{−k}, adversarial | shadow NC at T = 250 → 4000 | played | state |
|---|---|---|---|
| k = 0 | 0.239 → 0.239 | 0.414 → 0.414 | 1.05 → **1.39** |
| k = 0.25 | 3.1e‑2 → 1.5e‑2 | 3.7e‑2 → 1.8e‑2 | 0.27 → **0.66** |
| k = 0.5 | 8.1e‑3 → 9.9e‑4 | 9.4e‑3 → 1.2e‑3 | 9.5e‑3 → 1.2e‑3 |
| k = 1 | 2.9e‑4 → 1.7e‑5 | 3.4e‑4 → 2.1e‑5 | 3.3e‑4 → 2.1e‑5 |

Random-direction persistent proposals (TV 0.378): shadow 0.037 → 0.032, played 0.12 → 0.048,
state 0.23 → **0.36**.

The k = 0.25 row is the separating case: shadow and played converge, while state diverges. That is
consistent with the sufficient thresholds k > 0, k > 0, k > 1/2. Necessity of k > 1/2 for state is
**J**; the bound is sufficient only.

**Reading of the LD6 finding (corrected after Codex's audit at `abeadc66`).**
* **Mechanism.** The implementation is **played**, with one insertion per 17-round batch. It is not
  state. The earlier reading here ("propagation through fitting is the state mechanism") was a
  misclassification by source, and is withdrawn.
* **Optimizer side.** Per-batch played insertions are a periodic sequence of inexact predictive
  steps. Their convergence conditions, stated for the actual #88 recurrence, are in
  `docs/c5-alternation-played.md`. The exact teacher stays below the strategic gate at
  α = 1/4096, which is consistent with small insertion terms there.
* **Deployment side.** The observed post-fit deployment exploitability (51.21/16.01 milli-native
  Played, 51.24/16.20 Shadow) is nearly identical under played and shadow. Mechanism therefore
  does not explain it. The target-sensitivity trace points instead to the **supervision channel**:
  * conditional policy targets change by TV ≈ 0.99 at rows with own reach 7.6e‑9 to 8e‑8;
  * the mass-weighted change is < 4e‑6;
  * the targets are fitted with per-row (uniform conditional) supervision.
* That channel is analysed separately in `docs/c5-supervision.md` (inverse-mass target sensitivity,
  gradient propagation through shared parameters, and strategic weighting). Which target head
  carries the effect is Codex's ablation; this note claims no causal attribution.
* The immediate current-policy exploitability is still the current-iterate effect of Lemma 1. The
  average guarantee does not cover it.

## 5. Does guarded or diminishing admission recover the guarantee?

**Theorem 5.1 (ledger guard) — T, E.**

*Setting.* Shadow mode, with any budget sequence B_t.
* Keep the a-posteriori ledger L_t = Σ_{s≤t} w_s ε_s. It is exact once g_s is known.
* Admit the proposal at round t iff L_{t−1} + 2U w_t Ω_t ≤ B_t. Otherwise play x_t.

*Claim.* L_T ≤ B_T, so Reg_w(x̃) ≤ Reg_w(x) + B_T. With B_T = o(W_T), convergence holds for
**arbitrary** proposals. The rate is max(native rate, B_T/W_T).

*Proof.*
1. By Lemma 1.1, ε_t ≤ 2UΩ_t. Rejected rounds add 0.
2. Beneficial proposals (ε < 0) credit the ledger. ∎

*E.* Persistent adversarial proposals, B_t = U W_t/√t:
* NC 4.2e‑2 → 1.3e‑2, which is the budget rate.
* 679 of 3999 admitted. Ledger/W = 1.42e‑2 ≤ budget/W = 1.58e‑2.

*E (control).* Near-equilibrium proposals x* + 10% noise:
* 93% admitted, but NC is budget-limited (1.3e‑2 at T = 4000). The internal iterate reaches
  ~10⁻¹⁵.
* The ledger measures proposals **relative to the internal iterate**, not to equilibrium. Once
  PDCFR+ has overtaken the proposer, a fixed-quality proposer only consumes budget.
* To preserve the native rate, use B_t ∝ w_t (so B_T/W_T = O(1/T)), or stop admitting once ε_t > 0
  persistently (R).

**Proposition 5.2 (diminishing mixing) — T (shadow), C (state), E.** Play
x̃_t = (1 − β_t)x_t + β_t p_t.
* Then Ω_t ≤ β_t, so shadow and played converge for **arbitrary** p_t iff the w-weighted mean of
  β_t → 0.
* State mode needs β_t = o(t^{−1/2}), by Proposition 3.3.

*E.* Against adversarial proposals:
* β = t^{−0.5}: shadow 9.9e‑4, state 1.2e‑3.
* β = t^{−0.25}, state: diverges (0.66).

So diminishing admission recovers the guarantee **only if it also gates writes to the accumulator**
at the faster rate.

**Remark 5.3 (re-weighting the average instead) — T.** Down-weighting proposal rounds in the
*average* only does not help.
* The rival's values were computed against x̃, so averaging x instead creates exactly the pairing
  mismatch of `docs/c5-followups.md` §1 (rule (C)).
* The mismatch is the same 2U Σ w Ω.
* Proposal error can be moved between the regret and the pairing terms, but not removed.

**Remark 5.4 (alternation and safeguards) — C.**
* Under alternation, the Phase B alternation term J_t is computed from played iterates. A
  replacement changes it by ≤ 2U w_t(Ω_t + Ω_{t+1}).
* A B-type safeguard therefore keeps its guarantee only if it is applied **after** proposal
  admission, to the iterates actually played.

## 6. Answers

1. **Does the PDCFR+ guarantee survive arbitrary replacement?**
   * Not for arbitrary persistent replacement. The counterexample makes NC stall, and under state
     mode it grows.
   * Yes, asymptotically, for any finite disturbance, in all three mechanisms.
   * Never for the current iterate.
2. **Can replacement be treated as an inexact predictive step?**
   * Yes for the **played** mechanism: it is exactly PDCFR+ with prediction λx̃ − dR, and the
     penalty enters the predictive bound's Σ‖r − m‖² term.
   * In **shadow** form the penalty is even simpler: an exact additive Σ w ε, bounded by
     2U Σ w Ω.
   * **No** for the state mechanism. Accumulator rewrites are not predictions, and their penalty
     scales with ‖R_t‖ ~ √t.
3. **Sufficient conditions on cumulative error:**
   * shadow: Σ w_t Ω_t = o(W_T);
   * played: the t-weighted mean of θ_t² → 0;
   * state: Σ √t·Ω_t = o(T).
   With w = t⁵, "cumulative" means "recent".
4. **Do guarded or diminishing admission rules suffice?** Yes for shadow and played:
   * the ledger guard with budget o(W) recovers the guarantee for arbitrary proposals, at rate
     max(native, B/W);
   * mixing with β_t → 0 (w-Cesàro) also recovers it.
   For state-mode architectures, the guard or the decay must also govern accumulator writes, at
   rate o(t^{−1/2}).

**Recommendation (R).**
* Keep PDCFR+'s accumulators authoritative, and let proposals affect only the played iterate
  (shadow), with a ledger guard.
* A playing network may represent the current policy (played insertion) without touching the
  accumulators. That is the implemented design, and it is covered by the played results.
* Only a design that writes network outputs into R or the innovations would be state, and would
  need the o(t^{−1/2}) gate.

## 7. Fixture for `claude/native-adversarial`

**F4:** the 6×6 game, seed 11. Assert:
* (a) Theorem 3.1's identity to 1e‑12·W;
* (b) the k = 0.25 separation: shadow NC decreasing, state NC increasing from T = 250 to 4000;
* (c) guard ledger ≤ budget at every round;
* (d) all modes coincide bitwise when x̃ = x. This is the analogue of Codex's exact-first-proposal
  control.

## 8. Status

| Result | Label |
|---|---|
| Lemma 1.1; Theorem 3.1; Theorem 5.1; Remark 5.3 | T, E |
| Proposition 3.2: representation T; penalty bound imported | C |
| Proposition 3.3 and Theorem 4.1 (state): RM+ T; PDCFR+ weighted and discounted | C, E |
| Theorem 4.2 (shadow) | T, E |
| Theorem 4.2 (played, state); Proposition 5.2 (state) | C, E |
| Necessity of k > 1/2 for state mode | J |
| LD6 reading | Corrected: played, not state; deployment effect attributed to the supervision channel as a hypothesis (see `c5-supervision.md`) |
