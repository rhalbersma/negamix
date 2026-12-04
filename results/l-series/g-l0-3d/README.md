<!-- SPDX-License-Identifier: BSL-1.0 -->
# G-L0/3d: data-distribution and deployment audit

**Branch:** `claude/l-series-3d`, stacked on `claude/l-series-3c` (#141).

**Unchanged by this branch:**
- #138, #140, #141: no commits to their branches.
- Codex's pinned LD4 modules.
- `lseries_deploy.py` (the G-L0/3c S1-RS reference). It is audited here through a subclass, not modified.

**Not done:** neural training, full-scale datasets, new optimizers, a native port, LP optimization, full-scale F9.

**Tests:** `pytest training/test_lseries_3d.py` gives 19 passed in about 40 s, single thread at nice 19. The 3c and gate suites still pass; see the PR.

## Part A: trajectory-distribution correctness (`lseries_trajectory.py`, `trajectory_audit.json`)

**Finding [tested]: the G-L0/3c generator was not self-play.**

`lseries_dataset.trajectory()` (schema v1) redrew the acting private type **uniformly at every decision**. A public action a was therefore taken with probability mean_h σ(a|h). This semantics:
- ignores the acting seat's posterior;
- is not a stated coverage distribution either;
- can take actions of probability zero under the current PBS.

Persistent-deal self-play draws one deal (h0, h1) ~ chance per episode and plays each seat's own type. Its public-node law is P(n) = r_0(n)ᵀ C r_1(n), with the Bayes posterior C ∘ r_0 r_1ᵀ / P(n).

**Three independent computations agree for self-play.** The closed form, explicit enumeration over deals, and the persistent sampler agree:
- closed form vs enumeration: ≤ 1e-16 on KP3 and LD4, with and without exact-zero actions;
- sampler: χ² p = 0.07–0.89 on terminals and on (node, deal) posterior cells, 2¹⁵ samples.

**Fixed-profile results** (random behaviour profile; "zeros" = 30 % of (type, action) entries set exactly to 0):

| game | zeros | TV(v1 law, self-play) | v1 mass on probability-zero terminals | v1 sampler χ² vs self-play | v1 sampler vs its own exact law |
|---|---|---|---|---|---|
| KP3 | no | 0.069 | 0 | p ≈ 1e-253 | p = 0.60 |
| KP3 | yes | 0.107 | 0 | p = 0 | p = 0.98 |
| LD4 | no | 0.050 | 0 | p ≈ 1e-236 | p = 0.66 |
| LD4 | yes | 0.092 | **0.0099** (29 zero-probability public nodes) | p = 0 | p = 0.06 |

**Re-solving generator, exact.** I enumerated the actual generator exactly, branching over the sampled iteration t (`played_only`, T = 16) and over actions:

| game | scope | path signatures | TV(v1, self-play) | sampler χ² vs own exact law (persistent / v1) | v1 sampler vs self-play exact |
|---|---|---|---|---|---|
| KP3 | full game | 31 | **0.045** | p = 0.51 / 0.22 | p = 0 |
| LD4 | first subgame | 47 | 3e-17 | p = 0.87 / 0.61 | p = 0.61 |
| LD4 | first two subgames | 4,065 | **0.079** | p = 0.81 / 0.34 | p = 3e-4 |

On the first LD4 subgame each seat acts once from a uniform range, so the two laws coincide there. They diverge as soon as a seat acts a second time.

**Coverage vs self-play.** v1 is now named for what it is: an off-policy behaviour (`deal='uniform_type'`), kept only for archival reproduction. The deliberate coverage sampling is the four per-PBS **variants**: reached, rare type, exact-zero own reach, zero rival mass. v2 applies these to PBSs drawn from genuine self-play trajectories, and the v2 manifest says so.

**Correction.**
- `trajectory(..., deal='persistent')` draws the deal first from the env stream, then plays own types. It is the default of `build()`.
- **Schema `lseries-pbs-values/v2`.**
- **v1 is reproducible bit for bit** with `deal='uniform_type'`:
  - KP3 a13b3d95…6944 is recomputed in the tests.
  - LD4 ef8982a7…8492 was recomputed in `dataset/ld4_v1_recheck.json`.

**Empty ranges and zero-probability states [tested]:**
- Self-play never records a PBS with an empty range or r_0ᵀ C r_1 = 0. This is checked on 64 KP3 trajectories and 8 two-subgame LD4 trajectories.
- The v1 law puts mass 0.0099 on probability-zero LD4 terminals.
- In the dataset, empty ranges occur only in the deliberate `zero_rival_mass` variant. There they are flagged (`empty_range`), the corresponding types are masked (M = 0), and their values are 0.
- Own-zero types with rival mass remain unmasked.

## Part B: S1-RS numerical audit (`lseries_s1audit.py`, `s1rs_audit.json`)

`S1Audit` subclasses the 3c `S1Run`. Each item below is checked with code independent of the gadget LP:

1. **Gadget constraints.** For every (leaf, seat p), the rival's typed BR values against the *reconstructed behavioural* continuation (via `traverse`, not the LP duals) are compared with V̄_J.
2. **The D term, per round.** D_t = Σ_p Σ_h r_p[h] max over p's trunk paths of Σ_J [B_J − ℓ^on_J]⁺. Here B is p's typed BR value against the rival's completed continuation, and ℓ^on is the theorem-literal learning value, the completed **on-policy** value.
3. **Gadget-side term E.** E is the rival's gain from measured gadget violations, in the same max-path form.

The full bound checked is W·NC ≤ regret + W·E + Σ w D, term by term.

**Learning-value variants:**
- `leaf='br'`: the G-L0/3c runs, where ℓ is the oracle BR value.
- `leaf='onpolicy'`: the theorem-literal variant.

**Grid:** 6 cases × floor {off, on} × leaf variant × completion {exact-zero, threshold 1e-9} = 48 runs, plus adversarial fixtures. It covers:
- both seats gadgeted at every leaf;
- P1 roots: KP3 (0,), LD4 (1,) and LD4 (3,);
- nested zero / 1e-80 sets in both seats' ranges and inside the trunk.

**Results** [tested, one deterministic run per cell]:

**The full bound holds in all 48 runs.**

**The regret-only certificate fails in 5 runs.** All five use the theorem-literal on-policy leaves with exact-zero completion and floor-level reaches. NC exceeds the regret term by 0.049–0.21 (table below).

| case | floor | NC | regret term | D_cum/W | E | ε_LP |
|---|---|---|---|---|---|---|
| LD4 (3,), uniform | on | 0.263 | 0.051 | 0.553 | 0.434 | 0.074 |
| LD4 (3,), nested zero + 1e-80 | on | 0.075 | 0.026 | 0.100 | 0.100 | 0.051 |
| LD4 (1,), seat1 1e-80 + zero | off | 0.150 | 0.083 | 7e-18 | 0.107 | 0.054 |
| LD4 (1,), seat1 1e-80 + zero | on | 0.151 | 0.042 | 0.250 | 0.229 | 0.124 |
| KP3 root, uniform | on | 0.173 | 0.046 | 0.634 | 0.634 | 0.634 |

What this means:
- **The D and E terms are genuinely needed.** They are not slack in the proof. The excess is charged by D, by E, or by both: in LD4 (1,) with the floor off, D ≈ 0 and the gadget term E = 0.107 carries it, because V̄ built from on-policy values is unattainable at the zero and 1e-80 rival types.
- **The max over trunk paths is what gives D its size.** D takes the maximum over p's trunk realizations, so leaves reached only at 1e-80 trunk probability enter at full weight. D/W therefore reaches 0.55, although the same Lemma R1 gaps weighted by *actual* reach are about 1e-80.
- **With threshold-1e-9 completion every cell is clean:** D/W ≤ 7e-18 and ε_LP = 0. The regret-only certificate then holds.

**The G-L0/3c `br` variant passes the regret-only certificate in every cell,** including exact-zero completion with the floor. There, D measured against on-policy values is non-zero (up to 0.51) but is not the learning value, so it is reported as a diagnostic only.

**Gadget feasibility under floating point:**
- **Typical cases.** ε_LP = 0 in every `br` run, and the independent check finds violations ≤ 1e-16.
- **Random extreme-range LD4 fixtures** (1e-12…1, exact zeros). ε_LP = 0, but the independently measured violation is up to **3.6e-8** (HiGHS feasibility tolerance), giving E up to 1.8e-8. The regret-only inequality then holds only to 1.7e-13, which is inside the test tolerance; the full bound with E holds.
- **Conclusion.** A reported zero slack does not mean exact feasibility. Production certificates must add the measured E (or V̄ − tolerance) rather than trust ε_LP = 0.
- **Uniform-slack objective.** One infeasible floor-level rival type forces ε for every type, so the uniform-slack objective (my 3c choice) is not robust to such types. Range-weighted per-type slack would match E. This is noted only, not changed.

**Adversarial V̄ fixture:**
- **KP3.** Lowering one rival type's V̄ below anything attainable is detected: ε_LP = 0.0036 and an independent violation of 0.0036, identical to 1e-16, with E = 0.0073.
- **LD4 (3,).** The same perturbation (0.002·W) left the constraint slack, so nothing was detected, correctly.

**Scope.** Alternating updates (`lcfr-upstream`, Γ ≠ 0) are outside the claimed guarantee and were not run.

## Part C: L1 handoff (`kink_fixtures.json`, `dataset/*_v2`, spec §8)

**Read:** #142 (G5-EQ), in particular EQ1/EQ2, the A.5 counterexamples, A.6 and A.7 (O-1).

**Selection stays pluggable** (`SELECTORS`; `lp-highs-br/v1-provisional`).

**Fields added in schema v2:**
- `typed_min`: min over Y* of each type's BR value (#142's right derivative), as a **diagnostic, not a target**;
- `selection_excess` = value − typed_min;
- `reached_kink`: a reached type with excess > 1e-7, i.e. **certified** non-uniqueness, since both ends are attained;
- `offsupport_min_joint_gap`: an instance check of whether one rival equilibrium attains all off-support minima;
- `joint_residual` and `jointly_realizable`: whether the selected target vector is the on-policy value of **one** completed equilibrium pair.

**Reached-type kink fixtures [tested]:**
- **KP3 root, uniform ranges.** Seat 1's Q type (reached, own reach 1) ranges over [−1/27, 0] per unit rival mass. The LP selects the max end.
- **Coordinate-wise minima are not jointly feasible.** Seat 1's per-type minima sum is 0.111 (cf) below anything one equilibrium attains: a reached-type counterexample to taking coordinate-wise minima as a target.
- **Seat 0** is unique there (gap ≤ 3e-9 = LP tolerance).

**Smoke v2 datasets:**

| dataset | examples | sha256 | jointly realizable | certified reached kinks | off-support minima not jointly attained |
|---|---|---|---|---|---|
| `kp3_smoke_v2` | 72 | 3f56c68b…51f3 | 72 / 72 (residual ≤ 6e-17) | 13 type-entries | 6 of 61 seat-examples (up to 0.111) |
| `ld4_smoke_v2` | 104 | 3dec96a1…a0 | 102 / 104 | 90 | 21 of 74 (up to 0.203) |

**The 2 non-realizable LD4 examples** are `rare_type` PBSs with a reached type at 2.9e-7 reach. Their completed counterfactual regret is 0.003, which is #142 A.7 (E1)'s δ/ρ amplification at small positive reach. They are flagged, not dropped.

**Off-support minima vs O-EQ1.** On these smoke PBSs, the off-support minima are **often not jointly attainable** by a single rival equilibrium. This is an instance-level observation relevant to G5-EQ's O-EQ1, not an attempt to resolve it. I did not adopt minima as targets.

## Remaining obligations

| item | status |
|---|---|
| L1 selection convention | G5-EQ; open. v2 records the provenance needed under any convention |
| S1-RS with alternating updates | outside the guarantee; not run |
| S1-RS certificate for production | must charge the measured E and D; ε_LP = 0 is insufficient |
| full-scale datasets, model code, training | not started (not authorized) |
| v1 datasets | archival only; do not train on them (not self-play) |

## Reproduce (about 4 min in total)

```text
python training/lseries_3d_run.py a results/l-series/g-l0-3d/trajectory_audit.json
python training/lseries_3d_run.py b results/l-series/g-l0-3d/s1rs_audit.json
python training/lseries_3d_run.py c results/l-series/g-l0-3d/kink_fixtures.json
python training/lseries_dataset.py results/l-series/g-l0-3d/dataset/kp3_smoke_v2 kp3 8
python training/lseries_dataset.py results/l-series/g-l0-3d/dataset/ld4_smoke_v2 ld4 8
python training/lseries_dataset.py results/l-series/g-l0-3d/dataset/ld4_v1_recheck ld4 8 uniform_type
```
