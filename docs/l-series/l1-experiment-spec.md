<!-- SPDX-License-Identifier: BSL-1.0 -->
# L1 experiment specification: frozen-teacher PBS value learning (draft, not started)

**Status:** specification only.
- **Gate.** Neural training is blocked until the equilibrium-selection convention for off-support types is agreed in G5-EQ (#139 thread; #140 §5). The current `lp-highs-br/v1-provisional` selector is a placeholder.
- **Data.** Datasets come from `training/lseries_dataset.py` (schema `lseries-pbs-values/v1`).

## 1. Task

**Supervised regression.** Learn exact typed counterfactual values at a public belief state (PBS):
- **Input:** public state, raw ranges r[2, H] and normalized beliefs b[2, H].
- **Output:** per-seat, per-type conditional values v/M (seat units) on masked-in types.
- **Teacher:** frozen; the dataset is generated once, hashed and versioned.

**Games and sources.**
- KP3 and LD4.
- PBSs from sampled solver trajectories (`trajectory`), plus four controlled variants per PBS:
  - `reached`;
  - `rare_type` (one type at 1e-6 of the mean);
  - `exact_zero_own`;
  - `zero_rival_mass`.

**Splits.**
- Whole trajectories go to either train or validation, so no PBS of a validation trajectory appears in training.
- A third, held-out **test** set uses a different entropy and is drawn only once, for the final report.

## 2. Targets and masks

**Target.** The conditional value c = v / M, where M_s(h) = Σ_o C[h, o] r_{1−s}(o).
- The counterfactual value is reconstructed as M·ĉ for search use.
- Range invariance (I3) is then exact by construction for the target, and is tested for the model.

**Mask.** The mask is exactly `M > 0`. **A type is never masked because its own reach is zero.** Such types keep their best-response (deviation) values, which carry the #135 / #137 information.

**Provenance.** Every example records:
- the selector name and version;
- the primal–dual gap;
- the leaf NashConv of the selected profile;
- the completed counterfactual regret.

A model's version records the dataset hash it was trained on.

## 3. Baseline model: frozen-teacher MLP

**Architecture.**
- **Input:**
  - a one-hot public node (or the existing public-feature bag for LD4, `ld6.features`);
  - normalized beliefs b[2, H];
  - log-mass features log(1e-300 + Σ r_s);
  - own-zero flags.
- **Body:** a 2-layer MLP (width 128) with ReLU.
- **Output:** 2·H values; a masked MSE on c.

**Training protocol.**
- Fixed seeds, 3 replicates.
- Early stopping on validation loss only.
- No architecture tuning beyond this (per the G-L0/3c budget).

**Comparison: MLP to NNUE.** Same data, same masks, same metrics. NegamixNNUE (`negamix_b` features) with the same parameter budget (±10 %) and matched work (§5).

## 4. Metrics

Each metric is reported separately for **reached** types (own reach > 1e-9), **rare** types, **exact-zero-own** types and per game, on validation and test.

**A. Regression error. Not a strategic quantity.**
- Masked RMSE and max-abs error of c, and of M·c (counterfactual units).
- Calibration slope of ĉ against c.
- Range invariance: the maximum change of ĉ under rescaling of either range (I3).

**B. Strategic decision loss. The primary metric.**
- **Leaf-substitution exploitability.** At held-out PBSs, run depth-limited CFR-D (`lseries_kernel.Solver`) with the learned leaf values and with exact leaf values, at the same T, horizon and schedule. Deploy with explicit accumulation (deployment (a), `lseries_deploy`). Report the exact NashConv difference in the full subtree.
- **Best-response gap per type.** For each type, the counterfactual best-response value of the learned-leaf deployment minus the exact-leaf deployment, split into reached and off-support types. This is where errors in off-support values show up as exploitability.
- **Root-to-leaf ReBeL loop on LD4.** The F9-style mixture exploitability at the reduced scale T = 64 with 32 repeats, with learned leaves against exact leaves. Do **not** use the exact LP at full scale.

**C. Target stability (diagnostic).** For each PBS, the teacher spread across equilibrium selections (#140 §5). A model error below the teacher's own selection spread on off-support types is not meaningful. Report errors relative to that spread.

## 5. Matched-work accounting

**Work units:**
- leaf evaluations (one model forward per PBS query, or one LP);
- solver half-steps;
- model multiply-accumulates (MACs) per query;
- training examples consumed;
- wall time (single thread, nice 19). Wall time is reported but never used to rank methods.

**Comparisons.** Comparisons hold equal leaf evaluations and equal half-steps. The MLP and NNUE are compared at equal MACs per query and an equal training-example budget.

## 6. Stopping conditions and order of work

1. **Agree on the selection convention (G5-EQ).**
   - Re-generate the datasets with the agreed selector.
   - Freeze the hashes.
2. **MLP baseline.**
   - KP3 first; stop if KP3 test regression error on reached types is not below 1e-3 (in conditional units).
   - Then LD4.
3. **Strategic evaluation (§4B).**
   - Stop and report if leaf-substitution exploitability does not decrease with model capacity, or if off-support error dominates the decision loss.
4. **MLP-to-NNUE comparison at matched work.**

**Never:**
- no online self-play generation (that is L2/L3);
- no change of the teacher mid-experiment;
- no masking by own reach.

## 7. Open obligations before L1 starts

| item | owner | status |
|---|---|---|
| off-support selection convention | G5-EQ (#139) | open |
| dataset at full L1 scale (≥ 10⁵ PBSs per game) | L-series | not generated (smoke only) |
| model training code | L-series | not written (blocked by the item above) |

## 8. G-L0/3d addendum: data distribution and frozen-target provenance

**Distribution.** Train only on schema `lseries-pbs-values/v2`.
- v2 trajectories are persistent-private-deal self-play under re-solving.
- v1 (G-L0/3c) redrew the acting type uniformly at each decision. That is not self-play: TV 0.045 on KP3 and 0.079 over two LD4 subgames. v1 hashes are kept as archival fixtures only.
- The four variants (reached, rare_type, exact_zero_own, zero_rival_mass) are deliberate coverage perturbations. Report metrics on `reached` (the self-play distribution) separately from the variants.

**Selector interface.** A selector returns typed counterfactual values plus residuals. Every example records:
- `selector.name` and `selector.version` (the manifest also carries `status`);
- primal–dual gap, leaf NashConv, completed counterfactual regret;
- `joint_residual` and `jointly_realizable`: whether **one** completed equilibrium pair realizes the whole target vector (Lemma R1 on-policy = target);
- `typed_min` (#142 right derivative, min over Y* of B_J) and `selection_excess` = target − typed_min;
- `reached_kink`: reached types with certified non-unique values (excess > 1e-7, both ends attained);
- `offsupport_min_joint_gap`: an instance check of joint attainability of the off-support minima.

**Rules:**
1. A target vector is used for training only if `jointly_realizable`, or if its non-realizability is reported as part of the experiment. The current LP selector fails on 2 of 104 LD4 smoke examples, both from (E1) δ/ρ amplification at reach about 3e-7.
2. **Coordinate-wise safe minima (`typed_min`) are not a target.**
   - At the KP3 root they are not jointly feasible even for reached types: the gap is 0.111 cf.
   - Off-support minima were not jointly attained on 6/61 (KP3) and 21/74 (LD4) smoke seat-examples.
   - Adopting them requires a proof (O-EQ1, G5-EQ) or a per-example joint-gap of 0 with that gap recorded.
3. Report regression error on `reached_kink` types separately. At a kink no selection is continuous (#142 EQ3), so error there measures the selection convention, not the model.
4. Off-support metrics are reported relative to `selection_excess` and the selection spread (§4C).

**Deployment-side obligation (from the S1-RS audit).** Any certificate quoted for learned-leaf deployment charges the measured D and gadget-violation E terms. A reported zero LP slack is not sufficient: violations up to 3.6e-8 were measured independently.

**Unchanged:** neural training remains blocked on the G5-EQ convention.
