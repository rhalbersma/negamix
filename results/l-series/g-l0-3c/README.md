<!-- SPDX-License-Identifier: BSL-1.0 -->
# G-L0/3c: reproducibility closure, S1-RS deployment reference, L1 infrastructure

Branch `claude/l-series-3c`, stacked on `claude/l-series-closure` (#140). Policy: AGENTS.md / CLAUDE.md at #132
`8c754ce`.

**Unchanged by this branch:**
- #138 and #140: no commits to their branches.
- Codex's LD4 modules: `git diff 0ddb0c7 --name-only` lists only `lseries_*` files, `test_lseries_*`, `docs/l-series/` and `results/l-series/`.

**Not done:** neural training, L1 itself, a native port, LP optimization, new optimizers, and full-scale F9.

**Tests:** `pytest training/test_lseries_3c.py training/test_lseries_gate.py` gives 31 passed and 1 xfailed (the original F10 spec) in 47 s, single thread at nice 19.
- The #140 closure suite is unchanged: 8 passed, about 9 minutes, not re-run here.

## 1. Numerical reproducibility

| item | result |
|---|---|
| **F10, matched build** [tested] | New regression test `test_f10_matched_nofma_build` compares against both no-FMA upstream builds, using the archived JSONs in `g-l0-3b/f10/`. Every power-of-two checkpoint through T = 1024 agrees to ≤1e-11 (measured 3.8e-13), with exploitability 5.767353415e-4. The original F10 strict xfail and the archived results are kept. |
| **F3 diagnosis** (`f3_diagnosis.json`, 3 configs) | A = kernel values + kernel update; B = cfr_optimizer values (history-tree `evaluate`) + kernel update; C = kernel values + cfr_optimizer update (numba `apply_seat`). All three differ from `cfr_optimizer` by about 1e-15 from round 1 and grow to 1e-11–1e-10 by round 64 (dcfr), or about 2e-12 (pdcfr+). Swapping either half alone does not give bitwise equality, so both the value summation (over types vs over histories) and the update arithmetic round differently. **Numerical, not semantic.** Bitwise F3 would need the kernel to reproduce the reference's history-loop structure. Per instruction, I did not restructure the kernel; F3-bitwise stays failed as specified. |
| **F2 as specified** [tested] | `lseries_f2.py`, `test_f2_chisquare_2pow20_rollouts`: 2²⁰ LD4 rollouts drawn only from the `env` stream (other streams: 0 draws), under a fixed random profile. 4,080 terminal cells; cells with expected count < 5 are pooled (3,084 tested). χ² p = 0.373. Runs in 0.8 s. |

## 2. Coordination

- **Posted on #139** (the latest G-series PR; no G5-EQ PR exists yet): the #140 multiplicity fixtures and numerical-zero findings (comment 7408418723). I am not investigating equilibrium selection myself; that is G5-EQ's.
- **S1-RS source.** I read #139 `docs/g5r-consolidation.md` §A.3–A.6, which covers Theorem S1-W, Theorem S1-RS and the O-4 obligation.

## 3. S1-RS re-solving reference (`training/lseries_deploy.py`, `deployment.json`)

**Spec is explicit enough to implement.** S1-RS specifies storage, the deployment constraint, the existence claim and the bound. One choice was left open, so I made it: the gadget objective. Any feasible continuation suffices; I minimize a uniform slack ε_R and report it. All runs had ε_R = 0.

**Setting.** This follows the theorem's hypotheses:
- **Trunk:** simultaneous updates (Γ ≡ 0), linear weights w_t = t, and weighted regret matching on L_I. The certificate is measured, so the trunk recurrence does not matter for it.
- **Continuations c^t:** exact LP leaves plus #137 completion.
- **Learning leaves ℓ^t:** the oracle's best-response values. These equal the completed on-policy values whenever Lemma R1 holds.
- **Certificate:** Σ_s Σ_h r_s[h] Σ_{I∋h} [max_a L_I]⁺ / W_T.
- **NC:** independent typed best response over the full subtree.

**Deployments:**
- **(a) Explicit:** realization-weighted accumulation of the complete per-round profiles.
- **(c) Naive:** the average trunk plus a fresh completed LP at the average-trunk leaf ranges.
- **(b) S1-RS:** the average trunk plus a gadget LP per (leaf, seat). Seat p's continuation, at p's average entry reach, must satisfy BR_{o,J} ≤ V̄_J for every rival boundary type J.

| case (trunk RM with and without the 1e-80 floor; same up to 4 digits except where noted) | T | certificate | (a) explicit | (c) naive | (b) S1-RS |
|---|---|---|---|---|---|
| KP3 root, uniform | 16 / 64 / 256 | 0.104 / 0.0270 / 0.0115 | 0.0633 / 0.0154 / 0.0064 | **0.133 / 0.175 / 0.171** | 0.0633 / 0.0154 / 0.0064 |
| KP3 root, exact-zero type | 16 / 64 / 256 | 0.0665 / 0.0251 / 0.0114 | 0.0337 / 0.0139 / 0.0065 | **0.112 / 0.119 / 0.116** | 0.0337 / 0.0139 / 0.0065 |
| KP3 root, 1e-80 type | same as exact-zero, to all printed digits | | | | |
| LD4 (3,), uniform | 16 / 64 / 256 | 0.179 / 0.0601 / 0.0299 | 0.166 / 0.0588 / 0.0299 | 0.161 / 0.0577 / 0.0298 | 0.168 / 0.0582 / 0.0298 |
| LD4 (3,), exact-zero + 1e-80 types | 16 / 64 / 256 | 0.0276 / 1.80e-3 / 1.14e-4 | 0.0242 / 1.58e-3 / 9.99e-5 | 0.0156 / 1.02e-3 / 6.76e-5 | 0.0171 / 1.12e-3 / 7.06e-5 |
| LD4 root, uniform (floor off / on) | 16 | 0.363 / 0.366 | 0.299 / 0.300 | **0.443 / 0.438** | 0.268 / 0.269 |
| LD4 root, uniform (floor off / on) | 64 | 0.150 / 0.152 | 0.116 / 0.113 | **0.363 / 0.206** | 0.105 / 0.103 |

**Findings** [E, one seed per case]:
- **Claim 2 holds in all 34 runs.** S1-RS NC ≤ certificate. The gadget was feasible with ε_R = 0.
- **Claim 1** [tested]: the explicitly averaged continuation is gadget-feasible (BR_{o,J} ≤ V̄_J) in the test cases.
- **Memory:**
  - KP3: 18 floats instead of 24.
  - LD4 (3,): 164 floats instead of 252.
  - On deeper cuts the saving grows with the continuation size.
- **Naive re-solving is not safe.** It exceeds the certificate on KP3 (all T) and at the LD4 root, where it reaches 0.363 against a certificate of 0.150 at T = 64. It happens to be below the certificate on LD4 (3,). No guarantee covers it.
- **S1-RS vs explicit.** S1-RS can deploy a *less* exploitable profile than (a), e.g. LD4 root 0.105 vs 0.116, because any feasible continuation is allowed. On KP3 the two coincide.
- **Numerical zeros.**
  - With a 1e-80 entry type and exact-zero completion, Lemma R1 fails (0.1), as in #140 §4.
  - The certificate still holds, because V̄ stores best-response values. This is the theorem's remark variant: its bound adds D_cum, which I do not measure separately.
  - With threshold 1e-9, Lemma R1 holds to 1e-17.
- **Scope.** These are exact-arithmetic-faithful runs on small trees. This is not a proof check of the rate, and the alternating `lcfr-upstream` setting is not covered by S1-RS (Γ ≠ 0).

## 4. L1 frozen dataset generator (`training/lseries_dataset.py`, smoke only)

**Schema** `lseries-pbs-values/v1`. Each example carries:
- raw ranges and normalized beliefs (with an empty-range flag);
- per-type counterfactual masses M;
- typed counterfactual best-response values and conditional values;
- `mask = M > 0` (**never** derived from own reach) and separate `own_zero` flags;
- a category: reached / rare_type / exact_zero_own / zero_rival_mass;
- the trajectory id and split, where validation is every 4th trajectory, so splits are disjoint by trajectory;
- selector provenance and residuals: primal–dual gap, leaf NashConv, completed counterfactual regret.

**Hash:** sha256 over the canonical arrays plus metadata.

**Selection.** Selection is pluggable (`SELECTORS`). `lp-highs-br/v1-provisional` is marked provisional in every manifest.

| smoke dataset | trajectories | examples | sha256 | max residuals (gap / leaf NC / cf regret) | wall |
|---|---|---|---|---|---|
| `dataset/kp3_smoke` | 8 | 76 | a13b3d95…6944 | 5.6e-17 / 1.4e-17 / 2.8e-17 | 4 s |
| `dataset/ld4_smoke` | 8 | 124 | ef8982a7…92d8 | 1.4e-17 / 1.5e-9 / 5.5e-8 (cf regret: floor-level types, threshold 1e-9) | 38 s |

`test_dataset_deterministic_and_masks` checks:
- the same entropy gives the same hash, and a different entropy gives a different hash;
- mask == (M > 0);
- own-zero types with rival mass are present, unmasked and finite;
- zero-rival-mass entries are masked with value 0;
- the splits are disjoint.

## 5. L1 experiment specification

`docs/l-series/l1-experiment-spec.md` covers:
- the frozen-teacher MLP baseline;
- conditional-value targets with the M > 0 mask;
- regression error vs strategic decision loss (leaf-substitution NashConv, per-type BR gap);
- separate metrics for reached, rare and off-support types;
- target-stability normalization against the selection spread;
- matched-work accounting;
- the MLP-to-NNUE comparison and stopping conditions.

**Training is blocked on the G5-EQ selection convention.**

## Remaining obligations

| item | status |
|---|---|
| F3 bitwise | failed as specified; numerical (both halves); not pursued (would need restructuring) |
| F10 as originally specified (FMA build, 1e-8) | failed, strict xfail kept; the matched-build variant passes |
| F9 at original scale | not run (exact LP oracle excluded by budget) |
| S1-RS under alternating updates; D_cum measurement for the floor case | not covered |
| off-support selection convention | G5-EQ (#139), open |
| full-scale L1 dataset, model code | not started (blocked) |

## Reproduce

```text
python training/lseries_f3diag.py results/l-series/g-l0-3c/f3_diagnosis.json
python training/lseries_f2.py results/l-series/g-l0-3c/f2_chisquare.json
python training/lseries_deploy_run.py results/l-series/g-l0-3c/deployment.json     # about 5 min
python training/lseries_dataset.py results/l-series/g-l0-3c/dataset/kp3_smoke kp3 8
python training/lseries_dataset.py results/l-series/g-l0-3c/dataset/ld4_smoke ld4 8
```
