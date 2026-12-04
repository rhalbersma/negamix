<!-- SPDX-License-Identifier: BSL-1.0 -->
# G-L0/3b: closure gate for G-L0/3a (report)

Branch `claude/l-series-closure`, stacked on `claude/l-series-gate` (#138). Policy: AGENTS.md / CLAUDE.md at #132
`8c754ce`.

**Scope and boundaries.**
- Codex's LD4 modules are still imported read-only. The diff from `0ddb0c7` changes no pinned file.
- No neural training, no L1 and no native port were done.
- **Kernel change.** Hard-coded LD4 type counts were replaced by `tree.hands`, so KP3 can use the same kernel. The leaf
  oracle's mask became per type, M_i(h) = 0. This is needed for KP3, where M depends on the type.
- **The change preserves the G-L0/3a trajectories:**
  - the G-L0/3a tests pass unchanged (23 passed, 1 xfailed);
  - F9 repeat 0 replays to the identical profile digest.

Labels: [source] upstream measurement; [derived] argument; [tested] asserted by a test; [E] exact measurement, report only.

## Summary

| item | outcome |
|---|---|
| 1 KP3 Bayes parity | **passed** [tested], ≤1e-15. The joint posterior is not factored, and the zero-mass rule is declared. |
| 1 KP3 assembler = explicit enumeration | **passed** [tested]: three samplers, T = 4, horizon 1. The weighted-mixture realization plan matches the explicit Σ P(c) x_c σ_c to ≤1e-13 (roundoff over ≤625 terms), and 3,000 Monte Carlo assembler draws match the exact distribution (χ² p > 1e-3). |
| 2 F5 pilot | **run** [E]. The CFR-D expected-profile NashConv decreases: root 0.0165 → 0.0091 → 0.0054 at T = 16/64/256. The re-solved-leaf assembly does **not** converge at the root (≈ 0.022 at every T). See §2. |
| 3 F10 | **semantic parity established** [E]. In both no-FMA builds of unmodified upstream, our kernel matches every checkpoint to ≤3.8e-13 through T = 1024 (exploitability 5.767e-4 in both). The archived 5.153e-4 comes from FMA contraction under `-march=native`. |
| 4 #137 completion on the leaf LP | **applies, with a numerical caveat**. Exact zeros (KP3; LD4 with exact zeros): all C1 checks are exact. Upstream's 1e-80 regret floor creates non-zero but negligible reaches, where exact-zero completion leaves regret up to 0.12. See §4. |
| 5 equilibrium multiplicity | **variation exists only off the own support** [E]. Types with exact-zero or floor-level own reach: spread up to 0.058 / 0.079 per unit of rival mass. Reached types: ≤1.5e-7 (solver tolerance). See §5. |
| 6 profiling | The LP solve dominates (≈ 90 % of oracle time), construction is about 7–10 %, and completion is about 4 %. Reuse opportunities are listed; none is implemented. See §6. |

## 1. KP3 fixtures (`training/test_lseries_closure.py`)

**KP3 tree.** `lseries_kp3.KP3PublicTree` is built from the pinned `generic_leduc_games.kuhn()` history tree:
- 9 public nodes and 4 observations;
- chance is 1/6 off the diagonal;
- the LP value is −1/18.

**Bayes parity.**
- Three policies (uniform, random, random with exact zeros).
- Raw own reach matches `Benchmark('kuhn').inputs` to ≤1e-15.
- The joint posterior C·(r0 ⊗ r1)/mass matches `Benchmark.posterior` to ≤1e-15, wherever the mass is positive.
- Where the mass is zero, the pinned module falls back to the prior, while ours masks. This is a declared rule difference, not a parity failure.

**Assembler.**
- `enumerate_to_leaf` produces the exact distribution of `sampled_to_leaf`.
- Run for each sampler: `upstream_inclusive`, `played_only` and `linear_even`.

## 2. F5 convergence pilot (`f5.json`)

**Setup.**
- Depth-2 CFR-D with exact LP leaves and `lcfr-upstream`.
- PBSs: the root plus 32 PBSs sampled from played profiles, at depths 0, 2 and 4.
- Entropy 20261205.
- NashConv is normalized by m0·m1.

| T | **CFR-D expected profile**: root | median | max | re-solved leaves: root | median | max |
|---|---|---|---|---|---|---|
| 16 | 0.0165 | 5.9e-3 | 0.0170 | 0.0227 | 1.7e-3 | 0.0227 |
| 64 | 0.0091 | 1.5e-3 | 0.0091 | 0.0240 | 1.4e-4 | 0.0240 |
| 256 | 0.0054 | 3.7e-4 | 0.0054 | 0.0223 | 9.3e-6 | 0.0223 |

**The two metrics.**
- **CFR-D expected profile.** This is the uniform realization-weighted mixture of the complete per-half-step profiles: played(t), plus the leaf LP equilibria at played(t) reaches. This is the object the CFR-D bound concerns [derived].
- **Re-solved leaves.** This is the subgame average, plus one fresh LP equilibrium per leaf for the average's reaches. This is unsafe re-solving.

**Findings.**
- **Root.** The re-solved metric stalls at the root. The trunk average's off-support types have ~1e-80 reach, so the fresh LP leaves those types unprepared for best-response deviations (#135).
- **Deeper PBSs.** The re-solved metric converges at most deeper PBSs.
- **Rates.** The mixture metric decreases at roughly T^(−0.4) at the root. One seed and one tree, so this is not a rate claim.
- **Units.** Nothing in this pilot is measured in the original gate's units.

## 3. F10 diagnosis (`f10/`, three configurations)

**Builds.** All three configurations link unmodified upstream `liars_dice.cc` and `subgame_solving.cc`. Flags are in `f10/BUILD.md`.

| config | max \|ΔBR\| vs our float-terminal kernel, T ≤ 1024 | exploitability at 1024 |
|---|---|---|
| c1 `-O3 -march=native` (upstream CMake flags) | 2.3e-3 (≤1e-12 through T = 4, ≤4e-8 through 64) | 5.153e-4 (archived value reproduced) |
| c2 `-O3 -march=native -ffp-contract=off` | **3.8e-13** at every checkpoint | 5.767e-4 |
| c3 `-O2 -march=x86-64 -ffp-contract=off` | **3.8e-13** (bitwise equal to c2) | 5.767e-4 |

**Semantic vs numerical [E].**
- With FMA contraction disabled, upstream and our independent implementation agree to print precision over the whole trajectory. So there is **no semantic discrepancy**.
- The archived 5.153e-4 is specific to the FMA build. Regret-matching ties amplify ~1e-16 rounding differences into a 1e-3-scale spread by T ≈ 256. Perturbing a range by 1e-12 gives 3.8e-4 … 8.9e-4 (G-L0/3a `f10_sensitivity.json`).

**Gate status.**
- F10 as written (≤1e-8 of 5.153e-4) stays **failed as specified**, and the strict xfail is kept.
- A matched-build variant (≤1e-12 against the no-FMA builds) **passes** [E]. It is recorded here and does not replace the original spec.

## 4. #137 counterfactual completion on the L-series oracle (`completion.json`)

**Source.** #137 (`research/g5-reference` @ `5b39343`), `docs/g5-reference.md` §1 and `g5r_reference.py:complete`. I re-implemented the procedure on the public-type tree as `lseries_closure.complete`; no code was copied.

**Relation to our oracle.** The oracle already returns, for every own type, the counterfactual best-response value against the rival's LP equilibrium. Our zero-own-reach test in G-L0/3a showed this matches brute force. By Lemma R1 this equals the on-policy value of the completed profile, and the oracle never uses the uncompleted on-policy values.

| set | PBSs | completed sets | nested zero-reach sets | cf regret before → after | realization Δ | order Δ | 2nd pass Δ | value Δ | oracle vs completed |
|---|---|---|---|---|---|---|---|---|---|
| KP3, exact zero | 22 | 50 | 6 | 0.50 → 2.8e-17 | 0 | 0 | 0 | 0 | 2.8e-17 |
| LD4, exact zero | 48 | 613 | 108 | 0.12 → **0.12** | 0 | 0 | 0 | 0 | **0.12** |
| LD4, threshold 1e-9 | 48 | 771 | 108 | 0.12 → 8.7e-18 | 1.6e-78 | **1** | **1** | 0 | 1.6e-17 |

**Interpretation.**
- **The cause is numerical, not a defect of C1.**
  - The LD4 PBSs come from `lcfr-upstream` profiles, which never play exactly zero (regret floor 1e-80).
  - Some types therefore reach leaves with ~1e-80 mass. The LP treats this as zero.
  - Completion with an exact-zero test skips those sets, and residual regret of 0.12 remains there.
- **Thresholding at 1e-9 restores the counterfactual best response everywhere (Lemma R1 holds to 1e-17).**
  - It changes behaviour at sets whose realization is ~1e-78. C1's assumption of an exact-zero realization no longer holds.
  - Order independence and second-pass idempotence are therefore no longer exact: behaviour differs by up to 1, at negligible measure. The value change stays 0.
- **Consequence for targets.** Use the oracle's best-response values, which are threshold-free, rather than on-policy values of the raw LP. The tests cover the exact-zero case on KP3 and LD4, including nested sets.

## 5. Equilibrium multiplicity at identical PBS inputs (`multiplicity.json`)

**Setup.**
- 24 sampled LD4 leaf PBSs (entropy 20261206), with some own types set to zero.
- For every (seat, type):
  - min over rival equilibria (tolerance 1e-9 on the game value): one LP, exact;
  - max over rival equilibria: alternating LPs from 8 starts. This is a lower bound on the true maximum, so the reported spreads are lower bounds.

| own reach of the type | (seat, type) cases | max spread per unit rival mass | cases > 1e-6 |
|---|---|---|---|
| exactly 0 | 12 | 0.058 | 6 |
| regret floor, 0 < x ≤ 1e-9 | 64 | 0.079 | 19 |
| reached, x > 1e-9 | 116 | 1.5e-7 | 0 |

**Findings.**
- **Off the own support, the variation is large** [E]. The completed typed value target of a zero- or near-zero-reach type depends on which exact continuation equilibrium the solver returns, by up to 0.079 per unit rival mass. The largest counterfactual-unit spread is 0.165.
  - Fixture: own type 1 at public state (5,): range [−0.0625, −0.0125]. The HiGHS selection returns the minimum, −0.0625.
- **Reached types: no variation beyond the equilibrium tolerance** [E]. This is empirical, not proven. The sum Σ_h b_h·BR_h(y) is fixed across equilibria [derived], but per-type uniqueness is not guaranteed in general.
- **Open [hypothesis].** Which selection rule to use for off-support targets: pessimistic/minimum, a perturbed (quasi-perfect) LP, or masking such types out of value targets. This choice decides the L1 target semantics and is not made here.

## 6. Exact-leaf LP profile (`profile.json`)

`lcfr-upstream`, T = 64, horizon 2, uniform ranges, single thread.

| subgame | leaves | oracle calls | distinct exact queries | distinct normalized queries | oracle s | LP (build + solve) s | build per leaf | build + solve per leaf | completion / BR s | outside oracle s |
|---|---|---|---|---|---|---|---|---|---|---|
| root | 28 | 1,792 | 1,792 | 1,528 | 10.4 | 9.97 | 0.54 ms | 7.2 ms | 0.40 | 0.09 |
| bid 4 | 6 | 384 | 384 | **33** | 1.91 | 1.87 | 0.27 ms | 5.2 ms | 0.04 | 0.03 |

**Where the time goes.** The HiGHS solve takes about 90 % of oracle time, matrix construction about 7–10 %, and completion/BR about 4 %. Exactly identical repeated queries never happen: the ranges change at every half-step.

**Reuse opportunities. None of these is implemented; they are reported only.**
1. **Half the work is discarded.** Every call solves both seats' LPs but uses one seat's values. Caching the other seat's result for the next half-step needs the rival range to be unchanged, which never holds exactly. Solving only the needed side is about a 2× saving.
2. **Many normalized queries repeat.** At bid 4, 384 calls collapse to 33 distinct normalized PBSs (to 12 digits). Ranges that are scaled copies, such as half-steps where only the rival's off-leaf actions change, give the same LP after normalization. A memo keyed on the normalized beliefs would be exact (range invariance, I3).
3. **The sequence-form structure is cached per leaf root, but the payoff matrix is rebuilt per query.** It is bilinear in (b0, b1), so it could be precomputed once per leaf as type-blocked constant matrices.
4. **Warm starts.** Consecutive half-steps change one seat's range slightly, so HiGHS warm starts (the basis from the previous solve) are a likely large win.
5. **Upstream's own approach.** Upstream evaluates leaves with a value net (one forward pass); the exact oracle exists only for gates. Optimization effort should therefore follow the L-series plan rather than this LP.

## Reproduce

```text
python training/lseries_closure.py {f5|completion|multiplicity|profile} results/l-series/g-l0-3b/<name>.json
python training/lseries_closure.py f10 results/l-series/g-l0-3b/f10/f10_comparison.json results/l-series/g-l0-3b/f10
pytest training/test_lseries_closure.py    # 8 passed, ~9 min (Monte Carlo assembler checks)
pytest training/test_lseries_gate.py       # 23 passed, 1 xfailed
```

Run single-threaded BLAS at nice 19. Measured wall time: f5 156 s (sum of PBS solves); the others were not timed.

## Outstanding after G-L0/3b

**Original G-L0/3a gate items:**
- F3 bitwise: not attainable; semantic parity to ≤1e-13.
- F10 as specified: failed. Semantic parity is established by the matched build.
- F9 at the original scale (T = 1024, 1,024 repeats): not run. Estimated about 700 s per repeat with exact leaves.
- F2 χ² over 2²⁰ LD4 rollouts: not run.

**New open question from this gate:** the off-support value-target selection rule (§5).
