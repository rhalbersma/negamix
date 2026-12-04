<!-- SPDX-License-Identifier: BSL-1.0 -->
# LP13 neural calibration: diagnosis, B-AT repair and A–E certificate

LP13 was taken over from #105 at `42fe014`.

- **Work branch:** `claude/lp13-calibration` (draft #122).
- **This consolidation:** the essential checkpoints, all traces and this report.

All scores are exact best-response exploitability in mBB/hand, unless marked "native", which means 1 native unit = 1000 mBB. The seeds are 0 and 42.

The gate is never relaxed: **32 consecutive fits strictly below 1 mBB/hand in every required context, on both seeds, over the same fits.**

"Certificate" here means a **measured** gate: exact best-response exploitability of the stated network strategy, computed on the full LP13 tree at every fit. It is not a theoretical regret bound, and it certifies the recorded windows only. It makes no claim about fits beyond each phase's tested budget.

## 1. Certificate

**Versioned LP13 lineage:** A3R (archived, Codex) → **B-AT** (new) → C-tiny → D-tiny → E-avg. C-tiny, D-tiny and E-avg are LP3's recipes, unchanged.

Window maxima are given as teacher-conditioned / own-Bayesian / learned-belief. A bracketed value is logged at every fit but is **not part of that phase's gate**.

| Phase | Recipe | Window | Seed 0 | Seed 42 | Playing Adam | Proposal Adam | Teacher rounds |
|---|---|---|---|---|---:|---:|---:|
| A | A3R (archived) | 65–96 | own 0.787 | own 0.682 | 86,016 | 0 | 0 |
| B | B-AT | 93–124 | 0.973 / 0.883 / **(70.5)** | 0.752 / 0.917 / **(60.9)** | 101,888 | 0 | 2,108 |
| C | C-tiny | 1–32 | 0.833 / 0.529 / **(70.3)** | 0.526 / 0.760 / **(62.1)** | 105,984 | 4,096 | 2,652 |
| D | D-tiny | 101–132 | 0.756 / 0.614 / 0.616 | 0.992 / 0.514 / 0.627 | 122,880 | 20,992 | 4,896 |
| E | E-avg | 1–32 | 0.665 / 0.459 / 0.422 | 0.796 / 0.410 / 0.454 | 126,976 | 20,992 | 5,440 |

### Context schedule (owner-approved, phase-specific)

| Phase | Required contexts | Learned-belief context |
|---|---|---|
| B, C | teacher-conditioned, own-Bayesian | **Fails.** It stays at 59–70 mBB throughout B and C. LP13's SoG-PV recipe never supervises belief, and B and C fit at exact ranges. |
| D, E | teacher-conditioned, own-Bayesian, learned | Passes, at ≤ 0.627 mBB in the windows. |

- **LP13 B and C are not certified across all three contexts.** Learned-belief LP13 play is certified only from D onward. This is a recorded failure, not an omission.
- LP3 requires all three contexts from B onward. The LP13 certificate is therefore weaker in B and C than LP3's.
- Two windows come within a few hundredths of the gate:
  - B-AT seed 0, teacher-conditioned: 0.973;
  - D-tiny seed 42, teacher-conditioned: 0.992.

  Both pass strictly.
- On seed 0, D-tiny's first passing window is fits 68–99 (worst 0.997). The certified paired window, 101–132, is shared by both seeds.

### Admission and pre-admission scores (α = 1/4096; every proposal admitted)

| Phase | Admitted | Max pre-admission current iterate, s0 / s42 | Max raw proposal, s0 / s42 |
|---|---|---|---|
| C-tiny | 32/32, 32/32 | 0.302 / 0.210 | 1,221.8 / 1,244.8 |
| D-tiny | 132/132, 132/132 | 2.518 / 2.824 | 243.1 / 244.1 |
| E-avg | 32/32, 32/32 | 0.257 / 0.500 | 0.30 / 0.30 |

- The raw C proposal network is as poor as LP3's was (1,213 mBB). The tiny admission keeps the admitted iterate near the teacher.
- At the end of E-avg, the teacher's own exact average / current scores are 0.006 / 0.032 (s0) and 0.008 / 0.063 (s42).

## 2. Stage 1: parity, recipe transfer and localization

### Parity

| Checked | Result |
|---|---|
| Every archived LP13 state (A3R-096; BR-016/032/064/080; BR-frozen-080; BR-delayed-016) and the LP3 B3-112 and B3R-112/128/160 references | Recorded exact scores reproduced on both seeds in all three contexts, max error 7.5e-16 native. Adam steps and teacher rounds identical. |
| Forked continuations | Reproduce Codex's 64→80 moving and frozen traces to ~1e-16 |
| Cold entry from A3R | Reproduces BR fits 1–2 to 1e-15 |

Traces: `parity-*.jsonl`.

### Which LP3 corrections reached LP13

| | LP3 (B3R) | LP13 (A3R / LP13-BR) |
|---|---|---|
| Formulation | `negamix` | `sog` (SoG-PV, exact range) |
| Loss weights: belief, policy, value | 1, 1, 1 | 0, 0.01, 1 |
| Policy reduction | row mean | public-state sum |
| Value target | conditional | CFV (loss ≈ 1.8e-8; policy-only arm = base to 1e-5) |
| Width | 256/64 | 128/64 |
| Belief supervision | yes (B2 mass-weighted) | never |
| A teacher | PDCFR+ average | LP-vertex equilibrium |
| Gate contexts at A | three | own only |

Both share:
- the B3 own-realization policy weight with a fixed denominator;
- dual-range policy KL (B3R);
- the quantal target convention (τ 0.1);
- 128 Adam steps per fit;
- a lifetime LR clock, which puts LP13 B at lr 3.6e-5 from fit 64.

### Localization of the B residual (LP13-BR 64/80, moving and frozen)

- **Diffuse.**
  - 50% of the exact loss is in about 60 information sets (17 public states).
  - 80% is in about 190 information sets (41–64 public states).
  - 89–97% is in round 2.
- **Range-insensitive from fit 64.** The range graft gives about 0, and the teacher-conditioned and own contexts agree.
- **LP3 B3-112 contrast.** There the residual sat in 1–2 information sets and was range-driven: the range graft recovered 2.3 / 1.8 mBB.
- **Where the A and B teachers disagree.** These rows hold 33% of the weight and 50–58% of the loss.

### Teacher difficulty

| | LP13 | LP3 |
|---|---|---|
| Reach-weighted TV, A teacher vs B teacher | 0.12–0.13 | 0.008 |
| Behavioural midpoint between the A and B teachers | 15.5 mBB | — |
| Realization-plan midpoint between the A and B teachers | 0.02–0.03 mBB | — |

- The B teacher is not intrinsically harder: its entropy, sensitivity and concentration match LP3's.
- The LP13 A teacher leaves 61% of its rows unreached.

### Gradient and optimizer state

- The strategically important rows (1.2% of rows) carry 48% of the trunk-gradient norm.
- Those rows are anti-aligned with the rest: cosine −0.83 to −0.93, against −0.2 to −0.45 on LP3.
- The total gradient is 20–29% of the sum of the per-part norms.
- The Adam second moments inherited from A damp the effective steps to g/√v ≈ 0.1–0.25.

### Path placement

The students lie off all three interpolation paths from the LP equilibrium to the B teacher.

| BR-016 | mBB |
|---|---|
| Student | 46–48 |
| Nearest realization-path point | 0.7 |
| Nearest behaviour-path point | 6 |
| Nearest logit-path point | 20 |

- Progress per public state is very uneven. At fit 16 the 10th percentile is 0.14–0.20, and 34–37% of states are less than halfway.
- The student is not on a coherent behavioural path, nor on a realization-anchored one (#120 D1(a)). It lags state by state.

## 3. Stage 2: mechanism isolation

All arms are paired across seeds, use matched Adam work and are scored exactly.

### Screen from LP13-BR fit 64, plus 16 fits (own context at fit 80; base 12.67 / 16.59)

| Arm | s0 / s42 |
|---|---:|
| Frozen teacher | 12.35 / 17.28 |
| Free per-infoset logits, same schedule | 16.1 / 23.7 |
| Free per-infoset logits, to convergence | 0.22 / 0.20 |
| Belief supervision on | 95–105 |
| Teacher-range-only policy | 15.6 / 21.3 |
| Own-range-only policy | 11.7 / 16.0 |
| Adam moment reset | 8.45 / 11.07 |
| Phase LR clock | 8.51 / 10.00 |
| Widening to 256/128 | 5.43 / 6.83 |

Long base continuation: 2.95 / 3.56 at fit 160, with last-32 maxima of 5.3 / 6.2. The decline is geometric, with no floor.

### Cold B entry from A3R-096, 32 fits

| Arm | Own at fit 32 | Peak |
|---|---:|---:|
| Base (= B3R / LP13-BR) | 33.4 / 40.0 | 153 / 202 |
| Anchored transit only | 16.4 / 19.9 | 30 / 31 |
| Phase LR clock only | 11.8 / 20.4 | 110 / 152 |
| Anchored transit + phase clock (→ B-AT) | 3.12 / 3.54 | 10 / 13 |
| Adam reset, widening, or both | 35–48 | — |

At fit 96 the combined arm reaches own 0.835 / 0.849 and teacher-conditioned 0.912 / 0.696. Base at fit 96 is 9.5 / 11.3.

### Same-selection control (#120 D1(b))

- **Refit to the B family.** A3R was refit to the frozen PDCFR+ 4096-round average (NC 0.010), with no teacher motion. This alone reproduces the B failure curve:

| Fit | s0 / s42 |
|---|---:|
| 1 | 88 / 75 |
| 16 | 35 / 37 |
| 64 | 12 / 15 |
| 256 | 0.55 / 0.58 (last-32 maxima 0.73 / 0.79) |

- **Cold B entry from that same-selection student:** 7.84 / 9.37 at fit 32, against 33.4 / 40.0 from A3R. It still spikes to 104 / 153 at fit 1, which is the cold teacher's wander.
- **With matched selection, the phase clock alone is worse than base** (9.51 / 14.85). A faster clock tracks the wandering teacher more closely, so it helps only together with the anchor.

### Mechanism ranking

1. **Equilibrium-selection transit (primary; strong evidence).** LP13 A imitated the LP-vertex equilibrium, and the PDCFR+ B teacher selects a different one, 16× further away than on LP3. The motion-free refit reproduces the failure, and a matched selection recovers about 4× faster. Transit between the two through a shared-parameter network proceeds state by state, which passes through highly exploitable behaviour.
2. **Rate limit from the inherited lifetime LR clock and Adam moments (strong, as an amplifier).** The decline is geometric with no floor, and the reset and phase-clock arms cut 33–40%.
3. **Cold-teacher wander at entry (strong for the transient; generic).** LP3 shows it too.
4. **Shared-representation interference between information sets (moderate).** The gradients are anti-aligned, and widening helps from fit 64 but not at entry. The value head does not interfere. Belief KL through the shared trunk is catastrophic.
5. **Range sensitivity (weak for B).** It is a transient extrapolation at delayed entry (#120 D3).
6. **Objective inadequacy: rejected.** Free logits under the existing loss reach 0.2.
7. **Representational capacity: not supported.** The network reaches 0.84 at 128/64, and A3R represented an equilibrium at 0.5.

**Why LP13 differs from LP3 and KP13.** On LP3 the A and B teachers select nearly the same equilibrium (TV 0.008). KP13's B entry is cheap under either recipe (§5). On LP13 the selections differ by 0.12–0.13 in reach-weighted TV, and the behavioural path between them is about 15 mBB exploitable. The LP13 student must therefore cross a strategically expensive region, and a diffuse round-2 residual carries it, not a range-driven one.

## 4. The repair: B-AT, and its relation to #120

B-AT is defined in `training/calibrate_lp13.py`. It is B3R with two generic changes; nothing is LP13-, rank- or observation-specific.

1. **Anchored transit for K = 16 fits after the teacher restart.**
   - The policy term is (1−t)·KL(entry plan ‖ student at own ranges, weighted by the entry plan's own realization) + t·[B3R dual-range term], with t = min(1, fit/K).
   - The entry plan is the student's frozen own-context policy at B entry.
   - From fit K on the objective is exactly B3R.
2. **Teacher-round LR clock.** lr = 1e-3·(1 + teacher rounds/16)^−½, the clock the proposal network already uses, instead of lifetime fits × 17. Steps per fit, coefficients and width are unchanged. Successor phases keep this clock, which is recorded as `clock` in every row.

**B-AT is not #120's corrected objective, and it does not inherit #120's guarantees.**
- B-AT's anchor term and teacher term are evaluated at different range contexts: the anchor at own ranges, the teacher term at the B3R teacher and own ranges. They are therefore fitted on different network outputs.
- This is the form #120 §3.5 (`a3660a4`) withdrew. It does not form the realization mixture X_t = (1−t)X_A + tX_T.
- #120's corrected objective supervises the **same** mixed-target row b_t, with stop-gradient weight X_t(I), in every context. It gates t on the exact NC(X_t). Its per-context bound is NC(c) ≤ NC(X_t) + U·Σ_j √(2 d_j L_t/α_c).
- **B-AT has no such bound.** Its success here is empirical: an ablated, paired, exactly scored result on two seeds of LP13, with non-regression on LP3 and KP13.
- #120's corrected objective (arm D2(iii)) was **not tested** in this work.

### Ablations inside the certification evidence

- **B entry.** Both components are required (see the entry table in §3):

| Arm | Own at fit 32 |
|---|---:|
| B3R | 33.4 / 40.0 |
| Transit only | 16.4 / 19.9 |
| Clock only | 11.8 / 20.4 |
| B-AT | 3.13 / 3.54 |

- **D, forked from the C-tiny end** (worst context):

| Recipe | Peak | First window ends |
|---|---:|---:|
| LP3 D-tiny | 16 / 20 | fits 99 / 132 |
| D-tiny-H (belief KL on the detached latent; s0) | 20 | fit 117 |
| D-AT (transit + head-only belief) | tc/own ~3.1–3.6, learned 43 | fits 125 / 226 |

  D-AT lowers the policy peak but delays the learned context, so the minimal lineage uses LP3's unchanged D-tiny. **B-AT is the only new recipe the certificate needs.**

## 5. Generalization: B entry from each game's certified A state, paired with B3R at matched work

| Game | Recipe | Peak, s0 / s42 | First window ends | Paired window | Paired window maxima |
|---|---|---|---|---|---|
| LP3 (3 contexts) | B3R | 179 / 136 | 148 / 136 | 129–160 | 0.883 / 0.638 |
| LP3 | B-AT | 79 / 64 | 150 / 154 | 129–160 | 0.731 / 0.843 |
| KP13 (3 contexts) | B3R | 9.7 / 2.3 | 34 / 33 | 17–48 | 0.122 / 0.114 |
| KP13 | B-AT | 0.49 / 0.33 | 32 / 32 | 17–48 | 0.068 / 0.060 |

- **LP3:** no certification regression, and the entry peak is halved. On seed 42, B-AT's first window ends 18 fits later.
- **KP13:** B-AT is better on both measures.

Traces: `stage3/generalize/`.

## 6. Negative results and alternatives (all preserved)

- **Codex's B lineages (archived, unchanged).**
  - Cold moving B3R / LP13-BR: 17.36 / 25.68 at fit 64; 12.67 / 16.59 at fit 80.
  - Delayed entry: 38.87 / 39.20.
  - Frozen replay: 12.35 / 17.28.

  None passes. They remain the failed reference for B. Their checkpoints are in `results/calibration/leduc-priority/checkpoints/lp13-LP13-BR-*`.
- **Learned-belief context in B and C: failed (59–70 mBB).** See §1.
- **Belief supervision study** (B-AT fit-96 state, seed 0, 32 fits; `stage3/belief/`):

| Arm | Result |
|---|---|
| Belief KL through the trunk | tc/own 78–99 mBB |
| LP3 B2 mass-weighted | 32–87 mBB |
| B2 ramped in with a policy anchor | 20–27 mBB |
| B2 on the detached latent | tc/own unchanged; the learned context improves only 67 → 56 |

  Belief KL through the shared trunk is incompatible with SoG-PV's 0.01 policy coefficient. D and E pass without belief supervision, because fitting at learned ranges trains the belief head through the policy loss.
- **Entry arms that failed:** Adam reset, widening, or both (35–48 at fit 32). The phase clock alone after same-selection: 9.51 / 14.85.
- **D-AT:** certifies, but later (window 195–226; maxima 0.491 / 0.393 / 0.383 and 0.994 / 0.394 / 0.486). It is not part of the certificate.
- **After D-AT:**
  - E-avg certifies (maxima 0.379 / 0.363 / 0.374 and 0.881 / 0.339 / 0.443).
  - **E-current** passes as a labelled control (maxima 0.739 / 0.483 / 0.503 and 0.907 / 0.475 / 0.518). It is not promoted.
- **Checkpoints for these alternatives** stay on `claude/lp13-calibration` (#122), whose history is not rewritten. Their traces are here.

## 7. Reproduction

Run from the repository root with:

```
PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19
```

Use seed 42 for the second seed. Each phase restores its parent's full state: network, both Adam states, teacher, clocks, fixed denominators and RNG.

```bash
python training/calibrate_lp13.py --game lp13 --seed 0 --recipe B-AT   --parent A3R-096 --fits 124 --save-dir OUT/b --output OUT/b-at-0.jsonl
python training/calibrate_lp13.py --game lp13 --seed 0 --recipe C-tiny --parent results/calibration/lp13/checkpoints/B-AT-0-124.pt.gz  --parent-trace results/calibration/lp13/stage3/b-at-0.jsonl            --fits 32  --save-dir OUT/c --output OUT/c-tiny-0.jsonl
python training/calibrate_lp13.py --game lp13 --seed 0 --recipe D-tiny --parent results/calibration/lp13/checkpoints/C-tiny-0-032.pt.gz --parent-trace results/calibration/lp13/stage3/c-tiny-0.jsonl          --fits 132 --save-dir OUT/d --output OUT/d-tiny-0.jsonl
python training/calibrate_lp13.py --game lp13 --seed 0 --recipe E-avg  --parent results/calibration/lp13/checkpoints/D-tiny-0-132.pt.gz --parent-trace results/calibration/lp13/stage3/ablation-D-tiny-0.jsonl --fits 32  --save-dir OUT/e --output OUT/e-avg-0.jsonl
```

- The certified D-tiny trace is `stage3/ablation-D-tiny-{0,42}.jsonl`. The name is historical: it was first run as the D ablation arm, then promoted.
- The certified E trace is `stage3/e-avg-after-d-tiny-{0,42}.jsonl`.
- `stage3/e-avg-{0,42}.jsonl` is the **alternative** E after D-AT.
- **Consolidation check (all four commands, seed 0, first two fits).** Each command above was run with `--fits 2` and compared field by field with the first two rows of its certified trace (`b-at-0`, `c-tiny-0`, `ablation-D-tiny-0`, `e-avg-after-d-tiny-0`).
  - Every score in every context, the LR, the Adam step counts, the teacher and schedule rounds, the admission statistics and the streak match exactly (difference 0).
  - Only wall time, output paths and file-level metadata differ. The window-start checkpoints are gzip files whose headers carry a timestamp, so their SHA-256 changes on every run. The fresh B-AT anchor differs in bytes from `B-AT-anchor-0.pt` only through torch's zip root name (`anchor-B-AT-0` now, `anchor-0` when certified); its tensors are identical (maximum difference 0).
  - The C-tiny header now records `transit: 0` where the certified run recorded 16. The field has no effect outside B-AT and D-AT, which carry an anchor, and the rows are identical.
  - The launcher also asserts lineage itself: with `--parent-trace` it refuses a parent that is not the certified window end of the preceding phase, by SHA-256. The committed B, C and D end checkpoints match the `end_checkpoint` hashes recorded in their traces, and each phase starts at its parent's final Adam step, teacher round and schedule round on both seeds.
  - Full SHA-256 values and byte sizes of every retained checkpoint and archived parent are in `results/calibration/certificates/lp13-lp3-e.json`; all 18 were re-verified against the files at the consolidation head.
- **Tests** (13 pass in about 40 s):
  - `training/test_calibrate_lp13.py` checks that the archived `audit_leduc_lp13_phase_b.py` and `calibrate_lp13.py --recipe B3R` agree bit for bit, and match the recorded LP13-BR trace to 3.7e-15.
  - Also run: `training/test_lp13_diagnostics.py` and `training/test_audit_lp3_e_current.py`.

### Retained checkpoints (`results/calibration/lp13/checkpoints/`)

| File | Role | SHA-256 (first 16 hex) |
|---|---|---|
| `B-AT-anchor-0.pt` / `-42.pt` | frozen entry plans (transit anchors) | `6a85daca794b1479` / `31e0b1c4966b452e` |
| `B-AT-0-093-window-start.pt.gz` | B window start, s0 | `4df33907fa16b6ec` |
| `B-AT-42-088-streak-start.pt.gz` | start of s42's passing streak (contains window 93–124) | `c32f80044996a202` |
| `B-AT-0-124.pt.gz` / `B-AT-42-124.pt.gz` | B end = C parent | `5309b8561970bbbc` / `53ea6c5dd9063916` |
| `C-tiny-0-032.pt.gz` / `-42-032` | C end = D parent | `f97fb9a8eadfc606` / `3597902ac8f725af` |
| `D-tiny-0-132.pt.gz` / `-42-132` | D end = E parent | `aab346e20c5139bc` / `06fd286690bfaf17` |
| `E-avg-after-D-tiny-0-032.pt.gz` / `-42-032` | certified E endpoint | `78c8b3f4e7202e5d` / `b93ee5ca980157b5` |

- The A parents are archived by Codex in `leduc-priority/checkpoints/`:
  - `lp13-A3R-0-096.pt.gz`, SHA-256 `d0f798d2dbee3130`;
  - `lp13-A3R-42-096.pt.gz`, SHA-256 `65cff82ecd804b14`.
- Full SHA-256 values are in each trace's `end_checkpoint` field, which records the scratch path the run wrote to, and in `results/calibration/certificates/lp13-lp3-e.json`.
- There is no saved state at the start of the D window (fit 100). The window is reproduced from `C-tiny-*-032` in 132 fits, about 7 minutes per seed.

### Reproducibility limitations

- **The LP13 Phase A fit-512 RUNS resume artifact (`865a7cdd…`) is missing** from the archive; `lp13-resume.zip` holds only the fit-64 state. Phase A therefore cannot be regenerated from scratch. Everything from A3R-096 onward is reproducible from retained states.
- **No bitwise equality across machines.** The archive was produced on another machine, and same-machine runs match the recorded traces to ≤ 3.7e-15. Same-machine restarts are bitwise.

## 8. Compute

- **Stages 1–2:** about 3.5 CPU-hours.
- **Stage 3:** about 2.5 CPU-hours (2,393 fits).
- Every process was single-threaded under nice 19, with at most 3 running concurrently, in a separate 4-core container.
- One fit takes about 3–4 s, and an exact three-context evaluation is included in that.
