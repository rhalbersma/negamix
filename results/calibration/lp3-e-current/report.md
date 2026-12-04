<!-- SPDX-License-Identifier: BSL-1.0 -->
# LP3 E-current recovery

A secondary, bounded diagnostic of the failed LP3 E-current transition. Work branch: `claude/lp3-e-current` (draft #121).

- **Untouched:** the certified B3R → C-tiny → D-tiny → E-avg sequence, and every existing checkpoint, trace and negative result.
- **Units:** all scores are mBB/hand.
- **Gate:** 32 consecutive fits strictly below 1 mBB in the teacher-conditioned, autonomous-own and autonomous-learned contexts, on seeds 0 and 42.
- **Recipe parameters:** unchanged. These are PDCFR+ (α 2.3, γ 5), 17 rounds per fit, quantal target perturbation (τ 0.1, ε 2.324e-4) and 128 Adam steps per fit.

**Decision (owner-approved).**
- **E-current-v2 is a certified alternative LP3 E recipe.**
- **E-avg remains the preferred LP3 E recipe**, because E-current-v2 needs 5.5–9.7× its fits.

## Parity

The D-tiny fit-32 transition was restored on both seeds from the local archive after a SHA-256 check. That covers the Adam states, teacher arrays, clocks, denominators and RNG. The E-tiny four-fit trial was replayed with the unchanged `audit_leduc_phase_c.experiment`.

- **Recorded values.** All 115 per seed agree within 2.5e-14 native units:
  - endpoints 7.647/3.879;
  - 4-fit maxima 7.943/6.024;
  - current teacher 5.257/4.266 at entry and 5.364/4.237 at fit 4.
- **Fit-4 checkpoints.** They agree with the archived `lp3-E-tiny-*-004` to rounding, not bit for bit.
  - Teacher arrays differ by ≤ 1.1e-13, on an average array of magnitude 828.
  - Network weights differ by ≤ 1.9e-14.
  - Adam moments, clocks and RNG are identical.
- **No-op check for the `alpha` keyword.** `experiment` gains an optional `alpha` that defaults to the old value. The `42fe014` module and the working module replay C-tiny, D-tiny and E-avg (two fits, both seeds) bit for bit, in rows and in fit-2 checkpoints. They match the recorded traces within 4.2e-15 (`noop-check.jsonl`).

## Exact tabular teacher

The same PDCFR+ teacher was continued from the D-tiny fit-32 state with exact tabular play and scored exactly after every round, to round 100,096.

**Arms:**
- no admission;
- exact current-iterate proposals, the iterate the E-current network is trained to reproduce;
- exact realization-average proposals.

The two admitted arms each ran at α 1/4096, 1/256 and 1/16. A window is 32 fits × 17 rounds = 544 rounds, and fits are counted from E entry at round 4,896.

| Seed | Arm | Last round ≥ 1 | First 32-fit window ends | Rounds < 1 | Longest sub-1 run | Current at 10⁵ | Average at 10⁵ |
|---|---|---|---|---|---|---|---|
| 0 | none | 9,439 | fit 299 (round 9,979) | 95.2% | 166.6 windows | 4.7e-13 | 4.0e-9 |
| 0 | current, any α | 9,439 | fit 299 | 95.2% | 166.6 windows | 4.7e-13 | 4.0e-9 |
| 0 | average 1/4096 | 9,439 | fit 299 | 95.2% | 166.6 windows | 3.8e-13 | 4.0e-9 |
| 0 | average 1/256 | 9,418 | fit 298 | 95.3% | 166.7 windows | 5.3e-12 | 4.0e-9 |
| 0 | average 1/16 | 9,095 | fit 279 | 95.6% | 167.3 windows | 8.2e-11 | 3.4e-9 |
| 42 | none | 7,301 | fit 173 (round 7,837) | 97.5% | 170.6 windows | 4.2e-13 | 1.4e-9 |
| 42 | current, any α | 7,301 | fit 173 | 97.5% | 170.6 windows | 4.2e-13 | 1.4e-9 |
| 42 | average 1/4096 | 7,301 | fit 173 | 97.5% | 170.6 windows | 7.2e-13 | 1.4e-9 |
| 42 | average 1/256 | 7,295 | fit 173 | 97.5% | 170.6 windows | 4.4e-12 | 1.4e-9 |
| 42 | average 1/16 | 7,207 | fit 167 | 97.7% | 170.8 windows | 6.0e-11 | 1.3e-9 |

- **At entry** the current iterate is a strict period-2 cycle: 4.4/5.3 (seed 0) and 4.9/4.2 (seed 42). With 17 rounds per fit it alternates fit by fit, which is the high/low pattern of the failed trial.
- **Before crossing,** it settles on a plateau of about 1.8 (seed 0) or 1.1–1.6 (seed 42).
- **After its last round ≥ 1** it never returns above 1, and it ends four to five orders of magnitude below the average.
- **The average** stays ≤ 0.023 throughout.
- **Cold-start cross-check.** The teacher was also run from its B cold start, with no admission at any stage. It ends its transient at rounds 9,439 and 7,303, the same rounds as the continuation from D. So C-tiny and D-tiny admission neither caused nor lengthened the transient. This is a lineage cross-check only: the run matches the recorded B/B3/B3R rounds to 6.6e-7 / 1.1e-7 native units.

## Intrinsic oscillation, not admission disturbance

With zero admission the tabular teacher reproduces the trial's current-teacher scores to 1e-4: 4.404, 5.240, 4.492 and 5.364 on seed 0. It stays above 1 for another 267 fits (seed 0) and 141 fits (seed 42).

- **The E-current failure is intrinsic** to the PDCFR+ last iterate at that point of the trajectory, and it is a finite transient.
- **Exact current proposals are a no-op.**
- **Exact average mixing at 1/16** shortens the transient by only 340 rounds (seed 0) and 90 rounds (seed 42).

## Admission comparison (neural E-current, 512 fits)

From the same transition, with α the only change. Every proposal was admitted by recipe; there was no rejection guard.

| α | Seed 0 window end / max | Seed 42 window end / max | Teacher last fit ≥ 1 (s0 / s42) | Endpoints | Largest pre-admission shift |
|---|---|---|---|---|---|
| 0 | 310 / 0.921 | 177 / 0.948 | 267 / 141 | 0.175 / 0.174 | 0 |
| 1/4096 | 309 / 0.970 | 177 / 0.949 | 267 / 141 | 0.174 / 0.174 | 0.0013 |
| 1/256 | 309 / 0.939 | 177 / 0.945 | 267 / 141 | 0.178 / 0.175 | 0.021 |
| 1/16 | 315 / 0.949 | 179 / 0.915 | 273 / 141 | 0.177 / 0.174 | 0.33 |

- Up to α 1/256 the teacher's crossing matches the tabular control fit for fit. α 1/16 delays seed 0 by six fits.
- **E-current-v2 (α 1/4096):** the largest raw-proposal score was 5.64 (seed 0) and 4.96 (seed 42).

## Certificate: E-current-v2

**Recipe:** current-iterate targets, the playing network as the proposal, α 1/4096 and 17 rounds per fit, from the D-tiny fit-32 transition. Only the stopping rule changes: no 4-fit abort, and a 512-fit budget.

| Seed | First window (fits) | Window max | Sustained below 1 through fit 512 | Endpoint | Last-window max |
|---|---|---|---|---|---|
| 0 | 278–309 | 0.970 | 235 fits | 0.174 | 0.178 |
| 42 | 146–177 | 0.949 | 367 fits | 0.174 | 0.177 |

- **Work counters at fit 512, both seeds:** 167,936 playing Adam steps, 8,192 proposal Adam steps and 13,600 teacher rounds.
- **Gate check.** The coordinator independently recomputed both windows from `neural-E-current-v2-{0,42}.jsonl` over all three contexts.
- **Margin.** The seed-0 first-window maximum of 0.970 is close to the gate, but the run then stays below 1 for 235 further fits.
- **The original E-current failure stands as recorded.** It was the 4-fit abort firing during an intrinsic, finite last-iterate transient. It was not an admission or fitting failure.

## Economics

| | E-current-v2 (s0 / s42) | E-avg |
|---|---|---|
| Fits to first window | 309 / 177 | 32 |
| Teacher rounds to first window | 5,253 / 3,009 | 544 |
| Cost multiple vs E-avg | 9.7× / 5.5× | 1× |
| Wall time on one core (0.79 s per fit) | ~4.1 / ~2.3 min | ~25 s |

- The transient is fixed in teacher rounds: about 4.5k (seed 0) and 2.4k (seed 42) past entry. Those rounds alone cost about 0.2 s, so the cost is almost entirely the neural fits.
- Fitting more rounds into each fit would cut the fit count roughly in proportion. It changes the batch and the schedule clock, though, so it would be a new recipe, and it was not tested.

## Prediction strength (observational; the authorized tabular λ diagnostic follows below)

Two observational readings of the unchanged trajectory point at the predictive step:

- **Consecutive-iterate mean.** The mean of two consecutive iterates scores 0.02–0.07 at entry, and 0.0085 on the 1.8 plateau.
- **Policy without the prediction term.** The plain regret-matching+ policy of the stored regrets scores 1.5–1.7 at entry. On seed 0 it crosses 1 at about fit 129, against fit 267 for the current iterate.

The cycle therefore looks like a period-2 overshoot around a near-equilibrium centre. The tabular λ comparison (§ "Prediction-strength diagnostic") tests this directly.

## Reproduction

Run from `training/` with:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19
```

```bash
python audit_lp3_e_current.py parity  --seed 0
python audit_lp3_e_current_noop.py 42fe014 0
python audit_lp3_e_current.py tabular --seed 0 --fits 5600
python audit_lp3_e_current.py cold    --seed 0 --horizon 100000
python audit_lp3_e_current.py neural  --seed 0 --fits 128 --alpha 4096 --recipe E-current-v2 --keep KEEP
python audit_lp3_e_current.py neural  --seed 0 --fits 256 --alpha 4096 --recipe E-current-v2 --keep KEEP --resume-trace TRACE
python audit_lp3_e_current.py summary --seed 0 --recipe E-current-v2 --resume-trace TRACE
```

- Continue `neural` in 128-fit chunks to 512. Chunked runs reproduce an uninterrupted 512-fit run bit for bit.
- Use seed 42 for the second seed.
- `--alpha` takes 0, 4096, 256 or 16, meaning 1/4096 and so on.
- Tests: `training/test_audit_lp3_e_current.py` (5 tests).

### Checkpoints

| File | Role | SHA-256 |
|---|---|---|
| `checkpoints/lp3-E-current-v2-0-512.pt.gz` | E-current-v2 endpoint, s0 | `b937f813bc298dc19f60bc301f6cae18cddbcb4f4174fae2c398e173fc0ede87` |
| `checkpoints/lp3-E-current-v2-42-512.pt.gz` | E-current-v2 endpoint, s42 | `703ad51dd14fafe5c432effe61668a2f2f47dc6cf5d97a28ec5fdc042752db5b` |
| `leduc-priority/checkpoints/lp3-D-tiny-0-032.pt.gz` (archived parent) | D → E transition, s0 | `308184785f25ff15e9d0f8e3912600c3c38a2f426741381a0bb0b60ff6b9d77d` |
| `leduc-priority/checkpoints/lp3-D-tiny-42-032.pt.gz` (archived parent) | D → E transition, s42 | `2507500fa5075416610d773824b97d7542efacea97029ce605796efee23a16c9` |

- The window is reproduced from the archived parent in at most 309 fits, about 4 minutes.
- No intermediate window-start state is retained.

## Compute

About 75 single-core CPU-minutes, at nice 19 with one process at a time.
