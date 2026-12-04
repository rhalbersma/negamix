# G5 — Selective search schedules under exact certification

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** Fixture G5 of the selective-search roadmap (#124). It is stacked on G4 (#131), which passed its gate, and
it follows the agent policy in AGENTS.md / CLAUDE.md (#132 at `8c754ce`).

**Not in scope.** Neural caps (C6), training, new optimizers, S11, and G6–G10. #88 and calibration are unchanged.

**Executables** (in `research/c_series/g5/`; experiments run single-threaded at nice 19):

| file | purpose | output |
|---|---|---|
| `g5_selective_schedules.py` | main experiment | `g5_out_<GAME>.txt`, `g5_traces_<GAME>.json` |
| `g5_analyze.py` | summaries | `g5_summary.txt` |
| `g5_selective_schedules.py diag` | diagnostic arm 1: K sweep | `g5_diag_out.txt` |
| `g5_diag_decomp.py` | diagnostic arm 2: ledger vs Γ | `g5_diag_decomp_out.txt` |
| `g5_diag_gamma.py` | diagnostic arm 3: Γ by seat | `g5_diag_gamma_out.txt` |

`MANIFEST.md` records how to resume.

**Labels.**
* T theorem (inherited); E exact measurement; CF counterfactual cost model; H hypothesis; R recommendation.
* Single seed throughout (ρ rng 1, DL rng 7). Fixed horizons: KP13 T = 300, LP3 T = 200, LD4 T = 160. K = 8 inner
  iterations.

## 1. Guarantees (inherited, not new)

* Every certificate here is G1 (exact leaves) or G1 with sound caps (D = 0), restarted at each frontier change (G2).
* Each run asserts NC ≤ certified bound in every round. The certified incumbent is the minimum accepted bound over
  all segments; its NC is recorded when it is accepted.
* Typed caps and witnesses are reused only where G4 shows they are valid.
* **Result: 0 assertion failures in 10,560 round checks** (48 runs), plus the diagnostic runs.
* None of the empirical comparisons below is a theorem.

## 2. Design

**Trunk structure.** A trunk is a base cut S plus a set of expansion units (public subtrees, both seats).

| game | S | units | full set |
|---|---|---|---|
| KP13 | public `''` | `c`, `b`, `cb` (`cb` requires `c`) | S + all units is the full game |
| LP3 | preflop | board rank 0, 1, 2 | S + all units is the full game |
| LD4 | fewer than 2 bids | seat 0's third-bid rows, grouped by first bid (7 units) | S + all units is still depth-limited (fewer than 3 bids) |

**Schedules.** Five as requested, plus two controls and an explicit test of shrinking.

| schedule | behaviour |
|---|---|
| balanced-shallow | S, fixed |
| balanced-deep | S + all units, fixed. On KP13 and LP3 this is plain full-game #88: the reference |
| unbalanced | S + a fixed half of the units |
| deepening | S, then all units at T/4 |
| late-branch | S for T/4 rounds, then expand the half of the available units with the largest entry mass (re-search) |
| late-branch-rev | as late-branch, with the reverse ordering (ordering control) |
| repair | every T/6 rounds, add the unit with the largest continuation gap Σ_J (B_J − on-policy value at J). Above a budget of half the units, remove the trunk unit with the smallest ledger share |
| expand-shrink | S → all units at T/3 → unbalanced at 2T/3 |

**Defaults inherited from G4.**
* Every frontier change restarts the strategic clock, re-initializes the continuation solver and keeps the
  incumbent.
* Ranking passes are charged as online work.

**Three experiments.**
1. **Actual exact-oracle costs (E).** Leaves are the exact typed best response. Work counts node visits:
   * trunk;
   * oracle (2 × continuation terminals);
   * resolve (2K × continuation terminals);
   * accumulation (all sequences);
   * certification (trunk sequences);
   * ranking.
2. **Idealized cheap exact leaves (CF).** The same trajectories as experiment 1. A leaf (its value and its
   continuation) costs one unit per boundary type per seat, and accumulation covers trunk sequences plus boundary
   types. This is an accounting counterfactual: it is **not** a measured runtime.
3. **Synthetic sound caps (E trajectory, both cost models).** Leaves are exact + 0.05·(|ξ_J| + ½)·M_J, so the caps
   upper-bound the best response and D = 0.

**Metrics.**
* Work to reach an accepted bound. Thresholds: KP13 1e-2 / 1e-4 / 1e-6; LP3 and LD4 0.3 / 0.2 / 0.1 / 0.05.
* Accepted bound and incumbent NC at matched work of 0.25 / 0.5 / 1.0 × the smallest total work among the
  schedules.
* The full tables are in `g5_summary.txt`.

## 3. Results

### 3.1 Actual exact-oracle costs (E)

| game | best at every matched budget | work to thresholds (k) for the best schedule | best depth-limited schedule |
|---|---|---|---|
| KP13 | balanced-deep, i.e. full-game #88 (1.8e-10 at 531k) | 28 / 58 / 126 | repair: 816 / 936 / – |
| LP3 | balanced-deep, i.e. full-game #88 (0.030 at 2.5M) | 495 / 706 / 1251 / 1870 | deepening, but only because it reaches the full game: 2658 / 5627 / 6172 / –. No depth-limited trunk reaches 0.1 |
| LD4 | balanced-shallow (0.040) | 891 / 1560 / 4605 / 8468 | late-branch-rev is second (0.052); the full depth-3 cut reaches only 0.137 |

**Cost shares (actual).**
* The continuation re-solve is 64–88% of the work in every depth-limited schedule, and 83–85% on LD4.
* The oracle is 8–11%.
* Ranking and transport are below 0.5%.

**Result.** No selective schedule accelerates certification under actual costs.

### 3.2 Idealized cheap exact leaves (CF; not runtime)

**KP13.** Selective schedules beat full-game #88.
* Work to 1e-4 / 1e-6:
  * late-branch-rev: 39k / 64k;
  * repair: 33k / –;
  * full game: 58k / 126k.
* Certificate at matched work 37k: repair 2.7e-5 vs 2.2e-3.
* Certificate at matched work 74k: late-branch-rev 3.0e-7 vs 2.5e-5.

**LP3.**
* balanced-shallow leads at every matched budget (0.21–0.23).
* Every depth-limited schedule stalls between 0.185 (late-branch) and 0.34, and none reaches 0.1.
* Only schedules that reach the full game get to 0.1.

**LD4.**
* balanced-shallow is best (0.040 at 366k). late-branch-rev is second (0.051).
* The deepest cut is worse (0.19 at matched work).

**Result.** Cheap leaves remove the cost penalty, but on LP3 and LD4 they do not remove the certificate floor of
deeper or selective trunks.

### 3.3 Synthetic sound caps (E trajectory)

**Floors set by cap looseness.**
* KP13: 0.25 for balanced-shallow and 0.066 for unbalanced.
* LP3: 0.71–1.94 for the depth-limited schedules.
* LD4: 0.59–0.87.

**Retained incumbent.** Schedules that reach the full game (deepening, expand-shrink) escape the floor. expand-shrink
keeps its expanded-phase incumbent after shrinking: 1.3e-7 on KP13 and 0.16 on LP3.

**LD4.** Expanding schedules have the lowest floors (expand-shrink 0.59, late-branch 0.60), compared with 0.85 for
balanced-shallow.

**Result.** With loose caps, the ordering of schedules inverts: depth reduces exposure to the caps.

### 3.4 Ordering, restarts and shrinking (E)

**Mass ordering vs its reverse** (late-branch vs late-branch-rev, exact leaves):

| game | mass ordering | reverse ordering | which is better |
|---|---|---|---|
| KP13 | 1.3e-2 | 1.6e-10 | reverse |
| LD4 | 0.181 | 0.049 | reverse |
| LP3 | 0.185 | 0.207 | mass |

Entry mass is not a reliable ordering signal.

**Gap-driven repair.**
* Best under the counterfactual on KP13; worst on LP3 (0.26); middle on LD4 (0.13).
* It restarts four to five times. Each restart discards the segment's averages, so frequent restarts cost certificate
  progress even when the expansion choice is good.

**Shrinking** happened in repair (KP13, LP3, LD4) and in expand-shrink.
* Certificates stayed valid, with 0 assertion failures.
* The incumbent was retained across every shrink.

## 4. Diagnosis

This follows the revised G5 decision rule: a negative result triggers diagnosis, not abandonment. Three diagnostic
arms were run, which is the policy limit.

1. **Continuation cost (E).** Under actual costs the re-solve dominates (64–88%). On KP13 and LP3 the full game has
   no continuation, which is why it wins.
   * This explains the gap between §3.1 and §3.2.
   * It does not explain the LP3 and LD4 floors.

2. **K sweep (arm 1, E).** The shallow certificate does not improve with K = 32 or 128:
   * KP13: 7.8e-3 for every K;
   * LP3: 0.28 / 0.27, vs 0.21 at K = 8.

   Inexactness of the continuation solve is not the limiting factor at fixed T.

3. **Decomposition (arm 2, E).**
   * **KP13 shallow is limited by the trunk ledger.** Ledger/W falls 1.6e-2 → 1.2e-2 → 7.8e-3 at t = 75 / 150 / 300,
     roughly t^−½. Γ/W is 1.5e-3, and K = 32 reduces Γ fourfold while leaving the ledger unchanged.
   * **LP3 shallow is limited by Γ**: Γ/W ≈ 0.18–0.22 against a ledger/W of 0.03.

4. **Γ by seat (arm 3, E, approximate).**
   * LP3: Γ/W = −0.042 (seat 0) + 0.220 (seat 1).
   * Against seat 0's pre-update policy, seat 1's term is 0.177, so the alternation share is ≈ 0.04. The reference
     uses seat 1's post-update trunk policy, so this split is approximate.
   * The remaining ≈ 0.14 is the per-round continuation's exploitability against the moving trunk.
   * KP13 has no measurable alternation share.

**Hypotheses** (H; untested, not conclusions):

* **H-G5a.** With best-response leaves against a continuation that is re-solved every round, the trunk's #88
  regret loses the fast rate it has in the full game (KP13: about t^−½).
* **H-G5b.** The LP3 Γ floor comes from deploying a short-window average (K iterates) of a warm-started inner
  process. Its exploitability against a moving trunk does not shrink with K. A longer continuation average, or an
  exact subgame equilibrium per round, would test this.
* **H-G5c.** On LD4, shallow beats deep because every additional trunk row is learned under the slow depth-limited
  dynamics of H-G5a, while the continuation covers those rows more cheaply.

**Factors examined and excluded:**
* transport overhead: none (cold restarts; ranking < 0.5%);
* branching: 3 / 3 / 7 units;
* cap looseness: matters only for experiment 3.

## 5. Conclusion

1. **(E)** Under actual exact-oracle costs, no selective or iterative schedule accelerates certified convergence on
   KP13, LP3 or LD4. Full-game #88 dominates where it is available, and the shallowest trunk wins on LD4.
2. **(CF)** Under the idealized cheap-leaf model, selective schedules win on KP13 only, by about 2× in work to 1e-6.
   This is not a runtime claim.
3. **(E)** With sound but loose caps, depth reduces cap exposure, and the retained incumbent carries the best
   certificate across a shrink.
4. **(H)** The obstacle is the depth-limited learning dynamics (H-G5a/b), not the schedule. Until H-G5a/b are
   resolved, schedule design is second-order.

**Recommendations for follow-up** (each needs authorization; none is G6–G10 scope):
* (R) Test H-G5b with an exact per-round subgame solve (LP solve of the continuation given the trunk ranges) as a
  single arm.
* (R) Test H-G5a by replacing the best-response leaves with on-policy continuation values in the trunk update. G1
  then needs its D term.

**Caveats.**
* One seed and fixed horizons.
* Thresholds and matched-work fractions were chosen per game before the comparison.
* The idealized model keeps the K = 8 trajectory, so cheap leaves are charged but not made more accurate.
