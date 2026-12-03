# C5 envelope certificates in native depth-limited search (experimental)

This is an experimental draft on `claude/native-envelope`. It does not touch #105 or `research/*`. `cpp/` is byte-identical to 78c19ed (engine 0.1.0), and `cpp-ext` is unchanged.

**Spec.** `docs/c5-followups.md` (research/c-series d6465c6, PR #95):
- §2: the trunk max–sum;
- §3: range-robust per-history caps, the sublinear envelope, and the §3.3 validity conditions.

The closed-form envelope and its guards are `c5_caps_native.envelope` (#111, verified there against the reference).

**Labels.** **T** theorem, **C** conditional, **E** executed check on a finite run. Nothing here is a convergence or asymptotic claim.

**Milestones.**
- **LP3 (Leduc d2).** Results below, unchanged since the LP3 milestone (7dc4276); the rerun reproduces them exactly.
- **LD6 (Liar Die, cuts d2 and d4).** Adds:
  - the flat caps at both cuts;
  - nested caps (Lemma 3.1);
  - arm (d), selective repair inside a search invocation;
  - native peak memory, and lifetimes in rounds and in decisions.

**Answer to the principal question (E, two games, finite runs).**
- **Arm (c), reuse across strategic iterates for the decision certificate, gives no net advantage** in any LP3 or LD6 configuration against the integrated baseline (b-int). That baseline is the no-envelope arm credited with the frontier values the search already produced; against it, arm (c)'s net is minus its certification cost by construction.
- **Against the plain arm (b)**, arm (c) nets positive only where continuations stay unchanged for long:
  - LD6, every dynamics except re-search;
  - Leduc at τ = 5e-2.
- **Arm (d), the same certificates used to skip the search's own per-round checks, pays only on LD6 d2.** There it avoids 93% of those checks net of certification. The LD6 d2 caps are exact there: slack 0, a structural property of the game (C, below).
- **Arm (d) loses on LD6 d4 and on Leduc.**

## What is certified

A decision is the deployed profile after one outer round of native search: the trunk policy plus one continuation per frontier public state. For each exploiter seat d, the certified quantity is BR_d, d's counterfactual best-response value at the root; NC = BR_0 + BR_1.

BR_d is a max–sum over d's trunk information-set tree. Its leaves are:
- **Frontier leaves:** at frontier state b and exploiter type t, the exact typed best-response CFV V_{b,t}(w_b). This is a function of the defender's entry reach w_b, convex and homogeneous of degree 1 (T).
- **Trunk terminals:** chance × defender reach × payoff. In Leduc these are the folds inside the trunk; omitting them breaks equality with the engine (tested).

## Arms (`training/envelope_native.py`, `envelope_nested.py`, `envelope_screen.py`)

| Arm | Computation | Cost counted |
| --- | --- | --- |
| (a) full traversal | the engine's exact `best_responses` on the whole profile | 2 × game histories |
| (b) depth-limited, no envelopes | exact typed BR values at every frontier state (`Local.check`), then the trunk max–sum | entry ranges + check histories + trunk nodes |
| (b-int) integrated baseline (primary) | arm (b) credited with the frontier values the S4 search already produced (its checks and solves return them) | entry ranges + trunk nodes |
| (c) depth-limited with envelopes | per (frontier state, exploiter seat): a range-robust cap reused while valid, then the trunk max–sum | entry ranges + trunk nodes, certification checks, fallbacks |
| (c-nested), LD6 | outer caps at d2 derived from inner caps at d4 (Lemma 3.1), then the d2 trunk max–sum (`training/envelope_nested.py`) | ranges + trunk + inner certification checks + middle-zone max–sums + fallbacks |
| (d) selective repair (`training/envelope_screen.py`) | inside one search invocation, the caps replace the S4 per-round check of a held region whenever its certified gap bound is ≤ τ; the decision certificate uses the cap where the check was skipped | checks still run + certification + fallbacks, against the S4 checks |

**Entry ranges.** Arms (b) and (c) both need the per-decision entry ranges. Their evaluation is charged to both arms, in visits and seconds. The visits are multiplications along the entry chains: 48 per decision on Leduc d2, 60 on LD6 d2, 840 on LD6 d4. A fallback reuses the ranges already computed and is not charged for them again. This follows the S0 accounting change on `claude/native-search-s8` (6438ee6).

**What is excluded from every arm.**
- **The outer search.** `Search.advance` is shared by all arms and excluded from all of them. That covers the PDCFR+ trunk passes and, with `commitments=True`, the S5b typed best response per boundary request that no `Work` field counts (#112, 524684f). No arm sums engine `Work` counters of the outer search.
- **The dynamics' own frontier work** is reported separately: the S4 checks, and the local re-solves with every history counter of the solve summed (`boundary_histories` included; it is 0 for local solves).

**Arm (b) equals arm (a)** to 1e-12 at every decision of every dynamics (E, tested).

**The cap.** Arm (c) uses the C5 cap for each (state, exploiter seat). It stores:
- per-defender-history points κ[t, h]: the BR value of exploiter type t against defender reach e_h, one `Local.check` per defender type;
- a certification point (w0, V(w0)): one check at the current ranges;
- the closed-form sublinear envelope with its guards.

**Storage** is 120 B per cap on Leduc (3 × 3 types), 384 B on LD6 d2 (6 × 6) and up to 2.1 kB on LD6 d4 (36 × 6).

**Validity conditions (§3.3), all enforced, conservative rule only.**

| | Condition | Enforcement |
| --- | --- | --- |
| V1 | the defender's continuation inside the region is unchanged | its rows are compared bitwise with the certified rows |
| V2 | caps are evaluated at the post-change reach | the envelope is evaluated at the current w_b at every decision |
| V3 | stored sibling values are not reused when their weights moved | no stored leaf or trunk value is reused; the trunk max–sum is recomputed every decision from caps at the current reach |

An invalid cap is **refused and re-certified**. There is no transport or drift policy.

**Acceptance.** A decision is accepted for seat d iff V̂_d ≤ V_ref,d + ε (ε = 1e-3). V_ref,d is the exact value at the last exact evaluation. A rejected decision falls back to arm (b), whose cost is counted, and rebases V_ref (the ST5 baseline rule).

**C6 plug-in point.** `CapStore.valid(k, d, continuation)` is where a transport policy would decide to keep a cap across a defender change, for example by a drift bound (Prop 2.6) or a refresh schedule for w0. Here it is exactly V1. The refresh schedule for w0 is also C6; here w0 changes only at re-certification.

**Composition depth.**
- **LP3.** The composition has one level: the trunk max–sum over frontier caps. This is where §3.3's conditions act.
- **LD6.** Two-level nesting (Lemma 3.1) is in its own section below.

## Search dynamics (`envelope_native.trajectory`)

Every decision comes from the native depth-limited search: `Search(..., 'nested')` with PDCFR+ outer iterations and the fixed S4 rule (`check` 16, `nested_iterations` 256). After each outer round:
- **Trunk policy.** The deployed trunk is the normalized PDCFR+ average, or the current iterate.
- **Continuations.** Each frontier continuation is either:
  - **held** while its exact gap at the new entry ranges is ≤ τ (the S4 stored-continuation rule); or
  - **re-solved** with `Local.solve`.

| Dynamics | Trunk | τ | Re-solves per decision (of 8) |
| --- | --- | --- | ---: |
| held-avg | average | 1e-2 | 1.87 |
| held-avg-5 | average | 5e-2 | 0.56 |
| held-cur | current iterate | 1e-2 | 6.93 |
| re-search | average | (every continuation re-solved every decision) | 8 |

## LP3 results: E (Leduc d2, 8 frontier states, 300 decisions; `training/envelope_lp3.py`, `results/native-envelope/lp3.json`)

**Setup.**
- Single core at nice 19; the load average (0.8–1.5) is recorded.
- Visits are deterministic history or node counts.
- Seconds are a Python driver around the engine: arm (c)'s cap arithmetic is Python, arms (a) and (b) are mostly engine time. They are not a fair C++ comparison.

| | held-avg | held-avg-5 | held-cur | re-search |
| --- | ---: | ---: | ---: | ---: |
| initial construction (16 caps), visits | 30,096 | 30,096 | 30,096 | 30,096 |
| certifications (incl. initial) | 1,124 | 334 | 4,156 | 4,792 |
| reuse rate (cap uses that were reuses) | 0.766 | 0.930 | 0.134 | 0.002 |
| refused by V1 | 1,108 | 318 | 4,140 | 4,776 |
| cap lifetime at refusal: reuses (range changes under reuse) | 2.07 (2.07) | 6.17 (6.16) | 0.04 (0.04) | 0.002 (0.001) |
| cap lifetime at refusal: **decisions served** · **outer rounds alive** (coincide: one decision per round) | 3.07 · 3.07 | 7.17 · 7.17 | 1.04 · 1.04 | 1.002 · 1.002 |
| caps still alive after 300 decisions: mean rounds alive (censored) | 87.1 | 157.5 | 31.8 | 1.0 |
| accepted / rejected, seat 0 · seat 1 | 297/3 · 298/2 | 298/2 · 298/2 | 299/1 · 298/2 | 298/2 · 298/2 |
| **violations (V̂ < exact) / unsafe acceptances** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |
| visits, arm (a) | 1,161,600 | 1,161,600 | 1,161,600 | 1,161,600 |
| visits, arm (b) (incl. 14,400 range visits) | 1,151,100 | 1,151,100 | 1,151,100 | 1,151,100 |
| visits, **arm (b-int)**: arm (b) credited with the frontier values the search already produced (ranges + trunk) | 22,500 | 22,500 | 22,500 | 22,500 |
| visits, arm (c): ranges and trunk + certification + fallback | 22,500 + 2,225,520 + 15,156 | 22,500 + 618,576 + 11,367 | 22,500 + 8,337,312 + 7,578 | 22,500 + 9,010,656 + 11,367 |
| **net avoided visits, (b-int) − (c) = −certification − fallback trunk** | **−2,225,628** | **−618,657** | **−8,337,366** | **−9,010,737** |
| **net avoided visits, (b) − (c)** | **−1,112,076** | **+498,657** | **−7,216,290** | **−7,893,423** |
| net, decisions 0–49 | −980,784 | −340,467 | −1,232,118 | −1,309,923 |
| net, decisions 200–299 | +308,328 | +368,520 | −2,441,400 | −2,633,400 |
| frontier visits of the search dynamics themselves (re-solves + S4 checks) | 23.7 M | 4.1 M | 81.2 M | 82.9 M |
| regret rows updated by the local re-solves | 1.55 M | 0.20 M | 5.51 M | 5.69 M |
| seconds: (a) · (b) · (c) | 0.78 · 0.43 · 1.72 | 0.76 · 0.42 · 1.36 | 0.81 · 0.47 · 2.92 | 0.76 · 0.42 · 2.88 |
| cap store · Python peak of the replay (tracemalloc, first run) | 1.9 kB · 0.77 MB | 1.9 kB · 0.69 MB | 1.9 kB · 0.78 MB | 1.9 kB · 0.83 MB |
| native live-byte peak above baseline per decision, max: (a) · (b) · (c) | 10.5 · 9.7 · 42.5 kB | 10.5 · 9.7 · 40.8 kB | 10.5 · 9.6 · 40.8 kB | 10.5 · 9.4 · 40.6 kB |
| exact NC, first → last decision | 0.331 → 0.037 | 0.353 → 0.067 | 1.622 → 0.145 | 0.331 → 0.037 |
| certificate slack V̂ − exact, max · mean | 0.064 · 0.018 | 0.163 · 0.090 | 0.041 · 0.003 | 8e-17 · −6e-18 |

**Peak memory.**
- **Native.** Measured under the counting allocator of #112 (`tools/alloc_counter`, built from 0917437 into a scratch directory and loaded with `LD_PRELOAD`, `PYTHONMALLOC=malloc`; no file of it is added here). It counts every live heap byte: engine C++ allocations, NumPy buffers and Python objects.
- **Per-arm peak.** The row above is the largest live-byte peak above the pre-arm baseline over the 300 decisions (one arm at a time). Arm (c)'s includes certification.
- **Process peak.** 19.6 MB after the first dynamics, rising to 34 MB as the script keeps every trajectory in memory. It is dominated by the stored trajectories, not by any arm.
- **Python peak.** The tracemalloc row is from the first run (tracemalloc is off under the counting allocator). It includes the ledger records.
- **Reproduction.** The rerun under the allocator reproduces every LP3 number of the first run exactly (compared field by field).

### Adversarial regressions (held-avg, 300 decisions; each drops one condition)

| Variant | Condition dropped | Violations | Unsafe |
| --- | --- | ---: | ---: |
| guarded | none (V1–V3 jointly) | 0 | 0 |
| stale-cap | V1: cap kept after the defender's continuation changed | 2 | 1 |
| old-reach | V2: cap evaluated at its certification reach w0 | 2 | 0 |
| degree-1 | range-robustness: conditional values at w0 × current mass, the parent's class (b) | 80 | 0 |
| stale-leaf | V3: last decision's leaf values reused at states whose continuation is unchanged but whose reach moved | 2 | 0 |
| joint (stale-cap + old-reach + stale-leaf) | all three §3.3 conditions | > 0 (tested) | |

These are the native analogues of ST1 (sibling reuse, degree-1), ST4 (stale caps) and ST5. Each failure shows that its condition is necessary on this fixture. They are not counterexamples to the spec.

## LP3 reading (E: one fixture, finite runs; no general efficiency claim)

1. **Soundness holds under real search dynamics (E; T for the envelope).** Every guarded acceptance and every cap evaluation was checked against the exact oracles: 0 violations and 0 unsafe acceptances in 1,200 decisions over four dynamics.
2. **Envelope reuse does not give a net advantage under realistic search dynamics on LP3.** The principal finding is negative, qualified as follows.
   - **Re-search and current-iterate dynamics.**
     - Under per-decision re-search, every continuation changes every decision, so V1 refuses every cap.
     - Under current-iterate dynamics, 6.9 of 8 continuations change per decision.
     - In both cases certification costs (nh + 1) = 4 checks per cap, so arm (c) costs about 8 times arm (b).
   - **Held-continuation dynamics.**
     - **Break-even.** One certification costs about 4 frontier checks per seat, against 1 check per state per decision for arm (b). A cap pays off only if it lives roughly 8 decisions.
     - **Measured lifetimes.** At refusal a cap has served 3.1 decisions (2.1 reuses) at τ = 1e-2 and 7.2 (6.2 reuses) at τ = 5e-2. One decision is one outer round in every dynamics here, so the lifetimes in strategic rounds are the same numbers.
     - **Totals.** Net visits are negative early (decisions 0–49), when continuations are re-solved often, and positive late (200–299), when they settle. Over 300 decisions the total is −1.1 M at τ = 1e-2 and +0.5 M at τ = 5e-2.
   - **The S4 rule already computes arm (b)'s leaves: the integrated baseline (b-int) is the primary comparison.**
     - A held continuation is checked at the new ranges every round (the S4 gap test), and `Local.solve` returns the exact typed BR values of its final policy at its ranges, equal to a check to 7e-16 (E).
     - So a search running the S4 rule already holds arm (b)'s frontier values. Arm (b) then costs only its entry ranges and trunk max–sums, and arm (c) cannot avoid any frontier visit.
     - The integrated net is **−certification** by construction, negative under every dynamics (−0.6 M to −9.0 M).
   - **Relative scale.** In every dynamics, certification is 9–15% of the search's own frontier work.
3. **Where envelopes could pay (C, not shown here).** Envelopes could pay only where the certified profile's frontier values are not a by-product of the search. Examples:
   - certifying many candidate trunk profiles per decision against fixed continuations;
   - holding continuations without a check: this became arm (d) at LD6, which also loses on Leduc (below);
   - a cheaper certification pass. The spec's "d sees h" relaxation, one traversal instead of nh + 1, is not available from the engine at 78c19ed and is not implemented.

   The second example needed certificate lifetimes far longer than those measured on Leduc.
4. **Range-robustness is what makes reuse possible at all (E).**
   - Nearly every reused cap was reused at a changed reach: lifetimes in range changes ≈ lifetimes in decisions.
   - The degree-1 shortcut fails 80 times, so per-history caps with the envelope are required.
5. **Acceptance here is easy (E).** Exploitability falls from about 0.33 toward 0.04 along the run, so V̂ ≤ V_ref + ε holds against the decreasing baseline even with envelope slack up to 0.16. The acceptance rate says nothing about envelope tightness; the slack columns do.

## LD6 results: E (`training/envelope_ld6.py`, `results/native-envelope/ld6.json`)

**Game.** LD6 is perfect-recall six-sided Liar Die (`training/ld6.py`), with 352,945 histories.
- **Cut d2:** 5 frontier states; 6 × 6 types; a 12-row trunk.
- **Cut d4:** 10 frontier states; 36 × 6 types; a 132-row trunk.

**Entry chains.** Roll channels refine along the path, because each claimant rolls a new die. The entry chains therefore:
- map path symbols to action slots through the engine's per-observation symbol lists;
- coarsen a boundary channel to an ancestor's channel by mixed-radix prefix.

With these chains the trunk max–sum reproduces the engine's best responses at both cuts (tested). Earlier own sequences come from the engine's own parent pointers.

**Setup.** Same as LP3, with these differences:
- **Decisions:** 200 per dynamics, except 40 for re-search.
- **Seed:** one.
- **Load average:** 1.0–1.6.
- **Allocator:** everything runs under the counting allocator.

**Dynamics.** As for LP3, with τ = 1e-2 (held), τ = 1e-3 (held-3), the current iterate (current), and per-decision re-search (resolve). Under the S4 rule no LD6 continuation is re-solved after round 1, at either cut, even at τ = 1e-3; under current, d4 re-solves 6. One decision is one outer round in every dynamics, so lifetimes in decisions and in rounds coincide. Both are shown.

### Flat caps, guarded (arm (c) at the cut)

| | d2 held | d2 held-3 | d2 current | d2 resolve | d4 held | d4 held-3 | d4 current | d4 resolve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decisions | 200 | 200 | 200 | 40 | 200 | 200 | 200 | 40 |
| re-solves per decision (of 5 · of 10) | 0.025 | 0.025 | 0.025 | 5 | 0.05 | 0.05 | 0.065 | 10 |
| initial construction, visits | 9.88 M | 9.88 M | 9.88 M | 9.88 M | 30.9 M | 30.9 M | 30.9 M | 30.9 M |
| certifications (incl. initial) | 10 | 10 | 10 | 238 | 20 | 20 | 26 | 176 |
| reuse rate | 0.995 | 0.995 | 0.995 | 0.405 | 0.995 | 0.995 | 0.994 | 0.780 |
| refused by V1 | 0 | 0 | 0 | 228 | 0 | 0 | 6 | 156 |
| lifetime at refusal: **decisions served · outer rounds alive** | — | — | — | 1.03 · 1.03 | — | — | 1.0 · 1.0 | 1.0 · 1.0 |
| caps alive at the end: mean rounds alive (censored) | 200 | 200 | 200 | 16.6 | 200 | 200 | 199.7 | 32.2 |
| accepted/rejected, seat 0 · seat 1 | 198/2 · 199/1 | 198/2 · 199/1 | 198/2 · 198/2 | 38/2 · 39/1 | 199/1 · 199/1 | 199/1 · 199/1 | 198/2 · 197/3 | 39/1 · 39/1 |
| **violations / unsafe** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |
| visits, arm (a) | 141.18 M | 141.18 M | 141.18 M | 28.24 M | 141.18 M | 141.18 M | 141.18 M | 28.24 M |
| visits, arm (b) | 141.16 M | 141.16 M | 141.16 M | 28.23 M | 140.91 M | 140.91 M | 140.91 M | 28.18 M |
| visits, **arm (b-int)** | 28,800 | 28,800 | 28,800 | 5,760 | 424,800 | 424,800 | 424,800 | 84,960 |
| visits, arm (c): certification + fallback | 9.88 M + 1.41 M | 9.88 M + 1.41 M | 9.88 M + 2.12 M | 393.6 M + 1.41 M | 30.9 M + 0.70 M | 30.9 M + 0.70 M | 32.3 M + 2.11 M | 1,133.7 M + 0.70 M |
| **net, (b-int) − (c)** | **−9.88 M** | **−9.88 M** | **−9.88 M** | **−393.6 M** | **−30.9 M** | **−30.9 M** | **−32.3 M** | **−1,133.7 M** |
| net, (b) − (c) | +129.8 M | +129.8 M | +129.1 M | −366.8 M | +108.9 M | +108.9 M | +106.1 M | −1,106.3 M |
| net (b) − (c), first sixth · last third of the decisions | +12.0 M · +46.6 M | +12.0 M · +46.6 M | +11.3 M · +46.6 M | −56.2 M · −118.7 M | −8.4 M · +46.4 M | −8.4 M · +46.4 M | −11.2 M · +46.4 M | −168.8 M · −358.5 M |
| frontier visits of the dynamics (solves + S4 checks) | 164.9 M | 186.9 M | 164.9 M | 978.2 M | 161.2 M | 170.1 M | 171.0 M | 858.3 M |
| regret rows updated by the local solves | 99 k | 183 k | 102 k | 3.97 M | 75 k | 101 k | 208 k | 3.02 M |
| seconds (a) · (b) · (c) | 1.9 · 6.1 · 0.7 | 2.2 · 6.6 · 0.7 | 2.2 · 6.6 · 0.8 | 0.5 · 1.3 · 18.1 | 2.0 · 6.8 · 2.8 | 2.0 · 6.7 · 2.8 | 2.1 · 7.0 · 3.0 | 0.4 · 1.4 · 50.0 |
| native peak above baseline (a) · (b) · (c) | 159 · 12 · 337 kB | 159 · 11 · 336 kB | 159 · 11 · 336 kB | 159 · 11 · 336 kB | 159 · 69 · 424 kB | 159 · 67 · 424 kB | 159 · 69 · 425 kB | 159 · 68 · 423 kB |
| cap store | 3.8 kB | 3.8 kB | 3.8 kB | 3.8 kB | 41.3 kB | 41.3 kB | 41.3 kB | 41.3 kB |
| exact NC, first → last | 0.893 → 0.0023 | 0.892 → 0.0025 | 0.485 → 0.0167 | 0.893 → 0.0051 | 1.169 → 0.0022 | 1.169 → 0.0020 | 0.592 → 0.0171 | 1.169 → 0.0086 |
| certificate slack, max · mean | 0 · 0 | 0 · 0 | 0 · 0 | 0 · 0 | 0.050 · 0.002 | 0.050 · 0.002 | 0.015 · 0.001 | 0.008 · 0.001 |

- **Arm (b) is almost arm (a) on LD6.** The trunk is tiny, so the frontier checks cover nearly every history: 705,816 against 705,890 visits per decision at d2.
- **Re-search still reuses caps** (0.41 at d2, 0.78 at d4). Some re-solves return defender rows bitwise identical to the previous ones, and V1 compares bitwise.

**Dropped conditions on the LD6 dynamics** (violations / unsafe; held, held-3, current, resolve):

| Variant | d2 | d4 |
| --- | --- | --- |
| stale-cap (V1) | 0, 0, 0, 0 | 0, 0, 0, 0 |
| old-reach (V2) | 3, 3, 2, 3 | 0, 0, 2, 0 |
| degree-1 | 0, 0, 199 / 1 unsafe, 0 | 0, 0, 195, 0 |
| stale-leaf (V3) | 3, 3, 2, 3 | 0, 0, 2, 0 |
| joint | 3, 3, 2, 3 | 0, 0, 195 / 1 unsafe, 0 |

- **V1 is not exercised by the LD6 dynamics.** A defender continuation changes almost never, and when re-search changes one, the stale cap still bounds it. Its necessity is shown on LP3 (2 violations, 1 unsafe) and by the nested N1 regressions below.

### Nested caps, Lemma 3.1 (`training/envelope_nested.py`; LD6, outer cut d2, inner cut d4)

**Construction.** An outer cap at a d2 state is derived from the inner caps of the d4 states below it.
- **κ[t, h] and V(w0).** Each is a max–sum over the exploiter's information sets in the middle zone, the rows between d2 and d4.
- **Leaves of the max–sum:**
  - the inner caps, evaluated at the defender reach propagated from the outer state through the current middle-zone defender policy;
  - the middle-zone terminals.
- **Type mapping.** Doubt terminals are typed by the channels of their chains; inner types by channel coarsening.
- **Soundness (T, Lemma 3.1).** The inner caps are upper bounds, the max–sum is monotone in its leaves, and the envelope is monotone in its points, so the derived cap is an upper bound.
- **Exactness (E, tested).** With exact inner leaves, the middle max–sum reproduces `Local.check` at the outer state to 3e-17, at deployed and random reach.

**Validity conditions** (all enforced; refuse and re-derive; only invalid inner caps are re-certified with checks):

| | Condition |
| --- | --- |
| N1 | an inner cap is used only while the defender's continuation inside its region is unchanged |
| N2 | inner caps are evaluated at the reach propagated through the current middle-zone defender policy |
| N3 | an outer cap is reused only while the middle-zone defender policy and every inner cap it was derived from are unchanged; no derived value outlives either (V3) |

**C6 plug-in points.** `NestedStore.valid_outer` and `NestedStore.valid_inner`.

**Dynamics.** The d4 search trajectories above. The outer state's middle zone is part of the d4 trunk, so it changes every round. The flat caps compared at the two cuts are measured on the same decisions.

| d4-search dynamics | held | held-3 | current | resolve |
| --- | ---: | ---: | ---: | ---: |
| nested guarded: violations / unsafe | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |
| inner certifications (refused) · outer derivations | 20 (0) · 1,602 | 20 (0) · 1,602 | 26 (6) · 1,008 | 176 (156) · 322 |
| outer reuses / refusals | 398 / 1,592 | 398 / 1,592 | 992 / 998 | 78 / 312 |
| outer lifetime at refusal: decisions served · rounds alive | 1.0 · 1.0 | 1.0 · 1.0 | 1.0 · 1.0 | 1.0 · 1.0 |
| visits: inner checks + middle max–sums | 30.9 M + 1.56 M | 30.9 M + 1.56 M | 32.3 M + 1.18 M | 1,133.7 M + 0.31 M |
| **net against (b-int) at d4** | **−32.1 M** | **−32.1 M** | **−33.1 M** | **−1,133.9 M** |
| net against arm (b) at d4: nested · flat d4 caps | +107.7 M · +108.9 M | +107.7 M · +108.9 M | +105.3 M · +106.1 M | −1,106.5 M · −1,106.3 M |
| **flat d2 caps on the same decisions**: certifications · net against arm (b) at d2 | 1,602 · −1,834.9 M | 1,602 · −1,834.9 M | 1,008 · −1,814.6 M | 322 · −367.5 M |
| seconds of the nested arm · native peak · store | 11.0 s · 444 kB · 45 kB | 10.4 s · 447 kB · 45 kB | 9.0 s · 446 kB · 45 kB | 51.6 s · 447 kB · 45 kB |
| slack max · mean | 0.050 · 0.001 | 0.050 · 0.001 | 0.015 · 0.0006 | 0.008 · 0.0003 |

**Regressions, one per dropped condition.**

| Variant | On the d4 dynamics (held, held-3, current, resolve): violations | Region level: violations / cases (worst V − V̂) |
| --- | --- | --- |
| guarded | 0, 0, 0, 0 | **0 / 71** (2e-17) |
| stale-inner (N1) | 0, 0, 0, 0 | **27 / 71** (0.043) |
| inner-old-reach (N2) | 0, 0, 3, 0 | **31 / 71** (0.055) |
| stale-middle (N3) | 1, 1, 0, 1 | **27 / 71** (0.167) |
| joint (N1 + N2 + N3) | 1, 1, 2 (1 unsafe), 1 | **58 / 71** (0.167) |

**What the region regressions do** (deterministic; a late held d4-search profile):
- certify each outer cap;
- edit one zone, either the middle-zone defender rows or one inner region's defender rows, to each pure action and to uniform;
- reuse or re-derive the outer cap as the variant allows;
- compare it with `Local.check` at the outer state.

The dynamics rarely exercise N1, so the region level is where its necessity shows.

**Reading (E; C where marked).**
- **Nested composition is what makes outer caps affordable when the middle zone moves.**
  - The flat d2 caps are refused at almost every decision, because the d4 trunk changes every round. Re-certifying them costs 1.98 G visits over 200 decisions.
  - Re-deriving the nested outer caps from valid inner caps costs 1.56 M middle visits, about 1,300 times less.
- **Nesting gains nothing over flat inner caps (E).** It nets the same as the flat d4 caps, to within the middle max–sums. The expensive part, the inner certification checks, is identical in both.
- **Against the integrated baseline it is again −certification** (−32 M, or −1.13 G under re-search).

### Arm (d): certificates for selective repair inside one search invocation (`training/envelope_screen.py`)

**The question.** Are certificates more valuable for selective repair within one search invocation than for reuse across changing strategic iterates?

**Definition.**
- **Invocation.** One native depth-limited search at a fixed root, R outer rounds.
- **The S4 rule.** After each round, every held continuation is checked exactly at the new ranges (`Local.check`) and re-solved iff gap > τ. Those checks are real search work: their values are what (b-int) credits.
- **Arm (d).** For a held region with valid caps for both seats (V1 and V2), it bounds the engine's ranged conditional saddle gap, `gap = (x0·B0 + x1·B1) / Σ c x0 x1` (`evaluators.hpp`), by putting the caps in place of the exploiter-type BR values B.
  - **Bound ≤ τ:** the check is skipped. The exact check would have held the region too.
  - **Bound > τ:** the exact check runs, as in S4. "Re-check only the regions whose caps fail."
  - **Re-solve:** a re-solved region loses its caps.
  - **Certification:** caps are certified after `certify_after` consecutive passed checks (0 means right after the solve). The certification point reuses that check's or solve's values, so certification costs only the nh unit-range checks per seat.
  - **Decision certificate:** uses the cap where the check was skipped. A rejected decision pays the skipped checks (fallback).
- **Same trajectory.** Arm (d) produces the same search trajectory as S4. This is asserted against the exact gap, computed as an uncharged oracle: 0 mismatches and 0 bound violations in every run.

**Results** (net = skipped check visits − certification − fallback; solves are identical in both and excluded):

| game, cut, τ | decisions | S4 checks (visits) | certify_after 0 · 1 · 2: checks skipped | net visits, certify_after 0 · 1 · 2 |
| --- | ---: | --- | --- | --- |
| Leduc d2, 1e-2 | 300 | 2,392 (1.12 M) | 151 · 80 · 125 | −1.60 M · −0.38 M · −0.20 M |
| Leduc d2, 5e-2 | 300 | 2,392 (1.12 M) | 388 · 418 · 432 | −0.34 M · −0.10 M · −0.06 M |
| **LD6 d2, 1e-2** | 200 | 995 (140.4 M) | 995 · 990 · 985 | **+131.3 M · +130.5 M · +130.5 M** |
| **LD6 d2, 1e-3** | 200 | 995 (140.4 M) | 995 · 990 · 985 | **+131.3 M · +130.5 M · +130.5 M** |
| LD6 d4, 1e-2 | 200 | 1,990 (139.8 M) | 799 · 794 · 789 | −28.4 M · −28.3 M · −28.5 M |
| LD6 d4, 1e-3 | 200 | 1,990 (139.8 M) | 799 · 792 · 788 | −28.4 M · −28.5 M · −28.5 M |

- **Soundness and cost of the screen:**
  - 0 bound violations, 0 trajectory mismatches, 0 decision violations and 0 unsafe acceptances in all 18 runs;
  - the screen's arithmetic takes ≤ 1 s per run, with a native peak ≤ 7 kB;
  - the local solves are unchanged: 22.5 M and 3.0 M visits (Leduc), 24.5 M and 46.5 M (LD6 d2), 21.5 M and 30.3 M (LD6 d4).
- **Answer (E, two games).**
  - **Yes on LD6 d2.** Selective repair inside the invocation avoids 93% of the S4 check visits net of certification. This is the only configuration where certificates beat the integrated baseline.
  - **No on LD6 d4 and on Leduc.** There, the screen fails on the expensive regions, so the certification is not repaid.
- **Is arm (d) an existing arm?** No. It uses the same caps and validity conditions as arm (c), but it saves against a different cost:
  - arm (c) can replace only frontier values the S4 search already has, so it nets −certification against (b-int);
  - arm (d) removes the S4 checks themselves.

  Its decision certificate is arm (c)'s on the skipped regions.
- **Why LD6 d2 (C, consistent with the data).** A doubt is decided by the claimant's most recent roll only. After an accept, the earlier rolls are payoff-irrelevant, so at the d2 frontier the exploiter's typed BR values are linear in the defender's range. The envelope is then exact: arm (c)'s slack is exactly 0 over all 640 d2 decisions, and the screen bound exceeds the exact gap by |mean| ≤ 4e-17. The screen fails only when the gap itself exceeds τ.
  - **At d4,** seat 0 holds a payoff-relevant new roll among 36 types. The caps of seat 1 as exploiter are loose there (slack up to 0.05), so the screen passes only on the small linear regions.
  - **On Leduc,** private cards stay payoff-relevant throughout, and the envelope slack exceeds the margin τ − gap.
  - **The positive LD6 d2 result is therefore a property of the game's information structure at that cut**, not a general efficiency claim.

### Memory and lifetimes (LD6)

- **Native peaks** (counting allocator, as for LP3), above the pre-arm baseline:
  - arm (a): 159 kB;
  - arm (b): 11–69 kB;
  - arm (c): 336–425 kB, including certification;
  - nested arm: 444 kB;
  - screen: ≤ 7 kB.
- **Process peak:** 509 MB. Almost all of it is the 8 stored trajectories (full profiles per decision) the script keeps for the variant replays.
- **Lifetimes.** Every dynamics produces one decision per outer round, so the two columns coincide.
  - Under the held LD6 dynamics no flat cap is ever refused: every cap is alive for all 200 rounds.
  - Re-search refuses flat caps after 1.0 decisions and rounds.
  - Nested outer caps are refused after 1.0 because the middle zone moves every round; their inner caps live 200 rounds (held).
  - Arm (d) caps on LD6 are never refused (198–200 rounds alive). On Leduc they live 3.1–16.3 rounds at refusal.

## Tests (`training/test_envelope_native.py`, about 35 s; in the python-native CI job)

**LP3 (Leduc d2), about 2 s.**
- **Arm (b) equals arm (a)** at every decision.
- **Guarded, all three dynamics (held, current iterate, re-search):**
  - every V̂ ≥ exact;
  - every accepted decision's exact BR is ≤ V_ref + ε;
  - every rejection rebases V_ref on the exact value;
  - every cap at every decision is ≥ the exact typed BR value at the current reach.
- **Ledger:**
  - reuse, refusal, range changes under a reused cap, and rejections all occur on the held run;
  - rounds alive = decisions served = reuses + 1;
  - on re-search, certifications + reuses = all cap uses, and reuse is under 10%.
- **Each variant above, and the joint drop, produces violations.** stale-cap also produces an unsafe acceptance.
- **V1:** a cap stays valid under an exploiter-only change and is refused on a defender change.
- **V2 and range-robustness:** at random, zero, 1e-300 and subnormal defender reach, every cap bounds the exact value, while the degree-1 shortcut does not.
  - **Engine 0.1.0 subnormal ranges.** At subnormal maxima the pinned engine returns NaN; this is the 0.1.0 defect fixed in 0.1.1, `claude/engine-subnormal-fix`. Those trials therefore use the exactly upscaled reach (×2^1000) and homogeneity.
  - Along the search dynamics no range is subnormal.
- **Trunk terminals:** the trunk max–sum equals the engine's best response only when the trunk terminals are included.

**LD6, about 30 s.**
- **Entry chains:** the trunk max–sum over exact frontier values equals the engine's best responses at d2 and d4.
- **Flat guarded caps:** sound on a d4 trajectory.
- **Middle max–sum:** exact against `Local.check` at the outer states.
- **Nested guarded caps:** every outer cap bounds the exact outer value, and every acceptance is safe.
- **Each nested condition** (N1, N2, N3, and the joint drop) produces region-level violations, while guarded produces none.
- **Screened invocation:**
  - sound and trajectory-identical to the S4 search;
  - the unscreened invocation reproduces the S4 trajectory's re-solves, and its check count equals screened checks run + skipped.

Boost Software License 1.0.
