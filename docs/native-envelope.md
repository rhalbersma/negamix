# C5 envelope certificates in native depth-limited search (experimental)

This is an experimental draft on `claude/native-envelope`. It does not touch #105 or `research/*`. `cpp/` is byte-identical to 78c19ed (engine 0.1.0), and `cpp-ext` is unchanged.

**Spec.** `docs/c5-followups.md` (research/c-series d6465c6, PR #95):
- §2: the trunk max–sum;
- §3: range-robust per-history caps, the sublinear envelope, and the §3.3 validity conditions.

The closed-form envelope and its guards are `c5_caps_native.envelope` (#111, verified there against the reference).

**Labels.** **T** theorem, **C** conditional, **E** executed check on a finite run. Nothing here is a convergence or asymptotic claim.

**Milestones.** LP3 (Leduc) is this document. LD6 follows.

## What is certified

A decision is the deployed profile after one outer round of native search: the trunk policy plus one continuation per frontier public state. For each exploiter seat d, the certified quantity is BR_d, d's counterfactual best-response value at the root; NC = BR_0 + BR_1.

BR_d is a max–sum over d's trunk information-set tree. Its leaves are:
- **Frontier leaves:** at frontier state b and exploiter type t, the exact typed best-response CFV V_{b,t}(w_b). This is a function of the defender's entry reach w_b, convex and homogeneous of degree 1 (T).
- **Trunk terminals:** chance × defender reach × payoff. In Leduc these are the folds inside the trunk; omitting them breaks equality with the engine (tested).

## Three arms (`training/envelope_native.py`)

| Arm | Computation | Cost counted |
| --- | --- | --- |
| (a) full traversal | the engine's exact `best_responses` on the whole profile | 2 × game histories |
| (b) depth-limited, no envelopes | exact typed BR values at every frontier state (`Local.check`), then the trunk max–sum | entry ranges + check histories + trunk nodes |
| (c) depth-limited with envelopes | per (frontier state, exploiter seat): a range-robust cap reused while valid, then the trunk max–sum | entry ranges + trunk nodes, certification checks, fallbacks |

**Entry ranges.** Arms (b) and (c) both need the per-decision entry ranges. Their evaluation is charged to both arms, in visits (multiplications along the entry chains, 48 per decision) and seconds. A fallback reuses the ranges already computed and is not charged for them again. This follows the S0 accounting change on `claude/native-search-s8` (6438ee6).

**Arm (b) equals arm (a)** to 1e-12 at every decision of every dynamics (E, tested).

**The cap.** Arm (c) uses the C5 cap for each (state, exploiter seat). It stores:
- per-defender-history points κ[t, h]: the BR value of exploiter type t against defender reach e_h, one `Local.check` per defender type;
- a certification point (w0, V(w0)): one check at the current ranges;
- the closed-form sublinear envelope with its guards.

**Storage** is 120 B per cap on Leduc (3 × 3 types).

**Validity conditions (§3.3), all enforced, conservative rule only.**

| | Condition | Enforcement |
| --- | --- | --- |
| V1 | the defender's continuation inside the region is unchanged | its rows are compared bitwise with the certified rows |
| V2 | caps are evaluated at the post-change reach | the envelope is evaluated at the current w_b at every decision |
| V3 | stored sibling values are not reused when their weights moved | no stored leaf or trunk value is reused; the trunk max–sum is recomputed every decision from caps at the current reach |

An invalid cap is **refused and re-certified**. There is no transport or drift policy.

**Acceptance.** A decision is accepted for seat d iff V̂_d ≤ V_ref,d + ε (ε = 1e-3). V_ref,d is the exact value at the last exact evaluation. A rejected decision falls back to arm (b), whose cost is counted, and rebases V_ref (the ST5 baseline rule).

**C6 plug-in point.** `CapStore.valid(k, d, continuation)` is where a transport policy would decide to keep a cap across a defender change, for example by a drift bound (Prop 2.6) or a refresh schedule for w0. Here it is exactly V1. The refresh schedule for w0 is also C6; here w0 changes only at re-certification.

**Composition depth.** On LP3 the composition has one level: the trunk max–sum over frontier caps. This is where §3.3's conditions act. The nested certification of a region cap from its children's caps (Lemma 3.1) is not exercised here: each Leduc d2 frontier state is solved as one unit by `Local.solve`. Its natural place is LD6.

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
| cap lifetime at refusal: decisions (range changes) | 2.07 (2.07) | 6.17 (6.16) | 0.04 (0.04) | 0.002 (0.001) |
| accepted / rejected, seat 0 · seat 1 | 297/3 · 298/2 | 298/2 · 298/2 | 299/1 · 298/2 | 298/2 · 298/2 |
| **violations (V̂ < exact) / unsafe acceptances** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |
| visits, arm (a) | 1,161,600 | 1,161,600 | 1,161,600 | 1,161,600 |
| visits, arm (b) (incl. 14,400 range visits) | 1,151,100 | 1,151,100 | 1,151,100 | 1,151,100 |
| visits, arm (c): ranges and trunk + certification + fallback | 22,500 + 2,225,520 + 15,156 | 22,500 + 618,576 + 11,367 | 22,500 + 8,337,312 + 7,578 | 22,500 + 9,010,656 + 11,367 |
| **net avoided visits, (b) − (c)** | **−1,112,076** | **+498,657** | **−7,216,290** | **−7,893,423** |
| net, decisions 0–49 | −980,784 | −340,467 | −1,232,118 | −1,309,923 |
| net, decisions 200–299 | +308,328 | +368,520 | −2,441,400 | −2,633,400 |
| **net when (b) reuses the search's own frontier values** | **−2,225,628** | **−618,657** | **−8,337,366** | **−9,010,737** |
| frontier visits of the search dynamics themselves (re-solves + S4 checks) | 23.7 M | 4.1 M | 81.2 M | 82.9 M |
| regret rows updated by the local re-solves | 1.55 M | 0.20 M | 5.51 M | 5.69 M |
| seconds: (a) · (b) · (c) | 0.78 · 0.43 · 1.72 | 0.76 · 0.42 · 1.36 | 0.81 · 0.47 · 2.92 | 0.76 · 0.42 · 2.88 |
| cap store · Python peak of the replay (tracemalloc) | 1.9 kB · 0.77 MB | 1.9 kB · 0.69 MB | 1.9 kB · 0.78 MB | 1.9 kB · 0.83 MB |
| exact NC, first → last decision | 0.331 → 0.037 | 0.353 → 0.067 | 1.622 → 0.145 | 0.331 → 0.037 |
| certificate slack V̂ − exact, max · mean | 0.064 · 0.018 | 0.163 · 0.090 | 0.041 · 0.003 | 8e-17 · −6e-18 |

**Peak memory.** The native engine's own allocations are not measured. The Python peak includes the ledger records.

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

## Reading (E: one fixture, finite runs; no general efficiency claim)

1. **Soundness holds under real search dynamics (E; T for the envelope).** Every guarded acceptance and every cap evaluation was checked against the exact oracles: 0 violations and 0 unsafe acceptances in 1,200 decisions over four dynamics.
2. **Envelope reuse does not give a net advantage under realistic search dynamics on LP3.** The principal finding is negative, qualified as follows.
   - **Re-search and current-iterate dynamics.**
     - Under per-decision re-search, every continuation changes every decision, so V1 refuses every cap.
     - Under current-iterate dynamics, 6.9 of 8 continuations change per decision.
     - In both cases certification costs (nh + 1) = 4 checks per cap, so arm (c) costs about 8 times arm (b).
   - **Held-continuation dynamics.**
     - **Break-even.** One certification costs about 4 frontier checks per seat, against 1 check per state per decision for arm (b). A cap pays off only if it lives roughly 8 decisions.
     - **Measured lifetimes.** The mean lifetime at refusal is 2.1 decisions (τ = 1e-2) and 6.2 (τ = 5e-2).
     - **Totals.** Net visits are negative early (decisions 0–49), when continuations are re-solved often, and positive late (200–299), when they settle. Over 300 decisions the total is −1.1 M at τ = 1e-2 and +0.5 M at τ = 5e-2.
   - **The S4 rule already computes arm (b)'s leaves.**
     - A held continuation is checked at the new ranges every round (the S4 gap test), and `Local.solve` returns the exact typed BR values of its final policy at its ranges, equal to a check to 7e-16 (E).
     - So a search running the S4 rule already holds arm (b)'s frontier values. Arm (b) then costs only its entry ranges and trunk max–sums, and arm (c) cannot avoid any frontier visit.
     - The integrated net is **−certification** by construction, negative under every dynamics (−0.6 M to −9.0 M).
   - **Relative scale.** In every dynamics, certification is 9–15% of the search's own frontier work.
3. **Where envelopes could pay (C, not shown here).** Envelopes could pay only where the certified profile's frontier values are not a by-product of the search. Examples:
   - certifying many candidate trunk profiles per decision against fixed continuations;
   - holding continuations without a check;
   - a cheaper certification pass. The spec's "d sees h" relaxation, one traversal instead of nh + 1, is not available from the engine at 78c19ed and is not implemented.

   The second example also needs certificate lifetimes far longer than measured here.
4. **Range-robustness is what makes reuse possible at all (E).**
   - Nearly every reused cap was reused at a changed reach: lifetimes in range changes ≈ lifetimes in decisions.
   - The degree-1 shortcut fails 80 times, so per-history caps with the envelope are required.
5. **Acceptance here is easy (E).** Exploitability falls from about 0.33 toward 0.04 along the run, so V̂ ≤ V_ref + ε holds against the decreasing baseline even with envelope slack up to 0.16. The acceptance rate says nothing about envelope tightness; the slack columns do.

## Tests (`training/test_envelope_native.py`, about 2 s; in the python-native CI job)

- **Entry ranges.** Arms (b) and (c) both need the per-decision entry ranges. Their evaluation is charged to both arms, in visits (multiplications along the entry chains, 48 per decision) and seconds. A fallback reuses the ranges already computed and is not charged for them again. This follows the S0 accounting change on `claude/native-search-s8` (6438ee6).

**Arm (b) equals arm (a)** at every decision.
- **Guarded, all three dynamics (held, current iterate, re-search):**
  - every V̂ ≥ exact;
  - every accepted decision's exact BR is ≤ V_ref + ε;
  - every rejection rebases V_ref on the exact value;
  - every cap at every decision is ≥ the exact typed BR value at the current reach.
- **Ledger:** reuse, refusal, range changes under a reused cap, and rejections all occur on the held run. On re-search, certifications + reuses = all cap uses, and reuse is under 10%.
- **Each variant above, and the joint drop, produces violations.** stale-cap also produces an unsafe acceptance.
- **V1:** a cap stays valid under an exploiter-only change and is refused on a defender change.
- **V2 and range-robustness:** at random, zero, 1e-300 and subnormal defender reach, every cap bounds the exact value, while the degree-1 shortcut does not.
  - **Engine 0.1.0 subnormal ranges.** At subnormal maxima the pinned engine returns NaN; this is the 0.1.0 defect fixed in 0.1.1, `claude/engine-subnormal-fix`. Those trials therefore use the exactly upscaled reach (×2^1000) and homogeneity.
  - Along the search dynamics no range is subnormal.
- **Trunk terminals:** the trunk max–sum equals the engine's best response only when the trunk terminals are included.

Boost Software License 1.0.
