# Machiavellian audit: optimizer-independent detection of broken deterrents

This audit asks whether one can tell, from the current profile alone, which public state an exploiter attacks, and whether repairing it there pays off. It builds on the off-path deterrence study in `docs/mmd-offpath.md`:
- **Leduc obs 53** `krrc|K|k` is the reach-starved MMD deterrent;
- **LD6 obs 2** `1a` is the transient MMD error and the #71 neural failure;
- **#64 Leduc obs 50/53** are the neural failures.

**What the detector may use.** Only the current profile σ, exact best responses computed from σ, and the game. It never uses observation numbers, an equilibrium or a reference policy. The suspect states are used only to evaluate the detector.

Exploitability E is half-NashConv in native units. In Leduc that is big blinds, so 1e-3 = 1 mBB/hand; LD6 pays ±1. Everything is exact and float64. The LPs are solved with HiGHS at default tolerances, so detector values below about 1e-8 (Leduc) are at solver resolution.

## Result in brief

1. **The fixed-exploiter score D1 is not a usable detector.** D1 is the defender's best local deviation against one fixed exploiting best response, weighted by that exploiter's counterfactual reach. It fires spuriously and massively at exact equilibria: 0.38–0.63 at converged PDCFR+ in both games, 1e8 to 1e17 times the exploitability. The exploiter is one pure best response, and at an equilibrium the defender can always exploit that pure response. This is a negative result.
2. **The re-optimizing-exploiter score D2 works.** D2 is the exact reduction of the exploiter's best-response value when the defender re-chooses its rows at one public state and the exploiter re-optimizes. It is computed by a small sequence-form LP.
   - **No spurious values.** D2 is zero at exact equilibria, and at most of the order of the exploitability at converged PDCFR+: Leduc ≤ 5e-8 at E = 2.6e-8, LD6 ≤ 1e-16.
   - **It finds the documented failures automatically, with the documented shares:**

     | Case | D2 rank | Share of E |
     | --- | --- | --- |
     | Leduc obs 53, dil-euc 200k (both starts) | #1 | 65% |
     | Leduc obs 53, dil-ent 200k uniform | #4 | 20% |
     | LD6 obs 2, MMD transients t = 197–737 | #1 | 33–42% |
     | Neural Leduc A seed 42 (#64), obs 53 | #1 | 88% |
     | Neural Leduc E seed 0 (#64), obs 50 | #1 | 86% |
     | Neural LD6 A seed 42 and D seed 0 (#71), obs 2 | #1 | 99% |

     The shares are the exploitability reductions reported earlier by reference substitution.
   - **It stays quiet where nothing is broken:** at the converged 20k LD6 iterates, and on the dil-ent random start, where obs 53 is not binding.
3. **Repairs differ.**
   - **(b) 1% best-response feedback in MMD fails.** It repairs the detected deterrent within the first 1,000 iterations (D2 at the suspect → 0). Yet global exploitability gets 3–15× worse than continuing plain MMD in three of four cases, and 1e8× worse on LD6 dil-ent. Mixing best-response feedback into the gradient changes the fixed point.
   - **(c) Restricted minimax repair by double oracle** in the detector's region removes the predicted amount exactly. On the Euclidean Leduc failure, obs 53 alone takes E from 2.81e-4 to 9.97e-5 (−65%, as D2 predicts), with 4 archived exploiters and 5 LP rounds. It is a local one-shot repair: on LD6 the ordinary continuation of MMD eventually does better.
   - **Detection succeeds while the BR-feedback optimizer fails.** This is the useful lesson for selective search: an exploiter-aware detector should steer where exact local re-solving happens, not bend the optimizer's gradient.

## Method

**Defender and exploiter.** For a public state o, the defender is r = seat(o) and the exploiter is d = 1 − r, playing τ = BR_d(σ_r).

**Defender action values.** At every public state and for both seats, the defender's counterfactual action values are computed against two opponents:
- the self-play opponent σ_d;
- the exploiting opponent τ.

Both appear in `audit_row` and `Audit.d1` (`training/machiavellian_audit.py`).

**D1, fixed exploiter.** Two variants, summed over the defender's information sets I at o:
- **Fixed continuation:**

      D1f(o) = Σ_I x_r(I) [max_a q_τ(I, a) − Σ_a σ_r(a|I) q_τ(I, a)]

  q_τ are counterfactual values against τ (τ's and chance's reach weight them), and r's continuation below I is held fixed.
- **Re-optimized continuation (D1r):** the same with the max over r's best-response continuation against τ.

This is the improvement of u_r(·, τ) when only o's rows change while τ stays fixed. It is an upper bound on the reduction of BR_d, but not a lower bound.

**D2, re-optimizing exploiter.**

    D2(o) = BR_d(σ_r) − min_{σ_r' = σ_r off o} BR_d(σ_r')

- **What is free.** The defender's rows at o. Its continuation below o is held fixed behaviourally (D2). In the D2sub variant, its whole subtree below o is re-optimized.
- **Computation.** It is solved exactly as one LP per state. The defender's region sequences are variables, linked to fixed rows by fixed behavioural products; the exploiter's best response is dualized over its treeplex.
- **Properties.** D2 ≥ 0, and D2 = 0 at every state of an exact equilibrium. D2/2 is exactly the global exploitability reduction obtainable by changing that state's rows alone.
- **Cost.** One Leduc snapshot (96 D2 and 96 D2sub LPs plus D1) takes 1.3–2.1 s; one LD6 snapshot (95 + 95 LPs) about 10 s.

**Ranking.** All public states are ranked by each score. Full vectors for every snapshot are in `detection-*.jsonl.gz` (`d1_fixed`, `d1_reopt`, `d2`, `d2sub`), together with the top 5, the suspect's rank, and the top state's share of E (D/2/E).

**Remedies on the failing checkpoints.** Matched iteration budgets for (a) and (b); one-shot for (c).
- **(a) Continuation:** dilated MMD continues unchanged. It uses a Python implementation on the native primitives, checked against the native step to 1e-10.
- **(b) BR feedback:** each seat's utility gradient is 0.99 g(σ_d) + 0.01 g(BR_d(σ)). It is formed exactly as the gradient against the sequence-form mixture of the two realization plans (tested), and the best responses are recomputed every 10 iterations.
- **(c) Double oracle.** The region is the defender's rows in the subtree of the top-D2 state. The defender is free only there. Each round solves the LP min over the region of max over the archived exploiters, then adds the exact best response to the repaired profile to the archive, and stops when it no longer improves. The budget is the three top-D2 states, repaired in sequence.

**Snapshots.** The trajectories were re-run from the archived configurations, deterministically:
- Leduc dil-ent and dil-euc (α = .01, η = 3 / α = .1, η = .3, copy magnet K = 167), uniform and seeded random starts, 200k iterations;
- LD6 dil-ent and dil-euc, uniform start, 20k;
- PDCFR+ as the negative control.

The LD6 t = 737 states were regenerated the same way.

## Detection tables

**Leduc, suspect obs 53 `krrc|K|k`.** D2 rank and share of E over time:

| Run | t ≤ 51k | t = 101,515 | t = 200,000 | Top D2 states at 200k |
| --- | --- | --- | --- | --- |
| dil-euc, uniform | #49–#69 (≈0), except #7 at 13k (6%) | #1 (32%) | **#1 (65%)** | 53 (3.6e-4), 47 `krrc|Q|k` (3.2e-4), 92, 90, root |
| dil-euc, random1 | #43–#74 | #2 (18%) | **#1 (65%)** | 53, 47, 92, 90, 29 |
| dil-ent, uniform | mostly #60–#70; #9 at 6.7k | #9 (2%) | #4 (20%) | 22 `krc|J|k` (1.2e-3), 33, 38, 47, **53** (7e-4) |
| dil-ent, random1 | #62–#73 | #8 (2%) | #41 (0%: not binding) | 28, 22, 30, 34, 1 |
| PDCFR+ current (negative control) | – | – | 20k: #51, 4.6e-8 | top 2.4e-7, at E = 9.9e-8 |

**D1 at the same snapshots.** D1f's top state is never obs 53. Its top shares are 700–190,000,000% of E. Obs 53 ranks only #6–#45.

**LD6, suspect obs 2 `1a`.** D2 rank over time:

| Run | t ≤ 102 | 197 | 381 | 737 | 1,426 | 2,759 | 5,340 | 10,335 | 20,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dil-ent | #2–#5 (root first) | **#1 (33%)** | **#1 (33%)** | **#1 (36%)** | #2 | #5 | #52 (0) | #51 (0) | #52 (0) |
| dil-euc | #2–#7 | #2 | **#1 (27%)** | **#1 (42%)** | #2 | #2 | **#1 (43%)** | #2 | #8 (0) |
| PDCFR+ | #10–#12 while E > 1e-2; #3–#5 near 1e-4 | | | | | | 2,000: D2 ≤ 1.1e-16 | | |

The shares at t = 737 (36% and 42%) equal the obs-2 downstream substitution shares measured in `docs/mmd-offpath.md`.

**Negative controls: converged references** (`negative-controls.jsonl.gz`).

| Profile | E | Top D2 | D2 at the suspect | Top D1f |
| --- | --- | --- | --- | --- |
| Leduc PDCFR+ 20k average | 2.6e-8 | 5.2e-8 (`krc|K|k`) | 4.5e-8 | **0.46 (root)** |
| Leduc PDCFR+ 20k current | 9.9e-8 | 2.4e-7 | 4.6e-8 | **0.38** |
| Leduc Q1 reference | 1.0e-6 | 4.3e-7 | 7.6e-9 | **0.46** |
| LD6 PDCFR+ 20k current | 8e-17 | 1.1e-16 | 5.6e-17 | **0.63** |
| LD6 Q1 reference | 9.9e-7 | 8.0e-7 | 5.6e-17 | **0.36** |

- **D2:** no spurious large improvements. Its top values are bounded by the profile's own NashConv (2E), within LP tolerance.
- **D1:** fails the negative control.

**Neural checkpoints** (detection only, read-only, deployed own-strategy policy; `neural-*.jsonl.gz`).

| Checkpoint | E | Top D2 state (share) | Documented failing state |
| --- | --- | --- | --- |
| #64 Leduc phase A seed 42 | 2.02e-2 | **obs 53, 3.5e-2 (88%)** | obs 53, 17.7 of 20.2 mBB |
| #64 Leduc phase E (t1e-4) seed 0 | 1.11e-2 | **obs 50, 1.9e-2 (86%)** | obs 50 |
| #71 LD6 phase A seed 42 | 4.86e-3 | **obs 2 `1a`, 9.7e-3 (99%)** | obs 2, 4.83e-3 of 4.86e-3 |
| #71 LD6 phase D seed 0 | 2.09e-3 | **obs 2 `1a`, 4.2e-3 (99%)** | obs 2, 2.08e-3 of 2.09e-3 |

All four neural failures are found automatically at rank #1, with the documented shares. D1 ranks obs 2 only #2 and puts the root first with spurious shares of 3,700–12,500%.

## Remedy comparison

**Leduc.** Start: the 200k uniform checkpoints. (a) and (b) run 20,000 further iterations each. The "BR computations" column counts only the remedy's own best responses.

| Checkpoint | Remedy | Final E (current / average) | Obs 53 D2 | Work | Tail (last 10% epochs) |
| --- | --- | --- | --- | --- | --- |
| dil-euc, E = 2.81e-4 | (a) continuation | 1.44e-4 / 7.2e-4 | 5e-5 (was 3.6e-4) | 20,000 traversals (3.9e7 history visits), 9 s | log10 std 0.01, max/min 1.06 |
| | (b) 1% BR feedback | **4.29e-3** / 8.9e-4 | 0 from the first record | 44,000 traversals (8.5e7), 4,000 BR, 36 s | 0.09, 1.96 |
| | (c) double oracle | **9.97e-5** (obs 53 only); 7.22e-5 (3 regions) | 0 | 3 regions (6, 3, 3 rows); archives 4 / 7 / 5; 16 DO LPs; 4.5 s including detection LPs | – |
| dil-ent, E = 1.77e-3 | (a) continuation | 1.00e-3 / 1.8e-4 (oscillating 1.9e-3 … 8.7e-3 … 2.5e-3) | 0 at the end | 20,000 traversals, 9 s | 0.11, 1.9 |
| | (b) 1% BR feedback | **1.48e-2** / 5.8e-4 | 0 | 44,000 traversals, 4,000 BR, 36 s | 0.13, 2.9 |
| | (c) double oracle | 5.86e-4: regions 22 `krc|J|k` (1.77e-3 → 1.15e-3), 33 `krc|K|` (→ 6.2e-4), 40 (→ 5.9e-4) | – | archives 8 / 16 / 15; 39 DO LPs; 4.3 s | – |

**LD6.** Start: the regenerated t = 737 transients, where obs 2 is ranked #1. (a) and (b) run 20,000 further iterations each.

| Checkpoint | Remedy | Final E (current / average) | Obs 2 D2 | Work |
| --- | --- | --- | --- | --- |
| dil-ent, E = 2.53e-2 | (a) continuation | **1.9e-11** / 1.4e-3 (monotone: 1e-2, 3e-4, 2e-6, 1e-8, 2e-11) | 0 after 2k | 20,000 traversals (7.1e9 history visits), 153 s |
| | (b) 1% BR feedback | 1.9e-3 / 1.8e-3 (plateau at 2e-3 to 3e-3) | 0 after 2k | 44,002 traversals (1.6e10), 4,006 BR, 501 s |
| | (c) double oracle | 9.7e-3: region obs 2 subtree, 678 rows (2.53e-2 → 1.62e-2, archive 24); obs 73 (→ 1.19e-2); obs 85 (→ 9.7e-3) | 0 | 33 DO LPs; 29 s |
| dil-euc, E = 5.29e-2 | (a) continuation | **2.0e-4** / 1.0e-2 | 2e-2 … ≈0 | 20,000 traversals, 167 s |
| | (b) 1% BR feedback | 5.9e-4 / 9.0e-3 | 5e-4 | 44,002 traversals, 4,006 BR, 502 s |
| | (c) double oracle | 2.26e-2: obs 2 subtree (5.29e-2 → 3.08e-2, archive 28), then obs 85, 73 | 0 | 34 DO LPs; 24 s |

**Stability.** None of the runs diverges.
- **(b)** settles on a plateau set by the mixed-feedback fixed point: Leduc 4e-3 to 2e-2, LD6 6e-4 to 3e-3.
- **(a)** on Leduc dil-ent keeps its known oscillation, with a tail max/min of 1.9.

**Interpretation of (b).** The gradient is taken against an opponent that plays its exact best response 1% of the time. MMD then optimizes a game against a partly adversarial opponent, whose fixed point is not a Nash equilibrium of the original game. The targeted deterrent is restored at once, but at the cost of a global bias of 1e-3 to 1e-2. Detection works and this optimizer fails. For future Negamix selective search this suggests:
- use the D2 detector to direct exact local re-solves (as in (c)), or to direct refinement effort;
- do not inject best-response feedback into the global gradient.

**Interpretation of (c).** It removes exactly the predicted amount: D2/2 for a one-state region, and more with the subtree region. It needs a handful of LPs with small archives (3–28 exploiters). It is a local repair of a given profile, not an optimizer; continuing plain MMD from the LD6 transients eventually beats it (dil-ent reaches 1.9e-11). Region repair makes most sense where the optimizer stalls: the Leduc 200k Euclidean checkpoint, where obs 53 holds 65%.

## Conclusions

- **Detection works without reference or equilibrium information,** provided the exploiter is allowed to re-optimize (D2, an exact local minimax LP). It ranks the documented off-path failures first, with the shares known from reference substitutions:
  - Leduc obs 53 (MMD and neural);
  - Leduc obs 50 (neural);
  - LD6 obs 2, both during the MMD transient and in the #71 neural checkpoints.

  It is silent at converged PDCFR+.
- **The fixed-exploiter score fails at equilibria** and is not a detector. The exploiter must be allowed to re-optimize.
- **Repair should be local and exact, not gradient injection.** A 1% best-response gradient mixture repairs the targeted deterrent but biases the whole profile, by 3–15× in three of four cases and by orders of magnitude on LD6 dil-ent. A double-oracle restricted minimax repair in the detected region achieves the predicted reduction at small cost.

## Reproduction

The native module is built from `cpp/` (`cmake --preset gcc-release -DNEGAMIX_BUILD_PYTHON=ON && cmake --build --preset gcc-release -j1`). `NEGAMIX_CPP_BUILD` may point to an existing build of the same sources.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
(cd training && python -m unittest test_machiavellian_audit)
python training/machiavellian_audit.py detect-leduc      # trajectories + PDCFR+ control, results/machiavellian-audit/detection-leduc.jsonl.gz
python training/machiavellian_audit.py detect-ld6
python training/machiavellian_audit.py controls          # converged references
python training/machiavellian_audit.py remedy-leduc --iterations 20000
python training/machiavellian_audit.py remedy-ld6 --iterations 20000
python training/machiavellian_audit.py neural-leduc      # read-only detection on #64 checkpoints
python training/machiavellian_audit.py neural-ld6        # read-only detection on #71 checkpoints
```

**Tests** (`training/test_machiavellian_audit.py`, 7, all pass):
- **Hand-checked toy with a broken deterrent:** Kuhn equilibrium with seat 1 always folding to a bet. D1 and D2 both rank state 2 first, and D2(2) = 10/9 exactly, which is the exploiter's whole excess.
- **Exact equilibria:** D2 = 0 at every state (Kuhn, RPS\*), including the subtree variant. D1 > 0 at the RPS equilibrium, the documented limitation.
- **LP attainment:** the LP value is attained by the repaired profile (Leduc, single-state and subtree regions), and rows outside the region are untouched.
- **Brute force:** the restricted minimax LP and the double oracle agree with nested ternary search (exact, since BR_d is convex in the free probabilities) on one-row and two-row Kuhn regions.
- **Mixed-feedback MMD:** the Python MMD step matches the native step (entropy and Euclidean), and the mixed gradient equals 0.99 g(σ) + 0.01 g(BR) exactly.

**Files.** `training/machiavellian_audit.py`, `training/test_machiavellian_audit.py`, and in `results/machiavellian-audit/`: `detection-{leduc,ld6}.jsonl.gz`, `negative-controls.jsonl.gz`, `remedies-*.json`, `neural-*.jsonl.gz`.

Boost Software License 1.0.
