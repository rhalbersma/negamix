<!-- SPDX-License-Identifier: BSL-1.0 -->
# H1 on KP3 and KP13: first paired results

These are measurements of finite runs (E). No asymptotic claim is made.

**What H1 tests.** H1 is about network **capacity**. It asks how the #104 width-ladder networks compare under one native depth-first search (`docs/matched-cost-harness-design.md` §1, §5.6, §9).

**Verdict status.**
- 128/32 is the controller-certified E lane.
- 256/64 is a #104 E pack that is pinned and parity-checked but **exploratory**: it is not controller-certified.
- So every 128/32 versus 256/64 comparison below is exploratory. It is not a certified H1 verdict.

## Configuration and gates

**Gates.** Plans are `results/matched-cost/gates/plan-kuhn{,13}.json`. All nine gates pass on both games (`gates-kuhn{,13}.json`, commit 3fc2b71):
- G-PIN, G-S0, G-NET and G-LADDER;
- G-INF, G-SCORE and G-WORK;
- G-NATIVE and G-TIME.

**Controller.** #105 at 4ffdf2b. The certified root-mode S0 archive has sha256 d7e253b8….

**Search.** This is the certified S0 configuration:
- d1 horizon, 256 nested iterations, check 16, **τ 2e-4**;
- fixed S4 rule 0, native neural candidate first, `forget`, `commitments=True`;
- 64 rows of 256 outer rounds;
- root deployment of the complete-strategy average.

**Deviation from §9.** §9 names τ = 1e-2. G-S0 certifies only the τ 2e-4 configuration, so the gated plan uses that. The discrepancy is open and has not been resolved here.

**Host.**
- Each (network, seed) trajectory ran in its own process under the counting allocator.
- Core 3, nice 19, single-thread BLAS, 1-minute load ≤ 1.0 throughout.
- **5 interleaved repeats in ABBA order** across networks within each seed. Wall time is the median over repeats, with the range in the summaries.

**Determinism.**
- Exploitability and history visits are identical across the 5 repeats.
- On KP3 they are also identical to a first single-repeat pass, archived as `kuhn-pass0-single-repeat.tar.gz`.

**S0 reproduction.** For 128/32, the window 33–64 worst values reproduce the S0 certificate:
- KP3: 0.793 / 0.788 mBB;
- KP13: 0.696 / 0.693 mBB.

**Units.** Exploitability is in milli-native units (mBB). "Seeds 0/42" lists values as seed 0 / seed 42.

## Direct policy and Δ_search (mandatory outputs)

**Reading the curves.** Every curve starts with the **zero-search point**: the frozen network's own direct policy, at zero search work. Δ_search = NC(searched) − NC(direct). A negative value means search lowered exploitability.

| Game | Network | Direct policy, seeds 0/42 | Searched, row 64 | Best searched row | Δ_search, minimum over 64 rows | Rows with Δ_search < 0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| KP3 | 128/32 (certified) | 0.0239 / 0.0315 | 0.567 / 0.566 | 0.561 / 0.554 | +0.537 / +0.523 | 0 / 0 |
| KP3 | 256/64 (exploratory) | 0.0013 / 0.0021 | 0.544 / 0.544 | 0.538 / 0.544 | +0.536 / +0.542 | 0 / 0 |
| KP13 | 128/32 (certified) | 0.0377 / 0.0209 | 0.502 / 0.462 | 0.502 / 0.462 | +0.464 / +0.441 | 0 / 0 |
| KP13 | 256/64 (exploratory) | 0.00088 / 0.00100 | 0.430 / 0.431 | 0.427 / 0.429 | +0.426 / +0.428 | 0 / 0 |

**Search adds no strategic value over the direct policy in either game.** This holds at every measured effort up to 16,384 rounds, for both networks and both seeds.

**Why the direct policy wins.**
- The searched arm starts its PDCFR+ prefix from uniform.
- It deploys the complete-strategy average, which converges toward the exact solution at the search's own rate. Row 1 is 5.39 mBB on KP3 and about 4.0 mBB on KP13, the same for every network.
- The network enters only through boundary candidates, which are then checked exactly.
- The networks' direct policies are already 13–490× below the searched result at row 64.

**Effect of checkpoint quality.**
- The 256/64 direct policy is 15–43× better than the 128/32 direct policy.
- Under search, the two networks' trajectories differ by at most 0.25 mBB on KP3 (row 5) and 0.09 mBB on KP13.
- A better checkpoint therefore did not become better search efficiency. Each network is compared with its own direct policy, never with the other's.

**The absolute 1 mBB gate** is met by every searched trajectory: at row 17–21, and in the 33–64 window. That says nothing about added strategic value, which is negative here.

## Wall time to target (paired, median of 5)

**Primary target: 1 mBB.** Wall time is cumulative over the trajectory (lifecycle L3); history visits use the audited 5.2 mapping.

| Game | Network | Row | Wall to 1 mBB, seeds 0/42 | History visits | Acceptance |
| --- | --- | ---: | ---: | ---: | ---: |
| KP3 | 128/32 | 21 / 19 | 0.448 / 0.432 s | 30.3 M / 27.4 M | 1.5% / 1.6% |
| KP3 | 256/64 | 19 / 19 | 0.908 / 0.910 s | 27.4 M / 27.4 M | 1.8% / 1.8% |
| KP13 | 128/32 | 17 / 17 | 1.230 / 1.263 s | 209 M / 220 M | 49.2% / 48.9% |
| KP13 | 256/64 | 17 / 17 | 2.012 / 1.860 s | 253 M / 238 M | 47.9% / 48.4% |

- **Paired result:** 128/32 reaches 1 mBB first in both seeds on both games. The comparison is **exploratory**.
- **Lower targets:** 0.1 and 0.01 mBB are censored for every searched arm (not reached in 64 rows). Every direct policy reaches 0.1 mBB; the 256/64 direct policies also reach 0.01 mBB.
- **Per-decision maximum:** 34–38 ms and 68–69 ms on KP3, and 146–152 ms and 186–188 ms on KP13. All are within the plan's `decision_budget` v1 (2 s on KP3, 5 s on KP13).

## Anchors

The anchors use the same row schedule, each in its own process. Their work counts are the engine's own counters; G-WORK audits the networked configuration only.

| Game | Anchor | Row reaching 1 mBB | Wall to 1 mBB | Visits to 1 mBB | NC at row 64 | Peak (counted) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| KP3 | REF full depth | 1 | 0.36 ms | 28,160 | 6e-12 | 83 kB |
| KP3 | stored mode (exact nested boundary, no network) | 20 | 0.116 s | 14.4 M | 0.583 | 3.2 MB |
| KP13 | REF full depth | 1 | 3.7 ms | 719,360 | 2e-12 | 2.1 MB |
| KP13 | stored mode | 16 | 1.585 s | 300 M | 0.493 | 4.7 MB |

- **REF dominates every depth-limited arm at every target, in wall time, work and memory (N1).** It reaches every target, including 0.01 mBB, in its first row.
- **Stored mode is not the networked configuration.** It has no S4 adaptive rule and uses the nested solve with τ 2e-4 and check 16, so its trajectory differs from the networked one after row 1.
- **On KP3, the network slows depth-limited search:**
  - stored mode reaches 1 mBB 3.7× faster than 128/32 and 7.8× faster than 256/64;
  - with 98% of candidates rejected, the network is almost pure overhead: inference is wasted on rejected candidates, which are then corrected exactly.
- **On KP13** (about 48% acceptance), 128/32 reaches 1 mBB 1.29× faster than stored mode, and 256/64 is slower.

## Confound decomposition (§5.6, at the 1 mBB target)

**What was measured.**
- **Streams:** each network's recorded boundary-request stream, up to its own target row.
- **F3 microbenchmark:** both networks on each stream, ABBA, 5 repeats.
- **F1/F4 replay:** both networks on both streams.
- **Shapley split:** the two-order split of T(256/64) − T(128/32).

| Game, seed | ns per forward, 128/32 | ns per forward, 256/64 | Ratio (MAC ratio) | Inference price | Evaluation count | Correction | Remainder | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KP3, 0 | 5,355 | 22,427 | 4.19 (3.79) | +524 ms | −43 ms | −18 ms | −4 ms | +459 ms |
| KP3, 42 | 5,661 | 22,281 | 3.94 (3.79) | +485 ms | 0 | −11 ms | +4 ms | +478 ms |
| KP13, 0 | 10,430 | 30,739 | 2.95 (3.03) | +530 ms | 0 | +220 ms | +33 ms | +783 ms |
| KP13, 42 | 9,920 | 31,081 | 3.13 (3.03) | +553 ms | 0 | +66 ms | −21 ms | +597 ms |

**Replay acceptance at identical contexts.**
- **KP3:** 0.8–1.1% for both networks.
- **KP13:** 128/32 accepts more than 256/64 on every stream: 0.469 vs 0.408–0.420 on seed 0, and 0.458 vs 0.434–0.437 on seed 42. The KP13 correction term is the end-to-end consequence of this.

## Preregistered predictions (§10, H1)

| # | Outcome | Evidence |
| --- | --- | --- |
| P1.1 | **Supported (exploratory pair).** | F3 ns ratio is 3.9–4.2 on KP3 and 3.0–3.1 on KP13, which is ≥ 1.5 and close to the MAC ratio. |
| P1.2 | **Supported at 10 and 1 mBB; its premise is refuted; untestable below 1 mBB.** | 128/32 is faster in both seeds, and the inference-price term is the largest term in every split. The premise ("low rejection, as in S6") is refuted at the certified τ 2e-4: rejection is 98% on KP3 and 51% on KP13. The win comes from inference spent on candidates that are mostly corrected, not from rare corrections. At 0.1 and 0.01 mBB every searched arm is censored. |
| P1.4 | **Supported.** | The smaller network lowers the counted peak: 6.94 vs 7.20 MB on KP3, 8.52 vs 8.84 MB on KP13. REF dominates memory: 83 kB and 2.1 MB. |

**Not run here:**
- the `resolve` deployment mode, which is #105's paired resolve-mode certification;
- the S6 `q3` cross-lineage check;
- the snapshot-continuation acceptance ceiling.

## Files

**Records.**
- `results/matched-cost/h1/kuhn-records.tar.gz` and `kuhn13-records.tar.gz` hold all point records: 1,280 per game (2 networks × 2 seeds × 5 repeats × 64 rows).
- `kuhn-pass0-single-repeat.tar.gz` is the first KP3 pass.

**Derived.**
- `summary-kuhn{,13}.json`: curves with the zero-search point, Δ_search, targets, acceptance, costs and anchors.
- `decomposition-kuhn{,13}.json`.
- `anchors/`.

**Code.**
- `training/matched_cost_h1.py` (`--repeats`);
- `training/matched_cost_h1_analysis.py` (anchors, decompose, summary);
- tests in `training/test_matched_cost.py` (`H1Protocol`).
