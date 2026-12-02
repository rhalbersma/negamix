<!-- SPDX-License-Identifier: BSL-1.0 -->
# Native B and BH predictive DCFR+

This full-depth optimizer study is based on the frozen Phase C audit in #88 at `88f069755f86758902b3ca8e550c71686a15c2e6`. The W64 three-headed NNUE Phase A–E work motivates a future teacher comparison. Phase A was stationary fitting, and the later recurrent and autonomous runs separate teacher-conditioned, own-strategy and learned-belief deployment. Those distinctions matter when advancing the neural track. #90’s checkpoint/replay and memory results concern depth-limited search. Its strategic commitments are distinct from the scalar full-depth budget used here.

## Implementation and precision

On the frozen per-seat counterfactual values, the accumulator and the averaging operation are exactly the existing PDCFR+ kernel. H predicts with `0.5 * d_t * g_t`. B proposes full then half then monotone for seat 0 and plays full on seat 1. BH proposes half then full then monotone for seat 0 and plays half on seat 1. Each alternative shares the same accumulator, centered innovation and pre-update realization average. Candidate tests sum products of candidate realization weights and the saved centered gains. If the first choice is rejected, the original policy stays available for zero-mass monotone rows. Full and half retain the usual uniform zero-mass policy.

The persistent account is \(A_t / w_t\), where \(A_t=\sum_{k\leq t} w_k J_k\) and \(w_t=t^5\). Advance it by multiplying the previous account by the existing average fade and adding the accepted improvement. The averaging clock controls this operation, and the regret clock independently controls discount and prediction. Both clocks are in the checkpoint, together with the four strategic arrays, account, intervention counters and optimizer kind. The account is FP64. Products and accumulation for acceptance use extended precision where the platform supports it. At a theoretical monotone zero, a small cancellation residual may be cleared within 64 FP64 epsilons of the absolute dot-product mass. The fallback multiplier uses a piecewise-linear scan of active-set breakpoints. The convergence proofs in #88 are in exact arithmetic.

Perfect recall lets the code compute candidate reaches in one topologically ordered sequence walk. For materialized games, the seat-1 backup reads the accepted seat-0 reach directly from the last own sequence and uses the existing seat-1 averaging weights. It skips seat 1's forward history pass. The procedural backend uses those reaches in its seat-1 recursion. It still visits the same decision and terminal histories. Candidate retries add sequence walks without adding history traversals.

The only additional persistent storage in C++ is the budget record. Scratch holds a previous-policy copy and the fallback breakpoints. The proposed policy is written into the existing current-policy array. Native measurements count dynamic buffer capacities and the budget record, with stack call frames and Python objects excluded.

## Reproduction and tests

The frozen C1 adversarial checks, C2 virtual diagnostics, C3 variants, cloned runs and the warm six-phase witness were run again. The native witness uses the same ten weighted groups rather than materializing 200,000,008 actions. Across 2,400 steps native B took 2,399 full steps and one monotone correction, finishing with a positive account of 0.2295. BH took 2,399 half steps and one monotone correction, finishing at 0.2087. The unguarded native external-feedback control finished at −17.668, compared with −17.663 in the frozen Python replay. These are execution tests on external feedback.

Native tests compare raw bits of all four arrays at five checkpoints for both guard variants, both topologies and nine games. Disk-resume tests compare every array and the budget snapshot with uninterrupted runs using different averaging and regret clock offsets. The existing native suite includes random-state clock offsets, checkpoint interchange, LD6 topology parity, and a three-headed NNUE topology regression.

```bash
cmake -S cpp -B build/native-b-bh -DNEGAMIX_BUILD_PYTHON=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/native-b-bh -j
ctest --test-dir build/native-b-bh --output-on-failure
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/build/native-b-bh:$PWD/training"
python -m unittest -v training/test_native_prediction_budget.py training/test_cpp_backend.py
phase=research/pdcfr_audit/phaseC
out=results/native-b-bh
bash "$phase/reproduce_frozen.sh" "$out/phase-c"
python "$phase/compare_frozen.py" "$out/phase-c"
python "$phase/probe_m_precision.py"
python "$phase/native_bh_benchmark.py" > "$out/benchmark.jsonl"
python "$phase/native_collapse.py" > "$out/collapse.jsonl"
python "$phase/plot_native_budget.py" "$out/benchmark.jsonl" "$out/exploitability.png"
```

## Collapse cost

The observer reruns native trajectories separately from timing. It uses #88’s collapse-cost diagnostic with the prediction coefficient \(\lambda\) actually used. For positive \(\lambda\), the prediction can be written \([d_t b_t+(d_t+\lambda)g_t]_+\). The pointwise projection inequality therefore uses \(a=(d_t+\lambda)/(2\lambda^2)\) and \(\beta=d_t^2/(2(d_t+\lambda))\). The diagnostic sums the positive temporal increase in \(\beta\omega_t-a_{t-1}\omega_{t-1}\), multiplied by the preceding squared prediction error, where \(\omega_t=w_t r_{\mathrm{new}}/s_{\mathrm{new}}\). Zero predictive mass has zero diagnostic weight. Reported costs are divided by \(\sum_t w_t\) and split by seat. CFR+ and DCFR+ have no predictive collapse metric here.

## Results

At the archived horizons every Phase C game curve and statistic matched exactly for CFR+, DCFR+, PDCFR+, H, B and DB, excluding timing. The maximum relative-scale discrepancy across the C2 diagnostic arrays was 1.24e-10. The cloned-action results reproduced all intervention counts and the equality of B and DB with PDCFR+ on each input. Individual cloned gaps moved by up to 0.00718 in the hardest transients.

The frozen always-monotone Python control showed arithmetic-order sensitivity. KP13 NashConv was 3.43e-4 on this rerun versus 1.33e-6 in the archive. Replacing only the dot-product reductions inside the frozen breakpoint calculation with accurately summed products reproduced the archived KP13 gap and correction counts bit for bit. Both versions and all other per-game M results are archived.

### Matched rounds

Values below are exploitability, the half-sum of both exact best-response values, in each game’s native payoff units. The biased matrix controls add an exact 1/8 bonus to the first row and subtract 1/4 on the first column. Both start uniformly with zero accumulators, and both start away from equilibrium.

| Game | Rounds | CFR+ | DCFR+ | PDCFR+ | H | B | BH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pennies | 4000 | 0 | 0 | 0 | 0 | 0 | 0 |
| pennies-biased | 4000 | 0.000645 | 0.000363 | 9.71e-16 | 9.71e-16 | 9.71e-16 | 9.71e-16 |
| rps | 4000 | 0 | 0 | 0 | 0 | 0 | 0 |
| rps-biased | 4000 | 0.000387 | 0.000194 | 1.13e-14 | 1.13e-14 | 1.13e-14 | 1.13e-14 |
| perturbed | 4000 | 3.9e-05 | 2.32e-05 | 2.05e-15 | 2.05e-15 | 2.05e-15 | 2.05e-15 |
| kuhn | 4000 | 4.3e-05 | 2.44e-05 | 1.21e-15 | 1.2e-15 | 1.21e-15 | 1.2e-15 |
| kuhn13 | 4000 | 5.81e-07 | 5.31e-06 | 2.08e-16 | 2.36e-16 | 2.08e-16 | 2.36e-16 |
| leduc | 30000 | 9.16e-07 | 2.41e-06 | 2.25e-09 | 2.25e-10 | 2.25e-09 | 2.25e-10 |
| ld6 | 3000 | 4.46e-05 | 4.4e-05 | 9.83e-15 | 6e-15 | 9.83e-15 | 6e-15 |

Neither guard intervened over the benchmark. The four strategic arrays of B and PDCFR+, and of BH and H, had identical digests at all 204 guarded checkpoints. The guarded curves differ on the work axis because they reuse a history pass.

| Game | Budgeted schedule | Final current | Final account normalized by wₜ | Extra persistent bytes | Extra dynamic scratch bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| leduc | b-pdcfr+ | 4.58e-09 | 2.92e-05 | 56 | 6976 |
| leduc | bh-pdcfr+ | 1.06e-08 | 2.55e-06 | 56 | 6976 |
| ld6 | b-pdcfr+ | 8.33e-17 | 3.15e-13 | 56 | 155632 |
| ld6 | bh-pdcfr+ | 2.78e-17 | 2.81e-13 | 56 | 155632 |

All account snapshots, intervention counters, history and sequence work, current policies’ exploitability, and setup and evaluation times are in the raw JSONL trace.

### Matched work and wall time

History visits count optimization passes only. B and BH use three exhaustive history passes per materialized round versus four for the other schedules. The candidate realization work is counted separately in information-set row visits. The table compares exploitability at equal history visits, and then at the largest sampled checkpoint feasible under a common wall-time ceiling. Times are single-threaded on the Cloud host and include game setup and optimizer execution. Exact response scoring time is recorded separately. These runs are single timing measurements.

| Game | Comparison | CFR+ | DCFR+ | PDCFR+ | H | B | BH |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| leduc | 116,160,000 history visits | 2.31e-06 | 1.58e-06 | 1.45e-07 | 1.58e-08 | 2.57e-08 | 2.78e-09 |
| leduc | 0.4 s ceiling | 2.31e-06 (15,000r) | 1.58e-06 (15,000r) | 1.45e-07 (15,000r) | 1.58e-08 (15,000r) | 2.57e-08 (20,000r) | 2.78e-09 (20,000r) |
| ld6 | 2,117,670,000 history visits | 7.13e-05 | 6.29e-05 | 6.02e-13 | 3.6e-13 | 1.07e-13 | 6.38e-14 |
| ld6 | 6 s ceiling | 8.41e-05 (1,000r) | 6.29e-05 (1,500r) | 6.86e-12 (1,000r) | 4.1e-12 (1,000r) | 6.02e-13 (1,500r) | 3.6e-13 (1,500r) |

![Exploitability against history visits](../results/native-b-bh/exploitability.png)

### Collapse diagnostics

| Game | Schedule | Seat 0 cost / total weight | Seat 1 cost / total weight |
| --- | --- | ---: | ---: |
| leduc | pdcfr+ | 2.64e-16 | 3.64e-20 |
| leduc | h-pdcfr+ | 1.88e-18 | 1.56e-21 |
| leduc | b-pdcfr+ | 2.64e-16 | 3.64e-20 |
| leduc | bh-pdcfr+ | 1.88e-18 | 1.56e-21 |
| ld6 | pdcfr+ | 5.63e-19 | 7.35e-19 |
| ld6 | h-pdcfr+ | 2.27e-20 | 1.09e-20 |
| ld6 | b-pdcfr+ | 5.63e-19 | 7.35e-19 |
| ld6 | bh-pdcfr+ | 2.27e-20 | 1.09e-20 |

The half-preferred BH path had a lower measured collapse cost than B in both extended games. It retained H’s trajectory throughout this grid. The absence of interventions here leaves the warm external-feedback witness as the direct test of fallback behavior.

See the [native benchmark](../results/native-b-bh/benchmark.jsonl), [collapse trace](../results/native-b-bh/collapse.jsonl), and [Phase C comparison](../results/native-b-bh/phase-c-comparison.json).
