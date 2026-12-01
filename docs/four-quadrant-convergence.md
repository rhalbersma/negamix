# Exhaustive four-quadrant convergence and stability

PR #60 preserves the materialized tabular and supervised benchmarks. PR #61 supplies the policy-only closed-loop recurrence and the trained sparse-refinement Leduc checkpoints. The primary comparison uses predictive DCFR+ in all four quadrants, with exact strategic scaffolding and the same public features throughout the neural runs.

| Quadrant | Graph | Strategic policy and memory |
| --- | --- | --- |
| Q1 | Contiguous history arrays | Exact current policy, exact regret and realization-average arrays |
| Q2 | Procedural successors | The same exact quantities |
| Q3 | Contiguous history arrays | W64 policy feedback and deployment, with exact regret and realization-average arrays |
| Q4 | Procedural successors | The same neural feedback, deployment and scaffolding |

The exact controls start from uniform policies and zero memory. The neural runs start from seeded FP64 Gaussian weights. At each 17-round batch boundary, the current network supplies the first behavior profile. The exact alternating recurrence updates the two seats, then supplies behavior for the remaining rounds in the batch. The current network fits the post-batch exact proposal. A separate policy-only network fits the realization-weighted average of the actual trajectory for deployment. Both keep weights across all fits. The established Adam recipe creates moments at the beginning of each fit and at the sparse-phase transition. No live Adam state exists between fits, so a boundary checkpoint includes everything needed for the next update. The topology audit checks the live moments within fits.

## Operation-level topology audit

The audit compares each seat's pooled action CFVs, root value, own-reach-weighted policy, and resulting policy, regret, innovation and realization-average arrays. It also compares neural input features through their effect on the targets and forwards, encoded targets, gradients, Adam moments, weights and deployed policies. The audit covers two complete fits per case. It pairs both seeds from Gaussian initialization for each of the six games with sparse fitting, both Gaussian Leduc seeds with joint fitting, and the two trained sparse Leduc checkpoints at round 2,176.

The recursive backup visits siblings in reverse depth-first order for history contributions, then sums action values in original slot order. Chance ratios use consecutive absolute chance reaches, just as in the array backend. The two original exact best-response evaluators differed in product parenthesization and sequence reduction order. Their maximum observed discrepancy was below `2e-16` BB/hand. The matched procedural evaluator now uses the array evaluator's terminal order, product parenthesization and public information-set reduction order. The original procedural evaluator remains an independent numerical cross-check.

The public feature chart holds information-set identities, action masks, and sparse feature indices. It carries no history nodes, successor edges or terminal utilities. Both backends use the same whole-chart NNUE batch. Q4 builds only its procedural indexing and generates successors on demand. Feature-chart preparation is a shared experiment input and is excluded from graph-runtime timing. The cold Q4 timings include chart loading and procedural discovery. The archived Q3 prefixes include the original runs' preparation and retained trace timing, with elapsed time added at continuation.

## Gates and measurements

An exact gate records the first sample strictly below `1e-6` payoff units. Matching Pennies and RPS have uniform equilibria, so the exact sample can pass at round zero. A neural gate requires **32 consecutive evaluations** below `1e-6` for the five smaller games or `1e-3` for Leduc. Every neural fit receives a complete two-seat best-response evaluation. The unit is BB per hand in Leduc and native payoff units in the smaller games. The Leduc 100 and 10 µBB stretch targets use the same 32-fit definition.

Elapsed time includes initialization, training and exact evaluations, as well as workload contention on the measured host. Cold time and kernel-only time are recorded separately where available. Wall-time plots therefore show observed run costs. History passes count separate full sweeps, so a procedural pass can combine work that requires several array sweeps. Successor generation, Adam work, peak RSS and persistent array sizes remain separate counters. The Q1 and Q2 exact harness constructs and discards a common seeded first profile before assigning the uniform start. The overhead is included in the observed setup cost and the profile has no strategic effect.

Each ordinary joint fit uses 128 full-network steps per policy copy. Sparse refinement spends the same 128 steps per copy on 64 full-network and 64 history-row-only gradient steps. The budget control repeats the same recipe with 256 + 256 steps per copy from the original fitted checkpoint. That control preserves a separate trajectory, with the original 128-step prefix and the later fitting work visible in its trace.

The endurance driver checks the gates before opening an output stream. It keeps the original recurrence, weights and strategic memory, counts each subsequent fit, and archives the first full batch boundary at or past each requested logarithmic round. It records a rolling 32-fit maximum and 95th percentile, row TV, saturation, non-finite values and RSS. Any non-finite state is archived at detection. It does not roll back or substitute optimizer settings.

## Reproduction

Run from the repository root with the archived PR #61 states available. The tracks write distinct directories. They can run separately with their own CPU allocation for independent timing.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
out=/tmp/negamix-four-quadrants
python training/quadrant_parity.py --archive results/materialized-closed-loop --output /tmp/negamix-parity.json
bash training/run_quadrant_matrix.sh "$out" exact 128
bash training/run_quadrant_matrix.sh "$out" materialized 128
bash training/run_quadrant_matrix.sh "$out" procedural 128
bash training/run_quadrant_controls.sh "$out" materialized
bash training/run_quadrant_controls.sh "$out" procedural
bash training/run_quadrant_fit_budget.sh "$out" materialized
bash training/run_quadrant_fit_budget.sh "$out" procedural
python training/quadrant_matrix.py summary "$out"
python -m unittest -q test_quadrant_matrix test_closed_loop_cfr test_four_quadrant test_cfr_optimizer test_gradient_selfplay >"$out/tests.log" 2>&1
python training/archive_four_quadrants.py "$out" "$out/archive"
python training/quadrant_report.py "$out/archive"
python training/quadrant_plot.py "$out/archive"
```

The measured endpoints, gate outcomes, raw trajectories, checkpoint states, work and memory counters, and the plots are in [the results directory](../results/four-quadrant-convergence/).
