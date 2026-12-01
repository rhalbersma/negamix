# Gradient-trained predictive DCFR+ from random initialization

The experiment starts from PR #55 and uses its square-root global-regret and clock-normalized realization-average codec. Two shared-weight 256-wide public perspective accumulators and both rank-range vectors feed two clipped W64 layers in FP64. Belief, value, CFV and policy have separate readouts from the second layer. The coupled model from PR #55 is a control. Neither principal run warm starts from an earlier checkpoint.

At projection boundaries the optimizer knows the NNUE weights, Adam moments, the update clock and two global scalars. Each batch decodes the current policy and both memory heads, runs (K) exact predictive DCFR+ updates, and generates the target state. Adam fits all participating weights. The exact arrays are local to the batch. The joint belief target conditions on public history and current-policy reach, using deterministic enumeration of compatible private deals. No actual dealt private rank enters the network. The downstream policy and CFV readouts index the acting rank.

The deployed average is a separate forward rollout. At each public observation, ranges follow preceding decisions of that average policy, and positive average scores are squared before normalization. The average's training target is the realization mass from the exact batch evaluated at the current-policy ranges. This leaves an input-distribution difference between fitting and deployment in games with multiple decisions. Matrix games control for that difference.

The detached observer discounts and adds the actual realization contributions from every policy used inside the exact batch. Its checkpoint is stored separately and its arrays never enter the training computation. In an alternating update seat 0's earlier choice changes only opponent reach for seat 1, so the pre-update profile gives the same own-realization contributions as the corresponding per-seat updates. The regression test verifies this against the existing exact implementation on four games. Reported strategic traversals count two forward and two counterfactual backups per update. Separate observer traversal counts cover the extra forward pass. Wall time includes setup and evaluator work. Fit wall time includes target generation and loss diagnostics.

## Settings and gate

Claude's published implementation uses FP64, Adam at 0.001, 16 steps per fit, and policy/regret/average/value/CFV/belief loss weights of 1/0.25/0.75/0.5/1/0.05. We reused those settings with the #55 codec and Gaussian standard deviation 0.025. Clipped trunk and memory biases use a mean of 0.08 and the current-policy bias uses a mean of 0.25. Projection losses are masked MSE and belief KL, whose gradient is the masked cross-entropy gradient. The controlled higher-effort variant uses 128 steps, cosine decrease to 1% of the starting fit learning rate, and inter-fit decay ((1+t/16)^{-1/2}).

Each baseline mode runs 256 fits per seed and K, with seeds 0 and 42. A batching configuration advances the ladder when both seeds sustain current and deployed-average exploitability at or below 0.001 game payoff units for the final 32 consecutive fits. Thresholds for Leduc are additionally reported in BB/hand when reached. An exact tabular control and an independent analytic projection control share the random starting policy and strategic iteration budget. The tabular and analytic paths may attain substantially lower errors than the practical ladder gate. Wall times are elapsed times to each log row on one available core, including contention from the other research jobs, and support only an approximate cost comparison.

Claude's branch snapshot and inherited codec are recorded for reproducibility. [Claude's implementation](https://github.com/rhalbersma/negamix/blob/2933d81cd87508d5f28246997fb3894101a03854/training/selfplay_train.py) · [PR #55](https://github.com/rhalbersma/negamix/pull/55)

## Reproduction

Run from the repository root in an environment with PyTorch, NumPy, Numba, SciPy and Matplotlib.

```sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -q test_gradient_selfplay test_strategic_memory test_belief_bootstrap test_cfr_optimizer
bash training/run_gradient_ladder.sh /tmp/negamix-gradient
python training/plot_gradient_selfplay.py /tmp/negamix-gradient pennies pennies.png
```

A single run can be continued with the original options and a larger `--fits` value by adding `--resume`. Published checkpoints are trusted Torch artifacts. The payoff column is half the sum of the two exact best-response values. The recorded error-to-update ratios divide the projection's decoded (L_2) error by the exact target's change from the previous network state. The trace carries both this ratio and the error relative to the target norm. In a nearly stationary regime the update itself can be smaller than the projection error even when current exploitability is low.
