# Gradient-trained predictive DCFR+ from random initialization

The experiment starts from PR #55 and uses its square-root global-regret and clock-normalized realization-average codec. Two shared-weight 256-wide public perspective accumulators and both rank-range vectors feed two clipped W64 layers in FP64. Belief, value, CFV and policy have separate readouts from the second layer. The coupled model from PR #55 is a control. Neither principal run warm starts from an earlier checkpoint.

At projection boundaries the optimizer knows the NNUE weights, Adam moments, the update clock and two global scalars. Each batch decodes the current policy and both memory heads, runs (K) exact predictive DCFR+ updates, and generates the target state. Adam fits all participating weights. The exact arrays are local to the batch. The joint belief target conditions on public history and current-policy reach, using deterministic enumeration of compatible private deals. No actual dealt private rank enters the network. The downstream policy and CFV readouts index the acting rank.

The deployed average is a separate forward rollout. At each public observation, ranges follow preceding decisions of that average policy, and positive average scores are squared before normalization. The average's training target is the realization mass from the exact batch evaluated at the current-policy ranges. This leaves an input-distribution difference between fitting and deployment in games with multiple decisions. Matrix games control for that difference.

The detached observer discounts and adds the actual realization contributions from every policy used inside the exact batch. Its checkpoint is stored separately and its arrays never enter the training computation. In an alternating update seat 0's earlier choice changes only opponent reach for seat 1, so the pre-update profile gives the same own-realization contributions as the corresponding per-seat updates. The regression test verifies this against the existing exact implementation on four games. Reported strategic traversals count two forward and two counterfactual backups per update. Separate observer traversal counts cover the extra forward pass. Wall time includes setup and evaluator work. Fit wall time includes target generation and loss diagnostics.

## Settings and gate

Claude's published implementation uses FP64, Adam at 0.001, 16 steps per fit, and policy/regret/average/value/CFV/belief loss weights of 1/0.25/0.75/0.5/1/0.05. We reused those settings with the #55 codec and Gaussian standard deviation 0.025. Clipped trunk and memory biases use a mean of 0.08 and the current-policy bias uses a mean of 0.25. Projection losses are masked MSE and belief KL, whose gradient is the masked cross-entropy gradient. The controlled higher-effort variant uses 128 steps, cosine decrease to 1% of the starting fit learning rate, and inter-fit decay ((1+t/16)^{-1/2}).

Each baseline mode runs 256 fits per seed and K, with seeds 0 and 42. A batching configuration advances the ladder when both seeds sustain current and deployed-average exploitability at or below 0.001 game payoff units for the final 32 consecutive fits. The two Kuhn games may advance using the annealed K=17 configuration under the same gate. Leduc uses BB/hand. The other games use native payoff units per hand. An exact tabular control and an independent analytic projection control share the random starting policy and strategic iteration budget. The tabular and analytic paths may attain substantially lower errors than the practical ladder gate. Wall times are elapsed times to each log row on one available core, including contention from the other research jobs, and support only an approximate cost comparison.

Claude's branch snapshot and inherited codec are recorded for reproducibility. [Claude's implementation](https://github.com/rhalbersma/negamix/blob/2933d81cd87508d5f28246997fb3894101a03854/training/selfplay_train.py) · [PR #55](https://github.com/rhalbersma/negamix/pull/55)

## Reproduction

Run from the repository root in an environment with PyTorch, NumPy, Numba, SciPy and Matplotlib.

```sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -q test_gradient_selfplay test_strategic_memory test_belief_bootstrap test_cfr_optimizer
bash training/run_gradient_ladder.sh /tmp/negamix-gradient
python training/plot_gradient_selfplay.py /tmp/negamix-gradient pennies pennies.png
```

The archived traces are gzip-compressed, and each archived Adam run includes the final model, Adam state and detached-observer sidecar. A single run can be continued with the original options and a larger `--fits` value by adding `--resume`. Published checkpoints are trusted Torch artifacts. The payoff column is half the sum of the two exact best-response values. The recorded error-to-update ratios divide the projection's decoded (L_2) error by the exact target's change from the previous network state. The trace carries both this ratio and the error relative to the target norm. In a nearly stationary regime the update itself can be smaller than the projection error even when current exploitability is low.

## Results

The baseline uses 4,096 Adam steps in each run, 256 strategic iterations with K=1 and 4,352 with K=17. The last column is the worst of current and deployed average over both seeds and the final 32 fits. Each other column is the observed range across seeds at the final fit. Exploitability is in native payoff units per hand.

| Game | K | Current | Deployed average | Detached average | Sustained worst |
|---|---:|---:|---:|---:|---:|
| Matching Pennies | 1 | 0.0603–0.259 | 0.00361–0.00886 | 0.00320–0.00658 | 0.304 |
| Matching Pennies | 17 | 7.08e-6–2.63e-5 | 8.18e-5–1.99e-4 | 5.40e-6–7.27e-6 | 5.49e-4 |
| RPS | 1 | 0.0182–0.0219 | 0.00777–0.0158 | 7.93e-4–8.99e-3 | 0.0591 |
| RPS | 17 | 9.37e-6–2.06e-4 | 2.86e-4–3.48e-4 | 1.55e-6–2.44e-6 | 9.43e-4 |
| Perturbed RPS | 1 | 0.0174–0.0246 | 0.00190–0.00224 | 4.32e-4–5.69e-4 | 0.0399 |
| Perturbed RPS | 17 | 9.30e-15–1.21e-14 | 6.34e-13–1.43e-12 | 2.32e-13–4.25e-13 | 4.22e-12 |

At a matched 255 exact iterations, K=17 already gave deployed averages of 1.38e-4–1.65e-4 in Matching Pennies and 6.53e-4–1.39e-3 in RPS. That used 15 network fits versus 255 for K=1. The K=17 tabular and analytic controls on Matching Pennies and RPS approach numerical precision at 4,352 iterations. Adam K=17 used 13–23 elapsed seconds on the first two rungs in this run.

The Matching Pennies and RPS K=17 deployed averages still show projection error. In RPS they were roughly 143–185 times more exploitable than the detached averages of the same play. The median regret projection error over the last 32 fits was 0.99–1.35 times the size of the exact change in regret across those four K=17 runs. That ratio uses the small update as its denominator and can stay large as exploitability falls.

### Matching Pennies failure isolation

At K=1, giving seed 0 exact regret storage alone left current exploitability at 0.243 and increased detached average exploitability to 0.392. The current policy head still receives an Adam projection and continues to seed each strategic batch, so this control does not have exact strategic dynamics. Giving it exact average storage reduced deployed-average exploitability at the final fit from 0.00886 to 0.000496, while current exploitability was 0.123 and the sustained gate still failed. Removing auxiliary losses improved final current exploitability to 0.0133 and worsened the final deployed average to 0.0253. The coupled model ended at 0.273 current and 0.00462 deployed average. Gaussian draws downstream of the changed trunk dimensions differ between the two architectures, so this single comparison gives limited evidence about coupling by itself.

With 128 Adam steps per fit and the decayed schedule, K=17 finished after 2,176 exact iterations with current exploitability 1.53e-7–9.53e-7 and deployed averages 2.45e-5–3.67e-5 across the two seeds. Elapsed time was 60–80 seconds, including startup and contention. The combined schedule-and-effort control shows improved fit accuracy has a large compute price. This control varies fitting effort and schedule together.

Perturbed RPS is the first rung where the neural run closely follows tabular near the numerical floor. The deployed averages stayed below 4.22e-12 over the final 32 fits across both seeds. The corresponding tabular averages were in the low 1e-15 range. The deployment-vs-detached gap is much larger in symmetric RPS, despite the identical network family and optimizer schedule.

Claude's later stationary and self-play investigation published a stronger Gaussian initialization setting for Kuhn, with 64 Adam steps at 0.0003. Its two K=1 deployed averages were 0.00131 and 0.00199 after 1,024 strategic rounds in his architecture. The follow-up here reuses that setting with K=17 and a W64 root/root independent-head trunk, without repeating his learning-rate or capacity sweep. [Claude's initialization results](https://github.com/rhalbersma/negamix/blob/19c2216a8cdf6ab623d674e92c7d05643764da8d/results/gradient-nnue/init/summary.txt)

### Kuhn-3

The default K=17 branch passed on seed 0. Seed 42 finished at 0.000967 current and 0.00142 deployed average. Its detached average ended at 7.25e-6 and its last-32-fit worst value was 0.00280. The mean action-distribution changes when deploying the average under its own ranges were below (10^{-6}) in these runs. This points to average-head fitting or recurrent memory storage, rather than a large change caused by the different deployment ranges.

Claude's 64-step setting ended at deployed averages of 0.000934 and 0.000757. Both seeds missed the sustained gate, with last-32-fit maxima of 0.00225 and 0.00131. The fixed 64-step setting charged 16,384 Adam steps per seed at 4,352 strategic iterations and cost about 37 seconds on each seed.

```sh
for seed in 0 42; do
  python training/gradient_selfplay.py --game kuhn --seed "$seed" --batch 17 \
    --steps 64 --lr .0003 --fits 256 --output "/tmp/kuhn-claude-$seed"
  python training/gradient_selfplay.py --game kuhn --seed "$seed" --batch 17 \
    --steps 128 --anneal .5 --cosine-fit --fits 128 --output "/tmp/kuhn-precision-$seed"
done
python training/gradient_selfplay.py --game kuhn --seed 42 --batch 17 \
  --ablation exact-average --fits 256 --output /tmp/kuhn-exact-average-42
```

The annealed fit passed Kuhn-3 at 2,176 exact rounds and 16,384 Adam steps. Both final current readouts were below 4e-7. Final deployed averages were 1.06e-5 and 1.35e-5, with a worst sustained value of 2.42e-5 across the two seeds. The detached averages were below 6e-8. Observed wall time was about 34 seconds per seed. With exact average storage, seed 42 ended at 3.76e-6 deployed average and 1.09e-5 current. Its tail contained excursions to 0.00195. This control supports average-storage error as a contributor. The current head and the shared fit still affect the trajectory when average storage is exact.

### Kuhn-13

Default K=17 passed both seeds. The final deployed averages were 9.97e-5 and 2.90e-5, with a worst sustained current or average of 1.19e-4. K=1 missed the gate. The annealed schedule transferred from Kuhn-3 and improved both seeds at 2,176 exact rounds. Its final current exploitabilities were 6.10e-8 and 1.46e-7, and its final deployed averages were 3.59e-6 and 4.82e-6. The sustained worst was 9.75e-6, with elapsed times of 36–47 seconds per seed. The exact detached averages were below 3e-8. Both K=17 configurations cleared the gate for Leduc.

Reproduce the annealed Kuhn-13 case with the two Kuhn commands above that use 128 Adam steps, substituting `--game kuhn13` and a fresh output directory.

### Standard Leduc

The two baseline seeds missed the practical gate. Exploitability below is in mBB/hand at the final fit.

| Mode | K | Strategic iterations | Current | Deployed average | Detached average | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Adam | 1 | 256 | 197–227 | 262–383 | 59.9–92.0 | 27–30 |
| Adam | 17 | 4,352 | 47.7–54.8 | 145–180 | 6.18–6.26 | 27–48 |
| Annealed Adam | 17 | 2,176 | 14.0–29.6 | 79.0–79.2 | 4.03–6.10 | 68–118 |
| Analytic | 17 | 4,352 | 3.84–4.14 | 0.0154–0.0233 | 0.0154–0.0233 | 10–15 |
| Tabular | 17 | 16,388 | 0.000383–0.000736 | 0.0000499–0.000110 | 0.0000499–0.000110 | 6.0–6.5 |

The sustained tabular averages in the last 32 checkpoints were below **0.14 µBB/hand**. The tabular current policies retained different late transients. The maximum over that window was approximately 1.51 µBB for seed 0 and 0.727 µBB for seed 42. The Adam gaps remain large relative to the reference, particularly for deployed average behavior.

The storage factorial, frozen-target audit and head-specific repair experiments are in [Leduc memory isolation and repair](leduc-memory-repair.md).
