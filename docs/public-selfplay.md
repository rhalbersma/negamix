# Public-history neural self-play

The principal model reads public NNUE inputs through two 256-wide perspective accumulators and two clipped W64 layers in FP64. Its only readouts are private-type-indexed predictive policy, cumulative positive regret and realization-average mass. Numeric ranges are absent from the trunk. Belief, value, CFV and magnet heads are absent. The codec, Gaussian initialization recipe, policy masking and discounted-averaging recurrence come from the earlier W64 experiments.

Predictive DCFR+ derives counterfactual and realization updates from exact game-tree reaches. The rollout adapter can return exact public posteriors computed outside the network from the same game-tree chance weights and propagated reaches. Deployment reads the public-policy and average heads directly. The average head's positive scores are squared before legal normalization. Both neural memories are decoded from weights and two scalar normalizations. They are projected immediately after each batch of 17 exact strategic rounds. The exact table used inside the batch is discarded. The detached observer remains outside the training path.

The invariance test compares policy and both memory heads at identical Leduc information sets under arbitrary and nonfinite replacement range inputs. It also checks exact external reach and posterior propagation and verifies that the principal update does not construct auxiliary targets. The exact tabular control starts from the same network-induced policy. The analytic control uses the same public-history architecture and fits the three strategic arrays after each batch by exact supervised factorization.

## Reproduction

Run from the repository root in the PR #56 training environment.

```bash
PYTHON=python bash training/run_public_ladder.sh /tmp/negamix-public-ladder
```

The two Gaussian seeds are 0 and 42. Each rung charges 128 fits of 128 Adam steps with the existing power-law clock annealing and within-fit cosine schedule. At each smaller rung both seeds must hold current and deployed exploitability below 0.001 native payoff units over the last 32 fits. The Leduc gate checks the deployed average at 1 mBB/hand and reports current and detached values separately. The runner contains no search or distillation.

## Results at 2,176 exact rounds

Each smaller game passed on both seeds with the same configuration. These worst values cover the last 32 fits and use the adapters' native payoff units.

| Game | Worst current, both seeds | Worst deployed, both seeds |
|---|---:|---:|
| Matching Pennies | 1.71e-6 | 1.22e-4 |
| RPS | 1.94e-6 | 7.50e-6 |
| Perturbed RPS | 5.60e-7 | 1.75e-5 |
| Kuhn-3 | 2.53e-6 | 1.04e-5 |
| Kuhn-13 | 1.60e-7 | 2.46e-7 |

Leduc measurements are in mBB/hand. The neural runs used 16,384 Adam steps per seed. The exact controls used the same strategic iteration count and corresponding Gaussian start.

| Mode | Seed | Final current | Final deployed | Final detached | Worst deployed in final 32 fits | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Adam | 0 | 18.33 | 10.91 | 0.709 | 11.91 | 51.9 |
| Adam | 42 | 9.64 | 6.69 | 0.958 | 11.04 | 55.9 |
| Tabular | 0 | 10.99 | 0.0990 | 0.0990 | 0.157 | 5.3 |
| Tabular | 42 | 8.89 | 0.0461 | 0.0461 | 0.0911 | 5.6 |
| Analytic | 0 | 10.89 | 0.0993 | 0.0993 | 0.157 | 5.8 |
| Analytic | 42 | 8.90 | 0.0461 | 0.0461 | 0.0911 | 6.2 |

The simpler model reduced the deployed error at this horizon from 53.17 and 65.84 mBB in the earlier two-pass fixed-range run. The two-pass run used a different parameterization, retained auxiliary supervision and induced a different Gaussian starting policy. This is a comparison of complete baselines.

The [logarithmic convergence plot](../results/public-selfplay/ladder.png) uses full neural trajectories and the seed-0 exact controls.

```bash
python training/plot_public_ladder.py results/public-selfplay /tmp/negamix-public-ladder.png
```
