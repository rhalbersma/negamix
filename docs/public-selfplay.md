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

The [logarithmic convergence plot](../results/public-selfplay/ladder.png) uses full neural trajectories and the seed-0 exact controls. The Leduc panel includes the resumed runs and the higher-budget average trajectory.

```bash
python training/plot_public_ladder.py results/public-selfplay /tmp/negamix-public-ladder.png
```

## Saved-state continuation

The post-reset replay starts from the two 2,176-round checkpoints committed to PR #56. It restores the weights, global memory normalizations, strategic clock, Adam moments and detached observer. The replay increases the Adam budget to 256 steps per projection and keeps K=17 and the same learning-rate schedule. The later transient-session checkpoints had been lost in the reset. The replay reproduced both previously observed 4,352-round deployed and detached exploitabilities exactly.

| Exact rounds | Seed | Current (mBB) | Deployed (mBB) | Detached (mBB) | Worst deployed in final 32 fits (mBB) | Adam steps | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,352 | 0 | 7.328 | 2.243 | 0.108 | 2.897 | 49,152 | 160.6 |
| 4,352 | 42 | 5.486 | 2.045 | 0.143 | 2.564 | 49,152 | 161.0 |
| 6,528 | 0 | 2.389 | 3.203 | 0.066 | 3.203 | 81,920 | 262.1 |
| 6,528 | 42 | 1.111 | 1.516 | 0.047 | 1.690 | 81,920 | 264.7 |
| 8,704 | 0 | 0.493 | 1.843 | 0.042 | 1.948 | 114,688 | 361.9 |
| 8,704 | 42 | 0.996 | 0.954 | 0.018 | 1.397 | 114,688 | 359.6 |
| 10,336 | 0 | 0.722 | 0.916 | 0.020 | 1.072 | 163,840 | 509.1 |
| 10,336 | 42 | 0.623 | 0.605 | 0.010 | 0.818 | 163,840 | 506.3 |
| 10,880 | 0 | 1.693 | 0.779 | 0.017 | 0.907 | 180,224 | 558.4 |
| 10,880 | 42 | 1.066 | 0.490 | 0.009 | 0.639 | 180,224 | 557.3 |

Seed 42's 8,704-round checkpoint was below 1 mBB in deployment. Its final window still included fits above 1 mBB. Seed 0 finished at 1.84 mBB. The replay driver doubles the late fit budget to 512 Adam steps only when both endpoint deployed averages are below 2.5 mBB and the sustained gate remains open. This increases projection effort while keeping K=17, the model and the Adam schedule unchanged.

The replay writes durable snapshots every 16 fits. No tabular strategy arrays enter the primary checkpoints. The separate observer sidecar remains diagnostic.

```bash
PYTHON=python bash training/replay_public_late.sh /tmp/negamix-public-continuation
```


### Sustained Leduc gate

Both seeds completed the same 10,880-round horizon with their deployed realization-average exploitability below 1 mBB/hand at all 32 final evaluations. The worst values were 0.907 and 0.639 mBB. The endpoint deployed values were 0.779 and 0.490 mBB. Each deployed strategy uses only the neural readout. The detached observer was excluded from training and remained an independent check.

The shared snapshots are named `leduc-512-10880-adam-17-0` and `leduc-512-10880-adam-17-42`. Resume the 10,336-round 512-step checkpoints for the final 32-fit window with the same arguments and `--fits 640`. At 10,880 rounds from the same starting policies, the tabular controls finished at 0.001090 and 0.000952 mBB and the analytic projection controls finished at 0.001086 and 0.000953 mBB for seeds 0 and 42.

## Progressive auxiliary supervision

The four warm arms start from the same two sustained 10,880-round checkpoints and run a matched 32-fit continuation. They keep K=17, 512 Adam steps per fit, the same learning-rate schedule and all pre-existing optimizer moments. Each added head starts with small Gaussian weights and fresh Adam moments. Cumulative arms enable value, value plus CFV, and value plus CFV plus belief, using loss coefficients of 0.5, 1 and 0.05. Earlier added heads have identical initial parameters in every arm that includes them.

Targets come from the exact game adapter on each arm's own trajectory. Only the enabled losses backpropagate. They share the public trunk, while the deployed policy and stored strategy still have no range inputs. Rollout belief and reach are computed externally by exact propagation even in the belief-supervised arm.

```bash
PYTHON=python bash training/run_public_supervision.sh /tmp/negamix-public-supervision
```

Pass a second argument with the replay directory to run the same comparison from local raw checkpoints. The runner checks the sustained gate before creating any auxiliary arms.

All measurements are in mBB/hand at 11,424 exact rounds. Each continuation used 16,384 additional Adam steps.

| Additional supervision | Seed | Current | Deployed | Detached | Worst deployed during continuation |
|---|---:|---:|---:|---:|---:|
| None | 0 | 0.844 | 0.687 | 0.013 | 0.787 |
| None | 42 | 1.144 | 0.482 | 0.007 | 0.577 |
| Value | 0 | 16.949 | 46.650 | 0.839 | 71.501 |
| Value | 42 | 29.042 | 83.636 | 1.057 | 85.244 |
| Value + CFV | 0 | 13.906 | 52.917 | 1.131 | 55.119 |
| Value + CFV | 42 | 31.279 | 60.130 | 1.255 | 76.037 |
| Value + CFV + belief | 0 | 37.856 | 235.485 | 2.112 | 237.080 |
| Value + CFV + belief | 42 | 40.584 | 189.133 | 1.949 | 200.632 |

At the inherited weights, value alone degraded deployment on both seeds. Adding CFV on top of value had mixed effects on deployed exploitability, and adding belief on top of both worsened it on both seeds. All three auxiliary configurations lost the gate. The matching public-only controls sustained it for 32 more fits. These measurements cover the short, matched warm continuation and its particular loss weights. The default public model remains auxiliary-free.
