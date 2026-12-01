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
