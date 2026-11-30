# MMD policy target audit

MMD generates supervision for the policy head. These diagnostics separate
the quality of that label from how a fitted network plays. All evaluations
use exact Ivey in the existing capped 8 BB game, in mbb/hand. No optimizer
updates were made to any checkpoint in the baseline archive.

## Direct targets over the baseline

At each checkpoint from epoch 0 to 220 in increments of 10, the exact critic
and the last scheduled magnet generate a frozen MMD target with the
baseline settings (`eta=.25`, `tau=.1`). The direct-target evaluation
plays these probabilities as a table at the corresponding histories.
It applies no network fitting or new exploration mixture.

The target improved the loss against the Nash reference in all 23
checkpoints. It lowered exact Ivey in 8 and raised it in 15. The median
change in exact Ivey was +5.58 mbb/hand. In all 15 regressions the target
also lost more against the starting policy's original Ivey opponents. A
best-response switch can amplify the loss, but does not explain its sign
in these sampled regressions.

## Matched fits

Each arm starts with a copy of the same 64-wide model and a fresh AdamW.
The training labels and input features for the new generation are frozen.
Fresh arms draw from the new generation only. At epoch 220 the replay arms
also use the four latest cached generations, and both sets of arms use the
RNG from the saved baseline state. Earlier checkpoints use `42 + epoch`
for the new hand sample because the historical states are model-only.
Policy-only arms update the backbone and policy head, while head-only arms
freeze the backbone. Multitask arms use the original value, CFV, policy,
and belief objective. All arms use the original visitation/coverage mixing
and batch size, and are evaluated after 120 and 480 optimizer updates.
The 480-step fit holds the target fixed for four times the usual update
budget.

**Frozen inputs** use the checkpoint's original range features at every
history. **Live inputs** re-enumerate the network with its own updated
Bayesian ranges. The difference between those two scores holds the
trained weights fixed and measures the effect of the input changes.
KL is relative to the one frozen policy target and does not itself
measure exploitability.

## Results

| Epoch | Starting policy | Direct target | Policy-only frozen | Policy-only live | Head-only live |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 730.99 | 695.24 | 701.36 | 688.38 | 683.85 |
| 40 | 653.31 | 672.39 | 674.67 | 662.92 | 641.80 |
| 45 | 661.01 | 694.27 | 696.71 | 677.03 | 658.13 |
| 220 | 429.88 | 435.46 | 435.13 | 418.67 | 441.18 |

Fit columns use 120 updates. At epoch 220 the policy-only fit on frozen
inputs closely matched the direct target (weighted KL 5.4e-5), while the
same network with live range inputs improved exact Ivey by 16.46 mbb/hand
relative to its frozen-input score. The head-only fit moved in the
opposite direction at that checkpoint, from 428.10 on frozen inputs to
441.18 with live inputs. Risk from feature changes depends on the fit.

| Epoch-220 arm | Live Ivey at 120 updates | Live Ivey at 480 updates |
| --- | ---: | ---: |
| Fresh policy only | 418.67 | 424.45 |
| Fresh multitask | 418.32 | 419.80 |
| Replay policy only | 421.23 | 417.60 |
| Replay multitask | 423.24 | 427.72 |

At the standard 120-update budget, fresh policy-only and fresh multitask
performed similarly. Replay arms gave up 2.56 and 4.92 mbb/hand relative
to the corresponding fresh arms. Holding the target for 480 steps reversed
the replay effect for policy-only fitting. No one-step arm establishes
sustained convergence. The three exact action-probability blends all
raised Ivey at epochs 40, 45 and 220, so shrinking these particular
direct updates did not restore an improvement.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python training/audit_mmd_target.py "$RUN" --target-scan --epochs $(seq 0 10 220) --output "$OUT/mmd-target-scan.csv"
python training/audit_mmd_target.py "$RUN" --output "$OUT/mmd-target-fits.csv"
```

Use the trusted baseline archive with the epoch models, resume state and
Nash reference. [Target scan](../results/leduc-plateau/mmd-target-scan.csv)
· [Matched fits](../results/leduc-plateau/mmd-target-fits.csv)

## Magnet ablation

Across 14 selected checkpoints, replacing the scheduled magnet with the
current network, shrinking its coefficient from 0.1 to 0.025, and setting
it to zero each preserved the direction of the exact Ivey change. At
epoch 220 the starting policy scored 429.88, the usual target 435.46,
and the target without regularization 435.59. This leaves the local
unregularized improvement direction as a contributor to the observed
regressions. [Magnet scan](../results/leduc-plateau/mmd-magnet-scan.csv)

Two separate forks of the saved epoch-220 state ran through epoch 228.
One used constant tau 0.1. The other used
`0.1 * 2 ** (-(epoch - 220) / 3)` during those updates. The first update
produced identical scores in both arms. The constant and annealed arms
ended at 418.15 and 418.06 mbb/hand respectively. Their best sampled
scores were 418.15 and 416.89. This one-seed, eight-update test isolates
regularization strength under the baseline recipe.
[Matched continuation](../results/leduc-plateau/mmd-magnet-fork.csv)

Reproduce the scan with `--magnet-scan --epochs 39 40 41 44 45 49 60 90
129 179 214 218 219 220`. For the annealed fork, copy the run archive,
add `tau_half_life=3.0` and `tau_anneal_start=220` to the copied trusted
resume state's configuration and run `training/neural_wide.py --resume
--epochs 228 --tau-half-life 3 --tau-anneal-start 220 --output <fork>`.
The constant arm needs only the original resume configuration and its
own run directory.

## Reference training protocols

The first stage of Negamix is a Leduc adaptation of DeepNash's learned
policy with no decision-time lookahead. The later stage adds Ataraxos-style
decision-time refinement and keeps the baseline available for comparison.

- **DeepNash.** R-NaD adds a policy-dependent, zero-sum log-ratio term to
  the trajectory rewards. A fixed coefficient (0.2 in the published
  configuration) acts against a reference refreshed from the slow target
  network at outer iteration boundaries. The reward transform blends
  between consecutive references during the first half of the new
  interval. Full-trajectory V-trace estimates feed a scalar critic
  regression loss and a NeuRD advantage-weighted logit update. The shared
  residual U-Net has one scalar value head and three policy heads for
  deployment, piece selection, and piece displacement. The published
  competition agent also includes a separate two-step tactical value
  filter. Negamix's first-stage no-lookahead objective uses the learned
  policy as the reference design.
  [DeepNash paper and supplement](https://arxiv.org/pdf/2206.15378)

- **Ataraxos.** Each move network predicts a policy and a categorical
  win/loss/draw value. Training uses a clipped importance-ratio objective
  with two reverse KL terms, one to the collection policy and one to a
  fixed rule-based policy that picks a movable piece uniformly and then
  a legal move for it uniformly. The authors' preprint lists a move magnet
  coefficient of `0.05 / t**0.3`, collection-policy KL coefficient
  0.1, and move Adam learning rate `clip(0.5 / t**1.1, 5e-6, 1e-4)`
  for training iteration `t`. Set-up training uses conditional entropy
  regularization with temperature `0.1 / t**0.3`. A separately trained
  belief model samples hidden states at inference, where rollouts supply
  values for a local tabular MMD update.
  [Ataraxos Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13626944/#Sec9)
  · [Ataraxos preprint, appendix D](https://arxiv.org/html/2511.07312v1#A4)
