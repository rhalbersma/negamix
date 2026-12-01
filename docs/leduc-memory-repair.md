# Leduc memory isolation and repair

Standard fixed-limit Leduc. Results use BB/hand, reported below in mBB/hand (1 mBB = 0.001 BB). All runs start with a Gaussian W64 FP64 network, parallel playing heads and K=17 exact predictive DCFR+ updates per strategic fit.

## Recurrent storage factorial

The four arms use seed 0, 2,176 exact rounds and 2,048 Adam steps with the baseline constant schedule. The current policy always comes from the network and seeds each batch. The deployed average always comes from the neural average head using its own preceding actions to form ranges. The stored average column normalizes the exact recurrent accumulator in arms that use one. The detached observer only audits the trajectory. Each arm generates its own neural trajectory because changing recurrent memory changes the fitted targets.

| Regret storage | Average storage | Current | Neural deployed average | Exact stored average | Detached average | Seconds |
|---|---|---:|---:|---:|---:|---:|
| Neural | Neural | 47.38 | 145.84 | — | 6.848 | 30.5 |
| Exact | Neural | 11.00 | 117.01 | — | 0.117 | 27.0 |
| Neural | Exact | 42.98 | 27.76 | 5.704 | 5.704 | 31.3 |
| Exact | Exact | 9.73 | 18.25 | 0.156 | 0.156 | 17.0 |

Exact regret storage brought the average of actual play below 1 mBB even while the neural policy head remained in the loop. Exact average storage reduced neural deployment error, including when exact regret storage was already present. In the exact/exact arm an exact 0.156 mBB average entered the last supervised projection and the deployed neural average still came out at 18.25 mBB. This gives a direct one-fit error floor under the 16-step recurrent budget. The baseline's corresponding last-fit target was already at 157.10 mBB because it inherited projected memory.

## Frozen-target fitting

Freeze the exact-regret arm's final realization numerator from its detached observer, its exact accumulated regret and its actual neural policy. The frozen average is 0.117 mBB. Each fit starts from the same pretrained weights and fresh Adam moments at 0.0003. The strategic clock, targets and sample weights stay fixed. For independent fitting, only the named head's objective has gradients, and the trainable condition includes the shared trunk. Joint fitting uses the baseline six objectives.

| Trunk and fit | Average at training ranges (mBB) | Average at target-average ranges (mBB) | Autoregressive deployed average (mBB) | Relative regret error at training ranges | Seconds |
|---|---:|---:|---:|---:|---:|
| Frozen, average only | 72.69 | 72.15 | 77.41 | 4.16% | 2.68 |
| Frozen, joint | 72.69 | 72.15 | 77.41 | 3.15% | 3.74 |
| Trainable, average only | 0.289 | 5.25 | 7.35 | 29.38% | 6.46 |
| Trainable, joint | 1.779 | 3.45 | 26.48 | 0.582% | 7.41 |
| Trainable, average only, both ranges in loss | 0.584 | 0.867 | 1.103 | 30.75% | 10.56 |

The table shows 2,048-step readouts. Training at both the frozen current-policy and target-average ranges produced an autoregressive average of **0.763 mBB** at step 1,024 and **1.103 mBB** at step 2,048. A fixed trunk plateau and joint-loss interference are visible even at training ranges. Range shift also materially affects deployment, particularly after the training-range fit becomes accurate. A trainable, independent regret fit reduced training-range relative regret error to **0.0199%**, from **3.15%** with the trunk frozen, while current exploitability rose from **11.00 to 41.74 mBB**. Improving one memory head can perturb the other strategic outputs through the shared trunk.

The recurrent context-only control ended at 298.96 mBB deployed average, compared with 145.84 mBB for the matched baseline. The stationary range improvement therefore does not account for the full recurrent failure.

## Targeted repairs

Independent optimization alternates one Adam step on strategy and playing auxiliary losses with one separate Adam step on the average objective. The shared trunk remains trainable; each optimizer has its own Adam moments. The average objective uses the current-policy and target-average ranges. The baseline W64 network and annealed learning rate are shared. We count each Adam step.

Residual-relative fitting additionally divides each memory row's squared root-coordinate error by a clipped squared scale of the exact change in that row. The same next-state unit is used for the previous and target coordinate values. The relative weight is clipped to [0.25, 16] before normalizing the mean. This gives stationary rows greater protection against projection loss and guards against division by a vanishing update.

The projection-frequency control keeps K=17 for policy and regret and fits the average every 34 exact rounds. Its numerator is exact only inside the two-leg batch. The process discards it at each completed projection and checkpoint. The next batch decodes both memories from network weights. The principal runs use this same storage rule and their detached observer never enters the fit.

### Results after 2,176 exact rounds

Each exploitability entry uses mBB/hand. The sustained column is the worst deployed average over the last 544 strategic rounds. Projection ratios are the median decoded error divided by the exact target change over that window. Optimizer work and the evaluator run on the same core and contribute to elapsed time. The runs shared the execution core, so fit-step counts and strategic traversals are the cleaner work measures.

| Arm and seed | Current | Deployed average | Detached average | Sustained deployed | Regret / average projection ratios | Adam steps | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Annealed joint, 0 | 29.59 | 79.20 | 4.03 | 84.38 | 1.96 / 1.92 | 16,384 | 68.0 |
| Annealed joint, 42 | 13.97 | 79.04 | 6.10 | 93.53 | 1.29 / 1.16 | 16,384 | 118.4 |
| Independent average, 0 | 27.58 | 22.63 | 6.85 | 35.19 | 1.31 / 0.90 | 32,768 | 133.4 |
| Independent average, 42 | 17.73 | 22.00 | 4.44 | 39.01 | 1.32 / 0.47 | 32,768 | 182.9 |
| Residual-relative, 0 | 90.97 | 93.48 | 19.31 | 93.48 | 1.01 / 1.74 | 32,768 | 183.2 |
| Average every 34 rounds, 0 | 20.15 | 50.47 | 4.95 | 64.81 | 1.86 / 1.92 | 24,576 | 116.3 |

The separate-average procedure reduces the deployed error on both seeds and improves its projection ratio at this horizon. It uses twice the Adam steps and adds target-average ranges to the loss, so the end-to-end comparison does not isolate a fixed-compute effect of optimizer separation. The detached averages and current policies remain far from the tabular reference. The two cheaper or residual-weighted arms missed the target by wider margins in the single-seed comparisons.

### Continuation to 4,352 exact rounds

Both independent-average runs resumed from their 2,176-round checkpoints, with the same model, optimizer states and schedule. The elapsed times include both legs. Exploitability is in mBB/hand.

| Seed | Current | Deployed average | Detached average | Sustained deployed | Regret / average projection ratios | Adam steps | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 36.67 | 110.94 | 6.196 | 110.94 | 1.37 / 2.49 | 65,536 | 274.7 |
| 42 | 13.78 | 33.32 | 3.467 | 37.93 | 1.41 / 0.79 | 65,536 | 335.0 |

The deployed average regressed on both seeds with additional training, even though the detached averages improved. This repair gave a short-horizon benefit and missed the sustained 1 mBB target. At the endpoint average projections still made errors of the same order as a strategic change. See the [deployed and detached trajectories](../results/gradient-selfplay-baseline/leduc-repairs.png).

## Reproduction

Run from the root with `PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Copy the frozen source checkpoint and its observer sidecar together.

```bash
out=/tmp/negamix-leduc-memory
for arm in none exact-regret exact-average exact-both; do
  python training/gradient_selfplay.py --game leduc --batch 17 --ablation "$arm" \
    --fits 128 --output "$out/$arm"
done
python training/leduc_stationary_memory.py "$out/exact-regret/checkpoint.pt.gz" "$out/stationary"
python training/leduc_stationary_memory.py "$out/exact-regret/checkpoint.pt.gz" \
  "$out/stationary-both-contexts" --both-contexts
base=(--game leduc --batch 17 --steps 128 --anneal .5 --cosine-fit)
for seed in 0 42; do
  python training/gradient_selfplay.py "${base[@]}" --seed "$seed" --fits 128 \
    --output "$out/annealed-$seed"
  python training/gradient_selfplay.py "${base[@]}" --seed "$seed" --fits 128 \
    --independent-average --average-both-contexts --output "$out/separate-$seed"
  cp -r "$out/separate-$seed" "$out/separate-long-$seed"
  python training/gradient_selfplay.py "${base[@]}" --seed "$seed" --fits 256 --resume \
    --independent-average --average-both-contexts --output "$out/separate-long-$seed"
done
python training/gradient_selfplay.py "${base[@]}" --fits 128 --independent-average \
  --average-both-contexts --residual-relative --output "$out/residual"
python training/gradient_selfplay.py "${base[@]}" --fits 64 --independent-average \
  --average-both-contexts --average-period 2 --output "$out/period2"
```

Regenerate the comparison plot with `python training/plot_gradient_selfplay.py results/gradient-selfplay-baseline leduc-repairs leduc-repairs.png`.

Claude is running the broader effort, annealing, width and root-codec comparisons on his self-play branch. This PR confines its follow-up to storage oracles, frozen-target range checks and head-specific repairs in the independent W64 trunk. [Claude's experiment configurations](https://github.com/rhalbersma/negamix/blob/2a0f16f3ce8c7cdc117c30b477c2eea61ac9b175/training/run_selfplay.py)
