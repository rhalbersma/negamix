# Mia Phase A value-head investigation

The principal frozen teacher is the bottom-up BH realization average from G2, with independently evaluated exploitability of 0.000770489 mBB/hand. The LP teacher stays as a separate frozen control. The original internal cash utilities are unchanged. Reported values use 1 BB = 0.5 internal cash units. All exploitability numbers are mBB/hand.

## Target and loss audit

For each public observation the value head predicts the roller's 21 conditional policy values and the receiver's value when defined. After a fresh throw, the known dice distribution integrates the roller outputs into the entry value. On acceptance the current roller receives the negative value of the next roller, keyed by claim and throws used. The supervised target is the frozen profile's on-policy continuation, in internal cash units. The exact search arm uses the LP entry values. The optimizer and verifier compute action advantages and best-response values independently.

The 1,446 public feature rows split into 123 roller observations and 1,323 claim observations. The teacher has 31,812 valid typed value targets in the range [−1, 1] cash units. The existing 96+96 stratified sampling gives first-throw roller types about 23.7% of the expected valid typed targets per batch. First throws have only 61 public layouts. The value loss is mean Huber with delta 1 cash unit, after masking, without scaling by parent reach. Belief and policy each contribute a separately normalized KL with weight one. Thus equal loss weights do not guarantee equal gradient magnitudes. Features are shared tokens for turn coordinates, claim and perspective, plus the exact belief override. No entry-key lookup is present in the NNUE.

On eight stratified batches per seed, the initial median public-trunk gradient norms were 0.00508 for value, 0.01059 for policy and 0.03023 for belief. At the final archived joint checkpoint, median value/policy gradient cosine was −0.319 in the public trunk and −0.351 in the subsequent strategic layer. These measurements establish competition in the observed batches. The value-only fit checks how much error remains when the shared representation adapts to value targets alone.

## Exact boundaries and optimizer residual

The existing whole-policy refinement runs independent local BH solves over the 61 turn-entry games. A budget of 256 local rounds means 15,616 updates across the DAG. Every budget starts from the same behavioral blueprint with fresh regret and averaging state. The independent best-response evaluator recomputes unilateral continuations over the original game. This is corrected complete-policy deployment, while direct neural deployment uses zero updates. The starting autonomous tabular average is already stronger than any corrected arm in this sweep.

| Exact-boundary start | 128 | 256 | 512 | 1,024 |
| --- | ---: | ---: | ---: | ---: |
| Autonomous tabular | 3.359 | 0.725 | 0.200 | 0.0222 |
| Neural seed 0 | 3.671 | 0.864 | 0.100 | 0.0280 |
| Neural seed 42 | 3.253 | 0.571 | 0.192 | 0.0268 |

256 is the first tested budget below 1 on every start. The earlier finite-horizon degradation of the tabular blueprint remains visible. The exact-boundary results describe optimizer residual against this finite benchmark and do not provide an anytime safety guarantee.

## Matched isolation

The principal A/B changes only the loss. Both runs use the same FP64 W64 network with 141,040 parameters, the same seeded initialization at seeds 0 and 42, stratification, and the same 2,048-step Adam schedule. Value-only updates the value head and upstream trunk. Its unsupervised policy and belief outputs are recorded for completeness. The search ablation keeps the archived trained joint policy fixed and swaps only the continuation model.

With joint training, the mean/max entry-value errors were 67.95/274.05 and 116.79/372.66 mBB. Value-only reduced them to 1.40/7.15 and 1.17/8.27 mBB. Typed value RMSE under teacher beliefs fell from 139.38 and 155.67 to 16.57 and 18.99 mBB. Fixed W64 capacity can therefore represent materially better typed and entry values on this data. This motivated controlled loss reweighting and a scalar-readout test before any optimizer or width sweep.

| Boundary with the frozen neural starting policy | 256, seeds 0 / 42 | 512, seeds 0 / 42 | 1,024, seeds 0 / 42 |
| --- | ---: | ---: | ---: |
| Exact LP | 0.864 / 0.571 | 0.100 / 0.192 | 0.028 / 0.027 |
| Original joint NNUE | 50.501 / 63.174 | 52.156 / 68.780 | 53.259 / 70.491 |
| Value-only NNUE | 1.306 / 1.156 | 0.891 / 0.950 | 1.058 / 0.875 |

Budgets and initialization are matched. The separate value model adds an offline forward pass to prepare the entry vector. Optimizer wall times in the traces cover whole-policy refinement. Best-response scoring is measured separately. Wall times describe whole-policy experiments on the shared research host.

## Structured controls

An exact continuation vector has zero entry error by construction. A separately trainable 61-parameter table fitted in full batches is a numerical control. It achieved 0.298 mBB mean error and 13.59 mBB maximum at the matched 2,048 Adam steps. Its entry-specific parameters make it a fixed-data optimization control. In addition, a direct scalar least-squares readout on the frozen strategic features tests the representation independently of the Adam dynamics. The joint feature ranks at the entry rows were 31 and 23 out of 61. The best-fit scalar means remained 33.42 and 34.16 mBB. Value-only feature ranks were 52 and 45, with in-sample scalar means of 0.125 and 0.225 mBB. Leaving out one entry at a time raised those means to 48.12 and 8.23 mBB. Fitting the known 61 layouts alone is weak evidence of generalization to unseen layouts.

[Raw traces](../results/mia-phase-a-value/) · [Frozen-teacher audit](mia-frozen-teacher-audit.md)

## Reproduction

Run from the repository root with the archived autonomous teacher and frozen neural checkpoints.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=results/mia-autonomous/bottom-up-bh.npz
frozen=(results/mia-autonomous/autonomous-mia-{0,42}-2048.pt)
out=/tmp/mia-phase-a
python training/mia_value_phase_a.py --profile "$p" --save "$out"
python training/mia_value_phase_a.py --profile "$p" --steps 8192 --save "$out"
python training/mia_value_phase_a.py --profile "$p" --objective joint --value-weight 4 --save "$out"
python training/mia_value_phase_a.py --profile "$p" --objective scalar --save "$out"
python training/mia_value_phase_a.py --profile "$p" --objective consistent --save "$out"
python training/mia_value_gradients.py "$p" "${frozen[@]}"
python training/mia_entry_readout.py "$p" "${frozen[@]}" "$out"/autonomous-value-64-{0,42}-2048.pt
python training/mia_nnue_components.py --exact-only --rounds 0 128 256 512 1024 \
    --certify 256 1024 --profile "$p" -- "${frozen[@]}"
python training/mia_nnue_components.py --learned-only --rounds 128 256 512 1024 \
    --certify 512 --profile "$p" --value-checkpoints "$out"/autonomous-value-64-{0,42}-2048.pt \
    -- "${frozen[@]}"
python training/mia_nnue_components.py --policy neural --learned-only --scalar-boundary \
    --rounds 128 256 512 --certify 256 --profile "$p" \
    --value-checkpoints "$out"/autonomous-scalar-64-{0,42}-2048.pt -- "${frozen[@]}"
```

Append any of the archived checkpoint paths to the component runner as value checkpoints to reproduce the weighted-joint and consistency controls. The positional checkpoints keep the policy source fixed. Float runs evaluate both exact game best responses using binary64. The certification runs normalize the stored binary64 policy rows and evaluate best responses rationally. Both neural starts and the tabular start crossed 1 mBB/hand at 256 exact-boundary rounds under rational evaluation. The independent typed value head crossed on both neural starts at 512, and the independent scalar readout crossed at 256.

## Optimization and joint restoration

The 8,192-step control retains W64, stratification and the Adam schedule shape. Its anneal is stretched across the longer horizon. Direct scalar training supervises only the 61 first throws. The consistency arm retains the three original objectives and adds unit-weight scalar Huber supervision and half-squared agreement between the scalar and dice-weighted typed predictions.

All entry errors and typed RMSE are in mBB. Entry error is measured under teacher beliefs. The scalar column is available for variants with a scalar output. Times exclude evaluation and are observed wall seconds on a shared host.

| Variant | Steps | Seed | Params | Mean/max entry | Scalar mean/max | Typed RMSE | Train s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original joint | 2,048 | 0 | 141,040 | 67.95 / 274.05 | — | 139.3850 | 28.95 |
| Original joint | 2,048 | 42 | 141,040 | 116.79 / 372.66 | — | 155.6706 | 31.99 |
| LP control, joint | 2,048 | 0 | 141,040 | 177.63 / 633.09 | — | 214.9360 | 29.13 |
| LP control, joint | 2,048 | 42 | 141,040 | 212.56 / 897.21 | — | 228.4746 | 28.80 |
| Typed value only | 2,048 | 0 | 141,040 | 1.4006 / 7.1473 | — | 16.5740 | 19.26 |
| Typed value only | 2,048 | 42 | 141,040 | 1.1723 / 8.2735 | — | 18.9944 | 23.24 |
| Typed value only | 8,192 | 0 | 141,040 | 1.5948 / 5.7429 | — | 3.6196 | 201.85 |
| Typed value only | 8,192 | 42 | 141,040 | 1.4363 / 3.4642 | — | 3.7620 | 214.51 |
| Scalar only | 2,048 | 0 | 141,105 | 418.04 / 1839.5 | 5.0081e-05 / 0.00029893 | 847.5795 | 51.55 |
| Scalar only | 2,048 | 42 | 141,105 | 421.51 / 1807.8 | 0.00062041 / 0.0044738 | 846.0951 | 58.14 |
| Joint, value ×4 | 2,048 | 0 | 141,040 | 39.839 / 166.07 | — | 91.4733 | 71.26 |
| Joint, value ×4 | 2,048 | 42 | 141,040 | 28.62 / 127.45 | — | 91.4678 | 65.58 |
| Joint, scalar consistency | 2,048 | 0 | 141,105 | 41.542 / 157.91 | 30.726 / 130.58 | 137.3842 | 86.72 |
| Joint, scalar consistency | 2,048 | 42 | 141,105 | 44.902 / 157.56 | 40.029 / 118.19 | 158.9823 | 93.07 |

## Direct deployment

Results are ordered teacher-conditioned, own-strategy and learned-belief. TV, KL and belief TV in this table use teacher conditioning. The traces contain all metrics in all three contexts. The value-only arms leave their policy and belief heads unsupervised.

| Variant | Steps | Seed | Exploitability in the three contexts (mBB/hand) | Policy TV | Policy KL | Belief TV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original joint | 2,048 | 0 | 50.778 / 45.564 / 47.495 | 0.02799 | 0.01507 | 0.04411 |
| Original joint | 2,048 | 42 | 47.440 / 45.544 / 47.053 | 0.03915 | 0.02515 | 0.04769 |
| LP control, joint | 2,048 | 0 | 72.455 / 76.467 / 75.634 | 0.18040 | 0.31592 | 0.21159 |
| LP control, joint | 2,048 | 42 | 105.632 / 103.406 / 100.470 | 0.18510 | 0.32362 | 0.21015 |
| Typed value only | 2,048 | 0 | 987.913 / 984.800 / 985.399 | 0.55969 | 1.19306 | 0.62501 |
| Typed value only | 2,048 | 42 | 972.900 / 971.366 / 971.519 | 0.55532 | 1.17174 | 0.62943 |
| Typed value only | 8,192 | 0 | 989.998 / 987.691 / 988.130 | 0.55886 | 1.18983 | 0.62470 |
| Typed value only | 8,192 | 42 | 976.648 / 975.510 / 975.657 | 0.55539 | 1.17213 | 0.62924 |
| Scalar only | 2,048 | 0 | 976.545 / 976.365 / 976.431 | 0.55606 | 1.17831 | 0.62195 |
| Scalar only | 2,048 | 42 | 980.661 / 980.409 / 980.350 | 0.55395 | 1.16833 | 0.62829 |
| Joint, value ×4 | 2,048 | 0 | 49.777 / 51.011 / 46.820 | 0.02420 | 0.01100 | 0.05031 |
| Joint, value ×4 | 2,048 | 42 | 42.743 / 44.737 / 41.353 | 0.02293 | 0.01009 | 0.04278 |
| Joint, scalar consistency | 2,048 | 0 | 56.511 / 62.158 / 56.254 | 0.02587 | 0.01310 | 0.04489 |
| Joint, scalar consistency | 2,048 | 42 | 48.102 / 51.124 / 46.240 | 0.03289 | 0.01869 | 0.04652 |

## Follow-up search controls

The search policy source stays the original trained NNUE under own-strategy beliefs. The variants below change its continuation vector. Each number is original-game exploitability in mBB/hand.

| Boundary | 256 rounds, seeds 0 / 42 | 512 rounds, seeds 0 / 42 |
| --- | ---: | ---: |
| Independent scalar | 0.707 / 0.460 | 0.084 / 0.231 |
| 8,192-step typed value only | 0.989 / 1.067 | 0.737 / 0.518 |
| Joint, value ×4 | 37.208 / 34.800 | 37.291 / 34.607 |
| Joint consistency, integrated typed | 37.006 / 19.602 | 36.636 / 19.982 |
| Joint consistency, scalar | 31.005 / 26.180 | 29.919 / 27.333 |

## Phase A decision

Value-only training establishes substantially better continuation predictions at the original width. More typed fitting reduced typed RMSE by roughly fivefold while leaving the mean entry error in the same range. Direct scalar supervision then fit the fixed entries very closely and recovered the exact-boundary search regime at the measured budgets. The scalar consistency objective and fourfold value weight improved some boundary measurements under joint training, with substantial residual error in both. The measured gradients, joint-feature rank and fixed-weight controls implicate competition for the shared representation. Wider networks and a larger optimization sweep remain separate questions.

The best learned-belief direct policies in the matched joint controls scored 46.820 and 41.353 mBB/hand. The 1 mBB/hand direct-deployment acceptance gate remains open. Phase B and Phase E remain paused. GT1 follows the Mia baseline.
