# Fresh width-64 Leduc baseline

The prior width-64 experiment reported 739.36 mbb/hand at epoch 30. Its training state and league were unavailable, so this run starts from random initialization with seed 42. It uses the baseline in [the width ablation protocol](neural-width-ablation.md). Both players use a neural forward pass and Bayesian range tracking at decision time. The exact critic and sequence-form best response run offline.

The first CPU budget tranche is 220 epochs. Each epoch consumes 100,000 aggregate self-play hands. Exact Ivey is measured before any hands and at every subsequent 100,000-hand boundary. Training stops early only if that evaluation falls below 1 mbb/hand. AdamW is reset each epoch, and the baseline keeps five replay generations. The Nash reference is generated locally by HiGHS. Different valid equilibrium solutions can yield different head-to-head Nash loss without changing exact Ivey.

## Reproduction

Use Python 3.12 and the [recorded dependency versions](../results/w64-restart/requirements.txt). Obtain the CPU PyTorch build from its CPU wheel index. Run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python training/neural_wide.py --width 64 --seed 42 --epochs 220 --ivey-target 1 --output runs/w64-restart
python training/plot_neural_wide.py runs/w64-restart/results.json results/w64-restart/ivey.svg
```

After an interruption, give the first command the same output directory and add `--resume`. Put the run directory on persistent storage and use a single writer. The resume state stores the current model, magnet, replay and NumPy RNG. The initial state and every completed training epoch update the resume file atomically. Every evaluated model and its corresponding policy and exact Ivey opponents are archived by epoch. Keep the whole directory, including the Nash reference.

Assess plateaus using matched training windows and checkpoint forks. Keep the baseline running and hold the game, width, optimizer settings, seed, and hand budget fixed when evaluating any one-factor ablation.

## First plateau and step-size ablation

Exact Ivey reached 651.41 mbb/hand at epoch 39, then rose to 710.91 at epoch 60 while head-to-head loss against the Nash reference continued to fall. The offline mirror-descent target itself regressed on exact Ivey in this interval. The following diagnostic treats its per-history action probabilities as a fixed tabular strategy for exact evaluation.

| Epoch | Neural policy | One exact MMD target |
| ---: | ---: | ---: |
| 20 | 917.54 | 866.89 |
| 30 | 730.99 | 695.24 |
| 35 | 677.47 | 653.65 |
| 40 | 653.31 | 672.39 |
| 45 | 661.01 | 694.27 |

The fork copies the epoch-62 resume state and historical files. It changes only the MMD step size from 0.25 to 0.125 in the copied state's `config['eta']` and supplies `--eta .125 --epochs 82 --resume`. The copy retains the initial model, magnet, replay, and RNG. The 20-epoch comparison holds the hand and update budgets fixed. Matched initial randomness does not imply identical visitation or replay samples after the policies diverge.

A continuation test from epoch 26 reproduced the uninterrupted epoch-27 model tensors and exact Ivey realization arrays bit for bit on this CPU environment.

Both arms began at 757.47 mbb/hand. At epoch 82 the smaller step measured 833.53, versus 848.75 for the baseline. It reduced the regression in this window, but both arms ended above the common starting value. The original baseline continued. [Matched per-epoch measurements](../results/w64-eta125.csv)

As a separate offline diagnostic, uniform sequence-form averaging across epochs 31–70 measured 596.30 mbb/hand. Directly averaging the weights of those same checkpoints and evaluating one width-64 network measured 641.64. These are retrospective diagnostics from one seed. Neither was used to generate baseline self-play or replace the baseline checkpoint.

The draft PR publishes a milestone table every ten epochs, with all intermediate 100,000-hand evaluations and the corresponding logarithmic SVG. The local run directory contains the complete model and Ivey league archives.
