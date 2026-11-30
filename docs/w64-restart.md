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
