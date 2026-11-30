# Neural-only width ablation

## Protocol

8 BB capped Leduc, three ranks with two cards each, four bets per street. Both agents use one neural policy evaluation per decision, with Bayesian public range tracking; no lookahead at decision time. The exact frozen-policy offline critic supplies conditional values and magnetic mirror descent improvement targets. Nash and historical trunk/Ivey policies are evaluation only. The exhaustive evaluation is seat-averaged; Ivey is the exact best response to the induced policy (NashConv/2 expressed in milli-big-blinds per hand).

Each epoch uses 100,000 trunk self-play hands (aggregate multinomial public trajectory counts), five-generation replay, half visitation-weighted and half uniform public-history sampling, 120 minibatches of 1024, AdamW learning rate 0.0005, magnetic reference refresh every five epochs, eta=0.25, tau=0.1, seed=42. The training loss is scalar value MSE + 2 CFV MSE + 0.12 policy cross entropy + 0.1 belief cross entropy. Belief labels integrate over the compatible actual card deals and observed actions under the frozen self-play strategy. The belief head is auxiliary; play still uses Bayes under its internal policy model.

## Network

Shared 83→256 transformer for each of two perspectives, concatenate 512, then two clipped-ReLU hidden layers, 25 value/CFV/policy outputs plus 54 belief logits. Width 32: 41,583 parameters. Width 64: 63,631. Fresh random initial weights for both arms; no Nash imitation.

## Observed results

Losses in mbb/hand (lower is better). The 32-wide control has only been run through epoch 16. The 64-wide run is continued from its own checkpoint, not from the small model.

| Width | Epoch | Ivey | Nash | Belief KL (nats) |
|---|---:|---:|---:|---:|
| 32 | 0 | 1965.98 | 835.65 | — |
| 32 | 8 | 1278.82 | 729.86 | — |
| 32 | 16 | 1259.46 | 666.86 | 0.01158 |
| 64 | 0 | 1911.74 | 804.39 | — |
| 64 | 8 | 1174.20 | 684.11 | — |
| 64 | 16 | 1036.82 | 587.33 | 0.00901 |
| 64 | 25 | 827.72 | 455.98 | 0.00657 |
| 64 | 30 | 739.36 | 388.53 | 0.00522 |

At epoch 16, the 64-wide network has 17.7% lower exact Ivey exploitability; gradient training took 40.9 s versus 34.1 s. Single seed, preliminary. Neither 10 nor 1 mbb/h has been reached. No demonstrated positive test-time search scaling yet.

## Reproduce and continue

Python, NumPy, SciPy, PyTorch. From the repository root:

```sh
python -m pip install numpy scipy torch
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python training/neural_wide.py --width 32 --epochs 16 --output runs/w32
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python training/neural_wide.py --width 64 --epochs 16 --output runs/w64
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python training/neural_wide.py --width 64 --epochs 220 --output runs/w64 --resume
```

The trainer generates an exact Nash reference with the sequence-form LP if absent. The resume target is the absolute epoch, not an additional epoch count. Preserve results.json, resume.pt, and all league files. Do not load untrusted pickle checkpoints. Model-only checkpoints are insufficient to reproduce replay and optimizer trajectory. Training resets AdamW each epoch by design. Raw historical checkpoints are not included in this PR. The reported run uses aggregate sampling, not uncached per-hand wall-clock timing. Code was imported through the GitHub connector; no clean-checkout CI verification yet.

Next: continue the 64-wide baseline toward 10, then 1 mbb/h against exact Ivey. Only after neural-only convergence, compare a single Ataraxos-style update and adaptive negamix at matched test-time compute.
