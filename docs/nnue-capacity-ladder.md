# Sustained NNUE calibration

This work stacks on the LP13 numerical reference and keeps #102 frozen. The task compares legacy equal BPV, legacy high-policy BPV, summed policy KL with conditional values, summed KL with CFV supervision, and exact-range SoG PV. Game-specific options include the RPS* policy control and LD6's additional high-policy and unsupervised-PV controls. The learner uses persistent FP64 Adam with the existing sparse refinement schedule and quantal log-domain targets.

The runner varies the accumulator and hidden widths independently, while preserving the game-specific input representation. It reports per-context exploitability, typed and absolute CFV error, head gradients, peak process RSS, and a single-public-state CPU PyTorch forward time. The inference timing measures library-native CPU operations on the frozen model with exact range input. It measures a different workload from incremental inference in the native S8 engine.

Each moving phase uses the established 17-round batch and original target and proposal conventions. The practical gate uses four consecutive measured endpoints at or below 0.001 in native payoff units, requiring exact own-strategy Bayesian performance and, where used for deployment, learned-belief performance. Passes are provisional at that short tail length. The runner archives failed checkpoints and metrics. The frozen replay option reconstructs the teacher from the failed checkpoint's strategic state and retains its exact/current target, range-input convention and perturbation. Use distinct output directories to compare a wider network with extra training work on the same target.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 0 42; do
    python training/nnue_capacity_ladder.py --root . --output work/capacity \
        --lp13 results/leduc-ranks/lp13/equilibrium.npz \
        --game pennies rps perturbed kuhn kuhn13 lp3 lp13 ld6 --seed "$seed" --fits 32
done
```

Set `--through E` for the gated run. Edit the budget by extending a stage that has no later descendant checkpoints, or run a separate experiment. Use `--freeze-from CHECKPOINT` with a single game and explicit loss arm to refit a problematic snapshot. Geometric checkpoints can be archived losslessly with `pack_capacity_checkpoints.py` and restored before resuming.
