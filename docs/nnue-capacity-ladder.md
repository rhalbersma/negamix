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

## Frozen LP3 historical control

The archived #66 quantal-log Phase A configuration uses the W64 network, the first-micro tabular teacher and equal BPV. At 512 fits it reaches exact own-strategy Bayesian exploitability of 0.266 and 0.286 mBB/hand (seeds 0 and 42). The learned-range scores are 0.271 and 0.291 mBB/hand. The fresh W64 32-fit points are 63.43 and 59.93 mBB/hand. This comparison shows why the short horizon is insufficient to identify a representation ceiling on LP3.

The historical autonomous quantal Leduc run started Phase E from random weights and measured a sustained tail after 1,024 fits. Its own-range rolling worst-32 scores were 0.25 and 0.21 mBB/hand. The new gated path has different initialization and succession of teachers, so those historical figures set a scale and remain separate benchmark data.

[Historical quantal-log benchmarks](quantal-logspace.md).

For a stalled moving phase, add `--warm-replay` to a frozen replay to continue from its exact network and Adam moments. A cold replay at a different width uses the same archived target and its original range-input convention. The report's search candidate frontiers score explicit-range networks on policy, conditional value, CFV, parameters and CPU time. The learned-range frontier additionally requires supervised beliefs and includes posterior TV.

The workspace initially hit its storage limit during LP13. The two W64 runs resumed from the last successfully written checkpoints. The unfinished writes were discarded. Lossless trajectory packing verifies each Torch archive member by SHA-256 and retains exact optimizer bytes.

## CPU-first selection

Training work is a separate axis. Selection should use the smallest checkpoint family that clears the strategic gate and has adequate boundary accuracy on the intended search workload. The 128/32 pair receives a longer Phase A budget. The 128/64 and 256/32 controls vary one dimension at a time around the small and baseline widths.

On LP13, 256/64 uses 292,162 parameters and 57,664 dense multiply-accumulates per public-state forward. The 512/128 control uses 657,922 parameters and 189,056 dense multiply-accumulates. In direct own-strategy Bayesian evaluation, 256/64 reaches 324/293 mBB/hand at 32 fits and 174/158 at 64 fits. At 32 fits, 512/128 reaches 87.8/70.4. The gain establishes a short-horizon width effect, with both architectures still above the Phase A gate. These dense counts exclude sparse accumulator updates and range processing.

The dedicated CPU benchmark uses warm, one-thread exact-range forwards and records thread CPU time separately from wall time. Python/PyTorch dispatch and full accumulator reads are included. A separate native S8 benchmark is needed to price incremental inference and controller integration on the deployed path.

At 128 fits, LP13 128/32 reaches 294.0/294.3 mBB/hand, approximately the accuracy of 256/64 at 32 fits. The smaller model uses 136,930 parameters and 19,616 dense MACs, 47% and 34% of the baseline respectively. Its slower learning is a reasonable trade if it eventually passes the quality gate. At the observed horizon both seeds retain substantial regret, which leaves that question open.
