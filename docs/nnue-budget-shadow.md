<!-- SPDX-License-Identifier: BSL-1.0 -->
# N3: NNUE improvement-account replay

The observer replays the NNUE self-play proposal rule from saved checkpoints without optimizing weights. Each B or BH arm gets an independent copy of the four strategic arrays and starts a fresh shadow account at the checkpoint clock. In Phase E, the frozen learned-belief policy replaces the current proposal every 17 rounds, as in the training loop. Between overrides the native exact guard determines the branch. Separate no-override controls retain the original optimizer iterate. These are frozen replay windows, without Adam fits or changes to the archived teachers. The LD6 D-factors checkpoints participate as a transfer check with and without Phase-E-style overrides.

The two value forecasts use the same frozen network and either exact profile ranges or learned ranges. Both substitute the seat-0 conditional value at the first public decision after each tested action. Terminal payoffs, intervening chance, and the opponent-reach weights remain exact. The value in each case describes the old profile, which is the one needed for the action-value comparison. A test substitutes true conditional values and recovers exact counterfactual action values in KP3, KP13 and Leduc. The matrix games use exact leaf utilities because their value encoding lacks a suitable opponent-turn type channel.

The estimator centers its forecast against the **played** policy. It multiplies each row by the candidate's actual own realization weights and tracks separate estimated accounts with the same fade. If the exact guard rejects the preferred proposal, the observer computes its score separately. Thus its false-safe and false-reject counts refer to the preferred proposal, while estimated account trajectories follow accepted exact updates. The independent utility-difference check recomputes full seat-0 payoff after only its update. The worst residual was (5.7\times10^{-16}).

## Phase E and LD6 transfer

Eight batches were replayed for each checkpoint and each guard. There are 16 override checkpoints and six no-override checkpoints, covering seeds 0 and 42 on the seven-game ladder. Leduc includes both the random-start and continuation Phase E checkpoints, plus Phase D no-override controls. The exact safeguard permitted the default candidate on all poker and LD6 windows. The matrix controls took eight isolated monotone corrections at the numerical zero boundary. The observed warm-state paths give no convergence guarantee.

| Override group | Evaluated seat-0 updates | One-step sign disagreements, exact / learned ranges | Worst account error, exact / learned ranges |
| --- | ---: | ---: | ---: |
| KP3 | 544 | 79 / 79 | 1.28e-5 / 1.28e-5 |
| KP13 | 544 | 0 / 0 | 1.24e-13 / 1.17e-13 |
| Leduc | 1,088 | 431 / 492 | 7.29e-4 / 4.25e-4 |
| LD6 | 544 | 221 / 220 | 3.65e-6 / 3.35e-8 |

Sign comparisons exclude deltas within (10^{-13}) of zero. Leduc's exact-range estimator would have rejected 80 accepted preferred proposals in the override windows. In the no-override controls, it would have rejected 591 Leduc and 245 LD6 preferred proposals. The learned-range estimator would have rejected 175 and 244 respectively in those controls. No observed preferred proposal was falsely classified safe at the (10^{-12}) threshold. Rejections in the observed paths provide limited coverage, so the absence of false-safe events does not validate estimated guarding.

At the end of the override windows, median current versus realization-average row TV to frozen, target-conditioned predictions was **0.00461 vs 0.00293** in Leduc and **0.0233 vs 0.00543** in LD6. Median deployed exploitability when conditioned on the current versus average target ranges was **0.00727 vs 0.00183** in Leduc and **0.00803 vs 0.00221** in LD6, in each game's native utility units. These comparisons change the target/range context of a frozen network. They establish the case for evaluating average-policy targets separately from Phase E current targets. They do not measure an independently trained average-target head. No retraining was needed to identify the estimator's sign and false-rejection errors.

The C4 follow-up distinguishes one-step sign errors from cumulative admission decisions, and attributes the weighted discrepancy to movement and private information states. [C4 handoff](c4-neural-budget-handoff.md)

## Reproduce

Build the native Python module as in the #91 report. Use the same one-thread settings. The non-LD6 weights and the rewind state come from #91's ancestry. The LD6 D-factors weights are pinned at `dd4f3db85222bbaeaae1a630bd28390a93d2b20f`. Each trace row has the checkpoint SHA-256.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/build/native-b-bh:$PWD/training"
src=results/negamix-nnue/q3
scratch=$(mktemp -d)
git fetch origin refs/heads/claude/ld6-nnue
for seed in 0 42; do
  git show "dd4f3db85222bbaeaae1a630bd28390a93d2b20f:results/ld6-nnue/D-factors/ld6-$seed/checkpoint.pt.gz" > "$scratch/ld6-$seed.pt.gz"
done
python training/nnue_shadow_budget.py "$src"/R-E-1024/*/checkpoint.pt.gz "$src"/E-cont/*/checkpoint.pt.gz \
  "$src"/E-t1e-4/*/checkpoint.pt.gz "$src"/E-cont-t1e-4/*/checkpoint.pt.gz "$scratch"/*.pt.gz
python training/nnue_shadow_budget.py --scaffold-only "$src"/D-equal-t1e-4/*/checkpoint.pt.gz \
  "$src"/E-t1e-4/*/checkpoint.pt.gz "$scratch"/*.pt.gz
python training/report_nnue_budget_errors.py results/nnue-budget-shadow/shadow.jsonl.gz results/nnue-budget-shadow/scaffold.jsonl.gz
python research/pdcfr_audit/phaseC/reuse_controls.py
python -m unittest -v training/test_native_prediction_budget.py training/test_cpp_backend.py training/test_nnue_shadow_budget.py
```

[Phase-E-style override traces](../results/nnue-budget-shadow/shadow.jsonl.gz) · [No-override controls](../results/nnue-budget-shadow/scaffold.jsonl.gz) · [Clock, precision and rollback audit](native-budget-audit.md)
