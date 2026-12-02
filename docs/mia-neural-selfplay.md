# Mia LP-free neural self-play

## G2e pilot

These runs use the Phase B–E feedback and target definitions. Phase B has an independent continuing tabular teacher. C and D use a separate public-feature proposal fitted to the current iterate. The playing network fits the realization average in B–D, with exact input beliefs in B/C and learned inputs in D. E supplies the playing network's own learned-belief policy at the next batch boundary and fits the resulting current iterate. All phases retain exact local regret and averaging scaffolding. They share numerical continuation backups over the same reduced DAG. The value targets evaluate the selected policy snapshot bottom-up, using only policy-conditioned continuation payoffs. The LP makes no contribution to the moving teacher, strategic updates, target generation or deployment.

This early pilot uses 16 fits of 32 stratified Adam minibatches, with 17 local BH rounds per fit. It uses a simpler minibatch recipe than the reference full/sparse schedule. Interpret it as a recurrence and measurement check.

| Phase | Seed | Strategic current (mBB/hand) | Strategic average (mBB/hand) | Deployed learned-belief (mBB/hand) |
| --- | ---: | ---: | ---: | ---: |
| B | 0 | 36.086 | 0.648 | 294.48 |
| B | 42 | 36.086 | 0.648 | 279.73 |
| C | 0 | 28.241 | 30.151 | 419.08 |
| C | 42 | 27.642 | 29.904 | 511.99 |
| D | 0 | 28.241 | 30.151 | 445.96 |
| D | 42 | 27.642 | 29.904 | 531.66 |
| E | 0 | 22.001 | 19.561 | 499.49 |
| E | 42 | 26.654 | 26.159 | 536.72 |

Teacher-conditioned and own-strategy evaluations also remain weak. They are preserved alongside the learned context in the trace. The Phase B teacher still learns at this budget. Closed-loop feedback produces weak deployed policies and degrades the strategic average relative to B for both seeds. The synchronized fixed-game safeguard theorem does not cover fresh network proposals or moving local boundaries. This pilot leaves the autonomous neural baseline open.

[Reporting units](mia-cash-game.md#reporting-units) · [Raw trace in cash units](../results/mia-autonomous/phase-b-e-pilot.jsonl)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python training/mia_nnue_loop.py \
    --save /tmp/mia-nnue-loop > /tmp/mia-nnue-loop.jsonl
```
