# NNUE objective study data

[Study protocol, paper audit and findings](../../docs/nnue-sog-loss-matrix.md).

- `matrix.jsonl.gz` has the full 840-cell early Phase A–E screen. `scores.csv` is a compact numerical view.
- `phase-a-formulation-ablation.jsonl.gz` and its CSV give the separate four-fit reduction × value-target control.
- There is one semilog plot per formulation and deployment context, plus the four-way Phase A plot. Solid lines are seed 0. Dashed lines are seed 42.
- `offpath-leduc.jsonl` includes all 24 Leduc Phase E checkpoints. `offpath-ld6.jsonl` contains the selected equal and PV controls.
- `pilot/` contains the separate uniform-tremble 32-fit Leduc Phase A pilot. Its normalization and horizon differ from the main matrix.
- `checkpoints/` contains lossless deduplicated archives of the full neural and strategic state. Each checkpoint preserves both Adam states used by the playing-network sparse recipe, the proposal optimizer where applicable, the regret and average state, and the iteration clocks.
- `manifest.json` pins the input teachers and software versions. `tests.txt` and `resume-test.txt` capture the regression and bitwise restore checks.

Given a pack file, restore it into a run directory with `python training/pack_nnue_checkpoints.py restore RUN_DIR PACK.zip`. Use `--phase E` to extract just the final phase. The large files can also be fetched individually using a blob-filtered Git checkout.

Native values in machine-readable files are half-NashConv in the game adapter's original payoff units. Graphs multiply by 1,000. In Leduc this is mBB/hand. The typed-value and CFV errors use the respective game's normalized training units.
