# Negamix G0–S0 calibration

The controller records G0, G1, A–E and S0 separately. `leduc` resolves to LP3. The ladder includes LP3 and LP13 as its two fixed-limit Leduc games. This work uses the Boost Software License 1.0.

## Reproduce

From a repository checkout with the archived teachers available and the existing Python training dependencies installed:

```sh
python training/calibrate.py --game all --through S0 --target-milli 1 --seeds 0 42 \
  --evidence results/calibration/evidence --teacher-root . --output work/calibration --plan
python training/calibrate.py --game lp13 --through A --target-milli 1 --seeds 0 42 \
  --evidence results/calibration/evidence --teacher-root . --warm-root work/calibration-warm \
  --output work/calibration --resume --max-fits 64 --max-models 1
python training/report_calibration.py work/calibration work/calibration-report
python -m unittest discover -s training -p 'test_calibration_state.py'
```

See `python training/calibration_audit.py --help` for the source refs needed to reconstruct the evidence catalog. `calibration_warm.py` extracts compatible endpoints from the #104 capacity study. `calibration_legacy.py` independently checks and imports LP3's archived Phase A run. It verifies the frozen teacher arrays, the model recipe, the 32 reported fits, the restored Adam clock and all deployment scores at the endpoint.

## Gates and resource allocation

- G0 verifies game adapters, independent reach/posterior calculations and procedural/materialized differential evidence. Mia uses its local signalling-game DAG and native occupation-update parity.
- G1 requires an independently checked equilibrium and a sub-milli tabular teacher. The references preserve both current and realization-average optimizer measurements where available. Mia uses the autonomous whole-DAG best-response interval. Its pinned local gaps and #96 historical rules remain separate. LP13 has CFR+ and PDCFR+ measurements in this increment.
- A–E require 32 consecutive evaluated fits per seed, with the maximum strict below the gate in every applicable context. All three contexts apply to BPV. Explicit PV certifies the own-strategy Bayesian deployment path. Checkpointing retains persistent Adam, the strategic clock, teacher state and proposal state. Each stage ID binds its configuration, implementation hashes, threshold and preceding certificate.
- The controller checks geometrically increasing fit caps within the requested budget. If a candidate misses the target but still improves, it retains the lane for more work at fixed capacity. At a detected stall it preserves the measured trajectory. In moving phases it diagnoses the actual frozen teacher under the stalled phase's target and input conventions before any retry. Hidden-width trials are bounded by `--max-models`. `--width ACC HIDDEN` allows an explicit independent accumulator trial. Broad architecture and optimizer sweeps remain outside this run.
- A fit is 128 playing Adam steps in this recipe. The certificate checks the local fit sequence and the cumulative Adam clock. Each seed may reach its window at a different fit. A checkpoint bookkeeping defect in the first run used the cumulative fit number in place of the local fit number on some diagnostic endpoints. The archived revalidation reconstructs those local indices from consecutive Adam steps and independently verifies the windows while preserving the original weights and optimizer states.
- Poker uses mBB/hand. Toy games and LD6 report milli-native payoff units. Mia converts internal cash to mBB/hand by multiplying by 2,000. Its ordinary and Mia stakes remain 0.5 and 1 cash units.
- Matched neural B/BH runs require a native safeguarded teacher adapter compatible with the phase recurrence. #94 learned accounts stay in shadow. G0/G1 certification and optimizer reference curves remain usable while this adapter is pending.

Incomplete runs are bounded by `--max-fits` additional fits per invocation. Resume from the same output directory to reuse their exact states. `--plan` verifies the stored evidence and emits the dashboard without training. `report_calibration.py` exports the fit record and summarizes CPU observations for the selected lineage. Its CPU measurements are PyTorch single-state forward timings. They are reported separately from native incremental timing. The tested width is an upper bound on the smallest trainable network until smaller candidates have been compared at sustained horizons.

## Native S8 handoff

The calibration controller leaves the frozen SoG implementation and Claude Code's engine branches intact. Matrix games have a validated degenerate S0 once A–E pass. Other games require the existing native growing-tree integration. The current checked revision has no verified calibration adapter.

The `--s0-driver` hook invokes a Python adapter with PLAN and RESULT JSON filenames. PLAN provides the exact frozen checkpoints and lineage, engine revision, seeds, threshold and window. RESULT binds the plan hash and that engine revision, identifies `native-c++` and explicit beliefs, identifies RM+ or PDCFR+, and records maximum absolute differences for policy, value and incremental accumulators. The gate requires at most 1e-8 for each comparison. RESULT supplies a finite move budget and a contiguous exact-deployed trajectory on both seeds, with measured search and memory counters. See `search_stage` for the exact keys. Per-command orchestration, native export, optimizer/expansion accounting and performance claims remain blocked until the adapter has end-to-end evidence. The report's native Pareto set is empty while these gates are open.

## Add a game

Register the canonical name in `calibration_state.py` and provide an existing training adapter or implement a compatible one. Add deterministic game descriptors and independent validation in `calibration_audit.py`, pin the G1 teacher and verify its unrestricted best response, then set the smallest plausible neural recipe. Document any strategically degenerate head or deployment context and ensure that the phase evaluator supplies every required score. Add an engine adapter only after A–E certification. Preserve payoff units and information-set identifiers when crossing adapters. Rerun dependent validation when any semantic implementation input changes.

## Archived resumable snapshot

Copy the per-game archives from `results/calibration/report/primary` into a local work directory and extract them into the same output root before running `--plan` or `--resume`. Each archive contains one selected lane, its latest optimizer-bearing state at each measured rung, per-fit traces, the 32-fit windows and the corresponding certificates or failed-gate records. Preserve each archive's relative paths. `matrix.json` and `matrix.md` describe the archived snapshot. `convergence.csv` retains context-specific scores behind the logarithmic plot. The CPU cost summary is `pareto.json`.

Mia's additional frozen-teacher probe resumes Adam and minibatch RNG from the #101 exact-range PV endpoints at step 2,048. It leaves the original learning-rate decay clock in place, holds W64, public features, teacher and losses fixed, and adds 512 steps per seed. The teacher is the G2 autonomous BH profile. The saved probe states and trace are separate from neural stage certificates.
