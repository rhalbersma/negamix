# Four-quadrant convergence: completion with persistent Adam

This PR is based on Codex's `experiments/four-quadrant-convergence` (rhalbersma/negamix#62) at commit **1e1a7d5**. Codex's branches are unchanged. It concludes the policy-only reference: extensive endurance testing moves to the intended belief–value–policy architecture in a separate stacked PR.

## Result

- **The convergence matrix is complete on seeds 0 and 42.** The exact quadrants Q1 and Q2 pass all six games (Codex, #62). Both neural quadrants Q3 and Q4 pass all twelve cells with one common recipe: Codex's sparse 128-step fit with **persistent Adam moments**.
- **The recipe needs no game-specific budget.** Matching Pennies, RPS, RPS*, KP3 and KP13 hold 1 µ over 32 consecutive fits, with worst values of 2.6e-15 to 7.1e-7. Leduc holds 1 mBB/hand at 0.36 and 0.34 mBB.
- **Q3 and Q4 are bitwise identical on all twelve cells.** Fresh runs from identical initial states agree in the strategic arrays, both networks' weights, every Adam moment and step counter, and every trace field, including all evaluator outputs.
- **Endurance was concluded early by the change of priority, at about 10k rounds on six cells.** Leduc kept improving to 12.5 and 4.9 µBB/hand, past both stretch targets. KP3 and KP13 did **not** hold the sustained 1 µ gate: 3–14% of fits exceed it. There is no numerical instability.

Units are native payoff units in the smaller games and BB/hand in Leduc.

## Why repeated 128-step fits failed and one 512-step fit succeeded

Codex's 128-step recipe creates fresh Adam moments at the start of every fit and at the sparse-phase switch. Its smaller-game exact realization-average targets were already at 1e-8 to 5e-7. Its deployed networks sat at 6e-6 to 5e-5, with worst-row TV of 1e-5 to 2e-4. The frozen-target diagnostic (`training/quadrant_fit_diagnostic.py`, `fit-diagnostic.json`) loads the round-2,176 checkpoints, freezes each target, and compares fitting procedures:

| Game (seed 0) | Target | Deployed at start | 8 fresh 128-step fits | One 512-step fit | 8 persistent 128-step fits | 8 fresh 128-step fits, lr/10 |
| --- | --- | --- | --- | --- | --- | --- |
| MP | 2.3e-7 | 2.2e-5 | 2.5e-5 | 2.3e-7 | 2.4e-7 | 5.6e-6 |
| RPS | 1.1e-8 | 2.3e-5 | 2.0e-5 | 1.1e-8 | 1.1e-8 | 2.6e-6 |
| RPS* | 2.7e-7 | 4.9e-6 | 4.3e-6 | 2.7e-7 | 2.7e-7 | 5.9e-7 |
| KP3 | 1.9e-7 | 9.5e-6 | 3.6e-6 | 1.9e-7 | 1.9e-7 | 8.9e-7 |
| KP13 | 9.0e-9 | 1.1e-5 | 7.7e-6 | 4.9e-8 | 1.0e-7 | 5.8e-7 |
| Leduc | 9.9e-5 | 1.5e-4 | 1.5e-4 | 1.4e-4 | 1.2e-4 | 1.2e-4 |

Repeating the fresh 128-step fit on an unchanged target does not improve it, so the failure is not caused by the target moving. Its cause is Adam's scale-free first steps. A fresh Adam moves every parameter by about the learning rate, about 8.5e-5 at round 2,176, whatever the gradient. Starting from a network fitted to 1e-14 TV:

- four fresh steps raise the worst-row TV to 7e-6–2.6e-3;
- after 128 steps it is still 2e-6–1.1e-4.

Each fit therefore undoes its own precision. A single 512-step fit has enough cosine tail to recover. Carrying the moments across fits removes the kick at the same 128-step cost: the second-moment estimate already holds the gradient scale. Leduc is limited differently: no variant takes its worst-row TV much below 7e-4, but Leduc clears its gate regardless.

**Change to the common protocol.** `closed_loop_cfr.py --adam persistent` keeps the per-network full-phase and sparse-phase Adam objects across fits and stores their moments in every boundary checkpoint. The fresh default is bitwise unchanged (`test_persistent_fit.py`, which also checks that a resumed persistent run is bitwise identical).

## Convergence matrix (`results/four-quadrant-completion`)

Each cell gives the worst deployed exploitability over the final 32 fits, for seeds 0 / 42. ✓ marks a sustained pass.

| Game | Q1 / Q2 exact | Q3 = Q4 persistent 128 | First sustained pass (round) | Fresh 128 (control, #62) | Fresh 512 control, Q3 / Q4 |
| --- | --- | --- | --- | --- | --- |
| MP | pass at 0 | 3.4e-11 ✓ / 3.1e-10 ✓ | 850 / 935 | 2.6e-5 / 4.0e-5 | 1.2e-7 ✓ / 7.5e-9 ✓ (both) |
| RPS | pass at 0 | 2.6e-15 ✓ / 2.3e-12 ✓ | 629 / 714 | 2.3e-5 / 1.9e-5 | 4.8e-9 ✓ / 2.6e-8 ✓ (Q3); 4.8e-9 ✓ / 2.6e-8 ✓ (Q4) |
| RPS* | pass at 61 | 4.5e-11 ✓ / 9.5e-12 ✓ | 816 / 765 | 6.3e-6 / 6.9e-6 | 1.4e-7 ✓ / 9.3e-8 ✓ (both) |
| KP3 | pass at 70 | 7.5e-8 ✓ / 7.1e-7 ✓ | 1,666 / 1,292 | 5.0e-5 / 2.1e-5 | 1.0e-7 ✓ / 1.1e-7 ✓ (both) |
| KP13 | pass at 64 | 3.0e-8 ✓ / 1.1e-7 ✓ | 1,666 / 1,955 | 1.9e-5 / 3.7e-5 | **1.44e-6 ✗** / 3.9e-8 ✓ (Q3); **1.37e-6 ✗** / 1.1e-7 ✓ (Q4) |
| Leduc | pass at 10,837 | 0.36 ✓ / 0.34 ✓ mBB | 1,768 / 1,717 | 0.27 ✓ / 0.29 ✓ mBB (Q3); 0.26 ✓ / 0.32 ✓ (Q4) | not run (Leduc used 128) |

Both negative controls are preserved:

- The fresh 128-step recipe fails on every smaller game.
- The fresh 512-step budget fails KP13 seed 0 in both quadrants.

A larger budget alone is not a reliable fix. Persistent moments are.

## Q3–Q4 parity and the KP13 evaluator note

`training/quadrant_persistent_parity.py` (`persistent-parity.json`) compares the fresh persistent runs. All 12 cells are bitwise identical in every saved tensor: the four strategic arrays, both networks, and both Adam objects per network. The training-side trace fields also match. The evaluator outputs (current, deployed, proposal and average exploitability) agree on every row.

**Evaluator note, separate from any trajectory finding.** Codex's archived Q3 smaller-game runs (from #61) and fresh Q4 runs differ in the low bits of KP13 evaluator outputs from round 0, and in later trajectory once a resume point differs. #62 attributes this to the two best-response evaluators' product parenthesization and reduction order (below 2e-16) and to the older archive. With current code, fresh runs show no evaluator difference at all. The discrepancy does not affect any gate.

## Endurance (concluded early; `endurance-summary.json`, `endurance/`)

The persistent Q3 runs were continued from their gated checkpoints without intervention (`training/quadrant_endurance_resume.py`). The driver is resumable, with a checkpoint every 16 fits and milestone archives. Per fit it records:

- exploitability, fitting TV, strategic correction magnitude, saturation, non-finite counts and RSS;
- optimizer diagnostics: gradient norms, Adam update norms per phase, first- and second-moment norms, parameter displacement, and in policy space the intended correction, the achieved displacement and the residual.

The collector is attached only during fits. An instrumented continuation is bitwise identical to a plain one.

| Cell | Final round | Final deployed | Fits above gate | Final rolling 32-fit max | Non-finite | Peak RSS |
| --- | --- | --- | --- | --- | --- | --- |
| Leduc 0 | 9,673 | 12.5 µBB | 0 / 441 | 15.1 µBB | 0 | 0.53 GB |
| Leduc 42 | 9,571 | 4.9 µBB | 0 / 435 | 7.9 µBB | 0 | 0.53 GB |
| KP3 0 | 10,013 | 2.5e-7 | 63 / 461 | 2.3e-6 | 0 | 0.52 GB |
| KP3 42 | 10,013 | 3.5e-8 | 27 / 461 | 1.3e-6 | 0 | 0.52 GB |
| KP13 0 | 9,418 | 3.6e-8 | 14 / 426 | 2.2e-6 | 0 | 0.52 GB |
| KP13 42 | 9,877 | 2.4e-7 | 35 / 453 | 1.1e-6 | 0 | 0.52 GB |

MP, RPS and RPS* were queued behind these and had not started.

- **KP excursions are fitting, not strategy.** The exact strategic target keeps converging. During KP13 seed 42's excursions, the deployed network's residual TV (up to about 8e-6) exceeds the intended correction (about 1e-6). The network's fit is lagging behind a target that changes little, while the strategic correction stays small. Gradient and update norms stay small and finite.
- **Consistent with the lr schedule.** The learning rate keeps decaying as (1 + rounds/16)^-½, so this looks like a slowly accumulating fitting error, not instability. Under the brief, no moment resets or other optimizer changes were made.
- **Status of the 1 µ gate.** Long-horizon maintenance of 1 µ on the Kuhn games remains an open item for the playing architecture's endurance tests.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
W=/tmp/four-quadrant-completion          # charts and #62 inputs copied from results/four-quadrant-convergence
python training/quadrant_fit_diagnostic.py results/four-quadrant-convergence --names pennies-0 rps-0 perturbed-0 kuhn-0 kuhn13-0 leduc-0 --output $W/fit-diagnostic.json
for game in pennies rps perturbed kuhn kuhn13 leduc; do for seed in 0 42; do
  python training/closed_loop_cfr.py --game $game --seed $seed --mode sparse --steps 128 --fits 128 --adam persistent \
    --topology materialized --output $W/q3-persistent/$game-$seed
  python training/closed_loop_cfr.py --game $game --seed $seed --mode sparse --steps 128 --fits 128 --adam persistent \
    --topology procedural --chart $W/charts/$game.npz --output $W/q4-persistent/$game-$seed
done; done
python training/quadrant_persistent_parity.py $W/q3-persistent $W/q4-persistent --output $W/persistent-parity.json
bash training/run_quadrant_fit_budget.sh $W materialized rps perturbed kuhn kuhn13   # fresh-512 control (Codex)
python training/quadrant_endurance_resume.py $W/q3-persistent/leduc-0 $W/endurance/leduc-0 --game leduc --seed 0 --cap 100000
python -m unittest test_persistent_fit test_quadrant_matrix test_closed_loop_cfr
```

Every archived checkpoint holds the strategic arrays, both networks, and (for persistent runs) both Adam objects per network, so each run resumes bitwise.

Boost Software License 1.0.
