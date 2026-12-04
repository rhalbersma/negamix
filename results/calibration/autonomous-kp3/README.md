# Autonomous zero-search KP3 self-play: archive

See `docs/autonomous-kp3-selfplay.md` for the contract, the derivation and the method. Everything here can be
reproduced with `run_all.sh`. Each run resumes from `<label>.state.pt.gz`, which holds the learner, the optimizer,
the predictor, the baselines, the RNG, the observer accumulators and the trace.

## K1: tabular outcome-sampling optimistic Hedge (certified)

The setup is η = 1, ε = 0.02, B = 4096, with linear realization-weighted averaging, run for 8192 rounds
(33,554,432 sampled games). η was chosen on pilot seed 1 over {0.4, 1, 2}. The certification seeds are 0 and 42;
seeds 1, 2 and 3 are supplementary.

The deployed average is certified on every seed:

- The final 32 scheduled checkpoints cover rounds 4224–8192 (17.3M–33.6M games).
- All 32 were reloaded from disk and re-audited with the independent compiled-tree best response.
- The audit agrees with the in-run trace to within 8e-17.

| seed | average, 32-window max | first sustained 32-window (games) | current, 32-window max |
|---|---|---|---|
| 0 | 4.40e-4 | 3,670,016 | 3.95e-2 |
| 42 | 2.87e-4 | 7,864,320 | 3.29e-2 |
| 1 (pilot) | 4.55e-4 | 4,718,592 | 4.90e-2 |
| 2 | 3.07e-4 | 8,388,608 | 3.36e-2 |
| 3 | 5.33e-4 | 12,058,624 | 4.25e-2 |

The current iterate does not converge at constant η. It fluctuates at a sampling-noise floor of about 1e-2 to
5e-2 half-NashConv, so only the realization-weighted average is certified. Importance weights reach about 200,
from exploratory actions at 1/q = 100 and P0's second decision. The ESS fraction is 0.05–0.09 per round.
Training takes about 40 s per run on one thread.
