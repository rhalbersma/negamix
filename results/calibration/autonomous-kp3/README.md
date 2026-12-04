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

## All arms: 33,554,432 sampled games per run, seeds 0 and 42

The deployed object is the realization-weighted average, as a tabular accumulator (K1) or as a separate average
network (all other arms). Column definitions:

- **avg own** is the maximum over the final 32-checkpoint window in the own-Bayesian context.
- **audit** means every archived window checkpoint was reloaded and the independent compiled-tree best response
  agrees to below 1.2e-16.
- **value MAE** and **belief TV** are measured on the current network over the late half of the run, against the
  exact conditional values and the exact Bayes posterior of the played profile. They are observer quantities.
- **fwd/bwd** count 4-row public-state passes of the acting network during training. Observer passes are excluded.

| run | avg own | first sustained (games) | audit pass | current own | current learned | avg learned | value MAE | belief TV max | train s | fwd/bwd | updates | trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k1-tabular-0 | 4.40e-04 | 3670016 | yes | 3.95e-02 |  |  |  |  | 46 | 0/0 | 0 | 24 |
| k1-tabular-42 | 2.87e-04 | 7864320 | yes | 3.29e-02 |  |  |  |  | 41 | 0/0 | 0 | 24 |
| k2-head-0 | 4.27e-04 | 4718592 | yes | 3.83e-02 | 3.33e-01 | 2.03e-01 | 1.068 | 0.444 | 198 | 1671168/0 | 65536 | 780 |
| k2-head-42 | 4.64e-04 | 3670016 | yes | 3.94e-02 | 2.50e-01 | 2.03e-01 | 1.086 | 0.447 | 202 | 1671168/0 | 65536 | 780 |
| k3-full-0 | 1.06e-03 | — | no | 6.64e-02 | 6.65e-02 | 2.28e-01 | 1.041 | 0.431 | 820 | 2162688/1048576 | 294912 | 44888 |
| k3-full-42 | 1.26e-02 | — | no | 2.06e-01 | 2.03e-01 | 4.21e-01 | 1.06 | 0.469 | 816 | 2162688/1048576 | 294912 | 44888 |
| k3-closure-0 | 4.27e-04 | 4718592 | yes | 3.83e-02 | 3.56e-02 | 2.03e-01 | 1.042 | 0.448 | 904 | 2654208/1048576 | 319488 | 44888 |
| k3-closure-42 | 4.64e-04 | 3670016 | yes | 3.94e-02 | 3.94e-02 | 2.03e-01 | 1.1 | 0.482 | 905 | 2654208/1048576 | 319488 | 44888 |
| k4-warm-0 | 8.66e-03 | — | no | 5.56e-02 | 5.56e-02 | 8.66e-03 | 0.577 | 0.279 | 801 | 2162688/1048576 | 294912 | 44888 |
| k4-warm-42 | 4.34e-03 | — | no | 1.12e-01 | 1.12e-01 | 9.28e-03 | 0.613 | 0.411 | 804 | 2162688/1048576 | 294912 | 44888 |
| k4-warm-closure-0 | 4.16e-04 | 4194304 | yes | 4.58e-02 | 4.58e-02 | 9.28e-04 | 0.563 | 0.143 | 865 | 2654208/1048576 | 319488 | 44888 |
| k4-warm-closure-42 | 3.30e-04 | 3670016 | yes | 4.18e-02 | 4.18e-02 | 3.34e-04 | 0.591 | 0.268 | 821 | 2654208/1048576 | 319488 | 44888 |
| k5-pv-0 | 3.14e-04 | 3670016 | yes | 3.61e-02 | 3.61e-02 | 2.04e-01 | 0.021 | 0.44 | 896 | 2686976/1048576 | 319488 | 44888 |
| k5-pv-42 | 3.83e-04 | 3670016 | yes | 3.86e-02 | 2.43e-01 | 2.04e-01 | 0.018 | 0.428 | 889 | 2686976/1048576 | 319488 | 44888 |
| k5-pvb-0 | 3.28e-04 | 3670016 | yes | 4.15e-02 | 4.15e-02 | 2.04e-01 | 0.022 | 0.025 | 1143 | 3735552/1048576 | 319488 | 44888 |
| k5-pvb-42 | 3.64e-04 | 3670016 | yes | 3.79e-02 | 3.79e-02 | 2.00e-01 | 0.017 | 0.479 | 1148 | 3735552/1048576 | 319488 | 44888 |
The NNUE has 44,888 parameters in total. K2 trains only the policy head (780 parameters). Each network arm also
keeps a separate average network whose trunk is frozen. Wall time per neural run is about 14–19 minutes of training
on one thread; the observer time is extra.

## Findings

1. **K1 certified.** The tabular outcome-sampling optimistic Hedge certifies at 3.7–12M games on 5 of 5 seeds.

2. **K2 certified.** The frozen trunk plus exact policy-head projection reaches K1 quality: window maxima are
   1.7e-4 to 4e-4, and the projection error is 0 to machine precision. The NNUE representation can follow the
   tabular dynamics exactly.

   This requires the own-context fixed point (docs §4). Without it, the average network deployed at 1.1e-2 while
   the reference average was at 1.3e-3.

3. **K3 with Adam-only projection fails**, on seeds 0 and 42 and on diagnostic seed 1:
   - The averages plateau at 1e-3 to 1.3e-2 and do not decay. The per-round projection residual is 0.02–0.09
     logits.
   - The failed averages violate the KP3 equilibrium relation β_K = 3α_J, where α_J and β_K are the probabilities
     that P0 bets with the J and with the K at the opening decision. For seed 42, α_J = 0.065 while β_K = 0.004.
     This is a weakly restored direction along the equilibrium family. A small systematic projection residual
     accumulates there instead of averaging out.

   Localization rules out:
   - representation: K2 and the warm network represent the equilibrium;
   - sampling: K1 and K2 use the same sampler and estimator;
   - the objective: the same intended step certifies when it is projected exactly.

   **The cause is optimization/projection.**

4. **K3 remedy certified.** Adam steps on all parameters followed by an exact policy-head closure of the
   acting-row residual: 4.3e-4 on seed 0 and 4.6e-4 on seed 42; diagnostic seed 1 gives 4.2e-4. Compared with K1
   and K2 at matched games, the curves are statistically indistinguishable. The trunk learning neither helps nor
   hurts the policy at this scale.

5. **K4, cold vs warm start**, with the same algorithm, budget and exploration, and with the optimizer, predictor
   and average network reset:
   - **Maintenance: none.** At constant η = 1 the warm current policy is knocked from 1.4e-6 to the sampling-noise
     floor of about 2e-2 to 5e-2 within the first rounds. The realization average follows to about 4e-4. This is
     forgetting caused by step-size noise, not by representation.
   - With Adam-only projection (k4-warm) the average then degrades further, to 4e-3 to 9e-3, and does not recover.
     This is the K3 failure mode.
   - With head closure it re-certifies:
     | | first sustained (games) | window max |
     |---|---|---|
     | warm, seed 0 | 4.19M | 4.2e-4 |
     | warm, seed 42 | 3.67M | 3.3e-4 |
     | cold, seed 0 | 4.72M | 4.3e-4 |
     | cold, seed 42 | 3.67M | 4.6e-4 |

     The sample-efficiency gain from warm start is 0–11%.
   - The warm average network keeps the Phase E belief head, so warm runs also certify in the **learned-belief
     context** (9.3e-4 and 3.4e-4).

6. **K5, heads added incrementally**, at matched games:
   - **+value**: value MAE falls from about 1.05 (untrained head) to about 0.02. Used as the estimator baseline, it
     leaves exploitability, ESS (0.073) and games-to-certification unchanged: 3.67M on both seeds, vs 4.72M and
     3.67M for K3-closure.
   - **+belief**: belief TV is 0.02 on seed 0 and 0.48 on seed 42. Seed 42's error sits at the deeper public
     states, obs 2 and 3. The extra cost is +39% forward passes and +28% training time.
   - In both K5 belief runs the strategic layer saturated, so the current policy became exactly insensitive to its
     range inputs. Own and learned contexts therefore coincide (current learned = current own). This is not a
     working learned-belief deployment.
   - The cold average networks have a frozen, untrained belief head, so their learned-context average is not
     meaningful (about 0.20 in every cold arm).
   - **Learned-belief certification of a cold-started network is not achieved.**

7. **The current iterate is never certified.** Constant-η sampled OMWU has a noise floor of about 2e-2 to 5e-2
   half-NashConv for the current policy in every arm. Only the realization-weighted average certifies.

8. **Teacher-conditioned evaluations (diagnostic only)** of the average networks give 4e-3 to 2.6e-2. These
   networks were trained only in their own context and are range-sensitive.

## Archive

Archived per run:

- the trace JSON (`k*/<label>.json`);
- the log;
- the resumable state `<label>.state.pt.gz`;
- deployment checkpoints `004224` and `008192` (gzip);
- for K1, all 64 tabular checkpoints.

The other network deployment checkpoints were audited first and then deleted to save disk space. Their SHA-256
hashes are in `checkpoint-manifest.json`. `audit.json` holds every per-checkpoint audit row.

`diagnostics/` holds two diagnostics:

- the K3 head-closure run on seed 1 (complete);
- the Adam-only K3 run on seed 1. It was stopped at round 6144 to respect the shared process cap, and it is
  resumable.
