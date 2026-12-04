# Mia frozen-teacher calibration

The immutable starting point is Negamix #105 at `42fe014`. The W64 three-head network has 141,040 trainable parameters. The matched screen forks both seeds from the common 2,560-step exact-range PV checkpoint, including Adam and minibatch RNG. A separate transfer restores the later 4,096-step PV pair from the same commit. The frozen target is the autonomous BH realization-average profile, with independent whole-game exploitability of 0.000770489 mBB/hand. One BB is 0.5 internal cash units.

The matched screen adds 1,024 Adam steps per arm from identical checkpoint state for each seed. The role-balanced minibatch, learning rate, teacher, widths and payoff units are common. The policy and value coefficients are 0.05 and 1, with the belief coefficient set to 1 only in the BPV control. The mean Huber value reduction is inherited.

The realization-weighted arm uses the roller's own reroll reach times private-dice probability. The receiver has no prior decision in the local turn, so all legal receiver rows are retained. The weights use the same local entry measure in all 61 turn-entry games. Weighted policy and belief losses use fixed denominators. Public-mass belief weighting uses the unnormalized probability of a claim or arrival at a throw under this measure, with zero mass on unsupported posteriors. Dual inputs combine equally weighted teacher-conditioned and explicitly reconstructed own-strategy Bayesian contexts. The latter is refreshed every 128 steps and detached before fitting.

| Arm | Seed 0 teacher / own | Seed 42 teacher / own |
|---|---:|---:|
| Existing exact-range PV | 14.618 / 15.051 | 10.374 / 10.244 |
| Own-realization-weighted PV | 13.469 / 13.817 | 10.278 / 8.721 |
| Dual-input weighted PV | 11.595 / 11.869 | 9.328 / 7.955 |
| Dual-input weighted BPV | 50.291 / 47.549 | 61.124 / 59.586 |
| Dual-input weighted policy alone | 8.011 / 8.603 | 6.135 / 6.369 |

Exploitability is in mBB/hand. The BPV arm's learned-belief endpoints are 100.416 and 75.311. The PV arms deploy with explicit beliefs. The policy-only arm is a diagnostic control, with its stored value head held at the 2,560-step checkpoint. Raw traces contain the replay metrics, matching conditions, per-context errors, per-head gradients and immutable model/Adam/RNG identifiers.

At the matched screen's final sampled update, policy/value trunk gradient cosines were −0.458 and −0.677 in dual PV. The weighted value gradient norm was 2.35 and 1.20 times the policy gradient norm. In the BPV arm, belief gradients opposed policy on both seeds (cosines −0.311 and −0.245) and had larger weighted norms. Policy-only fitting at the same width improved direct strategy accuracy. These controls demonstrate optimization interference for the tested joint losses. They leave the minimum achievable approximation error at W64 open.

The paired fixed-width continuation starts from the dual-input policy-only checkpoints at step 3,584 and fits the value head with its trunk input detached. The policy and value heads remain part of the same architecture. This diagnostic separates value approximation from changes to the shared strategy representation. Fit evaluations occur every 128 Adam steps using the independent whole-game best-response evaluator. Sub-gate rows must agree with the independent rational evaluator. The certification record checks the last 32 consecutive evaluated fits for each seed in all applicable contexts and retains maxima and medians.

The 4,096-step checkpoints reproduced their archived teacher/own scores exactly. Seed 0 went from 11.198 / 11.562 to 5.803 / 7.372 after a 1,024-step transfer with detached value gradients. Seed 42 went from 10.896 / 10.065 to 4.916 / 4.798. The earlier fork at 8,192 steps reached worst-context endpoints of 4.452 and 5.081, with 32-fit maxima of 6.800 and 6.725 and medians of 5.254 and 4.589. Typed value RMSE at these endpoints remained above 80 mBB. The loss trade-off therefore persists even when policy exploitability improves.

The initial variance control forks seed 0 at step 6,144 for 512 Adam steps with 384 minibatch rows per role versus 96. This processed the same number of sampled examples as 2,048 standard steps. The control scored 3.411 mBB/hand versus 5.916 at equal Adam steps and 4.452 at equal sampled examples. This motivated a paired larger-batch test from the 8,192-step checkpoints, with the same width, learning rate, teacher, and deterministic evaluation protocol.

At 10,240 steps, the larger-batch test reached 2.870 and 3.068 mBB/hand in the worse of the two exact-range contexts. The independent rational evaluator confirmed both scores. Replacing only the teacher's policy rows for three-throw turn entries reduced own-Bayesian exploitability by 2.491 mBB on seed 0. The overlapping opening and first-throw replacements also materially improved the deployed policy. These substitutions localize the residual; their gains are measured one at a time.

A separate occupancy-weighted control uses forward enumeration of accepted claims on the frozen teacher's Markov DAG to compute each entry's visitation mass. It mixes the resulting visitation-weighted policy objective equally with the full-coverage objective. Both parts preserve the same total optimization weight per role. This is separate from the unchanged larger-batch continuation and keeps a positive share of the original weight on rows outside the teacher's self-play support.

## Reproduction

Use the autonomous BH profile archived in the Mia G2 work, and the original Phase A `autonomous-pv-p0.05-mean-64-SEED-2560.pt` files. Their hashes appear in the restore trace. Run on a single thread per seed from the repository root.

```bash
python training/audit_mia_calibration.py AUTONOMOUS_BH_NPZ START_PT \
  --seed SEED --arms pv realization dual dual_bpv dual_policy --end 3584

python training/audit_mia_calibration.py AUTONOMOUS_BH_NPZ START_PT \
  --seed SEED --arms dual_value_detached --fork-arm \
  --blob POLICY_3584_BLOB --blob-sha POLICY_3584_SHA256 \
  --end 8192 --interval 128
```

The blob and SHA-256 are in the seed's matched-screen trace. The optional `--archive --save-every 2048` flags store resumable milestones via the repository's authenticated artifact route.
