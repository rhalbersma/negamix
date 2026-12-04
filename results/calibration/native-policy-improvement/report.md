# Native search as a policy-improvement operator

The frozen direct policies beat every tested d1 native root configuration
on KP3 and KP13. Full-depth tabular PDCFR+ improves on the frozen policy by
128 rounds on both games. Per-public-decision resolve passes counter and timing
reconciliation and fails the global quality gate. These records are separate
from the completed persistent root certification.

## Matched checkpoints

The same four certified Phase E checkpoint SHAs and v1 plans from the
root-mode certification were verified on entry. The driver is #108 at c8163f2
and its core source is byte-identical to 78c19ed. The archive preserves the
compiled extension SHA, compiler, checkpoint metadata and native incremental
inference parity. Direct policies use the production-shaped native three-level
NNUE forward with four public states and exact Bayesian range propagation.
This measures the policy search actually receives at an observation, without
the separate diagnostic perturbation used in some Phase E reports.

Each deployed profile is scored by the native exact exploitability evaluator
and independently by the Python best response. Scores agreed within 1e-12
native units. All values below are mBB/hand and signed change is
NC(searched) − NC(frozen).

| Game | Seed | Direct | Persistent d1 at 16,384 | d1 change | Network-initialized d1 endpoint | Resolve endpoint | Resolve window max |
|---|---:|---:|---:|---:|---:|---:|---:|
| KP3 | 0 | 0.02394 | 0.56706 | +0.54312 | 0.55372 | 83.768 | 83.946 |
| KP3 | 42 | 0.03150 | 0.56568 | +0.53419 | 0.55432 | 83.767 | 83.945 |
| KP13 | 0 | 0.03772 | 0.50185 | +0.46413 | 0.48791 | 42.107 | 42.274 |
| KP13 | 42 | 0.02085 | 0.46182 | +0.44097 | 0.46501 | 42.062 | 42.271 |

Cold restarts and persistent search have identical scores at each matched
round count. Independent cold points charge all work for that invocation.
Persistent points retain the optimizer across checkpoints and charge all
prior invocations and readouts. A policy blueprint starts from the frozen
profile and leaves the regrets, innovations and averaging clock at zero.
It slightly changes the endpoint and does not repair the regression. A Phase E
optimizer transplant into the truncated native tree would require an explicit
mapping for strategic state and continuation averages. This run uses the
supported policy initialization and persistent native state paths.

## Mechanism controls and cost

- Using exact fixed-profile continuation values from the frozen network's
  policy, with exhaustive terminal evaluation, gives endpoints around
  111.9 mBB (KP3) and 27.3 mBB (KP13). A fixed opponent continuation gives the
  prefix optimizer a different game. This control uses exact values for that
  explicit boundary policy.
- Running nested PDCFR+ on exact terminal payoffs with tolerance 1e-8 and a
  finite cap of 1,024 local rounds avoids neural boundary values. Its d1
  stitched endpoints after 4,096 outer rounds are 84.24 and 42.52 mBB. This is
  an exact-payoff, finite-optimization control. Full-depth PDCFR+ avoids the
  truncated boundary and first beats all four networks at the 128-round sampled
  point. It scores 0.0000253 mBB on KP3 and 0.0000149 mBB on KP13.
- Grafting frozen descendant rows onto the d1 root-mode prefix gives
  6.79–6.81 mBB on KP3 and 0.407–0.461 mBB on KP13 at the endpoint. Thus
  the changed prefix can already degrade the frozen policy. On KP3 the
  accumulated continuation readout repairs part of that damage, while a
  fresh resolve at the same prefix replaces its continuations and adds
  substantial exploitability.
- At equal persistent root work, the paired root windows remain below 1 mBB
  with maxima 0.793/0.788 (KP3) and 0.696/0.693 (KP13). The same root version
  with resolve missed all four windows. Each local resolve in the window met
  its exact conditional tolerance. Maximum local gap was 1.56e-5 native in
  KP3 and 4.19e-5 native in KP13. Small conditional gap leaves opponent
  off-path deterrence unconstrained. The large regression is associated with
  the continuation choice and its composition with the prefix even after
  finite local correction.
- The root endpoints use 90.4M and 660–671M counted history visits per seed,
  with 98,304 NNUE state evals. At 128 rounds, full-depth costs 14,080 and
  359,680 visits and 0.20–0.22 and 2.56–2.65 ms cumulative measured time
  respectively, including creation and prior readouts. Median direct
  complete-policy time is 0.117–0.124 and 0.167–0.203 ms. Timing was recorded
  during concurrent experiments, with host loads retained in the resolve
  trace. This is an accuracy and work comparison. Dedicated matched-host
  timing and allocator measurements use the #112 protocol.

## Resolve audit and scope

The audit compares each frontier entry range to independent products along
the Kuhn public path. It reconciles the five root visit buckets, entry-range
cost, exact candidate checks, local solves, updated regret rows, interventions
and readout timing. Each decision's conservative observed budget charge
includes its measured invocation and the full shared entry-range calculation.
The shared calculation is charged once in cumulative cost. The driver has no
deadline interrupt. Peak observed charges were 176 ms on KP3 (2 s budget)
and 579 ms on KP13 (5 s budget).

Over 64 root invocations per seed, resolve records 90.60–90.63M and
661.74–672.17M visits respectively, including 8,128 and 209,728 entry-range
visits. Resolve adds 15,360 and 13,312 regret-row updates. Total NNUE work
is 98,496 states per seed: 98,304 root and 192 resolve. The latter is itemized
in the local decision rows. Aggregate updated regret rows are 7.878–7.880M
and 7.536–7.700M. Cumulative charged time for all decisions is 6.67–7.78 s and
12.12–15.68 s. Per-game and per-seed traces contain the complete curves,
absolute score, delta, setup and per-invocation cost. The previous eight-,
32- and 256-round root records remain archived independently.

Certification applies to the previously passed root-mode PDCFR+ configuration.
Resolve has an explicit failed quality gate. Native B/BH search and adaptive
allocation require separate paired runs through #112's remaining gates. No
trained weights or upstream calibration fingerprints were changed.

## Reproduction

Build the pinned core and inference extension as in the root audit. Switch
the Python driver checkout to c8163f2 and run

```bash
PYTHONPATH=training:CORE_BUILD:EXT_BUILD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python training/audit_native_policy_improvement.py RUNS MATRIX S8_TRAINING REPORT \
  --game kuhn --mode curves
```

Repeat with `--game kuhn13` and with `--mode resolve` for both games. Set
`NEGAMIX_CONTROLLER_ROOT` to the calibration checkout containing the explicit
checkpoint setup. Exact-payoff controls remain finite local solves.
