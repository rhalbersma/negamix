# Autonomous cash-game Mia on the public Markov DAG

G2a uses the canonical private-look cash-game rules from #93. All methods solve one local occupation-flow game per turn-entry key. Accepting claim m on throw j switches roles, so the accepting branch pays the current roller minus the continuation at (m,j). The DAG has 61 keys and 1,200 dependency edges. Earlier discarded dice and prior public paths are absent from this state.

- **Pinned** supplies backward-induction LP values at every update.
- **Bottom-up** solves each local game from uniform to the requested horizon once, and passes its numerical realization-average profile value to its parents. Each plotted horizon is an independent run.
- **Simultaneous** uses the prior continuation vector for each 32-round block and publishes the new vector once the whole block finishes.
- **Depth-first** visits children before each parent, refreshing values after a 32-round local block. Each distinct key has one optimizer state and one update per block even when reached by multiple parents.

Autonomous continuation values start at zero. The continuation backup evaluates the local realization-average profile with the continuation vector actually used for that block. Each autonomous algorithm receives zero LP feedback. Best responses and LP diagnostics run outside the optimizer. Safeguards retain their fading accounts across block boundaries. The time-varying local objectives in the simultaneous and recursive variants fall outside the fixed-game convergence theorem.

The local gap is the sum of both unilateral improvements against the actual boundary values. The continuation error is the maximum absolute difference between the supplied and LP accepting payoffs. Every local play has at most one accepting branch, so uniformly perturbing those payoffs by at most epsilon moves every profile value and the saddle value by at most epsilon. The observed local profile value therefore differs from the true local saddle value by at most its maximum unilateral improvement plus epsilon. Global exploitability instead comes from independent full-DAG best responses with signs swapped across acceptance. The logged max local gap is a full gap, while global exploitability is half the opening security interval width.

## Matched work at 8,192 local rounds per key

| Schedule | Continuations | Current (mBB/hand) | Average (mBB/hand) | Opening boundary error (mBB) | Update time (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| B | Pinned | 1.41600 | 0.00258000 | 0 | 3.52 |
| B | Bottom-up | 1.24400 | 0.00242000 | 0.0000692000 | 3.52 |
| B | Simultaneous | 1.90000 | 0.00238000 | 0.0000580000 | 4.37 |
| B | Depth-first | 1.35800 | 0.00252000 | 0.0000684000 | 4.36 |
| BH | Pinned | 0.874000 | 0.000834000 | 0 | 3.61 |
| BH | Bottom-up | 0.534000 | 0.000770000 | 0.0000106400 | 3.57 |
| BH | Simultaneous | 0.226000 | 0.000696000 | 0.00000648000 | 4.30 |
| BH | Depth-first | 1.00400 | 0.000894000 | 0.0000126400 | 4.51 |

Tables report mBB/hand. The raw traces retain cash units. See the [Mia units convention](mia-cash-game.md#reporting-units). The trace includes CFR+, DCFR+, PDCFR+ and H. B and BH always selected their first candidates, so their strategic results match PDCFR+ and H respectively on this initialization. BH improved the realization average substantially at this horizon. Bottom-up gave nearly the same accuracy as the repeated shared-DAG schedules with fewer continuation backups. There is no measured speed benefit from recursive scheduling on this graph.

Timing covers optimizer/continuation updates after shape warmup and excludes LP evaluation, profile diagnostics and process setup. Raw records count local optimization calls, continuation backups, reused recursive keys and baseline roller/receiver row backups. These row counts exclude extra candidate checks. The persistent numeric payload is 916,144 bytes, alongside the 1,200 dependency entries and Python object overhead. The comparison is one deterministic start and one timing sample per configuration.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python training/mia_autonomous.py \
    --checkpoints-out /tmp/mia-profiles > /tmp/mia-autonomous.jsonl
python -m unittest discover -s training -p 'test_mia*.py'
```

## G2c. Frozen-teacher neural representation

The existing FP64 three-headed W64 NNUE uses two 256-wide perspective accumulators with 139 shared feature tokens. There are 123 post-throw public rows and 1,323 claim-response rows. Tokens encode previous rank, budget, throw index, claim, active role and perspective. Current dice rank indexes shared output channels. Only the roller has a dice type. The receiver has one dummy type and observes only the claim and throws used. Last-throw rerolls and acceptance of Mia are masked exactly.

The factorized posterior is formed from the teacher's occupation flow after a claim and uses the exact dice prior after a new throw. The strategic layers consume exact teacher beliefs during fitting. The belief loss separately reads the learned head, including when exact beliefs are supplied to the value and policy branches. Signals with zero mass have zero beliefs and no posterior target. Roller conditional deviation values are defined for each type even at zero-mass receiver signals. A receiver value conditional on the undefined posterior is masked.

Two seeds fit the same LP profile from random initialization for 2,048 stratified full-head Adam steps. At evaluation, teacher-conditioned uses the exact equilibrium ranges, own-strategy uses the posterior induced by the network's roller policy from the known dice prior, and learned uses predicted beliefs directly. Value RMSE and belief TV below use teacher targets as the common reference. Global results use independent rational best responses to the complete policy at the final checkpoint.

| Seed | Teacher context (mBB/hand) | Own strategy (mBB/hand) | Learned belief (mBB/hand) | Policy TV | Value RMSE (BB) | Belief TV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 72.4600 | 76.4600 | 75.6400 | 0.1804 | 0.2150 | 0.2116 |
| 42 | 105.640 | 103.400 | 100.480 | 0.1851 | 0.2284 | 0.2101 |

Both seeds start around 980 mBB/hand. The residual fitting gap remains large relative to the exact teacher and G2a. Neither exact nor learned belief inputs remove it. An early wiring trial erroneously sent the exact override through the belief loss. The archived results use the corrected loss, with a gradient regression test.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python training/mia_nnue.py \
    --save /tmp/mia-nnue > /tmp/mia-nnue.jsonl
python -m unittest discover -s training -p 'test_mia_nnue.py'
```

## G2d. Policy versus continuation errors

Each arm begins with either the frozen LP policy or the frozen network's policy under its own coherent beliefs. The matched offline probe starts each local BH update from that behavioral policy with zero regret and average accumulators. It uses either the LP's entry values or neural entry values obtained by integrating the roller's first-throw conditional outputs against the known dice distribution. Both continuation vectors stay fixed throughout the probe. Exact global evaluation uses the original game. A direct policy readout at zero iterations is independent of the boundary source. The raw grid includes rounds 0, 1, 16 and 128.

| Initial policy | Boundary | Seed 0 (mBB/hand) | Seed 42 (mBB/hand) |
| --- | --- | ---: | ---: |
| LP | LP | 3.31400 | 3.31400 |
| LP | Neural | 191.608 | 327.878 |
| Neural | LP | 3.13000 | 3.03600 |
| Neural | Neural | 177.688 | 332.594 |

The learned entry value error dominates this equal-round refinement test. It even damages the LP policy, which begins below 2e-12 mBB/hand. The exact-boundary refinement also moves the LP policy away from equilibrium. Finite, unprotected updates with newly initialized accumulators carry no fixed-point or safety certificate. The exact-boundary arms quantify this separately. The study is a complete-policy diagnostic over all 61 DAG keys.

For future native integration, S7 at aaa6496 measures typed boundary quality and certification cost separately. The Mia adapter can expose one exact chance distribution per new throw, one private-type mask, and a negative scalar accepting continuation. Identical accepting children share the claim and throws used. Cached numerical values also require a continuation source/checkpoint and version. Retained optimizer state belongs to its local objective and clock. This interface is recorded here for S8 coordination. The selective/window solver remains on its original branch.

```sh
python training/mia_nnue_components.py results/mia-autonomous/mia-{0,42}-2048.pt
python training/plot_mia_autonomous.py results/mia-autonomous
```
