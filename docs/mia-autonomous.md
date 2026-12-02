# Autonomous cash-game Mia on the public Markov DAG

G2a uses the canonical private-look cash-game rules from #93. All methods solve one local occupation-flow game per turn-entry key. Accepting claim m on throw j switches roles, so the accepting branch pays the current roller minus the continuation at (m,j). The DAG has 61 keys and 1,200 dependency edges. Earlier discarded dice and prior public paths are absent from this state.

- **Pinned** supplies backward-induction LP values at every update.
- **Bottom-up** solves each local game from uniform to the requested horizon once, and passes its numerical realization-average profile value to its parents. Each plotted horizon is an independent run.
- **Simultaneous** uses the prior continuation vector for each 32-round block and publishes the new vector once the whole block finishes.
- **Depth-first** visits children before each parent, refreshing values after a 32-round local block. Each distinct key has one optimizer state and one update per block even when reached by multiple parents.

Autonomous continuation values start at zero. The continuation backup evaluates the local realization-average profile with the continuation vector actually used for that block. Each autonomous algorithm receives zero LP feedback. Best responses and LP diagnostics run outside the optimizer. Safeguards retain their fading accounts across block boundaries. The time-varying local objectives in the simultaneous and recursive variants fall outside the fixed-game convergence theorem.

The local gap is the sum of both unilateral improvements against the actual boundary values. The continuation error is the maximum absolute difference between the supplied and LP accepting payoffs. Every local play has at most one accepting branch, so uniformly perturbing those payoffs by at most epsilon moves every profile value and the saddle value by at most epsilon. The observed local profile value therefore differs from the true local saddle value by at most its maximum unilateral improvement plus epsilon. Global exploitability instead comes from independent full-DAG best responses with signs swapped across acceptance. The logged max local gap is a full gap, while global exploitability is half the opening security interval width.

## Matched work at 8,192 local rounds per key

| Schedule | Continuations | Current exploitability | Average exploitability | Opening boundary error | Update time (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| B | Pinned | 7.08e-4 | 1.29e-6 | 0 | 3.52 |
| B | Bottom-up | 6.22e-4 | 1.21e-6 | 3.46e-8 | 3.52 |
| B | Simultaneous | 9.50e-4 | 1.19e-6 | 2.90e-8 | 4.37 |
| B | Depth-first | 6.79e-4 | 1.26e-6 | 3.42e-8 | 4.36 |
| BH | Pinned | 4.37e-4 | 4.17e-7 | 0 | 3.61 |
| BH | Bottom-up | 2.67e-4 | 3.85e-7 | 5.32e-9 | 3.57 |
| BH | Simultaneous | 1.13e-4 | 3.48e-7 | 3.24e-9 | 4.30 |
| BH | Depth-first | 5.02e-4 | 4.47e-7 | 6.32e-9 | 4.51 |

All payoffs are cash units per hand. The trace includes CFR+, DCFR+, PDCFR+ and H. B and BH always selected their first candidates, so their strategic results match PDCFR+ and H respectively on this initialization. BH improved the realization average substantially at this horizon. Bottom-up gave nearly the same accuracy as the repeated shared-DAG schedules with fewer continuation backups. There is no measured speed benefit from recursive scheduling on this graph.

Timing covers optimizer/continuation updates after shape warmup and excludes LP evaluation, profile diagnostics and process setup. Raw records count local optimization calls, continuation backups, reused recursive keys and baseline roller/receiver row backups. These row counts exclude extra candidate checks. The persistent numeric payload is 916,144 bytes, alongside the 1,200 dependency entries and Python object overhead. The comparison is one deterministic start and one timing sample per configuration.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python training/mia_autonomous.py \
    --checkpoints-out /tmp/mia-profiles > /tmp/mia-autonomous.jsonl
python -m unittest discover -s training -p 'test_mia*.py'
```
