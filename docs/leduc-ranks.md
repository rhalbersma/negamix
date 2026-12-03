# LP3 and LP13 fixed-limit Leduc

LP3 is the six-card benchmark. The `leduc` name remains an alias with the same observation IDs, legal actions, payoff units and neural feature encoding. LP13 uses thirteen ranks with two physical cards per rank. Both use a one-chip ante, two-chip pre-board bets, four-chip post-board bets, at most two raises per round, and the same showdown and fold rules. One BB is two chips. A public rank forms a pair with a matching private rank, and ties pay zero.

The absolute ordered private rank mass is `2(2 − [a=b])/(2R(2R−1))`. The joint mass including a board rank is this mass times `(2−[a=c]−[b=c])/(2R−2)`. The test independently enumerates all 15,600 ordered three-card draws in LP13. The existing six-card arithmetic order remains in use for LP3.

The materialized adapter shares the public betting tree and feature construction across rank counts. The procedural adapter stores the wide private deal above a reserved path delimiter and uses the existing 4-bit digits for subsequent edges. At the first LP13 PDCFR+ update, both evaluators return bitwise-identical seat best responses. The maximum policy difference is 3.33e−16. LP3 independently reproduces the #102 topology and 128-round CFR+ and PDCFR+ fingerprints bit for bit.

## Equilibrium and tabular work

The sequence-form LP operates on terminal payoff coefficients and both players' realization-flow constraints. The reference checks the extracted behavioral profile with two independent realization support LPs and the full-tree best-response evaluator. LP13's seat-0 value is −0.04633695059421132 BB. The support LPs report [−0.04633695059421292, −0.046336950594211175]. This is a float64 numerical bracket. The full-tree independently reports seat best-response values −0.04633695059421105 and +0.046336950594216 BB, with a regret gap at floating-point scale. The largest flow and inequality residual is 1.59e−13.

| Game | Histories | Information sets | Decision public states | Materialized arrays |
| --- | ---: | ---: | ---: | ---: |
| KP3 | 55 | 12 | 4 | 6.8 KiB |
| KP13 | 1,405 | 52 | 4 | 1.76 MiB |
| LP3 | 1,936 | 288 | 96 | 315 KiB |
| LP13 | 166,336 | 5,148 | 396 | 225.3 MiB |

LP13's terminal payoff matrix is 6,007 × 6,007, with 95,056 nonzero entries. The materialized tree's rectangular child array allocates space based on the 169-way private deal. The topology byte count includes this padding. The recorded LP elapsed time includes both support solves and best-response checks. Wall times were measured on the shared research host with one numerical-library thread per process.

| Game | CFR+ average at 4,096 | PDCFR+ average at 4,096 | CFR+ / PDCFR+ update time |
| --- | ---: | ---: | ---: |
| KP3 | 3.35e−5 | 9.85e−16 | 0.0068 / 0.0074 s |
| KP13 | 2.02e−6 | 2.84e−16 | 0.0745 / 0.0749 s |
| LP3 | 1.11e−5 | 3.02e−5 | 0.136 / 0.132 s |
| LP13 | 1.63e−5 | 1.04e−5 | 37.85 / 25.65 s |

The table gives exhaustive half-NashConv in the game's original scoring units. Leduc values multiply by 1,000 for mBB/hand. The neural LP13 study can use the archived LP policy as a near-zero-exploitability frozen teacher. Re-solving in the native S8 search harness requires its own parity and matched-work validation.

## Reproduction

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for game in kuhn kuhn13 lp3 lp13; do
    python training/leduc_rank_reference.py --game "$game" --rounds 4096 --output "work/reference/$game"
done
PYTHONPATH=training python -m unittest test_leduc_ranks
python training/four_quadrant_cfr.py parity --game lp13 --method pdcfr+ --iterations 1 --output work/lp13-parity
```

[Raw traces and frozen policies](../results/leduc-ranks/).
