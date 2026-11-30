# Standard Leduc neural-encoded CFR+ realization average

The three cold runs use the standard fixed-limit fixture and the
exact two-seat best-response evaluator. They use independent random
feature seeds with zero regret readouts and uniform initial behavior.
Only the standard game and public action-prefix features are built.
No LP is run, and the supervised equilibrium weights are never loaded.

## Alternation and strategic state

The model has a fixed shared random ReLU feature layer of width 128,
with separate learned linear readouts for cumulative regrets and
linearly averaged realization weights. Before each seat update,
the trainer decodes the current network. It uses the archived
CFR+ sequence-form update on temporary arrays, fits the entire
resulting regret target including the unchanged seat, and discards it.
The other seat is then evaluated under the updated network. A third
projection fits the neural averaged realization readout each complete
iteration. Before the update at index t, the averaging weight is
2/(t+2), equivalent to weighting each prior strategy by t+1.
For deployment, each action is taken from the nonnegative network
output normalized within its information set. The archived average
model independently re-enumerates its neural outputs from the public
action prefix. It performs no regret update, search, LP or policy lookup.

The CPU prototype caches the constant public feature design and
its fixed pseudoinverse during training. Neither holds strategic
state. Each is 96 by 129 doubles, or 198,144 bytes combined.
Across iterations the only arrays containing strategic information
are the neural readout matrices. The deployed checkpoint
contains the learned average head, the current regret coefficients
for resumption, and the frozen input map. Static coefficients and
two readouts require 9,618 doubles. Full-row-rank features enable
exact finite-domain interpolation. This is a feasibility control,
with more persistent coefficients than the tabular reference.
It supplies neither an efficiency nor a strategic generalization
claim.

## Cold-start results

Both policies were evaluated every 100 complete alternating updates,
including update zero. The run stops at 100 consecutive average
checkpoints **strictly below** 1 µBB/hand. The score for the saved
deployment network independently matches the tracked neural average.

| Seed | Updates to confirmation | Target seat passes | Neural average (µBB/hand) | Neural current (µBB/hand) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 40,600 | 81,200 | .595567 | 473.819 |
| 42 | 47,600 | 95,200 | .830179 | 823.016 |
| 43 | 27,400 | 54,800 | .595633 | 1,127.284 |

The target, neural average and current scores remain separate.
The three runs took about 18.95 s in one CPU process with shared JIT
compilation and a peak RSS of about 506 MiB. The first run charged
about 8.09 s to training and 2.28 s to evaluation including JIT.
The later runs took 5.33 and 3.07 s for training, with .079 and .045 s
for evaluation. Each complete strategic iteration uses two target
seat passes and three applications of the prefactored projection.
The raw log includes the exact number of BR seat passes and projection
applications. Each iteration has eight neural readout matrix products
including the target-residual checks, zero backward passes, and 288
public-history examples across the three full-batch projections. The historical standard-Leduc CFR+ reference remains
the primary comparison. The projected solver adds work for its two
neural readouts and has not established a wall-clock advantage.

A seed-42 checkpoint split at update 10 and resumed to 20 reproduced
the uninterrupted current and average coefficients bit-for-bit.
The nine archived pilot checkpoints of PR #22 belong to the separate
capped benchmark.

## Regret fitting and approximation budget

On frozen tabular snapshots from uniform through update 100,000,
both direct regret and separate direction-plus-norm fitting are
measured with the same width-128 feature design. At the final snapshot
the direct and factorized max regret errors were 3.69e-15 and
7.24e-15 BB respectively. Action-value regression error was 1.67e-15 BB.
The target current policy remained at 336.01 µBB/hand. Its fitted
current policies agreed in exploitability at the reported precision.
The logs retain separate behavior errors at zero-norm and positive-norm
rows. Across the online exact runs, the maximum sampled target residual
was 6.60e-15 BB.

In the seed-42 sensitivity run through 60,000 updates, absolute
independent zero-mean regret noise with standard deviation 1e-7 BB
finished at 1.637 µBB/hand average. A positive 1e-7 BB bias on
clipped-zero targets finished at 2.092 µBB/hand. Neither passed.
A correlated rowwise relative factor with standard deviation .001
passed the average gate at 52,800 updates and .682 µBB/hand. These
are single-configuration perturbation tests. They demonstrate that
error structure and support activation matter. They do not establish
a universal scalar tolerance or provide a residual model for the
earlier gradient-trained network. Exact interpolation neutralizes
shared-representation interference on this set of histories.
Approximate shared-gradient projection remains an open problem.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=training
python training/standard_regret_controls.py --output "$OUT/regret-controls.json"
python training/standard_neural_cfr.py --steps 120000 --cadence 100 --output "$OUT/cold"
python training/standard_neural_cfr.py --steps 60000 --cadence 100 --seeds 42 \
  --noise-probes --output "$OUT/noise"
python training/standard_neural_cfr.py --evaluate "$MODEL" --output "$OUT/evaluate"
```

The `--resume` option takes a single unperturbed checkpoint, with
matching seed and a higher update limit. The earlier completed gate
is tracked in the archived trajectory. Deployment reproduction can
also load the supervised checkpoint with `--evaluate`.

[Standard Leduc tabular reference](https://github.com/rhalbersma/negamix/pull/11)
