# Exact convergence ladder

The qualification threshold is sustained seat-averaged exploitability
at or below 1e-6 normalized game units. Matrix values use each game's
literal normalized payoff table. In Kuhn, one ante chip is the
normalization unit, reported as one BB-equivalent because the game has
no blinds. In capped Leduc, two native half-BB chips make one BB.
In every case NashConv is twice seat-averaged exploitability.

## Matrix and Kuhn gates

Matching pennies and ordinary RPS passed using moving-magnet MMD's
current policy and alternating CFR+'s linearly weighted average.
The original perturbed RPS matrix was verified against source.
Its 10,000-step moving-magnet run failed, then the unchanged 60,000-step
configuration passed across the three non-equilibrium starts, as
predicted by the [local spectral audit](perturbed-rps-spectrum.md).
The matrix neural representation uses a seeded float64 two-unit
tanh feature map and an exact trainable linear output projection.
The CFR+ average is represented by a separate fitted output head.
This is a numerical projection control with fixed hidden features.
It does not establish end-to-end neural optimization.

Kuhn began after all three matrix gates passed. Independent brute-force
enumeration of all 64 pure policies per seat agrees with the tree
best response. The known equilibrium family evaluates to -1/18
native ante chips for the first seat. The original Kuhn schedule
uses eta=alpha=1/sqrt(t). The published moving schedule is eta=.1,
alpha=1, gamma=.05.

| Kuhn method | Budget | Current | Realization average |
| --- | ---: | ---: | ---: |
| Tabular moving MMD | 10,000 | 2.89e-15 | .0013053 |
| Tabular annealed MMD | 10,000 | .0012226 | .0030769 |
| Tabular CFR+ | 400,000 | .0055828 | 9.28e-7 |
| Neural MMD, policy only | 3,000 | .0006335 | .0050101 |
| Neural MMD, sparse residual | 3,000 | .0001346 | .0046718 |
| Neural CFR+, policy only | 3,000 | .0361601 | .0001453 |
| Neural CFR+, sparse residual | 3,000 | .0355006 | .0001980 |

Kuhn tabular CFR+'s final value passed, but its final-1,000-update
maximum was 1.14e-6. Neural Kuhn missed the sustained gate.
The pretrained curves quoted in the directive are provisional values
and were not assumed to match. The belief, CFV, and joint heads,
annealed Adam, detached beliefs and reverse-KL comparison are available
for subsequent within-Kuhn experiments. Standard OpenSpiel Leduc and
new neural Leduc training were held at the gate. Earlier results and
the capped NNUE including its residual remain preserved.

## Prior capped-Leduc strategic audit

The old local update uses unregularized continuation values, normalized
by opponent-and-chance reach to obtain conditional action values.
That matches the type of Q used by behavioral MMD, but it is a
different operator from sequence-form MMD. At perfect recall, the
acting player's own prior realization weight is common to all
histories in one information set and cancels in the conditional
normalization. Counterfactual values retain chance and opponent
reach. Sequence-form MMD reads the payoff gradient from the bilinear
matrix, without that normalization, and the prox propagates
downstream regularization through the treeplex. This accounts for
the change in reach of the player's future information sets.
The KL weight at a local simplex is its **own** candidate parent
realization probability. Sequence-form fixed KL and literal
dilated entropy differ by a reach-dependent baseline when the
number of legal moves varies.

The caps and soft-reply implementation use the existing payoff and
flow constraints. Soft dynamic programming was checked against a
separate constrained optimization problem, and its leaf case
against the closed-form behavioral update. The legacy capped control
hard-refreshes a policy magnet every five epochs, distinct from
Sokota's geometric movement every update. The Kuhn control maintains
log-space policy and magnet states, skips zero-reach conditional
updates, and uses unnormalized counterfactual values for CFR+.
[Original MMD paper, Appendices C.3, E, G.3, H.3 and H.5](https://arxiv.org/pdf/2206.05825)

| Uniform start | Iterations | Seat update traversals | Current Ivey | Averaged Ivey |
| --- | ---: | ---: | ---: | ---: |
| Alternating CFR+ | 10,000 | 20,000 | 2.413 | .0150 |
| Fixed-magnet sequence MMD | 8,000 | 16,000 | 983.372 | 986.999 |
| Simultaneous annealed sequence MMD | 20,000 | 40,000 | 552.052 | 18.935 |
| Alternating annealed sequence MMD | 12,000 | 24,000 | 73.641 | 29.400 |
| Sequence extragradient | 20,000 | 80,000 | 8.158 | 15.253 |
| Adaptive unregularized mirror-prox | 20,000 | 83,400 | 18.642 | 1.113 |

Capped scores above are mbb/hand. A seat traversal counts an
update pass, including rejected line-search attempts, and excludes
evaluation. Running time and mean and maximum policy TV are in
each trace. The adaptive average starts at update 2,000. Its
last iterate and average were .103 and .131 from the near-Nash
start, versus 24.358 and 3.325 from the archived joint start.
The fixed-magnet regularized gap vanished to numerical precision
from all three starts despite the ordinary Ivey plateau. In the
certified-step literal entropy control, the regularized gap was
.01118 mbb/hand after 16,000 updates and ordinary Ivey was
3,127.795. These are distinct regularized objectives. In the
separate 300-update stability test, unregularized EG and adaptive
EG preserved sub-1 from a policy mixed with .0001 uniform
realization mass. Positive regularization drove the near-Nash
initialization away. The cold-start sub-1 last-iterate target
remains open.

## Reproduce

Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and use the existing CPU
dependency lock. In the following, ARCHIVE is the existing
joint-belief epoch-24 realization archive and NASH the capped LP
reference. For the matrix gate use seeds 42, 7, and 123. The
perturbed span is 60,000 and the two other matrix spans are 10,000.
For the CFR+ average use 8,000,000 steps.

```sh
python -m unittest discover -s training -p 'test_*.py'
python training/matrix_ladder.py perturbed moving-paper --steps 60000 --seed 42 --output "$OUT/perturbed"
python training/matrix_ladder.py perturbed cfr+ --neural --steps 8000000 --seed 42 --output "$OUT/projected-cfr"
python training/kuhn_ladder.py moving --steps 10000 --output "$OUT/kuhn-tabular"
python training/kuhn_ladder.py moving --architecture residual --steps 3000 --output "$OUT/kuhn-neural"
python training/sequence_mmd.py eg --start joint --joint "$ARCHIVE" --nash "$NASH" --alpha .02 --eta 2 --window 50 --power 1.2 --iterations 20000 --report 200 --output "$OUT/capped-eg.csv"
```

For capped sequence baselines use uniform, joint and near-Nash
realization starts. Use `fixed --alpha .02 --eta 1 --iterations
8000`, `anneal --alpha .02 --eta 1 --window 50 --power 1.2
--iterations 20000 --report 200`, and `cfr+ --iterations 10000
--report 100`. Adaptive uses `adaptive-eg --alpha 0 --eta 2
--iterations 20000 --report 200 --average-start 2000`. The short
stability tests use `--start near-nash --perturbation .0001
--iterations 300 --report 1`, with alpha zero and eta two for
both EG operators. Exact game logs and best-response plans are
stored outside Git. Full numeric curves, seeds and gate checks are
under [results](../results/convergence-ladder/).
