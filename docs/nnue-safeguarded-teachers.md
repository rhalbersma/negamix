# Safeguarded native optimizers as NNUE teachers

N4 starts from the #94 shadow-budget experiments and keeps their estimated accounts out of the optimizer. For B and BH, the native safeguard uses exact candidate reach and exact action values. Each method uses the same FP64 three-head network, Phase A fitting recipe, examples, Adam steps and deployment evaluation for a given game, seed and target kind. Leduc retains joint belief inputs and LD6 uses factorized inputs.

## Frozen Phase A

The final teachers use 30,000 native rounds in Leduc and 3,000 in LD6. An earlier native checkpoint is logged for each schedule. Both the current policy and realization-average policy are frozen and fitted independently on seeds 0 and 42. Each run uses two fits of 128 Adam steps. Both seats use the same evaluation protocol. Native update time uses a single measurement and excludes best-response evaluation. The reported traversal work charges three complete history visits per round on the observed first-choice paths.

PDCFR+ and B produced byte-identical array trajectories at both checked horizons on both games. B selected its first full-prediction candidate on every round. Matching policy hashes within each seed and target kind reuse the one fit and report which teacher was used. BH selected the first (half-prediction) candidate at every round. This pilot compares the resulting policies. There is no evidence about the effect of an actual intervention in these frozen runs.

| Game | Schedule | Teacher current | Teacher realization average | Learned-belief student from average, seeds 0 / 42 |
| --- | --- | ---: | ---: | ---: |
| Leduc | P or B | 4.58e-9 | 2.25e-9 | 0.92119 / 0.88711 |
| Leduc | BH | 1.06e-8 | 2.25e-10 | 0.91850 / 0.88065 |
| LD6 | P or B | 8.33e-17 | 9.83e-15 | 0.53589 / 0.54789 |
| LD6 | BH | 2.78e-17 | 6.00e-15 | 0.52095 / 0.53361 |

These are game-native exploitability units. The raw traces record all three belief contexts, current and average targets, row TV, losses and fit time. BH’s frozen average targets fit somewhat better in this short run. BH’s LD6 current target changes the seed ordering, and the substantial common fitting gap prevents a conclusion about long-run student accuracy.

```sh
PYTHONPATH=build:training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python training/nnue_safeguarded_teachers.py --save /tmp/n4-a > /tmp/n4-a.jsonl
```

## Closed-loop Phase B–E pilot

The existing Phase B–E recurrence uses a native materialized optimizer adapter. B retains an independent exact teacher starting at uniform. C fits a separate policy-only proposal and uses exact input ranges for the playing network. D keeps the separate proposal and uses learned range inputs. E feeds the playing head's learned-belief policy into the next strategic batch and trains the playing network on the post-batch current policy. B–D train the playing heads against the realization average. Teacher-current and teacher-average results are logged for each phase.

Each configuration starts with the same seed-specific weights and uses 17 strategic rounds per batch plus 32 playing Adam steps per fit. C and D additionally charge 32 proposal Adam steps per fit. Inside each phase the only experimental variable is the native optimizer. The actual work includes exact candidate sequence-reach reconstruction and the native opponent backup. The three logged history passes per strategic round count full graph visits. Information-set candidate work appears separately in the exact budget's choice counts and in wall time. Time measurements capture the actual loop update, excluding evaluation. Programs may share the host, so the timings are descriptive.

An exact safeguard account is retained for B and BH. In C–E the network replaces the behavioral policy at the batch boundary. This external replacement is outside the assumptions of the exact fixed-recurrence convergence result. Learned improvement estimates never select a branch.

```sh
PYTHONPATH=build:training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python training/nnue_safeguarded_phases.py --save /tmp/n4-loop > /tmp/n4-loop.jsonl
```

At two fits on both games, P and B agree throughout the three belief contexts to the logged precision. Every B and BH run chose its preferred first candidate. In Phase E, Leduc BH improved the exact current iterate on both seeds, but the learned policy was slightly better on seed 0 and worse on seed 42. LD6 Phase E learned-policy exploitability is 0.60424 / 0.61247 for P and 0.60426 / 0.61184 for BH in native units. Both games remain early in training. The pilot provides no comparison of actual fallback benefits or evidence for a preferred learned teacher.

The revised roadmap resumes N4 after GT2. Any future Mia experiment retains cash units inside the evaluator and uses the G2 reporting convention of 1 BB = 0.5 cash units and 2,000 mBB per cash unit.
