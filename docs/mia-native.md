# G2b. Native cash-game Mia

The C++23 implementation uses the same 61 reduced turn-entry keys as Python. Both use a forward occupation-flow pass and a backward reroll backup within each turn. The continuation boundary consists of one accepting payoff per public signal. Accepting changes roles, so the two whole-game best-response backups alternate which child bound they query. The Python program coordinates the existing DAG schedule and checkpoint I/O. It reaches the native kernels through the existing extension. No public game-history tree is needed.

The roller feedback is the conditional continuation value of each legal action, given the observed fresh die pair. To form its chance-weighted counterfactual feedback, weight by the dice probability and exclude the roller's own preceding reroll reach. Its performance-difference calculation weights each centered row by the candidate's new occupation flow. The receiver feedback is already weighted by its opponent's signal mass, so the payoff pair is minus challenged mass times its conditional utility and minus signal mass times the accepting payoff. An absent signal contributes zero. The full-game BR evaluator uses the independently implemented Python rational evaluator as a certificate check.

The differential tests compare all 61 feedback tensors, each native optimizer's current and realization-average arrays, B/BH counts and accounts, and both whole-game best responses. On Linux GCC the trajectories were bitwise equal at rounds 1, 4, 17, 64 and 256 for all six schedules. A first port used a library power for the integer averaging exponent. In the repeated autonomous arms it changed early estimates by one ulp and later moved some policy rows by more than 0.1. Explicit squaring matches the reference multiplication order and removed the observed drift. Clang and MSVC were unavailable on the measurement host.

Guarded native updates stage each local block before copying its buffers back. A rejected monotone balance exception leaves those buffers intact. The durable checkpoint serializes all local tables, clocks, continuations, budget accounts and interventions. Saving and loading at the same completed block boundary gives bitwise continuation on the verified fixture. Changing block boundaries changes the schedule in the moving-continuation arms.

The logical persistent payload is 916,144 numeric bytes plus 1,200 dependency entries and Python object overhead. The largest guarded native local block allocates 84,672 bytes of floating-point staging and scratch at the opening. The figures account for components. They do not measure an end-to-end memory reduction.

```sh
cmake -S cpp -B /tmp/negamix-mia-build -DNEGAMIX_BUILD_PYTHON=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/negamix-mia-build
export PYTHONPATH=/tmp/negamix-mia-build:training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s training -p 'test_mia*.py'
python training/mia_native.py --backend cpp --save /tmp/mia-native.npz
python training/mia_native.py --backend python
```

[Reporting units](mia-cash-game.md#reporting-units)

## Matched depth-first BH benchmark

At 8,192 rounds per local game, both implementations reported 1.004115675 mBB/hand current and 0.000894059 mBB/hand realization-average exploitability. Both made 499,712 preferred half-predictions and had zero alternate or monotone interventions on this start.

| Backend | Warmup (s) | Updates (s) | Two deployed-policy evaluations (s) |
| --- | ---: | ---: | ---: |
| Python / Numba | 31.49 | 4.83 | 0.0594 |
| C++ kernels | 0.713 | 2.51 | 0.00288 |

Warmup includes first-call compilation where applicable. Updates include Python DAG scheduling and numerical continuation backups. Timings are single measurements with one worker per run. [Raw timing records](../results/mia-autonomous/native-benchmark.jsonl)

[Bitwise differential trace](../results/mia-autonomous/native-parity.jsonl)
