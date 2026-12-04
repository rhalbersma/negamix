# Measured native Phase B pilot

This test uses the certified Phase A playing weights and the existing Phase B exact-feedback conventions. The teacher arrays, strategic round clock and safeguard account start cold. The playing network and Adam moments carry over. The reported lifetime clocks preserve the Phase A lineage. Phase-local Adam steps, strategic rounds and measured work appear separately at every evaluation.

The standalone `negamix_teacher_work` module runs the existing materialized Kuhn optimizer. It counts completed history passes and visits, realization rows, strategic updates, candidate attempts, candidate-policy/realization work and interventions. Each matched arm uses an independent process, and the second half restores the first half's strategic arrays, account, playing weights and moments. The JSON reports PyTorch forward calls separately for training and evaluation. Exact exploitability evaluation remains the existing Python evaluator. Reported history visits apply to native teacher work only. Phase elapsed time includes training and diagnostic evaluation. Peak RSS is process high-water memory. This is an instrumented correctness experiment on a shared host.

The native binding checks the entire ordered materialized history layout, chance and terminal-payoff arrays, parent sequences and the fixed nonuniform profile's exact best response against the Python reference. The measured native kernel also checks its history arrays against this same reference. PDCFR+ emits the documented per-seat observations. Guarded execution rejects a supplied observer before touching the strategic arrays or budget.

The B and BH counters can be compared at equal strategic rounds. The baseline uses the existing unguarded materialized PDCFR+ passes. The guarded kernel's reused candidate reach explains a traversal difference. A matched unguarded reach-reuse baseline and controlled benchmarking are required to isolate optimizer effects from this reuse. Full S0 performance comparisons also require native inference on the actual depth-first search path.

The search-engine pin remains 78c19ed. The standalone teaching probe is separate from the S0 driver and engine 0.1.1 migration. Learned improvement estimates never enter the optimizer.

## Build and run

The teaching module uses the repository's optimizer headers and is intentionally separate from the search extension. With a C++23 compiler, e.g.:

```sh
c++ -std=c++23 -O2 -shared -fPIC -ffp-contract=off -Icpp/include \
  $(python -m pybind11 --includes) training/native_teacher_work.cpp \
  -o negamix_teacher_work$(python-config --extension-suffix)
PYTHONPATH=.:training python -m unittest -v test_calibration_native_teacher
PYTHONPATH=.:training python training/calibration_native_measured_pilot.py RUNS OUTPUT \
  --game kuhn --seed 0 --optimizer bh --fits 16
PYTHONPATH=.:training python training/calibration_native_measured_pilot.py RUNS OUTPUT \
  --game kuhn --seed 0 --optimizer bh --fits 32
```

Set `NEGAMIX_CPP_BUILD` to the existing native exact-feedback build, used as the independent identity and trajectory reference. Use `kuhn13` for KP13 and vary `--seed` and `--optimizer` over the recorded arms. The pilot saves a new checkpoint generation before moving the manifest, then retires the superseded temporary generation. Its final phases remain pilot evidence unless the paired sustained gate passes.

## Matched outcomes after 32 fits

Exploitability is in mBB/hand. Each endpoint and window aggregates the worst applicable context per checkpoint. Every arm uses 544 strategic rounds. Histories are measured teacher visits. Peak RSS is the maximum over both pilot segments.

| Game | Seed | Optimizer | Endpoint | Window max | Window median | History visits | Neural calls train / eval | Wall s | Peak MiB | Gate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| kuhn | 0 | b | 0.05900 | 5.01312 | 0.08175 | 89,760 | 8,192 / 416 | 11.81 | 501.5 | False |
| kuhn | 0 | bh | 0.05729 | 4.03982 | 0.07998 | 89,760 | 8,192 / 416 | 12.50 | 501.5 | False |
| kuhn | 0 | pdcfr+ | 0.05900 | 5.01312 | 0.08175 | 119,680 | 8,192 / 416 | 12.33 | 501.4 | False |
| kuhn | 42 | b | 0.06412 | 5.38458 | 0.08410 | 89,760 | 8,192 / 416 | 15.68 | 501.6 | False |
| kuhn | 42 | bh | 0.05823 | 1.62088 | 0.07792 | 89,760 | 8,192 / 416 | 12.60 | 501.5 | False |
| kuhn | 42 | pdcfr+ | 0.06412 | 5.38458 | 0.08410 | 119,680 | 8,192 / 416 | 12.03 | 500.6 | False |
| kuhn13 | 0 | b | 0.09038 | 9.51890 | 0.12532 | 2,292,960 | 8,192 / 416 | 12.44 | 509.0 | False |
| kuhn13 | 0 | bh | 0.08985 | 1.33749 | 0.14771 | 2,292,960 | 8,192 / 416 | 12.36 | 509.2 | False |
| kuhn13 | 0 | pdcfr+ | 0.09038 | 9.51890 | 0.12532 | 3,057,280 | 8,192 / 416 | 13.21 | 509.2 | False |
| kuhn13 | 42 | b | 0.06723 | 3.44255 | 0.10463 | 2,292,960 | 8,192 / 416 | 13.50 | 509.2 | False |
| kuhn13 | 42 | bh | 0.10807 | 0.98665 | 0.26042 | 2,292,960 | 8,192 / 416 | 12.52 | 509.1 | True |
| kuhn13 | 42 | pdcfr+ | 0.06723 | 3.44255 | 0.10463 | 3,057,280 | 8,192 / 416 | 12.37 | 509.2 | False |

The four-fit split/resume regression compared complete teacher arrays, playing weights, playing Adam moments, clocks, work and evaluation scores for all three schedules. The longer deterministic native comparison covers 544 rounds on both games. A synthetic warm-state test also counts all three candidates on the monotone fallback. The matched trials do not claim throughput on the pinned S0 search engine.
