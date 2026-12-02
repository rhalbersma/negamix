# Native PUCT and strategic rows

This stack extends #74 independently of the frozen NNUE and training experiments. The growing public-tree allocation policy stays identical. C++ applies the active-row predictive DCFR+ recurrence using the existing Python clock constants, reach representatives from the just-completed C++ forward pass and counterfactual action values from the reverse pass. It preserves the same weighted realization numerator and legal-action fallback. The PUCT step uses the procedural C++ game adapter, the same pending active mask, the same turn-wise combined Q and mass, and the same NumPy random stream. Random draws occur in the same order. Model inference dispatch, the continual-resolving readout and outer iteration orchestration remain shared with the frontier reference.

The differential compares bit patterns for policy, regrets and realization numerators after each update in four complete local solves. Both hero seats and a downstream gadget are included. Every growth decision and cap term agrees. One full two-seat policy construction at 17 simulations agrees bitwise and has identical work counters.

With the single-thread frozen CVPN and a shared two-CPU host also running training, the median complete 64-simulation deployment fell from 9.448 s to 5.197 s over resolver seeds 0 and 42, a 1.82× improvement over the native-frontier variant. The replay alternated backend order between seeds. These timing measurements describe the shared host and should not be combined with the separate idle-host wall-ceiling comparison. Full readout and per-pass Python dispatch still incur substantial overhead.

```sh
PYTHONPATH="$PWD/build-cpp:$PWD/training" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m unittest -v test_sog_native_controller
PYTHONPATH="$PWD/build-cpp:$PWD/training" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python training/benchmark_sog_native_controller.py
```

[Raw CVPN controller timing](../results/sog-native-controller/cvpn.jsonl)
