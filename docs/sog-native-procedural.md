# C++ public-frontier reference for SoG–PDCFR+

This PR stacks on #72 and integrates the pinned #73 C++23 game rules. It extends the existing terminal boundary contract with a two-seat public boundary. The two values must be represented separately because learned conditional continuation values may be non-zero-sum at a concrete history.

For each seat update, the forward procedural walk follows the active public tree and collects the exact realization factors from the compatible histories. A stopped nonterminal observation is queried once per pass. The reverse walk pools action counterfactual values in reverse history order and backs up each seat's conditional value in action-slot order. At a chance node the conditional probability of an edge is the ratio of child to parent absolute chance. At a decision it is the current policy of that phase. No complete history tree is stored.

For a hero h, the opponent's value at a reached history x is handed off with the weight w_t times its absolute chance and the hero's realization reach of that half-round. Summation over compatible histories and division by the total round weight take place on the existing continual-resolving path. The Python controller retains the opponent gadget, strategic state, PUCT and random stream, and the final continual-resolving readout. The active set gates the traversal by public observation. The search solver still performs one PUCT growth step per complete strategic round.

## Differential

The exact test compares native and Python forward and reverse passes inside the same optimizer. It checks every action-CFV vector, counterfactual mass, own reach representative, cap term, policy snapshot and expansion. There are eight 33-simulation local solves across both seats and seeds 0 and 42, including downstream gadget entry with nonuniform and zero type reach. It also checks two complete 17-simulation deployments and uses the independent exhaustive scorer. The original Python versus materialized reference tests remain unchanged.

Build from the repository root with CMake and pybind11:

```sh
cmake -S cpp -B build-cpp -DNEGAMIX_BUILD_PYTHON=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpp -j 2
PYTHONPATH="$PWD/build-cpp:$PWD/training" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m unittest -v test_sog_native_frontier test_sog_procedural
```

## Initial throughput

The frozen CVPN comparison used complete two-seat construction and identical work at fixed simulation counts. At 17 simulations, procedural Python took a median 4.281 s, the native frontier took 0.947 s and the materialized Numba control took 0.067 s. All three produced an exact two-resolver seed mixture of 130.828 mBB/hand at that fixed budget. The native frontier was 4.5× faster than the original procedural Python reference. The materialized compiled path was 14.2× faster than the native-frontier path at this budget. Readout, PUCT and local row updates are still in Python. The measured result concerns the complete hybrid solver.

At a common 1.25 s wall ceiling the greatest tested feasible schedules were 5, 17 and 256 simulations respectively, with exact mixture exploitability 499.876, 130.828 and 5.936 mBB/hand. The paired raw measurements, larger budget ceilings and switch to native NNUE inference are in [the stacked continuation comparison](https://github.com/rhalbersma/negamix/pull/75).
