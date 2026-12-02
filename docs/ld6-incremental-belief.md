# Incremental log beliefs in LD6

PR #85 is frozen at `9a454089a08e813e8fe82d1ebad937a02fdd15ed`. This study reuses the native procedural PDCFR+ prefix solver in #83 and the two frozen untrembled D-factors networks. The only search input changed is the inference range presented to the value head. The solver computes its usual FP64 sequence reaches, chance weights, zero-mass rules and counterfactual backups. The policy head does not drive this prefix solver. No network was trained for this experiment.

## Representation and error bound

At public history \(h\) each player carries one factor over its ordered private die-roll history. The root has six channels for seat 0 and one channel for seat 1. Given the public action \(a\), multiply the acting seat's factor by its private-type likelihood \(\pi(a\mid h,t)\). On an accept, that seat receives a fresh uniform die and its channels map to \(6t+d\), with \(0\leq d<6\). The common log chance term cancels under factor normalization. Conditional on the public history the joint LD6 posterior is the product of the two normalized factors. Neither traversal nor encoding allocates a joint table. An action with zero likelihood removes that channel exactly. A public state with an empty factor has no normalized joint posterior.

| Mode | Log-distance encoding | Support |
| --- | --- | --- |
| Exact | FP64, recentered by the largest live log weight | \(-\infty\) |
| Clipped | uint8, 1/8 nat per step, saturates at 31.875 nats | Packed mask |
| Adaptive | uint8, widens to uint16 at the same step, escapes to FP64 when the rounded distance exceeds 8191.875 nats | Packed mask for integers |
| Fine | uint16, 1/256 nat per step, escapes to FP64 beyond the representable grid | Packed mask for integers |

Adaptive and fine select the representation before storing the rounded codes. A uniform private roll clones the values and support without an additional rounding step. Fixed-point values can be recentered or narrowed on the next action. Log storage retains even a positive weight whose exponent underflows in FP64.

Let \(\ell_s\) and \(\hat\ell_s\) be exact and encoded log weights on common support. Use the gauge-independent error \(D_s=\operatorname{osc}(\hat\ell_s-\ell_s)\), where oscillation is maximum minus minimum. Multiplying both by the same action likelihood adds identical logs and restricts to a common support, so it cannot increase \(D_s\). A uniform roll copies the differences. Recentering only adds constants. An unsaturated nearest-grid encoding at step \(q\) adds a rounding difference in \([-q/2,q/2]\) in each coordinate, so its contribution to \(D_s\) is at most \(q\). Thus \(D_s\leq D_{s,0}+\sum_j q_{s,j}\), using zero quantum at FP64 steps. In floating point, if the per-step arithmetic error in the log difference is bounded by \(\delta_{s,j}\) in absolute value, add \(2\sum_j\delta_{s,j}\). The tests use a small explicit floating-point tolerance.

For the product, log differences add and their oscillation is at most \(D=D_0+D_1\). Conditioning on any common nonnegative likelihood, including a nonfactorizing card-removal mask, cannot increase that bound. After normalization the likelihood ratio \(R\) lies in \([a,b]\) with mean one and \(b/a\le e^D\). The chord of \((R-1)_+\) gives \(\operatorname{TV}\le(1-a)(b-1)/(b-a)\). Maximizing over the interval endpoints gives \(a=e^{-D/2}, b=e^{D/2}\) and the sharp \(\tanh(D/4)\) bound. This controls the encoding error for the same likelihood path. Search feedback can change the likelihood path itself and requires a separate deployment comparison. Saturation breaks the per-step rounding hypothesis.

## Experimental controls

- Replay six archived exact PDCFR+ strategies across all 95 LD6 public states. Compare FP64 factors with marginals independently pooled from the materialized chance histories. Audit the quantized support and posterior bound.
- Replay the #85 Leduc hand verbatim with its public-board compatibility mask. The 6-byte Leduc representation saturated both factors. The favored rank in both factors was incompatible with itself, exposing previously clipped tails.
- In an LD6 stress test, initially positive channels differ by 10 nats and have log weights of −80 and −90 or −9000 and −9010. Later likelihoods rule out the leader and expose the tails. The expected favored probability is about 0.999955 in both cases.
- With frozen seed 0 and seed 42 NNUE value heads, run the unchanged #83 optimizer at public depths 3 and 7 for 16, 64 and 256 rounds. Compare native sequence-gathered inputs with exact propagation and all compact variants. The same converged reference serves as the initialization and the below-horizon policy. Score the stitched average externally using exhaustive two-seat best responses. The materialized evaluator is a diagnostic independent of the procedural search traversal.
- At obs 2, measure #84's fixed-exploiter D1 improvement for the defender (seat 1) against seat 0's exact best response, with fixed and reoptimized defender continuations. Save the private-type conditional gaps, counterfactual masses and exploiter reach. Also report seat 1's accept-minus-doubt entry margins under its own exact best response at obs 1. The exact blueprint and a version forced to claim six at obs 2 provide negative and positive controls. Archived #80 final profiles provide additional context.

The finite search experiment tests whether encodings change a fixed harness. Depth-7 results start from an almost-converged blueprint and are insufficient evidence of cold-start search scaling or off-path safety in a new game.

## Results

The six policy replays checked 570 public states per encoding. The largest FP64 posterior TV against independent chance-history enumeration was 4.28e-15.

The archived Leduc posterior error was 0.749590 TV with coarse clipping, 9.15e-6 with adaptive range and 3.06e-7 with fine precision. On the LD6 synthetic tails the clipped errors were 0.74995 and 0.49995. The other modes recovered both conditioned posteriors to reported FP64 precision. The adaptive mode also widened in the real depth-7 search.

| Encoding | Worst replay TV | Worst search TV | Max deployed row TV vs. gathered | Largest absolute exploitability change vs. gathered |
| --- | ---: | ---: | ---: | ---: |
| gathered | Reference | Reference | 0 | 0 |
| exact | 0 | 0 | 1.61e-13 | 1.39e-16 |
| clipped | 0.0429 | 0.0352 | 0.996 | 0.0423 |
| adaptive | 0.0429 | 0.0352 | 0.996 | 0.0423 |
| fine | 0.0013 | 0.00112 | 0.0221 | 2.77e-05 |

Worst search TV is on the encoding’s own current-policy path, compared with exact propagation under the same likelihoods. Replay and search TV are joint measures. Exploitability is the half-sum of the two exact best-response values in LD6’s native utility units, with wins and losses valued at ±1. The gathered and incremental FP64 controls agreed within roundoff for all deployed policies.

| Encoding | Depth 3 time, 256 rounds (s) | Depth 7 time, 256 rounds (s) | Depth 7 frontier factor bytes | Depth 7 factor payload bytes | Full-game DFS path factor bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| gathered | 0.14 | 0.86 | 0 | 0 | N/A |
| exact | 0.422 | 1.4 | 11600 | 7200 | 10552 |
| clipped | 0.636 | 1.75 | 8225 | 1025 | 4910 |
| adaptive | 0.611 | 1.77 | 8261 | 1061 | 4910 |
| fine | 0.661 | 1.68 | 9125 | 1925 | 5943 |

The DFS path column measures the separate full-game replay. Factor bytes include the Python factor objects and owned NumPy arrays. Frontier bytes count distinct factors alive in the evaluator batch before decoding. The payload omits object headers. In shallow depth-3 search, fine used 6,020 bytes versus 4,480 for FP64 because masks and Python array headers dominated.

Native strategic memory was 163,920 bytes at depth 3 and 349,920 at depth 7 for every mode, including the blueprint, prefix optimizer and clocks. Each incremental mode additionally allocated a 155,520-byte full policy export per half-round. Native reach and CFV buffers remained allocated. Depth 7 also copied 17,280 bytes of range and mass requests into Python and decoded an 8,640-byte factor batch in every mode. Those figures track specific live allocations rather than whole-process peak RSS. The materialized exact-response evaluator allocated 21,542,605 bytes of history arrays separately from the native procedural solver’s reported memory. This prototype reduces encoded factor payload, but increases search memory and wall time compared with native gather.

Times are single-threaded on an AMD EPYC 9V74 host. They include per-search setup, native traversal and copies, inference, and stitched-policy readout. Shared model/reference loading and diagnostic scoring are excluded. Both per-seat work and phase timings are in the raw traces.

![Exploitability versus search time](../results/ld6-incremental-belief/search-time.png)

### Obs 2 deterrence

The unconstrained exact best response had zero obs-2 reach and zero fixed/reoptimized D1 in all 60 runs, so that comparison alone could not distinguish the encodings. The positive control that always claims six at obs 2 had best-response reach 0.5 and fixed D1 0.667. To inspect the otherwise unused route, compare the counterfactual value of opening with claim one to the best alternative for each of the six initial rolls. Positive gaps deter the opening. The forced-entry D1 keeps claim one fixed and optimizes the exploiter’s continuation. It is a vulnerability stress test even when the opening remains deterred.

| Encoding | Minimum opening deterrence margin over that encoding’s runs | Largest forced-entry fixed D1 over tested runs |
| --- | ---: | ---: |
| gathered | 0.0142 | 1 |
| exact | 0.0142 | 1 |
| clipped | 0.0142 | 1.01 |
| adaptive | 0.0142 | 1.01 |
| fine | 0.0142 | 1 |

At depth 3, 256 rounds, seed 0, coarse rounding raised exploitability from 0.1008 to 0.1432 without requiring clipping at that depth. At depth 7, 256 rounds, the two gathered runs reached 1.13e-7 and 2.53e-8, and coarse and fine were close despite a much larger worst posterior error for coarse. Fine limits the observed error and retains the tail odds in the clipping witness, but the costs and shallow sensitivity favor keeping the exact gather as the deployment reference. The compact encodings remain research controls.

Archived measurements include the [search grid](../results/ld6-incremental-belief/search.jsonl), [replay and deterrence controls](../results/ld6-incremental-belief/replay.json), [native reference storage](../results/ld6-incremental-belief/native-evaluation-storage.json).

## Reproduction

From the branch root, use Python with PyTorch, NumPy, Numba and Matplotlib, and a C++23 compiler. The reference source and frozen weights stay on their original commits.

```bash
git fetch origin refs/pull/83/head refs/pull/84/head refs/heads/claude/ld6-nnue
scratch=$(mktemp -d)
mkdir -p "$scratch"/{native,weights,build,mpl}
git archive d1d75908c055e9c6a19f04e71fad74c813a60bb0 cpp/include cpp/python/search_module.cpp |
  tar -x -C "$scratch/native"
git archive dd4f3db85222bbaeaae1a630bd28390a93d2b20f results/ld6-nnue/D-factors |
  tar -x -C "$scratch/weights"
git show b2a66c5b1b5e8ed684e6dd06a43c7333316f025a:results/mmd-offpath/ld6/finals.npz > "$scratch/failed.npz"
torch_include=$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "include")')
c++ -O3 -std=c++23 -ffp-contract=off -fno-fast-math -shared -fPIC -fvisibility=hidden \
  $(python3-config --includes) -I"$torch_include" -I"$scratch/native/cpp/include" \
  "$scratch/native/cpp/python/search_module.cpp" \
  -o "$scratch/build/negamix_search$(python3-config --extension-suffix)"
export PYTHONPATH="$scratch/build:$PWD/training"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$scratch/mpl"
python -m unittest -v training/test_ld6_incremental_belief.py
python training/bench_ld6_incremental_belief.py \
  --weights "$scratch/weights/results/ld6-nnue/D-factors" --offpath-control "$scratch/failed.npz" \
  --output results/ld6-incremental-belief
python training/plot_ld6_incremental_belief.py results/ld6-incremental-belief/search.jsonl
```
