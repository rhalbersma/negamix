# Native exact-belief NNUE in SoG–PDCFR+

The growing public tree, PUCT score and sampling, phase order, realization averaging, and continual-resolving handoff are from the SoG optimizer and procedural references (#70 and #72). The native frontier library from #74 uses the C++23 game rules from #73. CVPN is the SoG continuation reference in the traversal comparison. NegamixNNUE is a separate, frozen model comparison.

## Boundary adapter

The pinned checkpoint is the Leduc seed-0 `E-quantal-log-1024` checkpoint from #66 (commit `bede711ecb95231e40e8a7cc24eb9b9bdaa40261`). The SHA-256 of the checkpoint bytes is archived in the benchmark metadata. Its value head predicts type-conditional continuation values normalized by the maximum absolute game payoff. The adapter restores native big-blind units before backup. The policy head supplies the acting player's legal-action prior, including all three private ranks. A private rank selects an output at a history. It never enters the public transformer.

The loader verifies that the checkpoint encoder and procedural rules agree on per-observation actor, legal-action mapping, and exact deal probabilities. The archived encoder constructs a temporary materialized game during setup to recover its feature vocabulary. Only the public observation inputs and checkpoint weights are retained by the native network. The comparison also constructs the reference PyTorch encoder and an independent exact evaluation tree.

Each public observation inherits the raw transformer accumulators from its preceding public decision. A bag multiset difference adds and removes feature embeddings in both perspectives. The result is cached with the clipped shared latent. All subsequent exact-range queries at the observation reuse that latent. The cache is indexed by the 96 public observations, with no private history or persistent strategic state. Each cache slot holds 512 accumulator and 64 hidden FP64 values, plus a validity flag. A different checkpoint owns a different cache.

For each query the native network masks and normalizes both supplied exact range factors independently. It multiplies their outer product by absolute chance compatibility and normalizes nonzero joint mass. Zero joint support remains zero. The cached latent, exact factors and joint matrix feed the strategic layer and the value and policy heads. The learned belief head is bypassed. The resolving frontier retains the SoG convention for a zero opponent range and multiplies per-history conditional continuation values by absolute chance and the appropriate realization reach during backup. Per-iterate handoff still uses the opponent half-round with the outer optimizer's realization weights.

## Verification

The native transformer and dense reductions may round differently from PyTorch. An independent PyTorch differential covers every public observation, incompatible deal support, and zero factors. The direct and continually resolving tests compare the same frozen checkpoint and the same exact factors. Across seeds 0 and 42 and budgets 0, 5 and 17, expansion decisions and traversal work were identical. The largest observed deployed-policy deviation was about 4.1e-9, compared with about 6.3e-15 in the conditional values at the inference boundary. The deployed tolerance is 1e-8. Lower-precision changes or different refinement depths need their own parity checks.

## Reproduction

From this repository root, with the archived checkpoints available:

```sh
cmake -S cpp -B build-cpp -DNEGAMIX_BUILD_PYTHON=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpp -j 2
export PYTHONPATH="$PWD/build-cpp:$PWD/training"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_sog_procedural test_sog_native_frontier test_sog_nnue_boundary
python training/benchmark_sog_native.py --output /tmp/sog-native-deployment.jsonl
mkdir -p /tmp/sog-native-report
cp /tmp/sog-native-deployment.jsonl /tmp/sog-native-report/deployment.jsonl
python training/report_sog_native.py /tmp/sog-native-report
```

The benchmark uses two independent resolver seeds (0 and 42) and both seats. The clock covers complete two-seat policy construction, including all local resolves, continual-resolving overhead and model calls. Shared setup and one-time JIT or framework warm-up are recorded or run before timing. Exact best-response evaluation is outside the search clock and uses the independent materialized game. One Negamix mBB equals two SoG milli-chips. The exact realization-mixture exploitability and mean of individual resolver exploitabilities are recorded separately.

The wall comparison uses the largest tested fixed simulation count that both resolver seeds completed inside each common wall ceiling. It does not choose the row with the best observed exploitability. This is a fixed-schedule comparison, with unused time between sampled schedules. Individual policy construction times, visits, expansion work, and timed inference are in the raw records. Inference time covers the boundary decoder including its dispatch, with public reach aggregation outside the inference clock. No reported time is for playing a single online decision.

## Results

At 17 simulations, the native frontier with CVPN constructed the same policy in 0.947 s versus 4.281 s in procedural Python and 0.067 s in materialized Numba. On this two-seed workload those times correspond to approximately 794,000, 176,000 and 11.25 million history visits per second, respectively. Within the native frontier controller, replacing PyTorch NNUE with incremental C++ NNUE reduced time from 3.490 s to 0.888 s. The measured decoder cost per actual query fell from about 178 to 4.2 µs, including invocation and result conversion. At 64 and 128 simulations the frozen native and Torch seed-mixture scores differed by 0.08 and 0.17 mBB/hand respectively. The tolerance-tested deployment parity gate covers the stated budgets through 17.

| 1.25 s wall ceiling | Simulations | Measured median (s) | Exact mixture (mBB/hand) |
| --- | ---: | ---: | ---: |
| Procedural Python, CVPN | 5 | 0.962 | 499.876 |
| C++ frontier, CVPN | 17 | 0.947 | 130.828 |
| Materialized Numba, CVPN | 256 | 0.959 | 5.936 |
| C++ frontier, native NNUE | 17 | 0.888 | 215.324 |
| C++ frontier, PyTorch NNUE | 5 | 1.161 | 681.144 |

The frozen exhaustive-training checkpoint gives 1.883 mBB/hand at zero search. At 17 simulations it gives 215.324 mBB/hand, at 33 it gives 157.837, and at 256 it gives 49.517. The checkpoint was supervised on globally generated strategy-conditioned continuation targets. The SoG CVPN learned on finite continuation queries generated by the search actor. The frozen comparison changes the target distribution, value predictions, and policy predictions together. It is a negative search control for this checkpoint.

## Frozen head substitution

Each arm uses exact public factors and the same native frontier, optimizer, growing-tree allocator, and weighted per-iterate handoff. The frozen models are queried at the factors generated by that arm. The handoff can respond to the head swap through the normal resolve recurrence.

| Conditional values | Expansion prior | 17 sims (mBB/hand) | 64 sims (mBB/hand) |
| --- | --- | ---: | ---: |
| CVPN | CVPN | 130.828 | 44.922 |
| CVPN | NNUE | 151.491 | 39.016 |
| NNUE | CVPN | 214.201 | 144.000 |
| NNUE | NNUE | 215.324 | 171.095 |

The larger degradation follows the NNUE value head for this pair of seeds. The prior has a smaller, budget-dependent effect. The value swap changes both the continuation backup and the cap messages subsequently produced by that backup. The factorial alone cannot isolate those two paths.

```sh
python training/ablate_sog_nnue_heads.py --output /tmp/sog-nnue-head-controls.jsonl
```

[Raw deployment data](../results/sog-native-nnue/deployment.jsonl) · [Head substitutions](../results/sog-native-nnue/head-controls.jsonl) · [Matched wall ceilings](../results/sog-native-nnue/matched-wall.csv) · [Wall-clock plot](../results/sog-native-nnue/wall-exploitability.png)

## Frozen search-budget extension

| Simulations per resolve | Exact mixture (mBB/hand) |
| --- | ---: |
| 0 | 1.883 |
| 33 | 157.837 |
| 100 | 116.395 |
| 300 | 31.897 |
| 1,000 | 20.484 |

More search recovers much of the initial deterioration but remains 10.9× more exploitable than the direct frozen policy at 1,000 simulations. Evaluation used the same two resolver seeds and per-iterate handoff. [Raw extension](../results/sog-native-nnue/frozen-extension.jsonl)

```sh
python training/benchmark_sog_native.py --frozen-extension --output /tmp/sog-nnue-frozen-extension.jsonl
```

## CFV handoff control

The profile-handoff arm from the original SoG ablation forms the next cap from the final realization-average profile's continuation values, with the same absolute chance and hero reach normalization. It changes only the outgoing cap construction. The main four head arms retain per-iterate handoff.

| Frozen predictor | Per-iterate, 17 | Profile, 17 | Per-iterate, 64 | Profile, 64 |
| --- | ---: | ---: | ---: | ---: |
| CVPN | 130.828 | 124.390 | 44.922 | 40.170 |
| NNUE | 215.324 | 242.861 | 171.095 | 149.514 |

Values are exact seed-mixture exploitability in mBB/hand. The profile control changes the NNUE result by 22–28 mBB in these tests and the frozen NNUE remains worse under either handoff. This distinguishes sensitivity to outgoing cap construction from the larger value-head gap measured within the unchanged per-iterate protocol. These are two-seed frozen controls.

```sh
python training/ablate_sog_nnue_heads.py --profile-control --output /tmp/sog-nnue-profile-control.jsonl
```

[Profile handoff raw results](../results/sog-native-nnue/profile-control.jsonl)
