<!-- SPDX-License-Identifier: BSL-1.0 -->
# LD4 external reference: upstream ReBeL 1x4f on CPU

This document reproduces upstream ReBeL on one die with four faces. Everything was run from upstream [facebookresearch/rebel](https://github.com/facebookresearch/rebel) at `7960a42`, in scratch, CPU-only.

LD4 in Negamix is Codex's (#128). This document is an **independent cross-check plus an external baseline**, not a second implementation.

Tags: **[source]** read in code; **[run]** executed; **[inferred]** reasoning. Paths are upstream-relative.

Artifacts in `ld4-upstream/`:
- `ld4_crosscheck.json` and `codex_claims_crosscheck.json`;
- `eval_summary.json`;
- `checkpoints.sha256`;
- the build-compatibility patches, Apache-2.0 (see `NOTICE`).

## 1. Cross-check of Codex's LD4 claims (#128 at `5aa33cc`)

A small driver linked against upstream's `liars_dice_lib` checked each claim. **All agree.**

| Claim | Verdict | Evidence |
|---|---|---|
| Player 0 starts; turns alternate | agree | `csrc/liars_dice/liars_dice.h:102-107,121-129`; `liars_dice_test.cc:96-102` [source] |
| Quantity 1–2; bids ordered by quantity then face; strictly increasing | agree | `liars_dice.h:55,74-80,110-115` [source] |
| Challenge after every bid; forced after the top bid; **not legal as the first action** | agree | root legal range [0,8], i.e. liar excluded; after the top bid the range is [8,9], i.e. liar only [run]; `liars_dice.h:112-114` |
| Face 4 is wild | agree | `liars_dice.h:58,87`. Always on. A bid on the wild face counts the wild dice once [source] |
| A bid is true iff the matching dice across both hands reach the quantity | agree | `subgame_solving.cc:765-789` [source]; 128/128 (bid, deal) pairs match [run] |
| Payoff: ±1 per game, zero-sum, +1 to the winner of the challenge | agree | `subgame_solving.cc:80-98,285-293`. Not ±2, and not per die [source] |
| 16 equiprobable deals | agree | `liars_dice.h:56`; `subgame_solving.h:112-117` [source] |
| 8,177 histories; 4,096 decisions; 4,080 terminals; 256 public decision states; 512 infosets per seat; 1,021 sequences per seat | agree | `unroll_tree` gives 511 public nodes = 256 decision + 255 terminal; max depth 9 [run] |
| Game value +0.0625 for player 0 | agree | Upstream linear CFR at 2²⁰ iterations brackets v₀ ∈ [0.0624973, 0.0625001]; linear FP gives [0.0624984, 0.0625006] [run] |
| Uniform-profile best responses 0.6837053571428571 and 0.6264136904761903 | agree to 6e-9 | Exact rationals 3063/4480 and 8419/13440 match Codex. Upstream prints 0.68370536339 and 0.62641369261. The difference comes from a `float` cast at `subgame_solving.cc:785` [run; cause inferred] |

**Information state.**
- Rules and payoffs depend only on the last bid.
- Upstream's value-net query is 19 floats: the last-bid one-hot (9), actor, traverser, and the two 4-way beliefs. This matches the 256×19 first layer of the checkpoint.
- Strategies, Bayes updates and exploitability all use the full-history tree. So the effective information state is (private die, full bid path), which is Codex's modelling [source].
- The paper's input-size formula does not match the code [source].

**Extra parity fixtures for Codex:**
- Uniform-versus-uniform value for P0 = −1/64 exactly. Upstream gives −0.0156249983.
- Upstream full-game linear CFR at T = 1,024: exploitability 5.153e-4 (BRs 0.062530 / −0.061499).
- Upstream full-game linear FP at T = 1,024: exploitability 0.01181.

**Units.** Upstream "exploitability" = (BR₀ + BR₁)/2, i.e. half of NashConv, in ±1 game units (`subgame_solving.cc:802-821`). 1 milli-native = 0.001.

## 2. Pretrained checkpoints

- URL prefix: `http://dl.fbaipublicfiles.com/rebel/liarsdice_ckpt/` (`scripts/eval_all.py:38-39`). No host was blocked.
- The archives are TorchScript with CUDA-stored tensors. They load on CPU with a map-location patch.
- SHA-256 hashes for `1x4f_{cfr,fp}_{980,1000,1020}.ckpt` are in `ld4-upstream/checkpoints.sha256`.
- The repository states no expected values. Paper Table 2 (arXiv 2007.13544v2) gives, for 1x4f:

| Method | Exploitability |
|---|---|
| Full-game FP | 0.012 |
| Full-game CFR | 0.001 |
| ReBeL FP | 0.041 |
| ReBeL CFR-D | 0.017 |

## 3. CPU build: build-compatibility patches only, no semantic change

**Environment:** Python 3.13.18, torch 2.15.0+cpu, g++ 13.3, cmake 3.28.

**Patches:**
1. `CMakeLists.txt`:
   - minimum CMake version 3.18;
   - drop `-D_GLIBCXX_USE_CXX11_ABI=0`;
   - link `libtorch_python` into `rela`.
2. `subgame_solving.cc`: add `#include <fstream>`.
3. `real_net.cc`: load checkpoints to CPU. The default device was hardcoded to `"cuda"` at `:131`; it now falls back to CPU.
4. pybind11: the pinned version, v2.3, fails on Python 3.13. Bumped to v3.1.0, with explicit module-suffix cmake flags.
5. `cfvpy/selfplay.py:186`: skip the "≥2 GPUs" assert when `cpu_gen_threads > 0`.
6. `heyhi/__init__.py`: tolerate a missing `squeue`.
7. Python environment:
   - omegaconf 1.4.1;
   - the hydra fork `akhti/hydra@79d7898`, patched for Python 3.12+ (`find_module` was removed);
   - the pytorch-lightning fork `akhti/pytorch-lightning@ec1aa96`;
   - test-tube 0.7.5 and supporting packages.

**Result:** all 29 upstream gtests pass [run]. `gen_benchmark` was not built: it has an unpatched link error.

## 4. Evaluation reproduction (CFR-D checkpoints)

Command (as in `eval_all.py`): `recursive_eval --mdp_depth 2 --subgame_iters 1024 --num_repeats 1024 --cfr`, run with nice 19, BLAS single-threaded and 2 worker threads.

| Checkpoint | Sampled-mixture exploitability | Wall |
|---|---|---|
| cfr_980 | 0.007476 | 945 s |
| cfr_1000 | 0.012900 | 972 s |
| cfr_1020 | 0.013084 | 971 s |
| **Mean** | **0.01115** (paper: 0.017) | |

- **What the number is.** Each figure is an exact full-tree best response against the reach-weighted mixture of 1,024 sampled recursive strategies. That makes it an **estimate**, upward-biased relative to the ReBeL policy's expectation. It is not a certificate.
- **Full-tree linear CFR** at T = 1,024: 5.15e-4, matching the paper's 0.001 [run].
- **Unresolved:** why our mean is below the paper's figure. Candidates are torch version, float paths, or the released checkpoints differing from the paper's.
- **Not run:** the three FP checkpoints (paper 0.041). They take about 16 min each.
- **Work per repeat** [inferred from code]:
  - 128 subgame solves;
  - about 681 CFR iterations per solve (linear-even t);
  - about 87k CFR iterations and about 87k batched net calls;
  - about 1.9 thread-seconds, measured.

## 5. Smallest CPU training run (smoke test: full loop exercised)

**Command:**

```
run.py --adhoc --cfg conf/c02_selfplay/liars_sp.yaml env.num_dice=1 env.num_faces=4 env.subgame_params.use_cfr=true selfplay.cpu_gen_threads=1 device=cpu data.train_epoch_size=2048 max_epochs=21
```

**Defaults versus overrides.**
- The yaml's executable default is **FP**. `use_cfr=true` is the README's override.
- Scale changes:
  - generation threads: 60 → 1;
  - device: cuda → cpu;
  - epoch size: 25,600 → 2,048;
  - maximum epochs: 10,000 → 21.
- Everything else is unchanged: batch 512, train/gen ratio 4, replay, lr and the model.

**Result** [run]:
- The full loop ran in 490 s wall on about 2 cores: generation → replay (12,066 samples) → training → checkpoints at epochs 0, 10 and 20 → evaluation.
- Generation throughput: **24.9 samples/s per generation thread**. That is about 12.5 CFR subgame solves/s, or about 12.8k CFR iterations/s. An SGD step takes about 10 ms.
- Exploitability as logged by the trainer (average-strategy assembly): 0.66 at epoch 0, 0.52 at epoch 20.
- `recursive_eval` of the epoch-20 network with 64 repeats: 0.555.

**Full-run extrapolation** [inferred]:
- Reaching epoch 1000 needs 6.4M samples, about **71 generation thread-hours**.
- On wall clock that is about 1.2 h with upstream's 60 threads, if scaling is linear.
- Training itself takes about 10 CPU-minutes.
- Each evaluation takes about 32 thread-minutes.
- An upstream-faithful full LD4 reference run is therefore feasible but not small. On this container's 4 cores it would take about 18–24 h of wall time.

## 6. Implications for the roadmap

- **L3 parity references** (filled in `roadmap.md`):
  - full tree 5.153e-4;
  - ReBeL CFR-D 0.01115 measured, against the paper's 0.017;
  - ReBeL FP 0.041, paper value only;
  - cost 24.9 samples/s per generation thread.
- **Gate fixture F10 tolerance.** Upstream evaluates win probabilities in `float`, so F10's parity tolerance is relaxed from 1e-9 to 1e-8. Our exact rational fixtures stay exact.
- **Exact LD4 is already reproducible on both sides.** Codex's LP value and best responses agree with upstream's C++. That supports using LD4 as the bridge game for L3.
