<!-- SPDX-License-Identifier: BSL-1.0 -->
# F10 diagnostic builds (three configurations)

The driver is `docs/l-series/ld4-upstream` scratch `tools/ld4_crosscheck.cc`, a scratch file that is not upstream code. It is linked against the
unmodified upstream `liars_dice.cc` and `subgame_solving.cc` at facebookresearch/rebel 7960a42, with the build-compat
patches from `docs/l-series/ld4-upstream/`. The compiler is the system `c++` with torch from the Python site-packages.

Common flags for all three configurations: `-std=gnu++20 -fPIC -mcmodel=medium`, plus the torch includes and defines from upstream's CMake.

| config | flags | meaning |
|---|---|---|
| c1_native_O3 | `-O3 -march=native` | upstream's CMake flags (FMA contraction on); reproduces the archived 5.153e-4 |
| c2_native_O3_nofma | `-O3 -march=native -ffp-contract=off` | same build, without FMA contraction |
| c3_generic_O2_nofma | `-O2 -march=x86-64 -ffp-contract=off` | generic ISA, no FMA available |

Run: `OMP_NUM_THREADS=1 nice -n 19 ./<config> 1024 > <config>.json`.
