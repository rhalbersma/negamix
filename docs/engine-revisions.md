# Engine revisions

The native engine (`cpp/`, header-only `negamix::negamix`, Python modules `negamix_cpp` and `negamix_search`) carries one version string:
- `negamix::engine_version` in `cpp/include/negamix/version.hpp`;
- the CMake package version (`project(negamix_cpp VERSION …)`);
- `engine_version` on both Python modules.

A test (`cpp/tests/test_subnormal.cpp`) asserts the constant and the package version agree.

**Scheme**, `MAJOR.MINOR.PATCH`:
- **PATCH:** a correction that leaves every output bitwise unchanged wherever the previous revision was well-defined. It changes outputs only where the previous revision produced inf or NaN, or violated its documented semantics.
- **MINOR:** new behaviour or deliberate numerical changes.
- **MAJOR:** interface changes.

## Revision ledger

| Version | Commit | Status | Change |
| --- | --- | --- | --- |
| 0.1.0 | 78c19ed (`claude/native-search-s7`) | **pinned calibration reference, immutable** | S7 head. The engine pinned by #105 (`S8_REF`) and used by #107, #108 and the S0 driver. The version constant did not exist yet, so 0.1.0 is assigned retroactively. |
| 0.1.1 | this branch (`claude/engine-subnormal-fix`) | new revision, **not certified** | Exact rescaling of a positive subnormal range maximum in `ContinuationSolver::set_ranges` (below). |

**78c19ed stays the pinned calibration reference.**
- This revision does not migrate #105, #107 or #108.
- Their pins, drivers and evidence keep 78c19ed.
- Migrating any of them to 0.1.1 is coordinated with Codex after 0.1.1 is certified through #105's gates.
- Nothing here claims certification.

## 0.1.1: subnormal range maxima

**Defect (0.1.0).**
- `ContinuationSolver::set_ranges` (`cpp/include/negamix/search/evaluators.hpp`) rescales each seat's ranges by `scale = 1. / top`.
- For a positive maximum `top < 1/DBL_MAX ≈ 5.56e-309` (subnormal), the reciprocal overflows to inf. The rescaled ranges become inf or NaN, the rival's masses become inf/NaN, its typed values NaN, and the gap NaN.
- A reached state therefore reads as unreached, and `Local.solve` returns NaN values.
- Found by the adversarial oracle tests of #109 (`claude/native-adversarial`, `training/test_adversarial_oracles.py`, pinned there as an expected failure).

**Fix (minimal).**
- If `1. / top` is finite, the 0.1.0 path (`x * scale`) runs unchanged, bit for bit.
- Only when it overflows are the ranges divided, `x / top`. That is exact, lies in [0, 1], and maps the maximum to exactly 1.
- `x / top` is deliberately not used everywhere: for ordinary ranges it can differ from `x * (1/top)` in the last ulp, which would break bitwise parity with 0.1.0.

**Other normalisations checked; none needs the change.**
- `value_discrepancy` (evaluators.hpp, ~1208–1213) and `WindowSolver::solve` (`window.hpp`) already divide by the maximum.
- The remaining reciprocals in the engine are `1 / count` (uniform policies) and `p / mass` with `mass > 0` (`numeric.hpp`, `optimizer.hpp`), which cannot overflow.
- `cpp/python/*.cpp` has no range reciprocals.
- Raw (unrescaled) subnormal ranges can make the boundary contract's masses M underflow to exactly 0. Such a type's value is then ignored by the documented convention (M = 0). Its counterfactual contribution c·x·v underflows too, so this is consistent and was left unchanged.

**Semantics.**
- A positive range, however small (subnormal included), is a reached seat with well-defined, scale-invariant values.
- Only an all-zero range is the unreached convention: zero joint mass, NaN gap, zero rival masses and values.

## Floating-point environment

- **Compiler flags.** No preset or target enables fast math:
  - GCC and Clang get `-ffp-contract=off -fno-fast-math` through the `negamix` interface target;
  - MSVC gets `/fp:precise`;
  - no preset adds `-ffast-math`, `-Ofast` or `/fp:fast` (checked).
  - Note that linking with `-ffast-math` would set FTZ/DAZ process-wide on x86 through `crtfastmath.o`; nothing here does.
- **FTZ/DAZ policy.**
  - The engine neither changes the floating-point environment nor refuses to run under FTZ/DAZ. Bitwise parity and exactness statements hold with FTZ and DAZ off, the default of every supported compiler and platform.
  - Under **DAZ**, a subnormal input reads as zero, so a range whose positive entries are all subnormal **follows the zero-range (unreached) convention**. That is the defined result under DAZ.
  - Under **FTZ**, subnormal intermediate results flush to zero.
  - Normal-range evaluations under FTZ+DAZ remain finite and agree with each other bitwise in the tested cases. They are not claimed bitwise equal to the FTZ/DAZ-off results in general.
- **Tested.** On x86 (GCC, Clang and MSVC), `test_subnormal` sets MXCSR FTZ and DAZ (`_mm_setcsr`), checks that DAZ is effective, and asserts:
  - the zero-range convention for subnormal maxima;
  - unchanged scale invariance for normal maxima (DBL_MIN, 1e-300, 5.6e-309 just above 1/DBL_MAX, ordinary).
  - On a target without MXCSR the FTZ/DAZ cases are skipped, with a message.

## Tests

**`cpp/tests/test_subnormal.cpp`** (CTest; run by every `cpp.yml` job: GCC and Clang Release and sanitizer builds, and Windows MSVC).
- Cases: Kuhn d1 and Leduc d2, every boundary state, both seats.
- Range maxima: 1, 0.37, DBL_MIN, 1e-300, 5.6e-309 (just above 1/DBL_MAX), 5.5e-309 (just below), 1e-310, 1e-320, and 4.9e-324 (the smallest subnormal).
- **Scale invariance:** {top, 0, top, …} against {1, 0, 1, …}. Bitwise wherever rescaling is exact (the division path, powers of two), otherwise to a relative 1e-12. General tiny ranges are compared against the same ranges scaled by an exact power of two.
- **Zero against positive subnormal**, both directions, plus the FTZ/DAZ cases above.
- **Engine version.**
- The test fails on 0.1.0 and passes on 0.1.1. It was run locally with GCC Release, Clang Release and the GCC sanitizer build; MSVC runs in CI.

**`training/test_subnormal_ranges.py`** (Python; ports `ExactContinuation`, `random_policy` and `close` unchanged from #109, with provenance).
- **Oracle agreement:** every maximum above, for either seat, on Kuhn d1, Kuhn13 d1 and Leduc d2, equals the independent continuation-game oracle (built from terminals and game info only) to a relative 1e-9: gap, typed and on-policy values, masses.
- **Local solve:** a fixed-rule local solve at a subnormal maximum is finite, meets its tolerance and equals the solve at the rescaled range.
- **Zero against positive subnormal**, both directions.
- **Reference parity** (with `NEGAMIX_REFERENCE_BUILD` = a 78c19ed `negamix_search` build): on ordinary and tiny-normal ranges (1, 0.37, 1e-300, 7e-301) the check and the solve are **bitwise identical** to 0.1.0 (every value compared as `float.hex`) across Kuhn, Kuhn13, Leduc (d2 and round) and LD6 d2.
- Its three subnormal tests fail on 0.1.0 and pass on 0.1.1.

**Unaffected suites, unchanged:**
- CTest, GCC Release: 7 of 7, including the existing parity and search tests.
- Python `test_native_search`, `test_cpp_backend`, `test_s5`, `test_s6` and `test_s7`: 57 tests.

Boost Software License 1.0.
