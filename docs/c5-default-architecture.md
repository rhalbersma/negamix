<!-- SPDX-License-Identifier: BSL-1.0 -->
# Recommended default architecture (C5, on #95)

This is a research recommendation. It changes no production code. The current versioned LD6
recipe remains authoritative until its sustained 32-fit certification completes.

## Default: three mechanisms and one rule

1. **Strategic optimizer: R-PDCFR+.**
   * Alternating PDCFR+ with raw predictions.
   * The realized-improvement guard, with a simultaneous-round fallback.
   * Seat-1-faced accumulation with unshifted weights.
   * The transactional contract: seat 0 updates unconditionally; averages are written after the
     decision; the budget counts accepted alternations only; clocks advance once.
   * Certificate: NC(teacher) ≤ C_opt = (R̃_0 + R̃_1 + Σ w γ)/W, online, finite-time.
   * `c5-unified-optimizer.md`.
2. **Neural projection: realization-weighted.**
   * Policy: own-realization-weighted KL against the **averaged** teacher (the dilated-entropy
     M-projection).
   * Beliefs: public-mass-weighted cross-entropy.
   * Values (theory; adopt only after LD6 certification): counterfactual-mass-weighted conditional
     MSE.
   * Plain Adam; fixed weights (teacher reach, never differentiated).
   * `c5-realization-projection.md`.
3. **Deployment certification: drift-composed, anytime.**
   * Deploy only certified snapshots.
   * Between exact certifications, certify by D_c + (a row-pass Lemma-1 drift).
   * Re-certify exactly (min(S_pd, S_str), or exact best response where affordable) when the slack
     is exhausted, and on every teacher, range or frontier change.
   * `c5-learning-controller.md` §8a.

**Rule.** NC(deployed) ≤ C_opt + D_declared at every deployment. Speculative candidates are
never deployed.

**New tunables (corrected by audit; the earlier "one budget" understated them).**
* The deployment tolerance ε_fit, or its ratio to C_opt.
* The verification stage used for re-certification: exact best response, or min(S_pd, S_str).
* A stall-patience window for enabling optional safeguards.
* The fitting block length and teacher-snapshot cadence, both inherited from the existing training
  loop.

The re-certification *trigger* needs no extra parameter: it fires when the slack ε_fit − D_c is
exhausted. There are still no per-game weights, temperatures or schedules.

## Optional safeguards (enable only on a measured failure)

| Measured failure | Safeguard | Reference |
|---|---|---|
| D_declared stalls above ε_fit while C_opt is small | constrained fitting: primal-dual or augmented Lagrangian on smoothed S_pd, gate on min(S_pd, S_str) | anytime fitting |
| stall concentrated in a region | active-set supervision; local repair transaction (prefix change plus nested re-solve, certified as one unit) | constrained §2; frontier §3c |
| depth-limited play: local checks pass, global fails | parent-level certificate: trunk margins plus region bumps (kind (i) envelopes, kind (iii) constraint caps, decoupling masses) | frontier §3b |
| verification cost dominates and changes are local | incremental, cached, screened verification (gate the screen on change locality) | procedural S_pd |
| proposal insertions in use | proposal ledger (bounded insertion angles); for rate preservation, Σ sin φ = O(√T) | proposal note; unified audit |
| alternation slower in some game | H base prediction (admissible) | unified §1c |
| inexact subgame solves | measure γ_t and include it in C_opt | unified A2 |
| Adam exclusive-coordinate amplification suspected | diagnostics first (√v̂ quantiles, CReLU saturation share, flip counts); control variants only as experiments | Adam sensitivity |

## Not part of the default

* B or BH budgets: redundant or wrong-channel under R.
* Per-step exact admission: causes rejection loops.
* Neural value intervals as frontier caps: not certificates.
* Capacity escalation as a deduction: not identifiable from rejections.

## What remains open

* Sound frontier caps at scale (C6).
* Θ(rows) verification for global neural updates (amortized by drift certificates, not avoided).
* Whether the projection floor F_D is small for real games (empirical).
* The random-insertion rate theorem.
* End-to-end convergence (realizability).
