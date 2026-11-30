# IREG-PRM+: spectral norm preconditioning
2026-11-30. Follow-up to PR #14. Preliminary chat-side results, pending independent reproduction.

## Local theory
At fixed behavior and strictly stable active support, write r_I=N_I p_I/||p_I||_2, s_I=1^T r_I, H_I=(Id-p_I 1^T)/s_I, P_I=Id-1 p_I^T. Let K be the full behavioral counterfactual payoff derivative, including reach and continuation. At active indifference the predictive/corrective update derivative on the face is J=Id+L+L² with L=PKH. This is a fixed-point linearization, not the general moving-state derivative. Radial and equilibrium-family neutral directions must be distinguished from gap-carrying modes.

For x_I=log N_I and block projector E_I, at fixed policy, dL/dx_I=-LE_I. For a simple eigenvalue lambda_k with left/right vectors normalized w_k* v_k=1,
d lambda_k/dx_I=-lambda_k w_k*E_I v_k.
For imaginary lambda=i omega, d log omega/dx_I=-Re(w_k* E_I v_k). The sensitivities sum to -1 under uniform scaling. Repeated eigenvalues require invariant-subspace perturbation rather than this simple formula. Right-vector energy alone is not sensitivity.

For pure imaginary frequencies in [a,b], optimal uniform step is 1/sqrt(a²+b²), giving worst modulus sqrt(1-kappa²/(1+kappa²)²), kappa=b/a. This does not certify inactive directions, nonnormal transient amplification, or global convergence.

## Reported pilot evidence
Seed 42, standard Leduc, exact seat-averaged best response, two chips/BB. The original IREG run had an oscillatory plateau until ~20k, fast drop until ~28k and exponential tail. Reported active tangent spectra show expanding modes at 10k (dominant -0.176530±1.081284i) and 20k (-0.009521±1.004318i), none above 1+1e-6 at sampled 21k and later. At moving checkpoints these are instantaneous derivatives, not Lyapunov exponents. Paired perturbations over 1000 steps showed net decay even at early checkpoints. Late slow pair .999645±.018835i agrees with observed tail factor ~.999822. Reported 60k L frequencies .0188352–.9987334, ratio ~53.02. Reported polynomial prediction error 1.71e-9 at 60k. Slow mode spans preflop and postflop infosets; coordinate-dependent weights are not exploitability attribution.

The norm transplant from 30k into initial random policy reportedly improved 10k gap from 3673.55 to 10.698 micro-BB. Constant accelerated squared-norm growth beta=8 improved 10k gap to 77.24 but 30k to only 55.39 versus original .492. A 100-step beta=8 pulse reached 18.84 at 10k and 1.285 at 30k. Global shrink revived oscillations. This motivates improving scale quality, not just adaptation speed.

## Block-scale optimization
Minimize max log omega - min log omega over x, using successive trust-region linear programs, then uniformly balance extremes. Reported derivative finite-difference discrepancy 3.4e-10; 118 tangent coordinates, 108 mixed infosets, 46 positive frequencies.

| Log-scale bound | Achieved ratio | Predicted factor |
|---|---:|---:|
| Original | 53.02 | .999822665 |
| ±.25 | 35.85 | .999611591 |
| ±.5 | 26.03 | .999263720 |
| ±1 | 16.17 | .998100007 |
| ±2 | 10.138 | .995216747 |
| ±2 extended | 9.959 | .995047 |
| ±4 | 9.703 | .994787 |
| ±8 | 9.041 | .994012 |
| ±16 | 8.800 | .993688 |

All extended optimizations reportedly exhausted iteration budgets. The best actual balanced multipliers ranged .0241–16.65. This is not a certified lower bound. Uniform scaling is a gauge for ratio optimization; remove it before interpreting box constraints. Check rank changes, spectral multiplicities, neutral modes and full-map stability.

## Nonlinear oracle intervention
Optimize on the future 60k state, then transplant scale multipliers to earlier policies without changing their initial behavior. From 30k (.492 micro-BB), original after 1000/3000/10000 additional iterations: .411/.289/.0836; ±2: .00805/5.12e-7/1.17e-9. From 10k (3673.55 micro-BB), original after 1000/3000/10000 additional iterations: 3779.67/2736.18/1625.13; ±2: 26.744/.0218494/7.494e-10. Near numerical floor, do not interpret tiny differences as exact accuracy.

The intervention uses future equilibrium information, so is an oracle capacity experiment, not cold-start acceleration. Spectral costs were not charged. Single seed. No neural or search result.

## Next gate: beat CFR+ from the start
Compare against CFR+ realization average, not just its current policy. Charge two joint critics per IREG iteration, all derivative probes, optimization and rejected trials. Measure 16,64,256,1024 and later seat-equivalent budgets, wall-clock and sustained 1 micro-BB. Use three starts and held-out seeds. First reproduce prior source and logs; then estimate scales solely from current or past states. Test online full-map sensitivities with support changes and finite-time products, not just frozen equilibrium omega. Compare cheap local secant or reach-aware scales with oracle and unmodified IREG. Separate offline pretraining cost and online cost. No global convergence claim for rescaling variants. Preserve CFR+/DCFR baselines, local storage and eventual selective-search/forgetting requirements.

## Provenance
This documentation records reported interactive experiments, not independently verified repository artifacts. Archive scripts, snapshots, CSVs and reproducible commands in a follow-up implementation PR before claiming confirmed results. No code change or merge.
