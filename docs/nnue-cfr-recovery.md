# Diagnosing neural CFR+ in standard Leduc

The six-step alternating CFR+ NNUE deteriorated when extended. It reached 105.222 mBB/hand at iteration 384, then 497.756 mBB/hand current and 586.652 mBB/hand averaged at iteration 8,192. The run stopped there. The atomic seed-42 checkpoint, optimizer, RNG states and raw learning curve remain available. The final evaluation fields in that snapshot come from the earlier orderly export at 384. The 8,192 evaluation comes from the matching log and snapshot weights.

A controlled width-64 analytic projection restores convergence of the realization-average policy without a persistent tabular store, Nash supervision, or decision-time search. It reaches 1 mBB/hand in both Leduc seeds, at iterations 256 and 512. The primary practical limitation is that this method refits a public-observation target chart with an SVD after every update. The tested small-budget gradient learner remains far from the same benchmark.

[Matched Leduc hybrid plot](../results/nnue-cfr-recovery/leduc-hybrids.png) · [Leduc numerical and analytic controls](../results/nnue-cfr-recovery/leduc-reference.png) · [Hybrid summary](../results/nnue-cfr-recovery/hybrid-summary.csv)

## Protocol

Matching Pennies, symmetric RPS, perturbed RPS, Kuhn and standard fixed-limit Leduc use the archived shared game adapter and terminal-payoff convention. Exploitability is the half sum of the independent two-seat best responses in BB/hand. Multiply by 1,000 for mBB/hand and by 1,000,000 for µBB/hand. All new runs use FP64 and one Torch and BLAS thread. Seeds 0 and 42 use a width-64 random initializer with explicit policy-score perturbations, including on the matrix games. The exact starting regret is 0.1 times its induced starting behavior.

The tabular reference logs regret, policy, realized strategy accumulator, CFV, instantaneous regret, both realization reaches, and exact best responses at exponential intervals. A history-indexed reach vector retains the opponent reach of every compatible deal; its representative per-row companion is only one entry of that vector. A full-rank random-feature strategic memory from the archived implementation encodes and decodes each update. Leduc exact realization averages reach 0.538 and 0.853 µBB/hand at 65,536 iterations. The archived full-rank readout also reaches the micro-BB range. FP64 perturbations can separate the two recurrent trajectories over long horizons. As the equilibrium is nonunique, raw behavior distance alone has no strategic interpretation. The logs include policy and regret differences as numerical diagnostics and exact exploitability as the convergence criterion. The extended exact and full-rank controls finish below 1 µBB/hand at 2,097,152 iterations in perturbed RPS (0.218–0.236 µBB/hand) and Kuhn (0.282–0.311 µBB/hand). Matching Pennies and symmetric RPS were above 1 µBB/hand at their 262,144-iteration reference horizons.

The average accumulates the sequence mass r_i(I) times the current action probability. Its update weight is 2/(t+1) for CFR+'s linear weights and 6t/((t+1)(2t+1)) for DCFR's quadratic weights. Dividing by legal row mass at readout gives the behavioral realization average. Zero legal mass takes the common uniform fallback. A separate exact observer accumulates the same deployed current-policy trajectory in each hybrid. It never feeds the neural-only gradient learner's strategic updates.

## Component replacement

B and H feed the neural policy evaluated under its induced likelihood inputs back into the next iteration. B otherwise owns exact memories and uses exact CFVs. C feeds a neural regret readout into exact regret matching and retains the regret scale. D changes only recurrent average memory, whose exact counterpart remains an observer. E fits CFVs at each seat update and substitutes them in the actual regret calculation. F uses exact child continuation values and counterfactual mass while substituting the inferred distribution of opponent ranks. Counterfactual conditionals at zero own rank reach fall back to their exact values because public joint beliefs there leave the conditional undefined. The matrix games have no rank uncertainty, so F retains the exact critic on those games. G combines C and D. H uses joint gradient projection and exact enumerated training CFVs. D and G read their approximate accumulator in the input context where they fitted it. H evaluates its current and average policies in their respective deployed contexts.

Leduc at 128 iterations, seeds 0 / 42, mBB/hand:

| Arm | Final current | Exact average of its current trajectory | Neural average where fitted |
| --- | ---: | ---: | ---: |
| A · Exact | 24.13 / 16.95 | 3.15 / 3.73 | |
| B · Policy | 128.64 / 107.23 | 14.72 / 28.55 | |
| C · Regret | 130.02 / 79.76 | 26.77 / 25.11 | |
| D · Average | 24.13 / 16.95 | 3.15 / 3.73 | 78.61 / 118.32 |
| E · CFV | 296.88 / 251.78 | 128.53 / 90.40 | |
| F · Belief | 67.77 / 89.89 | 21.93 / 16.38 | |
| G · Regret + average | 88.53 / 55.35 | 41.27 / 46.97 | 184.18 / 194.55 |
| H · Complete gradient projection | 278.37 / 243.29 | 105.27 / 110.57 | 302.72 / 433.15 |

Averaging is independently correct before projection. D's current policies match A at every tested step. H's exact average still loses 105–111 mBB/hand, while neural average recurrence adds a further 197–323 mBB/hand. Regret and policy each measurably degrade play on their own. E also degrades play, but H has an exact critic, so E cannot explain H's failure.

At C's final step the ordinary readout introduces 105–131 spurious positive legal entries. Mean row regret-matched TV is 0.97–1.15%, and rises to 1.39–1.92% on the lowest positive-regret mass decile. The raw and globally normalized objectives coincide on this run because the target scale stays at its unit floor. Scale-aware and combined losses reduce low-mass TV but yield mixed or worse trajectory results. A ReLU inside the nonnegative loss and the policy-only surrogate both stall on this initialization. A global cumulative-regret scale is preserved in every applicable recurrence. The per-step archives expose signed bias, absolute and relative errors, support differences, pre/post exploitability and actual arrays. DCFR is included as a separate matched diagnostic. Holding every setting fixed, a 48-step regret fit lowers the exact averages to 3.62 and 4.12 mBB/hand at iteration 128 in 38.2 and 21.7 seconds. This approaches the matched tabular values (3.15 and 3.73 mBB/hand), but the regret-only hybrid still misses 1 mBB at that budget.

## Frozen-checkpoint fits

The teacher uses iterations 8, 128 and the final archived iteration. On the final Leduc snapshots, policy-only gradient projection yields about 2 mBB/hand on the exported current policy, although its current-policy target is itself approximately 1 mBB/hand. Fitting the average separately exports 11.8 and 13.9 mBB/hand from target policies below 1 µBB/hand. Both errors grow between fixed-context measurement and endogenous deployment. The joint fit exports 39.7 and 64.1 mBB/hand on the averages. Isolated belief fitting learns the fixed late posterior within 0.004 mean TV, while jointly trained belief errors are larger. Alternating objectives, freezing the trained belief readout, and freezing the trunk did not recover the joint projection at the tested budgets. In a separate seed-0 width check, the late joint gradient fits exported 179.5, 30.8 and 19.3 mBB/hand at widths 32, 128 and 256 with 128 Adam steps followed by L-BFGS. The width-32 certificate did not fit the joint chart. It is not a lower bound for all width-32 fits. Raw data include per-head initial gradient norm and signed alignment with the policy-head gradient.

To verify finite-support capacity, concatenate the desired public-observation rows for policy, value, CFVs, regrets and realization average. Center the columns and factor the result into an embedding chart and linear readouts. If d is the rank of the centered target matrix and b is the number of belief channels, the construction needs d+b hidden coordinates. Shift and scale the d strategic coordinates into the linear portion of the clipped trunk. Use nine separate coordinates for finite masked log-belief targets. A nonzero coupling from the resulting belief probabilities into the second layer is offset in the sparse chart on the fitted distribution. Held-fixed checkpoints are representable at width 64. This is a finite-game fit on the enumerated public observations and their fitted strategic distributions. It gives no guarantee under distribution shift or on games with a larger target rank.

## Recurrent analytic recovery and Ivey

The analytic run builds each target from a one-step alternating CFR+ update and exact continuation evaluations under the current strategic policy. Only network weights, one regret scale, iteration and checkpoint metadata persist to the next strategic update. The first layer reads the sparse public chart and fits one belief posterior per public observation from that iteration's self-play. It therefore demonstrates an accurate recurrent projection in the original width. Its learned policy and inferred beliefs need no oracle at deployment, but the analytic chart is insensitive to externally supplied likelihood changes at a fixed public history. Recovery by gradient learning with range-sensitive belief generalization remains open.

The chance-weighted training posterior uses the actual compatible rank pairs from enumeration and multiplies their mass by both action likelihoods. Privileged ranks never enter the net inputs. The rank known to the acting player chooses the corresponding output row. The gradient NNUE variants with an external posterior, no belief head, a disconnected head and a connected head were preserved as controls. Matrix and Kuhn analytic runs first crossed 1 mBB/hand in both seeds by 2,048 iterations, the end of their tested horizons. This does not certify their 1 µBB/hand target.

At the final checkpoint the analytic average reaches 0.612 µBB/hand (seed 0, 65,536 iterations) and 0.592 µBB/hand (seed 42, 98,304 iterations). Each run finishes below the micro-BB target for at least 74 consecutive logged evaluations spaced 256 iterations apart. Final current policies are 1.367 and 0.528 mBB/hand. The corresponding measured training runtimes are 199 and 277 seconds, including the repeated analytic fits. At the final seed-0 checkpoint the maximum row TV from the tiny-score cutoff is 0.378, at a row with own realization mass about 2e-10. Weighted by own realization mass, the mean TV is 2.6e-10.

The two 1 mBB checkpoints have 0.8460 and 0.2795 mBB/hand of exact exploitability. The Ivey benchmark fixes each Leduc analytic 1 mBB average checkpoint, trains a new width-64 network independently for each seat, and reports gains and gaps to a separately computed exact best response against that specific frozen policy. Its response is zero-lookahead. Its exact labels are an evaluation training target for Ivey only. All four trained Iveys attained their seat’s exact best-response value to within 3e-17 BB/hand. This comparison is specific to those frozen policies. The blueprint is never updated by those labels.

## Reproduction

Run from the repository root with Python, PyTorch, NumPy, SciPy, Numba and Matplotlib installed. Peak persistent network weight storage is about 0.82 MiB for 107,782 FP64 parameters in the Leduc memory model. Count evaluator work separately from strategic training. The plotted tree passes count complete reach and value passes as work units, including a collection pass over decision histories where applicable. These are deterministic traversals, with no sampled hands. Logged wall times exclude JIT compilation in the reference and exclude separately reported evaluation; CPU scheduling can affect them.

```bash
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s training -p 'test_belief_bootstrap.py' -v
python -m unittest discover -s training -p 'test_nnue_recovery.py' -v

runs=/tmp/negamix-nnue-recovery
python training/nnue_recovery_reference.py --output "$runs/reference" --horizon 262144 --games pennies rps perturbed kuhn
python training/nnue_recovery_reference.py --output "$runs/reference" --horizon 65536 --games leduc
python training/nnue_recovery_reference.py --output "$runs/reference-long" --horizon 2097152 --games perturbed kuhn
python training/nnue_recovery_hybrids.py --output "$runs/hybrids" --horizon 128 --archive-updates
python training/nnue_recovery_hybrids.py --output "$runs/hybrids" --games leduc kuhn --horizon 128 --arms A C D G H --method dcfr
for loss in raw scale-aware policy combined nonnegative; do
  python training/nnue_recovery_hybrids.py --output "$runs/hybrids" --games leduc kuhn --horizon 128 --arms C --formulation "$loss"
done
python training/nnue_recovery_hybrids.py --output "$runs/hybrids" --games leduc --horizon 128 --arms C --steps 48
python training/nnue_recovery_teacher.py --references "$runs/reference" --output "$runs/teacher" --games leduc kuhn --modes regret policy average value cfv log_belief joint factor alternating frozen-belief frozen-trunk
for width in 32 128 256; do
  python training/nnue_recovery_teacher.py --references "$runs/reference" --output "$runs/teacher" --games leduc --seeds 0 --modes joint factor --width "$width" --budget 128
done
python training/nnue_recovery_teacher.py --references "$runs/reference" --output "$runs/teacher" --games leduc --modes joint --auxiliary-weight 0.1
python training/nnue_recovery_factor.py --output "$runs/factor" --games pennies rps perturbed kuhn --horizon 2048
python training/nnue_recovery_factor.py --output "$runs/factor" --games leduc --horizon 32768
python training/nnue_recovery_factor.py --output "$runs/factor" --games leduc --horizon 65536 --resume
python training/nnue_recovery_factor.py --output "$runs/factor" --games leduc --seeds 42 --horizon 98304 --resume
for seed in 0 42; do
  python training/nnue_recovery_ivey.py "$runs/factor/factor-leduc-cfr+-$seed-gate-0.001.pt.gz" --output "$runs/ivey"
done
python training/report_nnue_recovery.py "$runs" "$runs/report"
```

The archived implementations are reused byte-for-byte from PR #44's stack (e126d3c31d984918a2b788d01259d39dbe881f8c). The existing main-branch model and older research branches are left intact. All additions use the repository's Boost Software License 1.0.
