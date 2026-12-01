# Conditioning neural strategic memory

## What the experiments found

Late Leduc has a small update embedded in a much larger strategic state. On the two archived micro-BB checkpoints, the ratio of accumulated regret norm to the change over 17 exact updates was **33,353** and **63,135**. For 1 mBB checkpoints the same ratios were 77.7 and 76.5. The 10th percentile of nonzero counterfactual increments on active regrets fell to roughly **4–6 × 10⁻¹⁰ BB** by the last decade. Directly fitting the whole state can erase these increments even when bulk loss or normalizer learning appears acceptable.

Exact fits of the normalized codecs recover the expected average exploitability of about **0.86 and 0.96 µBB** in the late stationary cases. Adam on zeroed memory heads with a shared warm trunk remains far from that level after 64 steps. Global scaling and strategy-aware terms reduce some regret-matched policy errors. Better regret matching on this measure does not imply a better complete realization-average policy. The limited L-BFGS controls remain at 0.65 and 0.75 BB/hand under the same memory-reset protocol. This experiment provides no reason to adopt L-BFGS as the training solution.

Square-root coordinates preserved more useful information during repeated projection. After 16 K=17 batches, late-window averages were roughly **145 and 66 mBB** in square-root coordinates, versus **295 and 444 mBB** for global regret with a clock-normalized average. Nevertheless, the exact averages of the actual square-root-model trajectories were **510 and 586 µBB**. Independent exact trajectories from the original anchors stayed below 1 µBB. This separates deterioration in the learned current trajectory from an additional, much larger error in recurrent average storage.

The residual-scaled readout pilot reduced this failure markedly in some runs. In its best late cases, seed 0 ended near **80 µBB** with whitened square-root coordinates and seed 42 near **243 µBB** with unwhitened square-root coordinates. Whitening helped seed 0 and hurt the same square-root arm for seed 42. The measured fixed-feature residual floors show missing correction directions despite an often well-conditioned design on its active span. The pilot offers a useful diagnostic and no reproducible micro-BB Adam solution.

[Stationary Adam fits](../results/strategic-memory-conditioning/stationary-fit.png) · [Batching and exact observer](../results/strategic-memory-conditioning/strategic-batching.png) · [Residual-relative error](../results/strategic-memory-conditioning/residual-relative-error.png)

## Literature and what transfers

Deep CFR uses reservoir samples of instantaneous counterfactual advantages and an advantage model, together with a separately supervised average-policy model. Its normalization can be harmless for regret matching while the estimator and clock schedules still matter for the absolute cumulative quantity. Single Deep CFR reconstructs the average from retained iteration models with reach-aware weighting, avoiding a separate learned average model. These papers motivate testing the average memory and detached exact observer independently. [Deep CFR](https://arxiv.org/abs/1811.00164) · [Single Deep CFR](https://arxiv.org/abs/1901.07621)

Deep (Predictive) Discounted CFR bootstraps cumulative advantages, predicts instantaneous advantages for the predictive update, and treats averaging separately. Its conditional sampled advantages address the dynamic range of reach-weighted regret. The authors explicitly identify the changing-denominator problem when cumulative regrets are normalized by varying sampling reach. Their sampled estimators and value baselines solve a different problem from deterministic enumeration. Here all strategic updates retain exact counterfactual weighting, and utility scales are explicit. [Deep (Predictive) Discounted CFR](https://arxiv.org/abs/2511.08174)

## Exact coordinate maps

Let p be the eagerly stored predicted policy for the next update. At the acting information set let ρ be opponent-and-chance mass and let a be the regret-centered conditional advantage. Write the update increment as (g=\rho a). If ρ is zero then g is zero and the conditional observer uses zero. The observer computes the real alternating reach separately for each seat, including the first seat's new strategy before measuring seat two. The implementation and tests compare (\rho a) to the exact tabular increment.

The optimizer stores nonnegative corrected regret R. With discount (d(t)=t^{2.3}/(t^{2.3}+1)), the published update is (R_t=[d(t-1)R_{t-1}+g_t]_+). The next policy is regret matching of ([d(t)R_t+g_t]_+). Persisting the resulting p with R suffices for the next evaluator. The past g is already consumed by its eager prediction.

| Codec | Encoded regret | Exact inverse |
| --- | --- | --- |
| Raw | R | Identity |
| Global | R divided by a global positive scale s | Multiply by s |
| Row max | R divided by row max, plus the square root of that row max | Multiply by the squared scale |
| Positive mass | R divided by row sum, plus asinh(row sum / 1e-6) | Normalize legal scores and multiply by the recovered positive mass |
| Reach | R divided by max(ρ, 1e-12) and global scale | Multiply by both factors at the encoded policy |
| Square root | sqrt(R / s) | Square the clipped readout and multiply by s |

For normalized state (U_t=R_t/z_t), the exact positive-scale update is
[
U_{t+1}=\Big[d(t)\frac{z_t}{z_{t+1}}U_t + \frac{\rho_{t+1}}{z_{t+1}}a_{t+1}\Big]_+ .
]
Our adapter decodes R, applies the authoritative tabular update, and re-encodes with the next scale. It works for changing reach and remains defined using a reach floor at zero. In the approximate reach arm, policy errors can also corrupt the ρ factor used at decode. Accumulating bare conditional advantages would instead assign a different temporal weight to historical updates.

The average numerator B stores discounted own realization mass, never a row-wise arithmetic mean. With (f_t=((t-1)/t)^5), update (B_t=f_tB_{t-1}+\pi_i(I) p(I,\cdot)) separately for each seat's actual trajectory. The global normalizer updates (M_t=f_tM_{t-1}+1). Tested coordinates are B, B/M, sqrt(B/M), and the factorization of B/M into a behavioral row and its total realization mass. When the factored mass is zero, the numerator is zero. Policy readout of an all-zero row uses legal uniform fallback. Projection error is evaluated after decoding, including squaring, positive support and row normalization.

All persistent row scales live in two slots of the existing spare output head, recovered from the neural model. The only persisted normalizers outside the model are global scalars and the exact clock. No per-row optimizer table crosses a gradient fit. Encoding with an analytic chart includes per-column equilibration for the optional scale head. This avoids classifying roundoff in high-magnitude average columns as nonzero singular modes before the fit. Legacy two-memory analytic fits are unchanged. These representations are defined for new valid public range inputs. This study does not demonstrate generalization to held-out ranges.

## Experimental controls

The Leduc targets come from the five attainable PR #50 predictive DCFR+ NNUE decades for both seeds, with original hashes. The KP-3 controls use deterministic exact replay from the same seeded initializer. The frozen target is 17 exact updates after the anchor. Analytic checkpoint outputs are treated as the common starting numerical state. All exact comparison trajectories begin at that same state. FP64 and hidden width 64 remain fixed.

The stationary comparisons copy the same source weights and zero the three strategic readouts before fitting. Adam uses 1e-3 and one unchanged 64-step budget across modes. In addition to plain MSE and per-head energy normalization, the strategic loss includes a clipped-normalized policy proxy and a square-root counterfactual-reach weight. All interpolation targets come from exact self-play. Joint value, belief and CFV supervision is a separate ablation on the same fit. The late joint Leduc runs show cosine alignment against regret of **−0.84 and −0.76** for the average head, and **−0.75 and −0.54** for the belief head. These are local gradients on this chart, alongside measured norms. They do not establish persistent interference for other trajectories or initializations.

The explicit Jacobian proxy is the singular spectrum of the shared hidden-feature readout design with an intercept. Its nonzero late condition ratios were about 322 and 262, with rank 62. The full nonlinear Jacobian is not inferred from that statistic. Saturation is recorded for accumulators and both clipped layers. In the analytic charts the many intentionally unused sparse coordinates contribute to the high accumulator saturation figure. The raw archives contain per-head distributions, actual reach, paired conditional and counterfactual increments, masks through the game adapter, and spectra.

The recurrent sweep warms network weights with an analytic fit of each encoding. All main fits use eight Adam steps per batch, with K=1, 4, 17 or 64. K changes the number of strategic updates between projections, while total fitting steps remain matched for the main comparisons. The exact no-projection reference and exact realization average of the projected model's own trajectory are distinct. Their cost is audited separately as diagnostic work. The adaptive arm tests stopping when both memory projection errors are at most a quarter of the corresponding updates, up to 32 Adam steps. None of the 32 Leduc batches met that criterion. A low ratio later in an unstable trajectory can also reflect a larger strategic update, so the ratio is an empirical diagnostic alongside predictive TV and exploitability. Pooled Spearman correlations with next-policy mean TV were 0.41 and 0.44 for ordinary recurrence, and near zero for the residual-scaled pilots.

Moment ablations keep weights warm while retaining moments, resetting all, or zeroing the first moment only. Full resets were worse in the two late K=17 square-root runs. Global coordinate transport is a separate frozen-feature plain-MSE comparison. It rescales weights by old/new output units, first moments by that factor and second moments by its square. Adam's adaptive step and epsilon prevent a claim of full optimizer invariance. It did not improve the late named controls. The residual pilot fits head *increments* relative to target residual RMS. The whitened arm transforms existing features into their numerically active span. It estimates the best representable residual separately from the step sizes and keeps the trunk frozen. Its overhead includes the feature factorization and span audit.

## Warm reconstruction and handoff

The late Leduc exact and analytically decoded paths both retain approximately **0.90 and 0.95 µBB** after 64 further rounds. Reconstructing from the predictive policy alone yields approximately **15 mBB** average loss. Preserving regret and the predicted policy while discarding the historical numerator keeps the current trajectory but yields **5.82 and 2.43 µBB** average loss. Keeping the average while replacing regrets allows large current degradation despite the good initial average. The cheap mass/factor Adam reconstruction is substantially worse. These controls distinguish the ability to warm-start **updates** from the ability to preserve the **deployed average**.

The reusable adapter for the roadmap is in **training/strategic_memory.py**. Use **Codec**, **encode**, **decode**, and **encoded_step** for exact strategic semantics. **FittingTarget** exposes plain, normalized and strategic losses. **restore_checkpoint** restores the W64 weights, Adam state, codec, global scales, strategic clock and RNG. Square-root regret plus square-root average is the strongest simple recurrent control here. Keep global/clock and raw as comparators. For gradient experiments, test warm residual-relative fitting separately from absolute memory reconstruction, and log the detached average before interpreting alignment or bulk MSE. This handoff is a numerical addition to the existing roadmap. [Roadmap PR #45](https://github.com/rhalbersma/negamix/pull/45)

## Reproduction

~~~sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ck=results/cfr-optimizer-ladder/checkpoints
out=/tmp/negamix-conditioning
python training/run_memory_conditioning.py --checkpoints "$ck" --output "$out/raw" --games leduc kuhn
python training/residual_memory_adam.py --checkpoints "$ck" --output "$out/raw"
python training/report_memory_conditioning.py "$out/raw" "$out/report"
python -m unittest discover -s training -p 'test_strategic_memory.py' -v
~~~

Both games use native payoff/hand in raw tables, with Leduc given in BB/hand. Timing starts after exact-kernel warmup. Raw logs separate Adam, other training, and detached observer/reference timings. Peak RSS includes runtime and previous cases, while the temporary exact-state array bytes are tracked per batch. No adaptive allocation or search changes are part of this milestone. Boost Software License 1.0.
