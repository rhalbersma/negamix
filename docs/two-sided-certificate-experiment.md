<!-- SPDX-License-Identifier: BSL-1.0 -->

# Two-sided decision-aware certificate allocation

This is the final allocation experiment on the existing small-game proposal suite. It replays all 56 offers at `6b4657a`: 12 KP3, 12 LP3, and 32 LD4, including the 19 #150 directional cases. The anchor and candidate hashes, offer thresholds, exact observers and four frontier sources are reused. The online policies receive no data from the exact observer. The 10% and 50% offline-evaluator arms are privileged controls with separately logged exhaustive table construction. Movement-radius scans are fully charged in their arm.

## Contract and allocation

The [agreed #150 contract](https://github.com/rhalbersma/negamix/pull/150#issuecomment-7415482492) requires independent validity of every interval supplied for a pooled opponent information set. Intersection with another valid interval tightens the enclosure and cannot repair an invalid interval. The certificate remains unilateral, with signed endpoints in native opponent-BR units. Absolute acceptance uses the upper anchor value, and absolute rejection uses the lower. A two-seat update can be assessed as two separately anchored unilateral changes and summed before converting to half-NashConv.

For the unclamped max-and-sum function F, a current subgradient g gives F(b)−F(b−d) ≤ g·d for upper-bound reductions d ≥ 0. For lower-bound increases F(b+d)−F(b) ≥ g·d. A currently inactive lower alternative can overtake the current maximizer and tighten the certificate by more than its zero local proxy. For example, increasing the second coordinate of max(0,−1) by 2 gives an increase of 1. A strictly binding retained clamp gives zero local influence below the clamp, and global convexity need not survive the clamp. The benchmark uses these indicators as local priorities, with no pruning and no claim that interval-width potential predicts actual improvement.

Width, upper, lower, sum and union use the corresponding weights times local width. Decision-aware allocation compares upper and lower width totals over each active plan divided by the remaining distance to the appropriate stopping threshold. It picks that direction and ranks by active width capped at the corresponding threshold distance. These ratios are priorities, including on the lower side where they are not bounds on attainable tightening. The hybrid computes width-weighted Jaccard overlap A of the current endpoint active frontiers, then uses width × ((1−A)+A·union). Disjoint plans give exactly the width priority. No parameter was fitted, no cost normalization was added, and all results use the same fixed rules across games.

## Results

No consistently better two-sided rule emerged. Across **63,378** checked intervals, all completed decisions agreed with the independent exact reference. Censored offers remain unresolved. Enclosure and tightening checks use the established empirical FP64 tolerance. Six regression tests include exact dyadic/rational expectations, asymmetric plans, ties, binding clamps, shared continuation margins and both decision directions.

| LD4 source / allocation | Work cap | Accept / reject / unresolved | Mean interval width | Useful improvement |
|---|---:|---:|---:|---:|
| Evaluator-free / width | 2× | 8 / 3 / 21 | 0.557 | 73.43 |
| Evaluator-free / upper | 2× | 6 / 3 / 23 | 0.775 | 49.24 |
| Evaluator-free / union | 2× | 8 / 4 / 20 | 0.677 | 73.43 |
| Evaluator-free / decision-aware | 2× | 5 / 2 / 25 | 0.686 | 49.24 |
| Evaluator-free / hybrid | 2× | 2 / 1 / 29 | 0.758 | 49.24 |
| Offline 10% / width | 4× | 11 / 8 / 13 | 0.051 | 106.36 |
| Offline 10% / upper | 4× | 18 / 12 / 2 | 0.044 | 110.21 |
| Offline 10% / lower | 4× | 7 / 12 / 13 | 0.050 | 106.36 |
| Offline 10% / sum | 4× | 12 / 10 / 10 | 0.045 | 110.21 |
| Offline 10% / decision-aware | 4× | 11 / 10 / 11 | 0.050 | 106.36 |

Width is in native seat-BR units, and useful admitted improvement is in milli-native half-NashConv units. The width-only evaluator-free arm admitted all useful LP3 improvements at 8× (50.58 milli-native) while none of the six influence-based arms admitted any. On KP3, all tested rules recovered the same evaluator-free gain at 8× and width led on gain per work. At 1× no frontier arm admitted useful improvement. Upper-only led on gain per work in informative LD4 cases at the larger caps. The union's extra LD4 rejection in the 2× evaluator-free arm came with a wider average interval and slightly lower useful gain per charged work than width. The lower-only arm improved some rejection counts where upper-only focused on acceptance. That trade-off did not yield an overall gain-per-work advantage.

The 4× LD4 upper-only mass replay saw 0.435 maximizing-action switches per expansion and previously inactive upper frontier reactivation on 39% of expansions. With the 10% offline evaluator these rates were **higher** (0.538 and 54%) despite better decision quality. Switch frequency alone is not a diagnosis of bad guidance. Positive upper-width proxies realized only 12% of summed potential with mass bounds and 20% with the 10% offline evaluator. The mass upper-only arm spent 52% of expansion work on steps that did not decrease the upper bound, versus 11% for offline 10%. The decision rule reduced this mass-arm waste to 37%, but still spent roughly 77% of expansion work on scanning and influence bookkeeping, and had no useful-gain-per-work advantage over width. Width-only spent 64% on scans in this comparison. Scan and update counts are proxy work, not instruction counts.

Agreement was associated with interval quality in aggregate but did not reliably predict improvement from the next expansion. For LD4 width-only, a positive overlap was associated with either endpoint improving in 44% of steps with mass bounds versus 22% at zero overlap. With the offline 10% evaluator this reversed: 16% versus 49%. These are descriptive rates conditional on visited frontiers, with unequal sample sizes and no causal inference. The untuned overlap hybrid did not rescue the broad-interval arm.

On LD4, full exact candidate BR took 22 ms across 32 offers and anchor-cached exact took 12 ms before setup. The latter consumed about 884k work entries amortized versus 474k for direct exact candidate BR. The informative upper-only frontier replay took 0.52 s online, while mass upper-only took 2.05 s. Their sampled transient Python peaks were 0.34 and 1.75 MB. Peak measurements include retained traces and passive observer objects on the first and last offer. They do not measure total native RSS or isolated verifier memory. The raw traces separate setup, per-step time, switch events, influence work, rejected and admitted offers and skipped budget tails. Budget points charge complete atomic expansions. Work includes a collection and selection pass for all modes, plus the endpoint-total passes for decision and hybrid, so absolute work figures differ from the prior experiment. The passive observer reads plan choices without changing cached priorities. Its time is measured separately.

![LD4 two-sided matched-work curves](../results/calibration/unified-ae/two-sided-certificate/ld4-curves.png)

## P2: archived neural frontier error structure

The read-only observer loaded three trusted W64 LD4 checkpoints from #128 at `bb2c1fa`: `results/calibration/ld4/A/0/resume.pt.gz`, `results/calibration/ld4/phase-a-range-repair/B/check-037.pt.gz`, and `results/calibration/ld4/A/42/resume.pt.gz`. The latter two labels denote the selected seed-0 repair and seed-42 baseline. Checkpoint hashes and all 1,024 acting-player infoset rows per context are archived. The audit compares the network's conditional head with exact profile continuation, multiplies by independently verified counterfactual mass, and separately compares against the true pooled BR counterfactual value (CBV). Teacher-profile evaluation supplies the teacher's strategy and ranges, while the own and learned contexts evaluate each network-induced profile. The reported teacher-profile BR is the teacher profile's score.

| Checkpoint, own-Bayesian context | Half-NashConv (milli-native) | Conditional MAE | Profile CFV MAE | CBV MAE | Max CBV error |
|---|---:|---:|---:|---:|---:|
| Seed 0 before repair | 13.349 | 0.0694 | 0.000201 | 0.000381 | 0.02989 |
| Seed 0 after repair | 0.353 | 0.0594 | 0.000134 | 0.000244 | 0.01764 |
| Seed 42 | 0.698 | 0.0635 | 0.000172 | 0.000292 | 0.01999 |

The lowest counterfactual-mass quartile in the own context reached maximum conditional error between 1.57 and 2.02. On teacher profiles, profile CFV MAEs were 0.000016–0.000025, while CBV MAEs were 0.000140–0.000148 and max CBV residuals around 0.0162. Accurate profile values therefore do not by themselves provide accurate or valid BR enclosures. Neural deployment improved after repair, but CBV underpredictions persisted. These data are diagnostic errors only, outside the online allocation comparison. No neural retraining or LD6/Mia exporter was needed for this audit.

## Reproduction

Use the four arguments of the [prior benchmark](directional-certificate-experiment.md) with `training/benchmark_two_sided_certificate.py`. Run with one Torch and BLAS thread. The raw combined JSON can be summarized by `training/summarize_two_sided_certificate.py RAW.json` and plotted by `training/plot_two_sided_certificate.py SUMMARY.json OUTPUT.png`. The tests run with `PYTHONPATH=training python -m unittest discover -s training -p 'test*directional*certificate.py'` and `PYTHONPATH=training python training/test_two_sided_certificate_allocation.py`. Evaluate the trusted pinned neural files with `PYTHONPATH=training python training/audit_p2_directional_neural.py CHECKPOINTS...`. The archive contains per-game compressed traces and the read-only neural audit.

The controlled comparison supports closing the small-game allocation workstream. Width is the strongest simple baseline with broad evaluator-free bounds, and upper influence retains value with informative bounds. Bounded re-solving needs an independently justified evaluator for pooled CBV intervals and validation at the actual frontier-belief distribution.
