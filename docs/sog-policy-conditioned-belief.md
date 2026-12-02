# Policy-conditioned belief state in native SoG Leduc

This PR starts from frozen #82. It keeps #79 as the exact search reference and #82's history-only predictor as the negative control. The value/policy checkpoints and PDCFR+ settings remain those of the native SoG reference. The comparisons use the existing resolver seeds and search allocation. The search uses exact realization reaches for strategic calculations, chance, support masks and opponent CFV handoff. Only the NNUE query's belief input can change.

## Sufficient information

At a public observation the posterior is proportional to known chance compatibility times the product of the two private rank factors. An observed action multiplies the acting player's factor for each rank by that rank's action likelihood. The other player's factors need no action update. Revealing a public card changes the known chance compatibility. Leduc's card removal remains in that compatibility matrix, so the resulting joint posterior can retain dependencies even though the path state stores two vectors.

Separate positive scalar multiples of either vector cancel when forming the posterior. With three supported ranks per player this leaves four relative log weights. A support mask specifies which odds exist. The public action identity and the rank likelihood ratios for the acting player complete the update. A scalar probability of the public action is insufficient in general. With a uniform two-type parent, likelihoods (1, 0) and (0, 1) both give a marginal action probability of one half and lead to disjoint posteriors. A likelihood vector alone also loses information about the parent.

The native path copies the current resolve root's factors after its existing gadget entry calculation. It updates along public edges with the current phase's strategy, using the rank-specific probability of the observed action and carrying the state through chance to the next public observation. The root NNUE query itself uses those exact entry factors in all three path modes. The zero-budget direct policy uses the existing exact input path. Neither new compact path reads true private cards for its belief updates.

| Mode | State used to form NNUE inputs | Bytes per path state |
| --- | --- | ---: |
| A | Exact native gather from compatible histories, frozen reference | 48 per observation |
| D | #82 history-only learned factors | No recurrent state |
| E | Exact incremental rank factors | 48 |
| H | Two 16-bit log distances and one support/anchor byte per player | 10 |
| L | Two 8-bit log distances and one support/anchor byte per player | 6 |

H stores 1/256-nat increments with a 255.996-nat maximum log distance. L stores 1/8-nat increments with a 31.875-nat maximum. Each update re-anchors at the largest surviving factor and quantizes only the acting player. Zero likelihood removes support and the encoder does not revive it. The exact realization support mask still governs whether to zero a leaf seat's values, even when a compact factor is clipped.

The table describes serialized state per path frame. It excludes the root input, strategic data, storage for the active public tree, transient decode buffers and recursion metadata. E, H and L use a public path walk and avoid a second full numeric belief table on that path. The exact strategic walk and CFV machinery still operate. This experiment supplies no end-to-end memory-elimination or cross-game scaling measurement.

## Witness replay

The six pairs are #82's pooled and within-training-seed witnesses at obs 50 and 53. They are replayed from the saved complete deployed policies. The conditional posterior is checked against independently gathered absolute chance and exact reaches of compatible histories. Exact propagation reconstructs both sides of each pair from every earlier public ancestor. Pair separation ranges from .963 to nearly 1. The public-history predictor emits one posterior for both policies at the shared observation. Its separation is zero. Parent factors plus the final likelihood recover both sides to floating-point tolerance.

For the recorded witnesses, retaining the parent alone can leave TV error .907. Using only the last action likelihood with uniform factors can leave .297. These are explicit omissions from the same cases, and show why the rank-specific likelihood and parent are used together. The compact states also distinguish every archived pair. This is a test of the added information at previously ambiguous histories, separate from the accuracy of the compression.

| Belief input | Mean posterior TV | 95th percentile | Maximum |
| --- | ---: | ---: | ---: |
| History only | .407906 | .825723 | .975287 |
| Exact path | 5.84e-17 | 1.21e-16 | 2.54e-16 |
| H | .000380 | .000835 | .001917 |
| L | .013686 | .026484 | .749590 |

The table includes 7,680 reachable profile–observation cases from #82's 80 archived complete Leduc deployments. The largest coarse error reflects cumulative loss of log-distance information. Legal zero support is still retained in the codec. The frozen value-head drift relative to exact inputs averages .000853 BB for H, .030126 BB for L, and .783640 BB for history only. The corresponding mean policy TV is .000080, .002828 and .075783. These are counterfactual input substitutions under the same underlying policies, with the original heads fixed.

The coarse tail in the raw replay makes the failure concrete. At obs 5 under an archived C policy, public reach was 9.86e-17. Both largest individual factors described rank 0, whose pair was incompatible with the board. The losing factors thus determined the normalized joint. Clipping them to the same 31.875-nat distance flattened the four leading compatible pair weights to about .25 each. One of those pairs had exact posterior mass .99959. Low self-play reach alone does not establish that a state is harmless against a deviation.

## Closed-loop quality and cost

| Mode | Seed 0 mixture | Seed 42 mixture | Seed 0 median seconds | Seed 42 median seconds |
| --- | ---: | ---: | ---: | ---: |
| A · Exact gather | .494 | .428 | 3.654 | 3.654 |
| D · History only | 8.071 | 12.203 | 3.795 | 3.893 |
| E · Exact path | .494 | .428 | 3.720 | 3.650 |
| H · 10 bytes | .755 | .630 | 3.728 | 3.657 |
| L · 6 bytes | .489 | .442 | 3.734 | 3.761 |

Results are exact two-resolver realization-mixture exploitability in mBB/hand at 1,000 simulations on the frozen 512-episode checkpoints. The 50-cell grid covers modes A, D, E, H and L, training seeds 0 and 42, five budgets (0, 33, 100, 300, 1,000) and both resolver seeds (0 and 42). Every A/E complete deployed policy matched bitwise across all 20 checkpoint/seed/budget combinations. The independent differential checked exact entry reaches, handoff caps, expansion choices and shared work counters at 0, 33 and 300 simulations.

At 1,000 simulations the path methods used approximately 1.54–1.55 million public belief updates and roughly 0.48–0.51 million NNUE queries per complete deployment on resolver seed 0. Exact gather and exact path used the same number of NNUE queries. Median standalone witness replay per complete path, including the Python binding, was 1.28 µs for E, 1.46 for H and 1.47 for L. End-to-end times include the full resolve and exclude independent exact scoring. The tied purposes of the two timing measurements are interpreter-inclusive replay and deployed search cost, respectively.

The frozen heads were sufficient for sub-mBB resolver mixtures for both compact representations in this grid. H had one individual score just above 1 mBB on each seed. L's four individual scores were .623, .567, .446 and .551 mBB/hand. Its sample search result coexists with the severe posterior tail above. This comparison tests frozen-head adequacy for the sampled threshold and supplies no causal result for a joint refit. Exact E remains available for Leduc. LD6 is outside this milestone.

## Reproduction

Build the existing C++ extension and run with the pinned #76 checkpoints and #82 artifacts available:

```sh
export PYTHONPATH="$PWD/build-cpp:$PWD/training"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_sog_policy_belief test_sog_learned_provider
taskset -c 0 python training/witness_sog_policy_belief.py --output /tmp/sog-policy-witness.json
taskset -c 0 python training/benchmark_sog_policy_belief.py --output /tmp/sog-policy-search
```

[Witnesses, posterior errors, head drift and timing](../results/sog-policy-conditioned-belief/witness.json) · [Raw search grid and policies](../results/sog-policy-conditioned-belief/search/)
