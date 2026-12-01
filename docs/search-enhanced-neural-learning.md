# Cheap search as a teacher for W64 Negamix

## Results

The run separates extra strategic updates from using search as a training teacher. The strong result is **batched analytic projection**. Certified fresh-search policy distillation found no meaningful improvement on the two natural Leduc anchors with the tested 1–16 rounds. Other short-search target recipes were unstable or inaccurate.

| Natural Leduc seed | Starting exploitability | A at 2 charged seconds | D, 17 updates per fit at 2 seconds | First sustained sub-1 µBB, longer D run |
| --- | ---: | ---: | ---: | ---: |
| 0 | 846.0 µBB | 1,839 µBB | 32.2 µBB | 4.28 s |
| 42 | 279.5 µBB | 1,662 µBB | 99.0 µBB | 4.56 s |

Performance is for the exported realization-average readout. The corresponding longer A controls still had 341 and 387 µBB at eight charged seconds. D reached 0.011 and 0.021 µBB at that same longer budget. With 17 updates per fit, fitting amortizes across more valid strategic rounds. This is numerical self-play acceleration on the analytic chart. The experiment leaves neural generalization and whether search can be an economical teacher for a generalizing network open.

Independent fresh test-time refinement through 1,024 rounds did not improve the D-16 two-second snapshots (33.0 and 95.8 µBB). It improved the weaker A snapshots from 2,192 and 1,427 µBB to 224 and 349 µBB. The replay uses the actual saved networks at the first finished generation at or just above the two-second mark. The training table instead compares the last finished generation at or below two seconds. Differences in the archived points follow from that convention. Some raw search offers worsened by more than 1 BB/hand before fallback. The matched direct advantage of batching survives the evaluation grid for these two A/D comparisons, while the tested fresh test-time search shows little amplification of the stronger models.

[Training cost](../results/search-enhanced-neural-learning/training-cost.png) · [Gain retention](../results/search-enhanced-neural-learning/teacher-and-retained-gain.png) · [Independent budgets](../results/search-enhanced-neural-learning/evaluation-budget-matrix.png)

## Training semantics and initialization

All runs preserve FP64, two 256-wide perspective accumulators, two clipped width-64 hidden layers, two private-range vectors, public observations, the acting seat, and the belief, value, CFV and policy heads. Joint inferred belief conditions the value, CFV and policy readouts. Cumulative regret and realization-average readouts stay separate. The analytic fit interpolates a public-observation chart and remains insensitive to many changes in the input reaches at fixed observations. It is a numerical control.

Cold starts share seeded perturbed random weights. Residual arms decode the actual PR #49 realization-average checkpoints and reset statistical memory once. They use that behavior as their first policy, initialize regrets to 0.1 times its probabilities, start the optimizer clock at zero and start with an empty average. The input checkpoint and its hash are recorded. The untouched PR #49 weights and all archived runs remain available. Archived PR #50 cold-start parity at zero search is tested independently.

| Arm | Semantics | State that survives a projection |
| --- | --- | --- |
| A | One published alternating predictive DCFR+ update | Corrected regret, eager predicted policy, weighted realization average, clocks and scale |
| B | B_train fresh broad predictive updates from the deployed average. A charged two-BR incumbent rule chooses each seat's best safe offer among the new current and the search average. Distill the combined policy. | Current and a realization accumulator made from that policy. Discard old regret and old clock. |
| B-raw | Same fresh search, export its raw realization-average proposal | Same reset as B. Independent scoring measures the resulting possible deterioration. |
| C-exact | From current behavior, obtain a safe teacher, then substitute its continuation behavior into the exact CFV backup. The reach and regret center belong to the update trajectory. | The biased updated regret and its predicted next policy, with the old realization-average trajectory advanced one sample |
| C-neural | Same teacher selection, but predict action CFVs with the current network evaluated at the teacher's range context | Same biased strategic state semantics as C-exact |
| D | One base update and B_train more contiguous exact predictive DCFR+ updates before fitting | Same as A, advanced through every exact strategic iteration, with the corresponding average and discount clocks |
| E | Same safer teacher as B. Regress the difference in policy scores and weighted realization values on the frozen trunk features in FP64. | Updated policy and average readouts. Each new teacher begins with fresh state. |

Published predictive DCFR+ discounts the previous nonnegative regret, adds current centered CFV and clips at zero. Its next strategy scores discount the corrected regret and add the most recent centered CFV again. The prediction uses no additional tree traversal. Realization averaging weights iteration k by k⁵. D preserves this recurrence between projections. Its in-exact-arithmetic equivalence to tabular batching requires accurate strategic memory projection and uses no policy teacher. The short-search policy resets, alternative continuation critic, and residual-only fitting have no CFR convergence guarantee. In C-neural, the analytic chart's limited range sensitivity also limits the meaning of changing its range input.

Each generation records exact before, teacher and post-fit exploitability, raw teacher, exact raw average target, current versus average, retention, strategic rounds, teacher rounds and passes, model calls, projection count and separate timing components. C compares teacher gain on current policies and records average performance separately. Other arms compare projected averages. Retention uses positive teacher gains above 1e-9 in payoff units. B observed no gains above 0.01 µBB on either natural checkpoint. Slight apparent improvement can also come from the numerical cutoff on tiny realization weights. B-raw, C and E show large harmful transients. The raw traces retain failures, including failed policy fitting by the frozen-trunk residual readouts.

## Games and cost controls

The six-game ladder is Matching Pennies, symmetric and perturbed RPS, three-card Kuhn, full-suit thirteen-card Kuhn, and standard fixed-limit Leduc. Units are native payoff/hand for the small games and BB/hand for Leduc. KP-13 adapts the uniform rule tree of Claude's PR #37 at the archived revision 413862e8e37a58cced4f60ce8514a9525203f764. Its 156 equiprobable ordered deals exclude repeats. The common interface handles 13 private channels, a normalized masked 13×13 joint belief, and 26 range inputs. For the analytic chart only, four public logit knots encode that full posterior inside the same W64 hidden layers. The small games and KP-13 are capped pilots. KP-13 D-16 finished around 2e-12 native payoff/hand in both pilots. This tests that the benchmark and exact targets extend without changing hidden width. [PR #37](https://github.com/rhalbersma/negamix/pull/37)

One full-width refinement round is a pair of alternating seat updates, counting two exact critic backups and two explicit all-history reach sweeps. Target construction counts three additional passes. It includes a decision-history accumulation pass. One Ivey refinement round is a single-seat update. Training-time work counts actual orchestration, fitting, forwards, search initialization, teacher generation and deployed guard calls. Offline exact scoring, checkpoint serialization, model construction/loading, and JIT warmup are outside charged algorithm clocks. The training process records peak RSS, which includes shared framework and prior-run memory. Wall-clock time can vary because the experiment ran on a shared two-CPU worker. Work counters and run configurations are retained.

The B_train grid is 0, 1, 2, 4, 8, 16 for primary comparisons. B-raw/C/E use focused pilots. Spatial depth is fixed to full width and full depth in this milestone. The sampled whole-profile evaluator starts fresh from each deployed average, tries a continued full-width predictive schedule, and safety-filters candidate averages with exact BR calls. Those calls are charged. Independent exact scoring separately reports the whole profile, both seats, pinned-root loss and continuation loss. It does not choose candidates. B_eval runs 0–1024 on natural Leduc, and is truncated to 128 on the cold ladder. Several measured training times support the iso-exploitability representation. No new selective-search mechanism is needed for these comparisons.

## Adversarial evaluation

The primary A and D-16 two-second checkpoints use matching W64 architectures and training-time round budgets for their independent Iveys. An Ivey trains by one-seat predictive regret minimization against the specified frozen opponent profile, using the same analytic heads and deployment interface. The full opponent policy is an explicit model. Its realized hidden information is unavailable. Separate Iveys train against the zero-lookahead profile and the 64-round enhanced profile. A supervised exact-response checkpoint for each zero-lookahead opponent validates the independent payoff ceiling. Further refinement cannot improve that exact response against its unchanged target. In the warmed rerun, the analytic learners' independent response gaps were at most 2.29 µBB against the frozen targets and 2.20 µBB against the enhanced targets. All eight supervised controls matched their independent exact BR values within 2e-12 BB/hand.

Defensive and offensive budgets vary independently through 128 rounds in the representative study. Offense can target the original frozen policy or adapt to the actual refined opponent. Historical PR #51 Iveys are a separate comparison. Exact policy-value guard evaluations of unilateral Ivey offers are charged. The complete raw surfaces contain both seats, payoffs, evaluator gaps, the exact exploitability of the Nash profile and actual costs. Equal-computation comparisons take the last offensive point within the defensive wall-clock ceiling. This cutoff can differ from matching iteration counts.

[Payoff surfaces](../results/search-enhanced-neural-learning/ivey-surfaces.png) · [Equal-compute curves](../results/search-enhanced-neural-learning/equal-computation.png)

## Interpretation and reproducibility

KataGo separated the cost of generating self-play experience from the cost of a high-quality policy target through randomized playout caps. It also separated exploratory visits from the policy to distill. Negamix similarly needs to distinguish generating behavior, search proposals and the policy used for evaluation. This experiment uses deterministic enumeration and fixed cap arms so that they can be compared cleanly. It leaves randomized caps, selectively admitting improvement targets, and learning meaningful semantic heads on truly held-out reach distributions to subsequent work. [David Wu, Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565)

~~~sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ck=results/nnue-cfr-recovery/checkpoints
out=/tmp/negamix-search-learning
python training/nnue_search_learning.py --games pennies rps perturbed kuhn kuhn13 --output "$out/runs" --seconds .23 --generations 384
python training/nnue_search_learning.py --games leduc --output "$out/runs" --seconds 1.15 --methods A B D --budgets 0 4 16
python training/nnue_search_learning.py --games leduc --regime residual --checkpoints "$ck" --output "$out/runs" --seconds 2.2 --full
python training/nnue_search_learning.py --games leduc --regime residual --checkpoints "$ck" --output "$out/extended" --seconds 8.5 --methods A D --budgets 0 16
for t in t0.5 t1 t2; do
  python training/eval_search_learning.py "$out/runs" "$out/eval" --tag "$t"
done
python training/eval_search_learning.py "$out/runs" "$out/eval" --regime cold --tag t0.1 --games pennies rps perturbed kuhn kuhn13 leduc --max-eval 128
python training/eval_learning_ivey.py "$out/runs" "$out/eval" "$out/ivey" --historical results/selective-residual-repair/ivey
python training/report_search_learning.py "$out" "$out/report"
python -m unittest discover -s training -p 'test_search_learning.py' -v
~~~

Resume training with the same configuration, a larger cumulative seconds or generation budget, and the resume flag. The final weights, optimizer clocks, average mass, regret normalizer, costs, and random states are saved. The archive keeps exact policy/average diagnostics, test-time matrices, raw timing logs, and the selected networks used for all reported evaluations. The milestone uses Boost Software License 1.0.
