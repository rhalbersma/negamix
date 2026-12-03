# LD6 belief conditioning and shared-parameter interference

## Protocol

Restore the two certified Phase B checkpoints and the archived Played C
teacher trajectory at alpha = 1/4096. The trajectory includes 17 strategic
rounds. Every single-fit cell restores the same model, Adam moments, clocks
and random states. The isolated cells keep the B explicit ranges and B policy
and value supervision. The full cells restore C policy and value supervision
with B ranges and then with C ranges. All cells use the existing 128-step
full/sparse Adam schedule. The original arms reproduce the archived exact
deployment scores in all three contexts.

For a public state h, let the exact joint target numerator be
N(h,i,j) = chance(h,i,j) × reach(h,0,i) × reach(h,1,j). Its mass M(h) is the
sum over i,j. The implementation uses the established log posterior
reconstruction to compute M and verifies the recovered target. Positive mass
has the conditional target N/M. Zero mass contributes no belief loss. The
fixed denominator is the sum of B masses over the public states for each seed,
held fixed across B and C arms and through the moving-teacher diagnostic.
The weight for h is M(h) divided by that fixed denominator. For LD6, the KL
of the factorized joint equals the sum of the two typed marginal KLs.
The loss uses the difference between log loss and target entropy, so the
mass-weighted model gradient is the gradient of a proper log loss applied
to the unnormalized numerator. The original arm uses one equal weight per
defined public state. No floor or novel supervision target is used.

The isolation arm detaches the input of the belief affine layer. This blocks
the belief objective's path into the feature transform, transform bias and
shared layer. The belief weights and bias still receive their gradients.
The policy and value gradients are unchanged by this routing operation.
With explicit range input, both strategic heads consume supplied ranges.
In the learned-belief deployment context, the changed belief head can still
change the policy through the range input.

The gradient-scale control multiplies the original belief loss by a fixed
per-seed constant chosen to match the initial C-arm norm of the concatenated
belief-head and trunk gradients of the mass arm. The same constant is used
for the corresponding B arm. This matches the global initial norm while
leaving the allocation between parameter groups and across rows measurable.

## Isolated intervention

Exact deploy exploitability is in milli-native. Values are teacher-conditioned /
autonomous Bayesian / autonomous learned beliefs. The same C teacher snapshot
defines teacher-conditioned scoring for every cell. The trace also reports
the readout under B teacher context.

| Belief recipe | Seed 0, B labels | Seed 0, C labels | Seed 42, B labels | Seed 42, C labels |
|---|---:|---:|---:|---:|
| Original | 0.491 / 0.488 / 0.439 | 37.448 / 30.371 / 35.225 | 0.568 / 0.575 / 0.568 | 15.486 / 14.982 / 15.663 |
| Mass | 0.665 / 0.726 / 0.663 | 0.660 / 0.720 / 0.658 | 0.599 / 0.604 / 0.600 | 0.598 / 0.603 / 0.599 |
| Isolated | 0.662 / 0.664 / 0.754 | 0.662 / 0.660 / 5.292 | 0.574 / 0.592 / 0.621 | 0.574 / 0.593 / 0.887 |
| Mass and isolated | 0.662 / 0.664 / 0.755 | 0.662 / 0.664 / 0.755 | 0.574 / 0.592 / 0.547 | 0.574 / 0.592 / 0.547 |
| Initial norm matched | 0.649 / 0.652 / 0.860 | 1.109 / 1.153 / 0.949 | 0.571 / 0.588 / 0.609 | 0.466 / 0.496 / 0.760 |

The C target numerator changed in L1 by 3.48e-5 and 3.01e-5. The public
mass sums moved by 1.58e-5 and 1.46e-5. Original belief trunk gradients
started at 0.896 and 0.444 on C labels. Mass weighting reduced them to
0.000648 and 0.000264. Initial norm matching used coefficients 0.00453 and
0.00157. It matched joint norms of 0.00417 and 0.000769 and left belief trunk
norms of 0.00406 and 0.000699. The mass recipe improved the paired gate
compared with this control. Part of the distinction is how a fixed total norm
is distributed between the trunk and the belief head.

The shared layer moved by 0.890 and 1.011 in parameter L2 distance with C
labels and original supervision, compared with 0.0134 and 0.0137 with mass
weighting. Its Adam first moments changed by 0.247 and 0.170 versus 0.00104
and 0.000326. The first Adam transform update norms were 0.0180 and 0.0199
versus 0.00167 and 0.00111. These measurements show the parameter and
optimizer-state disturbance. A comparison that resets or exchanges moments
would be needed to causally estimate additional amplification by those
moments. That intervention would depart from the matched restored state.

Mass weighting deliberately sacrifices some unweighted conditional accuracy.
Under C labels, post-fit mean joint TV was 0.270/0.241 with mass weighting
versus 0.222/0.183 for the original fit. The explicit input override changes
the strategy and its constructed posterior. The learned belief head itself
consumes only public features. The raw diagnostics include both scales of KL
and TV, both range inputs and both B and C comparison targets.

The isolated screen used 20 fits, 2,560 playing Adam steps and 165.18 summed
fit-seconds across both seeds. The 312.77 summed cell-seconds include score,
restore and gradient diagnostics. The two seed processes ran concurrently.

## Reintroducing the full transition

| Recipe | Inputs | Seed 0 | Seed 42 |
|---|---|---:|---:|
| Original | B | 51.944 / 45.463 / 49.900 | 16.278 / 16.207 / 16.338 |
| Original | C | 51.211 / 49.041 / 50.093 | 15.939 / 15.976 / 16.007 |
| Mass | B | 7.264 / 6.702 / 7.267 | 5.243 / 5.530 / 5.269 |
| Mass | C | 6.634 / 7.250 / 6.648 | 5.443 / 5.563 / 5.533 |
| Mass and isolated | B | 5.648 / 6.789 / 9.029 | 4.969 / 5.474 / 5.551 |
| Mass and isolated | C | 6.385 / 7.687 / 8.634 | 3.924 / 4.257 / 7.033 |

The mass-weighted full C fit still changes strategically important policy
rows substantially. For C ranges, mean first-to-last fit TV in the top
importance quartile was 0.123/0.115 with mass weighting and 0.100/0.112 in
the original fit. Importance is the B counterfactual mass times the action
value span. The expanded trace records loss and routed gradient contributions
by B-defined public reach, counterfactual mass, and this importance proxy.
For example, the lowest public-reach quartile's belief trunk gradient norm
fell from 0.863/0.402 with the original loss to 3.96e-11/8.75e-12 with
mass weighting. The highest quartile supplied almost all of the mass arm's
belief trunk gradient. This is the intended conditioning change. It gives
little direct supervision to the states least visited by the reference
policy. The fixed-reference global high-best-response-reach and low-public-
reach intersection was empty, so that intersection yields no policy-change
estimate. The separate observation-2 replay measures the archived rare-route
witness using opening action margins.

The observation-2 replay measured the minimum best-alternative-minus-claim-one
opening margin across the six dice types against exact seat-0 best-response
continuation, under the C explicit range readout. The unfitted minimum was
0.02620/0.02232 native. It became 0.23097/−0.00322 after the original fit and
0.03659/0.02376 after the mass fit. Mass weighting preserved a positive
margin on this witness on both seeds. The original seed 42 fit made entry
profitable for a type. Maximum private-row policy TV at obs 2 was
0.229/0.204 for the original fit and 0.058/0.038 for the mass fit. This
witness isolates one entry route. The remaining whole-game exploitability
still exceeds the gate. The four targeted replays used 512 playing Adam
steps and 56.31 summed cell-seconds.

The full screen adds 12 single-fit cells, 1,536 playing Adam steps, and
147.67 summed fit-seconds. Total summed cell-seconds were 271.62. These
single-fit comparisons hold the exact strategic target fixed within each
arm. Their clock is one scheduled fit from the B checkpoint.

## Bounded moving-teacher diagnostic

Restore the same B checkpoints for two three-fit runs per seed. The original
proposal network learns from the teacher's current policy each fit using
its existing Adam schedule. The replay applies the original tiny Played
admission rule at every fit. At the first teacher update it checks the archived
state digest. Teacher targets, ranges, and exact evaluation evolve normally.
Only the experimental mass arm's belief loss is changed. The first fit
reproduces the corresponding all-C single-fit arm.

| Recipe | Seed 0 worst context over fits 1 / 2 / 3 | Seed 42 worst context over fits 1 / 2 / 3 |
|---|---:|---:|
| Original | 51.211 / 45.425 / 33.853 | 16.007 / 20.803 / 16.908 |
| Mass | 7.250 / 2.201 / 6.218 | 5.563 / 4.308 / 3.511 |

The exact teacher realization-average endpoint remained 0.0022/0.0016
milli-native across the two loss arms. The rows use 51 strategic rounds,
384 playing Adam steps and 384 proposal Adam steps per run, with 131.63 s
summed cell time across the four runs. The seed 0 rebound and the continued
paired gate failure leave sustained Phase C paused. These experiments
support belief-mass weighting as a targeted repair of the isolated
conditional-posterior instability. The full transition needs work on
strategic targets and deterrence before further certification.

## Reproduction

Use the paired certified B window and checkpoint paths from the
LD6 Phase B record, the archived guard and the target factorial. Set
`PYTHONPATH=training` and use one CPU thread per process.

```bash
PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python training/audit_ld6_belief_conditioning.py RUNS MATRIX \
  results/calibration/ld6-admission-diagnostics/guard.jsonl \
  results/calibration/ld6-target-factorial/factorial.jsonl --seed 0
```

Use `--seed 42` for the other seed, then `--stage full --recipes original mass
combined` for the reintroduction cells. `--stage full --c-input-only --recipes
original mass` selects the two exact full-C deterrence replays. The
preceding traces omit the additional obs-2 columns. Run
`training/audit_ld6_moving_conditioning.py RUNS MATRIX GUARD --seed SEED` for
the bounded moving-teacher control. These entry points leave the frozen
production recipes and checkpoint files intact.
