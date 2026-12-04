# Leduc calibration priority

LP3 and LP13 retain their certified configurations, seeds 0 and 42, Adam
state, teacher clocks, width and loss-head layout. All scores below are
mBB/hand. The gate remains 32 consecutive fits strictly below 1 in every
applicable deployment context on both seeds.

## LP3 Phase B

The original B restore reproduced the certified predecessor configuration
and the failed B endpoints to 1e-12 native units. Both checkpoints had
73,728 lifetime playing Adam steps, 64 moving-teacher fits and 1,088 teacher
rounds. The worst-context endpoints were 13.582/4.185. The previous window
maxima were 15.696/15.798. The teacher realization-average endpoint, with
the recipe's perturbation, scored 0.441/0.396. The neural failure was much
larger than the teacher's own exploitability.

The independent archived frozen-B replay crossed the 32-fit fitting gate
on both seeds. It used 130 and 95 further fits, with maxima 0.972 and 0.993
and final maxima 0.520 and 0.672. That stationary replay did not certify
moving-teacher B.

All short controls fork the same paired checkpoints and preserve the
independently moving tabular trajectory. B0 is unchanged. B1 doubles the
number of Adam steps per strategic update. B2 weights belief KL by exact
joint public mass. B3 weights policy KL by chance times the teacher's own
realization reach. B4 applies both corrections. Belief and policy denominators
are fixed at the starting snapshot. The value loss and loss-head
coefficients are unchanged. The additional frozen control holds the exact
fit-64 target fixed and uses the same Adam work.

| Recipe | Worst context after 512 added Adam steps, seeds 0/42 | Worst context after 4 teacher batches, seeds 0/42 |
|---|---:|---:|
| B0 | 11.930 / 3.776 | 11.930 / 3.776 |
| B1 | 12.135 / 3.728 | 10.648 / 3.313 |
| B2 | 11.559 / 4.728 | 11.559 / 4.728 |
| B3 | 11.243 / 3.120 | 11.243 / 3.120 |
| B4 | 10.994 / 4.225 | 10.994 / 4.225 |
| Frozen B target | 12.577 / 3.708 | No teacher update |

At equal work B1 has only two teacher batches, and at equal progress it
spends 1,024 Adam steps. The small stationary control also misses the
first four endpoints, so those points do not attribute the entire gap to
target motion. B0's largest row drift starts at about 0.007/0.002 TV and
falls to about 0.003/0.002 in four fits. B3 is the best paired weighting
at equal short-run cost. B4's slightly better seed 0 endpoint comes with
worse seed 42 learned-belief play.

At B3 fit 96, after 12,288 additional Adam steps and 1,632 more teacher
rounds per seed, the three exact deployment scores were 0.304/2.918/0.307
and 0.317/2.146/0.316 (teacher-conditioned / own Bayesian / learned). In
the last 32 the worst context was 4.537 and 2.683. Both the learned and
teacher-conditioned windows passed individually. Own-policy Bayesian play
prevents Phase B certification.

Measured at fit 32, the exact own-vs-teacher-range policy gap is localized.
On seed 0 replacing observations 50 and 53 with the same network's
teacher-conditioned policy changes 6.550 to 2.867 jointly, with posterior
TV of 0.203 and 0.330. Adding obs 28 and 25 lowers it to 1.418. On seed 42,
obs 53 and 49 lower 3.132 to 1.095. The exact best-response evaluator is
rerun after each substitution. This is a causal profile diagnostic under
specified interventions, with no change to the deployed checkpoint.

B3R tests a direct response to the localized own-range projection gap.
It averages the original B3 policy CE/KL loss over the teacher's exact
input and the fitted network's exact own-strategy Bayesian range input.
The own ranges are frozen during each fit and recalculated from the
current model at the next fit. The teacher remains independently moving,
with the same policy targets, Adam schedule, belief and value supervision.
This is a separately versioned diagnostic fork from the B3 fit-96 saved
states. The B3 continuation uses exactly the same state and teacher work.

The paired B3R audit uses the original three strategic deployment contexts. After 16 B3R fits, the worst scores were 0.818 and
0.605, versus 2.590 and 2.118 for B3. Continuing from those saved states
passed the paired sustained gate at experiment fits 129–160. Each seed
ended at 94,208 lifetime playing Adam steps and 3,808 teacher rounds.
The exact window maxima were 0.537/0.357 and the endpoints were
0.218/0.354. The result certifies the versioned B3R moving-teacher recipe.
Neither the original B0 arm nor the frozen replay is promoted to B
certification.

## LP13 Phase A

Both fit-512 exact-range 128/64 SoG PV checkpoints were verified. They
had 73,728 cumulative Adam steps, with exact-range endpoints 5.546/3.913
and previous window maxima 5.774/4.018. Reproduction reproduced the
registered exact-range context to 1e-12 native. The policy intervention
transfers the generic own-realization weighting from LD6 and LP3, with
a fixed denominator set to reproduce the original SoG public-state-sum
scale under uniform row weights. Belief supervision remains disabled as
defined by the exact-range PV recipe. The unsupervised learned-belief
context is logged separately and does not qualify as a trained deployment.

The 16-fit A0 control reaches 5.438/3.859 at 75,776 Adam steps. A3 reaches
2.883/2.237 at the same work. This supports a fixed-capacity continuation
without a rank-specific loss coefficient. At 96 fits (86,016 lifetime
Adam steps) A3 reaches 1.341/1.310, with last-window maxima 1.623/1.555.
The A3R arm restores the exact fit-64 A3 checkpoints and tests the same
detached own-range exposure used on LP3. Its fixed teacher and absence of
a belief loss are maintained.

## LP3 Phase C

At the first transition, full proposal admission raised the exact
teacher current-policy exploitability from 6.875/4.694 to
1,213.130/1,209.462, and the 4-fit deployed endpoints were 17.496/10.847.
The failed control is preserved.

The tiny Played admission uses alpha = 1/4096, mass-weighted belief
supervision and dual-range realized policy supervision. It preserves
the C proposal network and its scheduled fitting. The first current-policy
proposals move 6.875/4.694 to 7.038/4.822 before the teacher update.
The admission rate is 100% by recipe, with nonzero policy movement;
this diagnostic does not use a rejection guard. After 32 fits the
deployed exact window maxima were 0.760/0.665 and the endpoints were
0.257/0.505. Both seeds ended at 98,304 total playing Adam steps,
4,096 proposal Adam steps, and 4,352 teacher rounds. This certifies the
specified tiny-admission C recipe. The independently preserved full-
admission arm failed.

## LP3 Phase D and Phase E controls

The tiny-admission D recipe keeps the separate proposal network and
consumes learned belief inputs in the main fit, with the same own-range
diagnostic term. Both seeds cleared all 32 fits. The maximum in any
deployment context was 0.669/0.329, and endpoint maxima were 0.207/0.208.
Each seed ended with 102,400 lifetime playing Adam steps, 8,192 proposal
steps and 4,896 teacher rounds.

At E, the playing network becomes the proposal source. The original
current-target convention failed its four-fit trial at the same admission
coefficient. The endpoint maxima were 7.647/3.879, and the 4-fit maxima
were 7.943/6.024. The exact current teacher scores at the endpoint
were already 5.364/4.237. The run did not continue this failed objective.
The separate E-avg recipe retains realized-average teacher targets and
uses the playing network's learned-belief proposal. Both its proposal
mixture and target convention are logged explicitly.

E-avg completed both 32-fit windows. Its worst-context endpoints were
0.202 and 0.197, with window maxima 0.224 and 0.208, at 106,496 lifetime playing Adam steps and 5,440 teacher
rounds. Every mixed proposal was admitted, with no rejection or teacher
freeze. This yields an A–E pass for LP3 using the explicitly versioned
B3R, C-tiny, D-tiny and E-avg sequence. The E-current objective still
has a failed transition at the same admission coefficient. None of the
tiny-admission results establish full proposal replacement.

## LP13 sustained Phase A and moving teacher entry

A3R passes the 32-fit exact-range window at experiment fits 65–96 on both
seeds. Window maxima were 0.787/0.682 and the certified endpoints were
0.506/0.493 at 86,016 lifetime Adam steps. At matched fit 96, A3 was
1.341/1.310. The LP13 Phase B launch restores the separately verified
A3R checkpoint pair and their Adam states. The exact independent teacher
starts from its original cold state, following the phase definition.
The exact-range pathway has the unchanged 1 mBB target.

## LP13 Phase B failure mechanism

Cold B strongly perturbs an already accurate A student. At fit 16, the
independently moving teacher averages had already reached 0.782/0.973,
while students were at 46.313/48.093. At fit 64, teachers reached
0.193/0.272 and students 17.362/25.683, at 94,208 lifetime Adam steps.
The teacher-conditioned student scores were 17.677/25.315, close to the
own Bayesian results. LP3's earlier own-range-only failure therefore
does not explain most of this LP13 gap.

The delayed-admission diagnostic copied only the independent teacher
state from the cold B run at 544 teacher rounds. It restored the student
and both Adam states from the certified A checkpoint. Before fitting,
the student scored 0.506/0.493 in its own exact ranges, but 34.404/25.752
under the strong teacher's ranges. The unfitted teachers scored
0.237/0.338. Unweighted policy KL under those teacher inputs was
0.682/0.674. This establishes a contextual projection mismatch even
when both policies are independently strong.

After 16 delayed fits at 88,064 lifetime Adam steps, students scored
38.867/39.204. This improves on cold entry at the same neural work,
46.313/48.093, and uses 816 versus 272 teacher rounds. It remains far
above the certification gate. Both recipes used the unchanged width,
teacher semantics, exact-range deployment and 128-step fitting budget.

The 16-fit continuation from the paired B fit-64 states compares exact
moving and frozen teacher targets at 96,256 lifetime playing Adam steps.
Moving B ends at 12.666/16.588 after 1,360 teacher rounds, with last-32
maxima of 23.874/33.309. Frozen replay ends at 12.345/17.280, holding
the teacher at 1,088 rounds. Removal of target drift gives little
improvement at matched fitting work. The dominant remaining gap is
strategic projection onto the strong independently trained teacher,
even over a stationary interval. Neither the cold continuation nor
the delayed-entry nor the frozen control passes LP13 B. LP13 C–E
therefore stay blocked.

## A–E matrix

| Game | A | B | C | D | E |
|---|---|---|---|---|---|
| MP | Certified | Certified | Certified | Certified | Certified |
| RPS | Certified | Certified | Certified | Certified | Certified |
| RPS* | Certified | Certified | Certified | Certified | Certified |
| KP3 | Certified | Certified | Certified | Certified | Certified |
| KP13 | Certified | Certified | Certified | Certified | Certified |
| LP3 | Certified | B3R certified | C-tiny certified | D-tiny certified | E-avg certified |
| LP13 | A3R exact-range certified | Failed gate | Blocked | Blocked | Blocked |
| LD6 | Certified | Certified | Incomplete sustained window | Blocked | Blocked |
| Mia | Failed gate | Blocked | Blocked | Blocked | Blocked |

The matrix JSON retains prior certificates, measured windows, incomplete
controls and the Adam clocks wherever source metrics are available.
LD6 resumes in a bounded checkpoint tranche. The previously certified
B checkpoints and all Mia checkpoints are unchanged.

## Reproduction

The archived stage matrix selects the LP3 B and LP13 A checkpoint pairs.
With that matrix and the existing run artifact root, the short comparisons
are reproducible with one CPU thread per process.

```bash
PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python training/audit_leduc_priority.py RUNS MATRIX --game lp3 --seed 0 \
  --recipes B0 B1 B2 B3 B4 freeze --fits 4
```

Use seed 42 for the second seed. For LP13 use `--game lp13 --recipes A0 A3
--fits 16`. Extend using the indicated winning arm and absolute experiment
fit count. The milestone checkpoints retain both Adam states, all teacher
state, clock, fixed weight denominators and RNG. Pass `--resume-evidence`
with the trace carrying the milestone artifact to restore from it.
The exact LP3 range diagnostic has its own script and reproduces the saved
scores before making any substitution.
