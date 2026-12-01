# Root-sensitive optimization pilots

This pilot follows the root-security geometry and observability studies. It leaves the frozen networks and PR #41 controller unchanged. The four starts are deterministic positive seeds in perturbed RPS, Kuhn and standard Leduc plus the archived seed-0 CFR+ current policy in Leduc. Every reported result is independently evaluated against the pinned sequence-form LP and exact two-seat best responses.

## Compared methods

- Alternating CFR+ and DCFR return their realization averages. Ordinary MMD and globally tuned MMD return their current policies. The published moving-magnet controls are (0.1, 1, 0.05). The globally accelerated control transfers the archived benchmark-specific settings. The parameter search is prior research and this pilot does not tune it against root loss. MMD uses the conditional tabular critic in the generic benchmark's payoff units. With an exactly zero input probability a finite logit floor is used. Numerical irreversibility of a saturated probability is a limitation of that frozen-current comparison.
- PR #41 is replayed at the same starts. The root-only plus full control spends cheap batches learning the root with frozen descendants and reserves every third block for full depth. Both use the previous entry-cap deployment.
- The dual bundle uses at most eight supporting planes. It proposes a maximizer of the lower envelope of those upper planes in a root probability trust box. That envelope is an optimistic approximation to the concave security value. Each proposed pin is checked with a full LP. A profitable feasible continuation is extracted from the LP and tested by exact best response against all opponent deviations. Rejected proposals shrink the box. Numerical master failures preserve the incumbent and are charged. Every fourth round offers the next average from an independent persistent full-depth CFR+ lane. Its opponent policy is offered separately and certified against the opponent's previous bound. Surrogate selection and table eviction do not remove full-depth computation. A finite activity cutoff and numerical tolerances can still limit progress.

The seed-42 comparison uses powers of two through 256 logical rounds. A round does not equate an LP to a critic sweep. Raw records preserve both counts, exact BR passes, reconstruction work where available, cumulative charged time and retained numeric arrays. Retained arrays exclude Python container, shared game representation and native LP scratch. The bundle charges construction and every online LP and best-response test. The separate LP used only for evaluation is outside all application clocks. Raw CFR and MMD policies are diagnostic competitive references. They are never presented as safe grafts.

## Results

On the deterministic Leduc seed, the bundle passed below 1 µBB/hand at 32 rounds and 33 pinned LPs, taking 317 ms. By round 256 its pinned loss was indistinguishable from zero, its global exploitability was 4,246 µBB/hand, and it had spent 2.40 s. Alternating CFR+ at 256 rounds took about 15 ms and had pinned loss 19.68 and global exploitability 957 µBB/hand. The bundle established a much better first move for this seed, with a larger global bound and far higher compute. On the frozen Leduc current policy, the starting pinned loss was 1.952 µBB/hand. The bundle crossed 1 at 17 paid pinned LPs and about 163 ms. Ordinary MMD crossed this threshold on the same trace at lower cost, while strongly degrading global exploitability as a raw profile. At 256 rounds the bundle's global exploitability was 177.48 µBB/hand versus 593.33 for the initial witness.

These runs do not establish that the root LP is a useful engine component at matched work. The bounded plane model can find accurate root distributions without driving the complete witness equally close to Nash, but depends on repeated expensive exact continuation solves. The one-root cheap refinement ablation did not recover that accuracy. The rates of a finite raw orbit, the behavior of a safety bound, and eventual equilibrium convergence of the independent full-depth lane are separate.

## Reproduce

~~~sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p study-opt
python training/probe_root_sensitive.py --output study-opt/optimization.jsonl.gz
python training/report_root_sensitive.py --raw study-opt/optimization.jsonl.gz --output study-opt-report
python -m unittest test_root_sensitive
~~~
