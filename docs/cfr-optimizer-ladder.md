# Strategic optimizer ladder before search

This study starts from PR #49 (d5be0fef6055e507bb75225d4a0296f57093511f). It fixes the game definitions, deterministic tree traversal, exact two-seat best responses, and the width-64 analytic NNUE. Exploitability is the half sum of the two exact best-response values. Standard Leduc uses BB/hand. Matching Pennies, symmetric RPS, perturbed RPS, and Kuhn use the adapter's native payoff/hand. The same numerical thresholds apply in native units, without calling those units big blinds.

## Algorithms and source audit

Let D(j,a) be the current action CFV minus the current strategy's expected CFV at information set j. Each seat alternates. The second seat evaluates after the first seat updates its behavior. Let X be the average accumulator in realization coordinates and Y the acting seat's current own-reach-weighted behavior. A round with averaging clock t uses X ← ((t−1)/t)^γ X + Y. This gives sample weights proportional to t^γ. Behavior is obtained by normalizing each legal row. Zero-mass rows use uniform legal actions. The current policy uses positive scores and the same zero-mass fallback.

| Method | Persistent regret update at clock t | Next strategy scores | Schedule |
| --- | --- | --- | --- |
| CFR+ | [R + D]₊ | R after update | γ=1, zero averaging delay |
| DCFR | d(t−1, α or β)R + D, exponent chosen by the **old** sign | Positive part of updated R | α=1.5, β=0, γ=2 |
| DCFR+ | [d(t−1, α)R + D]₊ | Updated R | α=1.5, γ=4 |
| PDCFR+ | [d(t−1, α)R + D]₊ | [d(t, α)R + D]₊ with updated R | α=2.3, γ=5 |

Here d(t, a)=t^a/(t^a+1) for t>0 and d(0, a)=0. The prediction uses the latest instantaneous regret and is centered on the behavior that actually produced it. It is an eager arithmetic operation using the same critic output. There is no extra predictor critic or traversal. At a positive clock, DCFR's β=0 gives a factor of one half for old negative regret. Signed regret remains available to future updates.

CFR+ uses the repo's zero-delay linear-averaging protocol. DCFR follows Brown and Sandholm's recommended schedule and the signed prior-discount form used by Xu et al. DCFR+ and PDCFR+ follow Xu et al.'s paper formulas and evaluation parameters. The authors' Python repository at d81089530a2a14dc3318984c828393ebcea139ee instead adds **1.5** in the denominator of its DCFR+ update. The separate `dcfr+-reference-code` control evaluates that equation with identical Leduc starts. Results for that control do not enter the four-way recommendation. The older PR #49 DCFR research pilot applies discounting at a different point in the update, so this study does not use it as the published DCFR baseline. [CFR+](https://arxiv.org/abs/1407.5042) · [DCFR](https://arxiv.org/abs/1809.04040) · [DCFR+ and PDCFR+](https://www.ijcai.org/proceedings/2024/0583) · [Authors' reference code](https://github.com/rpSebastian/PDCFRPlus/tree/d81089530a2a14dc3318984c828393ebcea139ee)

## Protocol

Two identical non-equilibrium initializations are reused across optimizers. The initial behavior comes from PR #49's biased width-64 initializer. Tabular CFR+ receives the archived 0.1 policy pseudomass. The published discounted update discards unsupported previous mass at its first update. Initial behavior remains matched. Discarding prior mass is recorded as a consequence of the zero discount for clock zero. The test with prior mass and a nonzero clock is separate.

The cap is 131,072 iterations in Leduc and 4,194,304 on the smaller games. The evaluator logs every iteration through 32 and about eight evenly log-spaced observations per octave thereafter. A sustained threshold is the first point in the run's *terminal* sequence of three or more logged points all below threshold. Both first and sustained crossings are measured on the grid, so each can occur between samples. A blank is censored at the horizon. Instantaneous regrets and sampled policy movement are recorded at each measurement. The fit of log exploitability against log iterations is local to each adjacent threshold interval. The output preserves rebounds without fitting a global rate law.

There are two reach passes and two CFV passes each tabular round. A realization projection over rows adds arithmetic to the update. Full tree equivalents in the analytic transfer also count target generation (reach, terminal backup, and the decision-history accumulation pass). Timing clocks exclude Numba compilation in the tabular runs and offline exploitability/residual scoring in all runs. The analytic first block can include JIT initialization. RSS is cumulative process peak and includes framework and compiler memory. Persistent strategic state bytes are separate. Wall times reflect concurrent work on the available CPU and independent historical runs, so work-count speedup is the controlled comparison.

The Leduc residual table records each single-row Nash substitution's effect on exact exploitability, alongside reach, private rank, seat, and public depth. This is an offline sensitivity check. The changes do not add up to full exploitability and can have either sign because other policy rows remain fixed. Current trajectories and both regret scales remain available independently of realization-average improvement.

## Frozen-blueprint residual tests

Use the two *actual* 1 mBB checkpoints from PR #49 (846.0 and 279.5 µBB/hand), with hashes in the raw rows. `native` resumes only CFR+ because the old cumulative regrets, linear realization weights, and clock belong to CFR+. In those cases the resumed current policy and the deployed archived average are distinct. `fresh` uses the blueprint as its first behavior with a zero average, a fresh discount clock, and 0.1 policy pseudomass. `prior-16` and `prior-256` separately initialize (R=0.1\sqrt{n}\,p), a synthetic weighted realization sum equal to (p)'s own sequence realization times the effective weight mass at n, and both clocks at n. The `regret-64`, `prior-average-64`, and `clock-64` controls isolate regret pseudomass, averaging state with its normalization clock, and regret clock. In particular added pseudomass without a nonzero regret clock washes out in the published discounted methods.

In `fallback`, a complete fresh-average proposal replaces the incumbent only when both exact best replies certify a smaller **sum** of losses. This certifies the scalar reported metric. It is not a per-type or per-seat safety claim. The actual retained behavior is carried through the benchmark and recorded by hash. Each charged verification adds two best responses and three tree-equivalent passes. Setup (frozen network decode and warm-state initialization) is charged to each warm run. Checkpoint loading and offline diagnostics are outside these clocks.

## Analytic NNUE transfer

The two strongest primary tabular alternatives transfer to the PR #49 width-64 architecture in FP64. The analytic SVD fit only uses exact self-play targets. The next policy head stores the already-computed predictive behavior, and the regret head stores the corrected cumulative strategic state. The average head stores the normalized realization accumulator. Two scalar normalizations and the iteration clock are persisted alongside the weights and RNG states. Past counterfactual regret innovations are consumed immediately into the predicted policy. They do not need a separate persistent table or new head. Checkpoints include the first measured crossings and the complete final states; resume preserves exact weights at the same horizon in the regression. The belief and value training targets follow PR #49's analytic suite. This finite-chart representation tests the strategic optimizer transfer, with no claim about neural generalization.

## Results and choice of optimizer

The table shows the earliest sampled point in the sustained sub-1 µBB tail of the Leduc realization average. The timing and total-work tables also report first crossings, including transient crossings.

| Regime | Method | Seed 0 | Seed 42 |
| --- | --- | ---: | ---: |
| Matched initial policy | CFR+ | 50,535 | 42,495 |
| Matched initial policy | DCFR | 84,990 | 42,495 |
| Matched initial policy | DCFR+ | 35,734 | 16,384 |
| Matched initial policy | PDCFR+ | 12,634 | 11,585 |
| Frozen blueprint, fresh memory | CFR+ | 11,585 | 11,585 |
| Frozen blueprint, fresh memory | DCFR | >32,768 | >32,768 |
| Frozen blueprint, fresh memory | DCFR+ | >32,768 | >32,768 |
| Frozen blueprint, fresh memory | PDCFR+ | 10,624 | 10,624 |
| Analytic width-64 NNUE | CFR+ (PR #49) | 46,848 | 69,888 |
| Analytic width-64 NNUE | DCFR+ | 26,560 | 26,688 |
| Analytic width-64 NNUE | PDCFR+ | 11,776 | 11,072 |

PDCFR+ uses 3.67–4.00× less exact tree work than CFR+ from the matched initializer. Its measured time to the sustained threshold was 0.62–0.73 seconds versus CFR+'s 2.20–2.76 seconds. It also clears the 1e-6 native-unit threshold in at most 83 rounds for both seeds of each smaller game. The seed-0 cold Leduc CFR+ average spent 46,068 rounds between sustained 10 and 1 µBB. PDCFR+ spent 4,442, although its earlier two threshold intervals were slower than CFR+'s. In that last interval the seed-0 descriptive log-log slopes were −0.76 and −5.77 respectively. These are local fits. Sustained current-policy convergence differs from the averaged results and remains visible on the plots.

The frozen blueprints narrow the absolute-work advantage to 1.09× at the 1 µBB target. Fresh PDCFR+ ends around 0.00084–0.00088 µBB/hand at 32,768 rounds, versus 0.144–0.295 for fresh CFR+. PDCFR+ raw proposals reach 1.21 and 1.29 BB/hand of exploitability during the transient. The exact two-BR fallback caps the deployed exploitability at the original 846.0 and 279.5 µBB. Heavy synthetic history (256 prior rounds) and native CFR+ continuation missed the sustained gate within budget on both seeds. Results for reduced priors and isolated controls are retained. The source-code DCFR+ control sustains the cold Leduc target after 42,495 and 27,554 rounds, slower than the paper-formula arm on both seeds.

The analytic PDCFR+ average reaches 0.00204 and 0.00161 µBB/hand at 32,768 rounds. It uses 3.98–6.31× fewer tree-equivalent passes and fits than archived analytic CFR+ to sustain 1 µBB. Measured analytic times to that gate were 78.6 and 34.8 seconds versus 141.6 and 171.8 archival seconds. The inter-run timing varies with CPU contention. DCFR+ also transfers, with smaller work savings. Analytic projection still fits every public-observation chart.

Use published PDCFR+ as the default cold uniform optimizer and benchmark the certified fresh-memory PDCFR+ lane for subsequent search comparisons. Retain the certified CFR+ warm baseline, since it is within about 9% of the PDCFR+ work to 1 µBB on these frozen starts. The practical warm deployment requires the incumbent fallback or separate safety validation because of the measured transient. This milestone evaluates uniform optimization before introducing search.

## Reproduce

Use the PR checkout. The first three commands generate the tabular ladder and source-discrepancy control. The fourth generates all warm-start regimes. In the comparison script, archive inputs must be ordered by seed 0 then seed 42.

~~~bash
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
raw=/tmp/negamix-cfr-optimizer
old=results/nnue-cfr-recovery
python training/run_cfr_optimizer.py --output "$raw/matched" --games leduc
python training/run_cfr_optimizer.py --output "$raw/matched" --games pennies rps perturbed kuhn
python training/run_cfr_optimizer.py --output "$raw/matched" --games leduc --methods dcfr+-reference-code
python training/run_cfr_optimizer.py --output "$raw/warm" --games leduc --checkpoints "$old/checkpoints"
python training/nnue_cfr_optimizer.py --output "$raw/neural" --methods pdcfr+ dcfr+ --horizon 32768
python training/extract_archived_curves.py "$old/factor-raw.tar.gz" "$raw/archived"
python training/report_cfr_optimizer.py "$raw" "$raw/report" --archived "$raw/archived"/factor-leduc-cfr+-{0,42}.jsonl
python -m unittest discover -s training -p 'test_cfr_optimizer.py' -v
~~~

[Raw runs, threshold and fit tables, and plots](../results/cfr-optimizer-ladder)
