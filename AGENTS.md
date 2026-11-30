# Instructions for Negamix research agents

Read [VISION](VISION.md), [THEORY](THEORY.md), [RESEARCH](RESEARCH.md), [ROADMAP](ROADMAP.md) and [STATUS](STATUS.md) before significant changes. Inspect the actual repository and relevant PR branches; documentation may precede merges. Use the repo as durable research memory, not chat history.

## Workflow

- PRs only; never push directly to main or merge without explicit user direction. Branch from a verified base, document dependencies on other PRs. All new code uses Boost Software License 1.0 (SPDX-License-Identifier: BSL-1.0). Preserve existing licenses and provenance.
- Keep small composable components; prefer C++ concepts for production architecture, Python for exploratory research. Separate game, evaluation, traversal, optimizer, representation and instrumentation. Do not refactor unrelated code.
- Preserve exact game rules, legal actions, payoff units, seeds, initialization and evaluator. Standard fixed-limit Leduc and capped 8 BB Leduc are distinct until proven equivalent.
- Test deterministic mathematical primitives and game/evaluator agreement; include clean-checkout commands and dependencies. No claim of tests run unless actually executed. Never invent results, files, citations or checkpoints.
- Archive machine-readable logs/configs and negative results. Store large checkpoints externally if needed; record path/location, SHA-256, architecture, seed, step and evaluator. Validate resume and avoid overwriting originals.
- Distinguish derived mathematics, independently reproduced experiment, archived but unverified experiment, preliminary report, conjecture and open question. Label reconstructed source and rendered/truncated data. Do not equate archive presence with verification.

## Scientific protocol

CFR+ alternating with realization-weighted linear average is the primary cold-start reference. Exact two-seat best response, half NashConv, convert to micro-BB/hand consistently. Target strictly below 1 micro-BB/hand for 100 consecutive evaluated checkpoints; preregister cadence. Current and averaged policies independently; no oracle switching. Count all warm-up, seat/joint traversals (define conversion), network forward/backward passes, examples, optimizer steps, target generation/fitting, wall-clock training time, diagnostic evaluation time separately, peak/persistent memory and checkpoint size. Report time-to-gate, not just fixed-budget accuracy. At least three seeds for pilots, more for robust claims; identical initialization and matched budgets. Report censored failures.

## Architectural guardrails

Recursive depth-first traversal, private-state infoset pooling, correct beliefs/reach, local policy updates. No explicit global LP/Jacobian/eigenbasis/Nash manifold or known support as production inputs. Diagnostic oracles allowed and labelled; charge their work if used in a candidate. First-order directional messages, selective search and neural communication must earn their costs. Prove conditions and distinguish local stability from global convergence and safety.

Neural-only self-play means network weights are sole persistent strategic representation (ordinary optimizer/checkpoint metadata allowed, disclose state); temporary exhaustive traversal targets allowed and discarded after training. No persistent tabular regrets or hidden average behind network; external diagnostics cannot drive training. Encode regret magnitude and actual policy/readout if required. Fixed-target equilibrium distillation and tabular hybrids are labelled controls, not self-play success.

## End of session

Open a PR for substantive changes, include reproducible commands, actual tests/results and limitations. Update RESEARCH for milestones, THEORY for new derived results, ROADMAP if priorities change, STATUS for next concrete task/checkpoint/blockers. Preserve VISION unless the user changes mission. Leave a short restart prompt referring to these files. Do not require the next session to reconstruct history from conversation transcripts.
