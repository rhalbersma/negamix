# Current research checkpoint

Date: 2026-11-30. This is a handoff snapshot, not a live training monitor. Refresh on each new session.

## Active milestone

Return to neural-only Leduc self-play after tabular optimization phase. Primary comparator alternating CFR+ realization average; candidate optimizers adaptive optimistic CFR+ and IREG-PRM+. See [neural restart PR #20](https://github.com/rhalbersma/negamix/pull/20).

## Repository pointers

- [PR #18](https://github.com/rhalbersma/negamix/pull/18), branch research/chat-tabular-archive: tabular scripts and available CSV exports.
- [PR #19](https://github.com/rhalbersma/negamix/pull/19), branch research/chat-equilibrium-geometry: equilibrium geometry and diagnostic scripts.
- [PR #20](https://github.com/rhalbersma/negamix/pull/20), branch docs/neural-selfplay-restart: detailed implementation handoff.
- PRs #1–6 earlier neural architecture/checkpoints/protocols; #7–12 MMD experiments; #13–15 retrospective and IREG; #16 plot. See RESEARCH for links. Do not assume open PRs are merged into main; inspect exact branches and dependencies.
- Previous recovery produced a separate archive named negamix-research-originals-2026-11-30.zip in chat. Long support/depth/depth-trust CSVs and binary intermediates were not fully transferred to Git. Availability and checksum manifest must be checked; do not invent paths or reconstruct data as original.

## State and blockers

No verified latest neural checkpoint has been established in this handoff. Previous capped width-64 training may have external checkpoint state. The earlier reference negamix_w64_epoch30.zip is only a starting pointer; recover latest valid evaluated checkpoint and its config, not simply the highest epoch. If missing, report and do a labelled cold restart. No claim that A/B/C neural-only implementations already exist. Archive code and numeric exports need clean-checkout validation, dependency audit and independent reproduction. Earlier tabular model may differ from capped 8 BB neural model. Do not silently mix them.

## Next executable work

1. Inspect repo and PR #20, inventory exact refs and checkpoint files, verify rules and payoff units, establish exact evaluator and deterministic tabular baseline.
2. Recover neural architecture and run capacity/precision diagnostics, distinguishing fixed-target and hybrid controls from true neural-only self-play.
3. Implement identical cold-start neural A/B/C pilots; fit transient self-play targets, discard after fitting; encode strategic memory in weights. Test actual alternating policy evaluation and neural interference.
4. Save machine-readable logs, configs, checkpoint manifests and a concise report through PRs. Update STATUS with exact commands, seed, commit, checkpoint checksum and next action.

## Decision record

Pause tabular coefficient tuning. Retain all negative results; adaptive optimism is preliminary, not a mandated winner. No explicit equilibrium geometry in production. No direct pushes to main. User hardware reported six-core Xeon E5-1650 v4 and GTX 1050 Ti; available execution hardware may differ.

## New-session bootstrap

Read VISION, THEORY, RESEARCH, ROADMAP, STATUS and AGENTS from the research constitution branch or merged main. Inspect linked PRs and current repo state. Continue the active milestone, not the whole historical conversation. If a scheduled experiment exists, check its real latest output before resuming; do not assume it has succeeded. At the end of the session update this file by PR, recording verified work and blockers.
