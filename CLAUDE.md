# Negamix — Claude Code instructions

@AGENTS.md

## Claude-specific execution
- Treat the imported shared policy as the repository-wide baseline. Keep this file short; do not duplicate that policy.
- Prefer direct deterministic tools and scripts over agent delegation for routine work. Use subagents only for genuinely independent tasks with explicit scope, inputs, deliverables and resource budgets.
- Prefer compact summaries, targeted file reads and relevant diffs. Avoid repeatedly ingesting full traces, unchanged documents or verbose agent transcripts.
- Let long-running experiments finish in bounded batches; avoid frequent status polling. Use supported completion notifications when available.
- Use the lowest available effort appropriate to the task. Reserve extended reasoning for mathematical proofs, novel algorithm design and difficult correctness failures. Model and effort selection remain operator-controlled.
- Before context compaction or handoff, persist a compact manifest and the exact next command. Resume from that manifest rather than reconstructing the research history.
- Coordinate with Codex and other Claude agents: check branch ownership and existing PRs before assigning work. Do not duplicate active experiments or modify another track without authorization.

## Research audits and implementation
- Pin upstream commits and cite exact source paths and symbols. Distinguish paper claims, executable defaults, explicit overrides, measured behavior and proposed Negamix extensions.
- Replicate reference semantics before introducing improvements. Keep parity controls separate from experimental variants.
- For mathematical work, state assumptions and quantifiers, distinguish sufficient from necessary conditions, and test counterexamples independently. Finite fixtures are not proofs.
- For native implementation, reuse existing C++ concepts and interfaces where semantics agree. Preserve independent oracle tests, regression parity and full work accounting.
- Proceed autonomously through authorized gates when evidence supports it. Escalate unresolved correctness issues, scope changes or exhausted diagnostic budgets; do not request routine approval at every successful step.
- Report concise milestone summaries with PR/commit links, actual test results, negative findings, blockers and next steps.
