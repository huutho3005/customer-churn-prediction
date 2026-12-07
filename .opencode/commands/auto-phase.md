---
description: Complete remaining tasks in the current PLAN.md phase and review it
agent: orchestrator
model: oneendpoint/deepseek-v4-pro-0813
subagent: false
---
Execute autonomous task cycles for all remaining incomplete tasks in the current phase only, in dependency order. Run the full pre-flight before the phase and again before each task: `git status`, `git log`, commit state of prerequisites, and tracked dependency closure. Stop on unexpected uncommitted changes or an untracked dependency. For each task follow the orchestrator's complete procedure: task-specific delegation, `.venv` tests, acceptance evidence, at most two repair attempts, PLAN.md update only after verification, staged-diff inspection for secrets and raw data, local conventional commit, and a clean working tree plus reproducibility check after each commit. Preserve pre-existing user changes and never include unrelated files.

At phase completion, delegate exactly one read-only review to `senior-reviewer` (Claude Opus). Require line-evidenced severity findings. Resolve substantive findings, reverify with relevant tests and acceptance evidence, update PLAN.md only after verification, inspect staged changes, and commit review fixes locally; then re-verify the working tree is clean.

Stop if Critical or Major findings remain unresolved, tests fail after two repairs, a dependency is missing from Git, or another stop condition occurs. Never push, rewrite history, or execute tasks outside the current phase. Report each task and the phase review with files, tests, commit hashes, decisions, and limitations; ML decisions in Vietnamese.