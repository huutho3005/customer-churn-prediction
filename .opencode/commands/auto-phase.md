---
description: Complete remaining tasks in the current PLAN.md phase and review it
agent: orchestrator
model: oneendpoint/deepseek-v4-pro-0813
subagent: false
---
Complete the remaining incomplete tasks in the current PLAN.md phase only, in dependency order, in fast development mode.

Pre-flight before the phase and again before each task: `git status --short --branch`, `git log --oneline -5`, commit state of the task's prerequisites, and the tracked dependency closure of every module the task imports. Stop on unexpected uncommitted changes, a missing prerequisite output, or an untracked dependency.

Per task: one focused delegation, targeted tests plus the task's evidence commands, at most two repair attempts, then code + tests + PLAN.md as **one atomic commit** after the acceptance checks pass. Inspect the staged diff for secrets, raw data, and unrelated files, and confirm the working tree is clean apart from pre-existing user changes. Do not run the full suite or a clean-export check between tasks.

Phase boundary (once, at the end): run the full suite, verify a clean export of `HEAD` reproduces it with the git-ignored data supplied separately, then delegate exactly one read-only review to `senior-reviewer` (Opus). Require line-evidenced severity findings, resolve substantive ones, reverify with targeted tests, and commit the fixes; stop if Critical or Major findings stay unresolved.

Never push, rewrite history, or execute tasks outside the current phase. Report each task and the review in under 200 words with files, tests, commit hashes, decisions, and limitations; ML decisions in Vietnamese.
