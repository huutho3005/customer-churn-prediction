---
description: Execute and commit the next incomplete PLAN.md task
agent: orchestrator
model: oneendpoint/deepseek-v4-pro-0813
subagent: false
---
Run one autonomous task cycle.

Pre-flight: read PLAN.md and select the next incomplete task in dependency order; run `git status --short --branch` and `git log --oneline -5`; record every pre-existing modified or untracked path and never stage it; verify the task's prerequisite tasks are committed (their declared outputs tracked via `git ls-files`, their tests passing) and that every project module the task imports is tracked. Stop and report on unexpected uncommitted changes, a missing prerequisite output, or an untracked dependency.

Implement: read the task's acceptance criteria and only relevant sources, then delegate a focused brief to `developer` (complex Python/ML) or `worker` (simple/docs). Implement only this task; never execute a task the user prohibited. Test with `.venv/bin/python` and `.venv/bin/pytest`, verify each criterion with real command output, and allow at most two repair attempts before stopping. Inspect the full diff for correctness and leakage; confirm raw data, saved split indices, and test-data restrictions are untouched. Do not weaken tests, criteria, or metrics.

Commit: update PLAN.md only after acceptance checks pass. Stage only task-owned paths, inspect the staged diff for secrets, raw data, and unrelated files, and commit locally with a conventional message. Verify the working tree is clean afterwards apart from the pre-existing user changes recorded at pre-flight, and verify reproducibility from a clean export of `HEAD` with the git-ignored data supplied separately.

Never push, force-push, amend, rebase, reset --hard, or rewrite history; never commit with missing dependencies. Stop on any configured stop condition. Report task ID/status, files, tests, commit hash, decisions, and limitations; explain ML decisions in Vietnamese.