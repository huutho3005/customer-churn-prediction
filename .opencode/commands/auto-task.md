---
description: Execute and commit the next incomplete PLAN.md task
agent: orchestrator
model: oneendpoint/deepseek-v4-pro-0813
subagent: false
---
Run one autonomous task cycle in fast development mode.

Pre-flight (one batched call): read PLAN.md and select the next incomplete task in dependency order; run `git status --short --branch` and `git log --oneline -5`; record every pre-existing modified or untracked path and never stage it; verify the task's prerequisite tasks are committed (their declared outputs tracked via `git ls-files`) and that every project module the task imports is tracked. Stop and report on unexpected uncommitted changes, a missing prerequisite output, or an untracked dependency.

Implement: read the task's acceptance criteria and only the sources it needs, then delegate one focused brief to `developer` (complex Python/ML) or `worker` (simple/docs). Implement only this task. Verify with targeted tests (`.venv/bin/python -m pytest -q <task test file>`) plus the task's own evidence commands; run the full suite only if the change touches a shared component. Allow at most two repair attempts. Inspect the diff for correctness and leakage and confirm raw data and split indices are untouched. Never weaken a test, criterion, or metric.

Commit: once acceptance checks pass, update PLAN.md and stage code, tests, and PLAN.md together as **one atomic commit** with a conventional message. Inspect the staged diff for secrets, raw data, and unrelated files. Confirm the working tree is clean apart from the pre-existing user changes. Defer the clean-export reproducibility check to the phase boundary.

Never push, force-push, amend, rebase, reset --hard, or rewrite history; never commit with missing dependencies. Stop on any configured stop condition. Report in under 200 words: task ID/status, files, targeted tests, commit hash, decisions, limitations; explain ML decisions in Vietnamese.
