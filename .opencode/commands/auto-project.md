---
description: Complete all remaining required PLAN.md phases with reviews
agent: orchestrator
model: oneendpoint/deepseek-v4-pro-0813
subagent: false
---
Execute autonomous task cycles for every remaining required incomplete task in PLAN.md, respecting dependencies and phase boundaries. Before the project run and before every task, run the full pre-flight: `git status --short --branch`, `git log --oneline -5`, commit state of the task's prerequisites, and the tracked dependency closure of every module the task imports. Stop on unexpected uncommitted changes, a missing prerequisite output, or an untracked dependency.

For each task follow the orchestrator's full procedure: task-specific delegation, `.venv` Python and pytest, acceptance evidence from real output, at most two repair attempts, PLAN.md update only after verification, staged-diff inspection for secrets and raw data, local conventional commit, and — after every commit — a clean working tree plus a reproducibility check from a clean export of `HEAD` with the git-ignored data supplied separately. Preserve pre-existing user changes; never stage unrelated files, and never commit a task whose dependencies are missing from Git.

At each completed phase, delegate one read-only Opus review, resolve substantive findings, reverify, and commit the fixes; stop if Critical or Major findings remain unresolved. Do not inspect test data until the authorized final evaluation task T4.4. Never push, force-push, amend, rebase, rewrite history, delete user files, alter acceptance criteria, or claim prospective validity. Stop under any configured stop condition. Report every task and review with status, files, tests, commit hashes, decisions, and limitations; ML decisions in Vietnamese.