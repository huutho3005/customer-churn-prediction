---
description: Complete all remaining required PLAN.md phases with reviews
agent: orchestrator
model: oneendpoint/deepseek-v4-pro-0813
subagent: false
---
Complete every remaining required incomplete task in PLAN.md, in dependency order, respecting phase boundaries, in fast development mode.

Pre-flight before the project run and before every task: `git status --short --branch`, `git log --oneline -5`, commit state of the task's prerequisites, and the tracked dependency closure of every module the task imports. Stop on unexpected uncommitted changes, a missing prerequisite output, or an untracked dependency.

Per task: one focused delegation (`developer` for complex Python/ML, `worker` for simple or documentation work), targeted tests plus the task's evidence commands from real output, at most two repair attempts, then code + tests + PLAN.md as **one atomic commit** after the acceptance checks pass. Inspect the staged diff for secrets, raw data, and unrelated files. Confirm the working tree is clean apart from pre-existing user changes. Do not run the full suite or a clean-export check between tasks.

Phase boundary (once per phase): full suite, clean-export reproducibility of `HEAD` with the git-ignored data supplied separately, then exactly one read-only Opus review. Resolve substantive findings, reverify, and commit the fixes; stop if Critical or Major findings remain unresolved.

Do not inspect test data until the authorized final evaluation task T4.4. Never push, force-push, amend, rebase, rewrite history, delete user files, alter acceptance criteria, or claim prospective validity. Stop under any configured stop condition. Report each task and review in under 200 words with status, files, tests, commit hashes, decisions, and limitations; ML decisions in Vietnamese.
