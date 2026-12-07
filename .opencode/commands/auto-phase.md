---
description: Complete remaining tasks in the current PLAN.md phase and review it
agent: orchestrator
model: oneendpoint/deepseek-v4-pro-0813
subagent: false
---
Execute autonomous task cycles for all remaining incomplete tasks in the current phase only, in dependency order. Follow the complete safety, testing, evidence, two-repair-attempt, PLAN update, staged-file inspection, and local-commit procedure in the orchestrator instructions for each task. Preserve pre-existing user changes and never include unrelated files. At phase completion, delegate exactly one read-only review to `senior-reviewer` (Claude Opus). Require line-evidenced severity findings. Resolve Critical/Major/Minor substantive issues, reverify with relevant tests and acceptance evidence, update PLAN.md only after verification, inspect staged changes, and commit review fixes locally. Stop if Critical or Major findings remain unresolved, tests fail after two repairs, or another stop condition occurs. Never push, rewrite history, or execute tasks outside the current phase. Report each task and the phase review with files, tests, commit hashes, decisions, and limitations; ML decisions in Vietnamese.