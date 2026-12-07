---
description: Execute and commit the next incomplete PLAN.md task
agent: orchestrator
model: oneendpoint/deepseek-v4-pro-0813
subagent: false
---
Run one autonomous task cycle. Read PLAN.md and select the next incomplete task in dependency order. First inspect git status and preserve all pre-existing user changes; never stage or commit unrelated files. Read that task's requirements, acceptance criteria, and only relevant sources. Generate a focused brief and delegate to `developer` (complex Python/ML) or `worker` (simple/docs). Never execute T2.2 during setup or when explicitly prohibited. Implement, test with .venv Python/pytest, verify criteria with evidence, and allow no more than two repair attempts. Inspect full task diff for correctness/leakage and ensure raw data/split indices/test-data restrictions are honored. Update PLAN.md only after verification. Stage only task-owned changes, inspect staged diff for secrets and raw data, commit locally with a conventional message. Never push or rewrite history. Stop on any configured stop condition. Report task ID/status, files, tests, commit hash, decisions, and limitations; explain ML decisions in Vietnamese.