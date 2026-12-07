---
description: Report PLAN.md progress, repository consistency, and recent commits
agent: worker
model: oneendpoint/deepseek-v4.1-flash-1017
subagent: false
---
Read PLAN.md and report completed/total tasks, current phase, next incomplete task, and any recorded review status. Inspect `git status --short`, `git log -5 --oneline`, and `git ls-files` using read-only commands. Summarize recent commits and current working-tree changes, and flag any inconsistency: a task marked complete whose declared outputs are untracked, a committed module importing an untracked one, or a working tree that is not clean. Do not modify files, run tests, stage, commit, or expose secrets. Do not inspect datasets.
