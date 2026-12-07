# Project Instructions

## Project

- **Name:** Customer Churn Prediction
- **Goal:** Learn machine learning and build a portfolio project.

## Workflow

- Read `PLAN.md` at the start of each session.
- Execute only the task explicitly requested by the user.
- Read only files relevant to the requested task.
- Never read entire CSV datasets; use Python to inspect and summarize data.
- Avoid unnecessary tool calls and subagents.
- Run relevant tests after implementation.
- Update `PLAN.md` after each completed task except during setup-only work; autonomous commands update it only after task verification.
- Stop after two unsuccessful debugging attempts.
- Do not commit changes without the user's approval, except that `/auto-task`, `/auto-phase`, and `/auto-project` may make local commits for successfully verified autonomous tasks as described below. This exception never permits pushing, rewriting history, or including unrelated user changes.
- Autonomous OpenCode workflow is configured in `opencode.jsonc`, `.opencode/agents/`, and `.opencode/commands/`. Use `/auto-task` for one task, `/auto-phase` for the current phase plus its review, `/auto-project` for all remaining required phases, and `/status` for read-only progress and recent commits. These commands are setup-only until explicitly invoked; do not start a PLAN task as part of configuration setup.
- Roles route to the configured DeepSeek V4 Pro, DeepSeek V4.1 Flash, and Claude Opus 5.5 High model IDs. The senior reviewer is read-only; project-local permissions deny pushes, destructive cleanup/reset/history-rewrite commands, and require confirmation for commits outside the documented autonomous process. No global OpenCode/provider settings are changed.

## Machine Learning

- Prevent data leakage in data preparation, feature engineering, validation, and evaluation.
- Use `random_state=42` wherever random state is applicable.

## Communication and language

- Keep responses concise and do not repeat source code in chat.
- Explain important concepts in Vietnamese.
- Write source code and project documentation in English.
