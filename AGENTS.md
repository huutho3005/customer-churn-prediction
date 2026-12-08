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
- Run targeted tests after implementation; run the full suite only at phase boundaries or when a shared component changes significantly.
- Update `PLAN.md` after each completed task except during setup-only work; autonomous commands update it only after task verification.
- Stop after two unsuccessful debugging attempts.
- Do not commit changes without the user's approval, except that `/auto-task`, `/auto-phase`, and `/auto-project` may make local commits for successfully verified autonomous tasks as described below. This exception never permits pushing, rewriting history, or including unrelated user changes.
- Autonomous OpenCode workflow is configured in `opencode.jsonc`, `.opencode/agents/`, and `.opencode/commands/`. Use `/auto-task` for one task, `/auto-phase` for the current phase plus its review, `/auto-project` for all remaining required phases, and `/status` for read-only progress and recent commits. These commands are setup-only until explicitly invoked; do not start a PLAN task as part of configuration setup.
- Roles route to the configured DeepSeek V4 Pro, DeepSeek V4.1 Flash, and Claude Opus 5.5 High model IDs. The senior reviewer is read-only; project-local permissions deny pushes, destructive cleanup/reset/history-rewrite commands, and require confirmation for commits outside the documented autonomous process. No global OpenCode/provider settings are changed.

## Fast development mode

Default for autonomous runs. It changes *when* checks run, never *what* they assert.

- Run targeted tests after each task (`.venv/bin/pytest -q <the task's test file>`); run the full
  suite only at phase boundaries, or when a shared component changes significantly.
- Run clean-checkout reproducibility verification only at phase boundaries.
- Combine code, tests, and the `PLAN.md` update into **one atomic commit per task**, after the
  acceptance checks pass.
- Use one focused delegation per task and avoid redundant subagent calls. Flash handles simple or
  documentation work, Pro handles complex implementation, and the reviewer runs at phase
  boundaries only.
- Read only the files a decision needs; do not re-read unchanged files.
- Keep task reports under 200 words: task ID, files, targeted tests, commit hash, decisions,
  limitations.
- Parallelise independent tests where it is safe to do so.
- Preserved without exception: data-leakage protections, every acceptance criterion, test-split
  isolation, and the two-repair-attempt limit. Never weaken a test to gain speed.

## Autonomous git discipline

These rules apply to every task, interactive or autonomous, and exist because a task was once
committed while its source dependency was still untracked.

1. Run `git status --short --branch` before starting a task and record every pre-existing
   modified or untracked path. That work belongs to the user: never stage, revert, or delete it.
2. Verify prerequisite tasks are **committed**, not just marked `[x]` in `PLAN.md`: each
   prerequisite's declared output must be tracked (`git ls-files`) and its tests must pass.
3. Stop on unexpected uncommitted changes that belong to a different task.
4. Verify every project module a task imports is tracked before implementation starts.
5. Never commit a task whose dependencies are missing from Git; commit the dependency first.
6. Verify reproducibility from the committed files **at phase boundaries, or when a shared
   component changes significantly**: export `HEAD` to a clean directory, supply the git-ignored
   inputs (`data/raw/`, `data/processed/split_indices.csv`) separately, and run the full suite
   there. Between tasks, targeted tests plus a clean working tree are sufficient.
7. Update `PLAN.md` only after the acceptance checks pass.
8. After each commit, confirm the working tree is clean apart from the pre-existing changes
   recorded in step 1.
9. Limit automatic repair to two attempts, then stop and report.
10. Never push, force-push, amend, rebase, `reset --hard`, or rewrite history.

## Statistical claims

- A statistic describes one dataset snapshot; it is evidence, not an invariant. Keep measured
  values in `reports/` or `tests/`, never as frozen constants or import-time assertions in
  `src/`, so importing a module cannot fail because of a data measurement.
- Do not remove a feature only because of high pairwise correlation. Flag it, keep it admitted,
  and settle the column combination empirically on training-only CV or validation data.
- The test split is never used for feature selection, tuning, or threshold choice.
- Feature availability stays *argued, never proven* for this cross-sectional dataset; no result
  may be described as forecasting future churn.

## Machine Learning

- Prevent data leakage in data preparation, feature engineering, validation, and evaluation.
- Use `random_state=42` wherever random state is applicable.

## Communication and language

- Keep responses concise and do not repeat source code in chat.
- Explain important concepts in Vietnamese.
- Write source code and project documentation in English.
