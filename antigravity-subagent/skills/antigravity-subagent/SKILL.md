---
name: antigravity-subagent
description: Delegate heavy coding, planning, research, and review tasks to Google Antigravity's unmodified `agy` CLI as a native Hermes subagent on your Google AI Pro quota, and harvest learnings back into Hermes memory and skills.
---

# Using Google Antigravity (`agy`) as a Native Hermes Subagent

This plugin lets you offload multi-step engineering, deep repository research, architecture planning, and code review to the **unmodified Google Antigravity CLI (`agy`)** running on your Google AI Pro quota while keeping Hermes in charge of conversation, memory, skills, and user interaction.

## When to Delegate to `agy`

- **Delegate to `agy`:** Multi-file implementation, refactoring, debugging/test loops, deep codebase audits, PR/diff reviews, or structured planning tasks that would otherwise consume many tool calls and large context windows on your primary API model.
- **Keep in Hermes directly:** Fast conversational turns, memory lookups/updates, messaging channel replies, skill curation, cron management, or single quick tool calls.

## How to Invoke

1. **`delegate_task`** is the default. The subagent runs in the background and its result re-enters the chat.
   - With model routes, pick the `option` whose description names Antigravity.
   - With `delegation.backend: antigravity`, set `agy_role` (`implement`, or read-only `plan`, `research`, `review`). Use `executor: "hermes"` for a task that needs Hermes' own tools.
   - `agy` and other subagents can share one call.
   - Use `action="steer"` to correct a running subagent and `action="continue"` for follow-ups: it keeps its whole conversation.
2. **`agy_delegate`** blocks the chat. Use it only for a specific `workdir` or `json_schema` run.
3. **`agy_quota`** before a large parallel batch.

## Limits to Plan Around

- Subagents find and use Hermes skills, tools and MCP servers by themselves. Name a skill in the task only if it must be used.
- They cannot see memory or the current chat. Put what they need from those in `context`.
- Read-only subagents cannot run shell commands. Paste any `git log`/`git diff` output they need into `context`.
- If the result says "Hermes denied", tell the user what was not done. Do not run the denied command yourself.
- With worktree isolation, the work is on the branch named in the result's `worktree`. Review and merge it.

## Preserving Hermes Memory & Self-Learning Across Delegation

1. **Before delegating:** Distill relevant facts from Hermes memory (`MEMORY.md`, `USER.md`) and any applicable Hermes skills into the `context` argument so `agy` respects the user's conventions immediately.
2. **Follow-ups:** Use `delegate_task(action="continue")` on the finished subagent.
3. **After delegating:** Read the result for decisions, pitfalls and verification (`agy_delegate` also returns them as `learning_dossier`):
   - Save durable project conventions or user preferences to Hermes memory.
   - If `agy` discovered a non-trivial reusable workflow or tricky fix, create or refine a Hermes skill so future sessions benefit automatically.
