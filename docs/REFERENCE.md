# Reference

Details behind the [README](../README.md).

## Hermes Skills and Tools

`agy` sees the list of your skills and five small tools: `skills_list`, `skill_view`, `tool_search`, `tool_describe` and `tool_call`. It loads the skills that fit the task and searches for tools when it needs one, so a large setup does not fill its context.

- **Scope:** the same tools a native subagent would get from its toolsets: web, browser, computer use, `execute_code`, past-chat search, skill editing, MCP servers and connected apps. A route's `toolsets` narrows it. `agy` uses its own files and shell instead of Hermes' versions, and cannot launch subagents.
- **Read-only subagents** get skills, web lookups, image analysis, and MCP tools that a trusted server marks as read-only.
- **Approvals:** calls run through the dispatcher a native subagent uses, so the same rules apply. MCP tools that write run **without asking** unless the server is set to `trust: untrusted` or a tool policy covers them. A subagent cannot ask you mid-task, so a command that needs approval is refused unless `delegation.subagent_auto_approve` is on.
- **Privacy:** the names and descriptions of your skills, and everything a used skill or tool returns, go to Google. Your MCP credentials stay in Hermes.
- **Keep things out:** list names or patterns in `hermes_tools_exclude`, for example `mcp__schedule__*` or `personal-*`. Set `hermes_tools: false` to turn all of this off.

This applies to `delegate_task` subagents. `agy_delegate` runs with `agy`'s own tools only.

## Safety

The rules are those of a native Hermes subagent:

- Launching does not ask. Set `ask_before_launch: true` to approve each launch that can write.
- Commands start in `agy`'s OS sandbox. When one needs to leave it, Hermes' command checks decide.
- When `agy` asks to edit a file, Hermes' file rules decide: ordinary paths are fine, while SSH keys, `.env` in your Hermes folder, system files and Hermes' `config.yaml` are refused. Like native subagents, it is not stopped from overwriting `~/.hermes/auth.json`. Edits `agy` makes inside its working directory without asking are not checked.
- Hermes' read rules (`.env`, credential stores) apply when `agy` asks to read a file. `agy` can read many files without asking, so do not rely on this to hide secrets.
- Plugin hooks see `agy`'s own edits and commands too, as `write_file`, `patch` and `terminal`. Findings go back to `agy` while it works, and Hermes' end-of-turn checks run on the files it changed. A hook can only block an action `agy` asks permission for, not edits it makes inside its working directory without asking.
- Read-only children run in `agy`'s plan mode, and Hermes refuses every edit or command they ask for.
- `--dangerously-skip-permissions` is never used unless you set both `implement_mode: dangerous` and `allow_dangerous: true`.

With `agy_delegate` on the `headless` transport, `accept-edits` cannot run commands at all; use `implement_mode: auto` or `transport: acp` for that.

## Direct Tools

`agy_delegate` runs one blocking task with explicit control over `workdir`, `use_worktree`, `conversation_id`, `json_schema` and `transport`. `agy_session` and `agy_quota` list its runs and your quota. For everyday work, use `delegate_task`.

## Troubleshooting & Error Codes

| Error Code | Cause | Recommended Fix |
| --- | --- | --- |
| `AGY_NOT_INSTALLED` | `agy` binary not found on `PATH` | Install from <https://antigravity.google/docs/getting-started?tab=cli>, or set `agy_command` to `which agy` in plugin settings. |
| `AGY_NOT_AUTHENTICATED` | `agy` is installed but not signed in / session expired | Run `agy login` (or `agy login --no-browser` over SSH), verify with `agy login --status`. |
| `AGY_QUOTA_EXHAUSTED` | 5-hour or weekly Google AI plan quota reached | Run `/agy quota` to check reset timer, switch to a lighter model, or route to `executor: "hermes"` until reset. |
| `AGY_MODEL_UNAVAILABLE` | Model unavailable on your plan or CLI version | Run `/agy models` to see live available models; note free trials exclude some paid Pro models. |
| `AGY_SANDBOX_UNAVAILABLE` | Host OS lacks Antigravity's terminal sandbox | Set `use_sandbox: false` and `implement_mode: accept-edits` in plugin settings (consider `default_worktree: true`). |
| `AGY_CLI_VERSION_MISMATCH` | Installed `agy` rejected a transport flag | Run `agy update`, or switch `transport` between `headless` and `acp` in plugin settings. |
| `AGY_TIMEOUT` | Task exceeded `timeout_seconds` | Resume using the returned `conversation_id`, or increase `timeout_seconds`. |
| `AGY_PERMISSION_DENIED` | `agy` stopped because a tool (usually a shell command) was denied | For implement tasks, set `implement_mode: auto` or use `transport: acp`. For read-only roles, ask for file reads and searches only. |
| `AGY_NO_RESULT` | `agy` ended without an answer | Check `files_changed`, then resume with the returned `conversation_id`. |
| `AGY_CONVERSATION_NOT_FOUND` | The conversation to resume does not exist | Check `agy conversations list`, or omit the ID. |
| `AGY_INTERRUPTED` | You stopped the subagent | `continue` it, or start a new task. |
| `AGY_PRIMARY_LOOP_BLOCKED` | `antigravity-subagent` selected as Hermes's main chat model | Pick an API/local provider in **Settings → Models**; use `Antigravity Subagent (agy)` only in **Settings → Models → Subagents**. |

## Disclosure

- **Subprocess & network:** Spawns your separately installed, unmodified `agy` CLI (`agy -p`, `agy acp`, `agy models`, `agy login --status`, `agy usage --json`, `agy --version`). Task prompts, context, and files `agy` reads are sent to Google under your own Antigravity account.
- **Credentials & environment:** Never reads `.env`, Hermes `auth.json`, `~/.gemini/` token files, browser profiles, or OS keychains. Strips Hermes API keys, bot tokens, and secrets from the child environment before spawning `agy`.
- **Approvals & filesystem:** `delegate_task` subagents launch without a prompt, like native ones (`ask_before_launch: false`); the direct `agy_delegate` tool asks before a write-capable run (`require_approval: true`). Hermes' checks apply to each command `agy` asks to run. Runs never pass `--dangerously-skip-permissions` without explicit `allow_dangerous: true`. Read-only roles enforce `--mode plan` plus a post-run git mutation check.
- **Hermes internals:** The provider reads the running subagent's directory, instructions and steering queue, and calls Hermes' command checks, through non-public modules collected in `provider/host.py`. The public SDK has no equivalent yet, so a Hermes update can break them; `test_hermes_seams_exist` checks for that. It does not run under `plugins.isolation: host`.
- **Local storage & telemetry:** Stores which `agy` conversation belongs to which subagent, compact run history in profile-scoped plugin state (`services.state`) and optional detached git worktrees in `services.data_dir/worktrees`. Zero telemetry and zero self-updating code.
- **Affiliation:** Independent community plugin; not affiliated with or endorsed by Google.
