# Antigravity Subagents for Hermes

**Put your Google AI plan to work inside [Hermes Agent](https://github.com/NousResearch/hermes-agent).** Hermes plans and stays in charge. Google Antigravity's official `agy` CLI does the work as a native Hermes subagent, in the background, while you keep chatting.

[Set up in one paste](#set-up-in-one-paste) · [Manual install](#manual-install) · [Google's terms](#built-to-follow-googles-terms) · [Features](#features) · [Privacy and safety](#privacy-and-safety) · [Reference](docs/REFERENCE.md)

> You: *Use agy-coder to build the settings screen, and agy-review to check the login code.*
>
> Hermes starts both, shows their progress, and brings the results back to your chat.

## Set Up in One Paste

You need Hermes 1.1.2 or newer, the [Antigravity CLI](https://antigravity.google/docs/getting-started?tab=cli) (`agy`), and a Google account with Antigravity access. Named routes such as `agy-coder` also need the `advanced-delegation` plugin from the Hermes marketplace; both setups below install it. Tested on macOS with `agy` 1.6.4; Linux and Windows are untested.

Paste this into a Hermes chat. Your agent does the setup and asks before anything that matters.

```text
Set up the "Antigravity Subagents" plugin for me: https://github.com/HashemHady/hermes-antigravity-subagent

Read its README first, then do these steps in order. Stop and tell me if one fails.

1. Check the requirements: `hermes --version` is 1.1.2 or newer, and `agy --version` works. If agy is missing, give me the official install link and wait.
2. Run `agy login --status`. If I am not signed in, ask me to run `agy login` in my own terminal. Never ask for my password, code or token.
3. Before installing, tell me in a few lines what this plugin sends to Google and what agy may do without asking. Wait for my OK.
4. Run: hermes plugins install HashemHady/hermes-antigravity-subagent#antigravity-subagent --enable
5. Run `hermes agy-subagent doctor` and fix what it reports.
6. Show me the models from `agy models`. Suggest one for coding and one for reviews, and let me choose.
7. Back up my Hermes config file, then look at `hermes config get delegation`.
   - Named routes need the `advanced-delegation` plugin from the Hermes marketplace. Check it with `hermes plugins list`.
   - If the backend is `model_map` and that plugin is enabled, add two options to delegation.backends.model_map.options with `hermes config set`. That command replaces the whole list, so include every option I already have, unchanged:
     - name `agy-coder`, provider `antigravity-subagent`, my coding model, description "Google Antigravity. Edits files and runs commands"
     - name `agy-review`, provider `antigravity-subagent-readonly`, my review model, description "Google Antigravity, read-only. Reviews and research"
   - Otherwise, explain my two choices and let me pick: use named routes (run `hermes plugins install advanced-delegation --enable`, set `delegation.backend` to `model_map`, then add the two options above), or set `delegation.backend` to `antigravity` so subagents use agy by default.
   Do not change my main model or my default route.
8. Ask if any skills or tools should stay private from Google, and add their names or patterns to the plugin's `hermes_tools_exclude` setting.
9. Show me what changed, where the backup is and how to undo it. Then tell me to restart Hermes, open a new chat and send: "Use agy-review to summarise this project in five lines." If I chose the `antigravity` backend, use: "Delegate a read-only review: summarise this project in five lines."
```

## Manual Install

**1. Sign in and install**

```bash
agy login
hermes plugins install HashemHady/hermes-antigravity-subagent#antigravity-subagent --enable
hermes agy-subagent doctor
```

**2. Choose how tasks reach `agy`**

*Option A: named routes (recommended).* You or Hermes pick `agy-coder` or `agy-review` for each task.

**Requires the `advanced-delegation` plugin** from the Hermes marketplace. The first command below installs it; skip that line if you already have it.

> [!WARNING]
> The last command replaces your whole route list. If `hermes config get delegation.backends.model_map.options` already shows routes, add the two new ones in **Settings → Models → Subagents** instead.

```bash
hermes plugins install advanced-delegation --enable
hermes config set delegation.backend model_map
hermes config set delegation.backends.model_map.options '[
  {"name": "agy-coder", "description": "Google Antigravity. Edits files and runs commands", "provider": "antigravity-subagent", "model": "gemini-4-neon-high"},
  {"name": "agy-review", "description": "Google Antigravity, read-only. Reviews and research", "provider": "antigravity-subagent-readonly", "model": "gemini-4-neon-high"}
]'
```

Run `agy models` to see the models your plan offers, and change `gemini-4-neon-high` if you want another.

*Option B: `agy` for every subagent.* Tasks can still opt out with `executor: "hermes"`.

```bash
hermes config set delegation.backend antigravity
```

**3. Restart Hermes and start a new chat**, then try:

```text
Use agy-review to summarise this project in five lines.
```

With option B, say "Delegate a read-only review" instead of naming a route.

**Update or remove**

```bash
hermes plugins update antigravity-subagent
hermes plugins disable antigravity-subagent
```

After disabling it, remove the two routes, or set `delegation.backend` back to what it was.

## Built to Follow Google's Terms

Google's [Antigravity terms](https://antigravity.google/terms) (read December 28, 2026) say that "running the unmodified Antigravity harness through its supported interfaces", including "**calling it as a tool or subagent from another harness**" and configuring it with "MCP servers, skills, rules, hooks, plugins", "**is permitted**". That is what this plugin does.

| The terms forbid | This plugin |
| --- | --- |
| Using Antigravity's credentials or OAuth tokens in other software | Never reads or copies them. You sign in with `agy login`; only `agy` uses that login. |
| Modifying or bypassing the Antigravity runtime | Starts the official `agy` you installed, unmodified, with its own tools and agent loop. |
| Using it as a raw model proxy for another agent loop | Hands `agy` one whole task and gets one result back. Refuses to be Hermes' chat model (`AGY_PRIMARY_LOOP_BLOCKED`). |
| Sharing, pooling or reselling accounts | One user, one sign-in. No account switching. |

This is our reading of the terms, not legal advice or approval from Google. A Google collaborator gave a stricter answer about automating `agy acp` on personal sign-ins on [November 30, 2026](https://github.com/google-antigravity/antigravity-cli/issues/1993). A user there reports that the terms were updated the next day to allow it, and asked Google to confirm; there was no reply when we checked. The terms can change, and say violations may suspend Antigravity access, with an appeal, without affecting your wider Google account.

## Features

**Real Hermes subagents**

| Feature | What you get |
| --- | --- |
| Background runs | Keep chatting; the result comes back to the chat |
| Live progress | Each `agy` file read, edit and command goes to Hermes' subagent feed and transcript |
| Steer, stop, continue | Correct a running task, stop it, or follow up later in the same `agy` conversation, even after a restart |
| Parallel and mixed batches | `agy` and other subagents can share one `delegate_task` call |
| Git worktrees | With `delegation.worktree_isolation`, each task works and commits on its own branch |
| Structured results | `output_schema`, image inputs, project `AGENTS.md` and per-route `instructions` |

**Skills, tools and plugins**

| Feature | What you get |
| --- | --- |
| Skills on demand | `agy` sees your skill list and loads what fits the task |
| Tools on demand | It searches your Hermes tools, MCP servers and connected apps, and loads only what it needs |
| Plugin hooks | Your hooks see `agy`'s edits and commands; their findings go back to `agy` so it can fix them |

**Control**

| Feature | What you get |
| --- | --- |
| Two routes | One that can edit and run commands, one read-only for reviews and research |
| Hermes' safety rules | Commands and file edits `agy` asks permission for go through Hermes' own checks |
| OS sandbox | Commands start in `agy`'s sandbox |
| Exclusions | Keep skills or tools away from `agy` by name or pattern |
| Models and quota | Live model list, `/agy quota`, and quota errors that carry their reset time for auto-resume |
| Diagnostics | `/agy doctor` and error codes with fixes |

## Using It

Just ask, naming the route when you care which one is used:

- "Use `agy-coder` to add dark mode and run the tests."
- "Have `agy-review` look for security problems in the payment code."
- "Tell that subagent to skip the tablet layout." (steers it while it runs)
- "Ask it why it chose that library." (continues the same conversation)

| Command | Shows |
| --- | --- |
| `/agy status` | Whether everything is ready |
| `/agy quota` | What is left of your Antigravity limits |
| `/agy models` | Models your plan offers |
| `/agy doctor` | Problems and how to fix them |

## Privacy and Safety

Please read this before installing.

- **What goes to Google:** the task and its context, the files `agy` reads, the names and descriptions of your available Hermes skills, and whatever the skills and tools it uses return. It goes through your own Antigravity account.
- **What does not:** the plugin never reads your Antigravity, Hermes or browser credentials, and MCP credentials stay in Hermes. There is no telemetry.
- **It acts like a native subagent.** Launching does not ask first, and tools that change things in connected apps can run without asking, under the same rules as your other Hermes subagents.
- **`agy` reads and edits project files on its own.** Hermes only checks what `agy` asks permission for, so keep secrets out of folders you give it.

Settings to tighten this, in the plugin's settings:

| Setting | Default | Use it to |
| --- | --- | --- |
| `ask_before_launch` | `false` | Approve each launch that can write |
| `hermes_tools_exclude` | `[]` | Hide skills or tools, e.g. `personal-*` or `mcp__calendar__*` |
| `hermes_tools` | `true` | Set to `false` to give `agy` no Hermes skills or tools |
| `use_sandbox` | `true` | Start commands in `agy`'s OS sandbox |

The [reference](docs/REFERENCE.md) has the full rules, disclosures and error codes.

## Good to Know

- `agy` does not see Hermes memory or your current chat. Hermes puts what it needs in the task.
- Pick reasoning effort through the model name, such as `gemini-4-neon-high`.
- `agy` cannot launch more subagents.
- The plugin uses some Hermes internals because the public plugin SDK has no equivalent yet. A Hermes update can break it; if that happens, run `/agy doctor` and open an issue.

## Development

```bash
PYTHONPATH="$HOME/.hermes/hermes-agent" uv run --python ~/.hermes/hermes-agent/.venv/bin/python --with pytest pytest tests/ -q
hermes plugins validate ./antigravity-subagent
```

Bug reports and pull requests are welcome. Include your Hermes and `agy` versions, and remove private details from logs.

## License

[MIT](LICENSE). An independent community project, not affiliated with or endorsed by Google or Nous Research.
