# Hermes

A local-first autonomous coding agent. One event-driven loop, tools declared as data, durable
sessions, and surfaces that only render. Built in the spirit of Hermes, deliberately smaller.

**Status: M7 complete — code execution and scheduling.** M1 shipped config, the typed event
model, the agent loop, the CLI, the OpenRouter/OpenAI transports, and the Windows terminal *backend*.
M2 added `write_file`, `apply_patch`, `list_dir`, `search_files` (rg when present, Python otherwise),
the `terminal` tool over the PowerShell 5.1 backend, `process_manage`, approval rules for destructive
actions, and a durable SQLite store for sessions, messages, events, and bounded process receipts.
M3 adds durable memory (`memory` reads, writes, and lists; `MEMORY.md` / `USER.md` / `SOUL.md` are
projections rendered from the database), `session_search` over an FTS5 index of messages and tool
results, and `hermes sessions list|show|replay` to inspect and re-emit what was recorded. M4 makes
long sessions fit: a three-tier prompt, fork-child compaction that keeps every tool call paired with
its result, `web_fetch` and `web_search`, deterministic parallel tool calls, and an optional
`HFTokenizerCounter`. M5 adds `delegate` (a bounded, read-only child session at depth 1), `skill`
(project-authored `SKILL.md` files loaded into context), and one terminal backend factory serving
both `terminal` and `process_manage`: local, SSH, or Docker from `tools.terminal`. M6 adds the rest
of the surface layer: an HTTP/WebSocket server with replay and disconnect-as-denial, Telegram/Discord/
Slack gateways over a client protocol with no vendor SDK, an exact-match plugin allowlist with
`--no-plugins`, and a dynamic MCP bridge (`tool_search`, `tool_describe`, `tool_call`) whose tools
never enter the request's schema. M7 adds `execute_code` — model-authored Python behind a Docker
sandbox (no network, read-only root, tmpfs workdir) or an explicitly configured subprocess runner
with an audit hook, where a non-zero exit and a timeout are normal results — and `cronjob_manage`
with a single-process scheduler: durable session-scoped jobs, a receipt recorded before each fire,
and a fresh child session per run under `hermes serve`.

`pytest -m "not live and not slow"` is green; `pytest -m live` makes one real tool call when `.env`
holds a key, and skips cleanly when it does not. Each milestone's criterion has an integration test:
`test_m2_acceptance.py` patches a failing test until it exits 0, `test_m3_acceptance.py` proves that a
session survives a restart, that `MEMORY.md` regenerates byte-for-byte, that a fact from five
sessions ago is findable, and that replay reproduces the emitted event stream exactly,
`test_m4_acceptance.py` runs a 60-turn tool loop at an 8k window and asserts that compaction fired
without orphaning a tool result, `test_m5_acceptance.py` proves a delegate cannot write, cannot
delegate again, and is recorded as a child session, and `test_m6_acceptance.py` drives one session
through the CLI and HTTP surfaces to the same event sequence, answers a gateway clarify, loads an
allowlisted plugin, and calls an MCP tool that is absent from the request schema. M7 adds
`test_m7_acceptance.py` — a job created through `cronjob_manage` fires into a parented child session
with a finished receipt — plus a real subprocess traversal matrix in `test_execute_code.py`.

## Read these first

| File | What it is |
|---|---|
| [`docs/PLAN.md`](docs/PLAN.md) | The architecture blueprint: layers, events, LLM layer, loop, tool triage, roadmap. |
| [`AGENTS.md`](AGENTS.md) | The binding style contract and the seven mistakes this design exists to prevent. |
| [`docs/reference/`](docs/reference/) | Read-only source material: the original project (zip + extracted), and both design PDFs. |

`AGENTS.md` outranks `docs/PLAN.md`. `docs/reference/` is there for shape, never for correctness.

## Shape of the thing

```
hermes/
├── AGENTS.md                  # contract
├── docs/
│   ├── PLAN.md                # blueprint
│   └── reference/             # source material (zip, extracted tree, PDFs)
├── src/hermes/
│   ├── main.py                # composition root — the only file that wires anything
│   ├── core/                  # events, Result, errors, clock, ids, logging
│   ├── config/                # pydantic models + loader (only reader of .env)
│   ├── llm/                   # provider-neutral types, transports, retry, tokens
│   ├── tools/                 # ToolSpec, Tool ABC, catalog, resolver, sandbox, builtins
│   ├── context/               # prompt tiers, budgets, compaction
│   ├── memory/                # SQLite source of truth + markdown projections
│   ├── session/               # state, stores, event log
│   ├── agent/                 # the loop, stop rules, approval
│   └── surfaces/              # CLI (M1), HTTP and gateways (M6)
└── tests/                     # unit / integration / e2e / snapshots; `live` is opt-in
```

The HTTP and gateway surfaces, the plugin loader, and the MCP bridge exist as of M6; M7 adds
`execute_code` and the scheduler behind `hermes serve` (see `docs/PLAN.md` §2 and §12).

## What runs today

```powershell
hermes init --path config.yaml   # write the documented config interface
hermes doctor                    # shell or backend, code page, long paths, rg, DB, tokenizer, preset
hermes tools                     # the catalogue the model sees; --schema NAME for one JSON Schema
hermes chat --profile fake -m "hello"
hermes chat -m "read the README" --json   # one AgentEvent per line, non-interactive
hermes serve                     # HTTP + WebSocket on 127.0.0.1:8765
hermes sessions list             # newest sessions, with message and event counts
hermes sessions show ses_...     # metadata plus the message transcript
hermes sessions replay ses_...   # events as JSONL (default) or through the CLI renderer
```

`chat --profile fake` streams `session.started` … `session.ended` through the real loop with the real
tools; only the model is scripted. `--message` runs one turn and exits, without it the CLI is a REPL.
`--json` requires `--message` and never prompts: approval is denied and clarify is unanswered.
`doctor` and `tools` never call a model, and `doctor` exits non-zero when a check fails.
`sessions replay --format json` is deliberately byte-comparable with `tests/snapshots/events/`.

## Next

All seven milestones are complete. What remains is hardening rather than a new milestone:
`execute_code` runs behind a Docker policy (the default) or an explicit `subprocess` policy. Its
traversal matrix is green on both Windows and Linux (PLAN.md Q6), but it stays out of every preset —
promoting it is a separate, explicit decision — though operators can name it explicitly.
`cronjob_manage` ships in `coding_plus` and `full`, and its
scheduler starts with `hermes serve` — a plain `hermes chat` run does not fire jobs. Three limits are
deliberate and documented: a delegate runs read-only at depth 1 with its own iteration cap, the
Docker backend has no daemon on this machine, so its tests skip locally while CI runs the real
boundary on Linux (and fails, rather than skips, if no daemon answers), and `rg` is absent, so
`search_files` runs its Python backend.

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest -m "not live and not slow"
ruff check src tests
mypy src
mypy --platform linux src  # CI type-checks on Linux; catches Windows-only imports
```

Windows 11 is the reference platform: PowerShell 5.1, explicit UTF-8 decoding, `taskkill /T` for
child trees. See `AGENTS.md` §3 before touching anything that spawns a process.

CI (`.github/workflows/ci.yml`) runs the same gates on Windows and Linux. The Linux job deselects
`windows`-marked tests; together the two jobs are the traversal validation PLAN.md Q6 asks for. Both
jobs also run the `slow` matrix: a real-uvicorn `hermes serve` end-to-end test, and — on Linux, where
the Docker engine runs Linux containers — the Docker `execute_code` boundary. Windows runners have
Docker too, but they run Windows containers, which reject the Linux flags the policy uses, so those
tests skip there.

## License

MIT.
