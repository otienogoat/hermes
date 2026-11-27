# Hermes

A local-first autonomous coding agent. One event-driven loop, tools declared as data, durable
sessions, and surfaces that only render. Built in the spirit of Hermes, deliberately smaller.

**Status: M2 complete — editing and execution.** M1 shipped config, the typed event model, the
agent loop, the CLI, the OpenRouter/OpenAI transports, and the Windows terminal *backend*. M2 adds
`write_file`, `apply_patch`, `list_dir`, `search_files` (rg when present, Python otherwise), the
`terminal` tool over the PowerShell 5.1 backend, `process_manage`, approval rules for destructive
actions, and a durable SQLite store for sessions, messages, events, and bounded process receipts.
`pytest -m "not live and not slow"` is green; `pytest -m live` makes one real tool call when `.env`
holds a key, and skips cleanly when it does not. `tests/integration/test_m2_acceptance.py` drives the
milestone criterion: a failing test is patched and re-run until it exits 0, unattended.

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

Everything except `memory/`, the M3+ tools (`memory`, `session_search`), `web_fetch`, and the HTTP
surface exists; those are created by the milestone that needs them (see `docs/PLAN.md` §2 and §12).

## What runs today

```powershell
hermes init --path config.yaml   # write the documented config interface
hermes doctor                    # shell + version, code page, long paths, rg, DB, tokenizer, preset
hermes tools                     # the catalogue the model sees; --schema NAME for one JSON Schema
hermes chat --profile fake -m "hello"
hermes chat -m "read the README" --json   # one AgentEvent per line, non-interactive
```

`chat --profile fake` streams `session.started` … `session.ended` through the real loop with the real
tools; only the model is scripted. `--message` runs one turn and exits, without it the CLI is a REPL.
`--json` requires `--message` and never prompts: approval is denied and clarify is unanswered.
`doctor` and `tools` never call a model, and `doctor` exits non-zero when a check fails.

## Next

M3 makes sessions remember: a `MemoryStore` whose SQLite rows are the source of truth, `MEMORY.md` /
`USER.md` / `SOUL.md` as reproducible projections, `session_search` over FTS5, and `hermes replay` to
feed a stored event log back through the CLI surface. M2's remaining gap is environmental, not code:
`rg` and Docker are absent on this machine, so `search_files` runs its Python backend and
`hermes doctor` reports the gap.

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest -m "not live and not slow"
ruff check src tests
mypy src
```

Windows 11 is the reference platform: PowerShell 5.1, explicit UTF-8 decoding, `taskkill /T` for
child trees. See `AGENTS.md` §3 before touching anything that spawns a process.

## License

MIT.
