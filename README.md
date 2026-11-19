# Hermes

A local-first autonomous coding agent. One event-driven loop, tools declared as data, durable
sessions, and surfaces that only render. Built in the spirit of Hermes, deliberately smaller.

**Status: M1 complete — offline event pipeline.** Config, the typed event model, the agent loop, the
three tools, and the CLI all run today over a fake transport, so the event model can be reviewed
before any network code exists. The OpenRouter transport is the next milestone.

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

Everything except `memory/` and the network transports exists; those are created by the milestone
that needs them (see `docs/PLAN.md` §2 and §12).

## What runs today

```powershell
hermes init --path config.yaml   # write the documented config interface
hermes doctor                    # config, profile, tools, sandbox, platform — no model call
hermes chat --profile fake -m "hello"
```

`chat --profile fake` streams `session.started` … `session.ended` through the real loop with the real
tools; only the model is scripted. `--message` runs one turn and exits, without it the CLI is a REPL.
`doctor` exits non-zero when a check fails, which is what CI should call.

## Next

`llm/openai_chat.py` and `llm/openrouter.py` behind the same `Transport` ABC, then one `-m live`
test against `cohere/north-mini-code:free`. The Windows terminal backend (`tools/terminal/`) follows
immediately after: it is the tool most likely to be wrong on this machine.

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
