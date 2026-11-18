# Hermes

A local-first autonomous coding agent. One event-driven loop, tools declared as data, durable
sessions, and surfaces that only render. Built in the spirit of Hermes, deliberately smaller.

**Status: blueprint approved, M1 not started.** This repository currently contains documents, not
a working agent.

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

Only `src/hermes/__init__.py` exists today. Every other path above is specified in
`docs/PLAN.md` §2 and created by the milestone that needs it.

## Target for M1

`hermes chat "hi"` streams from `cohere/north-mini-code:free` through OpenRouter, with three tools
(`read_file`, `todo_list`, `clarify`), one surface (CLI), a working Windows terminal backend, and a
single opt-in live test. Model name lives only in `config.yaml`.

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
