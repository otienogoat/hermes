# Hermes — Architecture Blueprint

| | |
|---|---|
| Status | Approved. Sections 0–5, A0, 6–13. |
| Scope | Blueprint only. No implementation bodies. Signatures, field lists, enums, DDL, YAML/JSON. |
| Authority | `AGENTS.md` (Style Contract + Mistakes Not To Repeat) wins over this document when they disagree. |
| References | `docs/reference/Improved Prompt Hermes-Style Agent Blueprint.pdf`, `docs/reference/Architecture Breakdown Agentic AI Project.pdf`, `docs/reference/agentic-ai-project/` |
| Platform | Windows 11 first. POSIX is a supported target, not the reference target. |

This is a blueprint for a **smaller agent in the same spirit as Hermes**, not a clone of it. Every
section is written so that a later implementation pass can be checked against it mechanically:
either a signature exists, or a field is listed, or an invariant is stated with a test that proves
it.

Anything describing Hermes' own behaviour that I could not confirm in the public docs is marked
**(assumed)**. Nothing marked assumed has been used as the sole justification for a decision.

---

## Contents

- [0. Charter](#0-charter)
- [1. Layer map](#1-layer-map)
- [2. Package layout](#2-package-layout)
- [3. Event model](#3-event-model)
- [4. LLM layer](#4-llm-layer)
- [5. Agent loop](#5-agent-loop)
- [A0. Local-model constraint set](#a0-local-model-constraint-set)
- [6. Tool triage](#6-tool-triage)
- [7. ToolSpec, manifest, catalog, resolver](#7-toolspec-manifest-catalog-resolver)
- [8. Harness map](#8-harness-map)
- [9. Cross-harness rules and surfaces](#9-cross-harness-rules-and-surfaces)
- [10. Scaling test plan](#10-scaling-test-plan)
- [11. Test strategy](#11-test-strategy)
- [12. Roadmap](#12-roadmap)
- [13. Open questions](#13-open-questions)
- [Appendix A. Glossary](#appendix-a-glossary)
- [Appendix B. File index](#appendix-b-file-index)

---

## 0. Charter

### 0.1 Problem

The reference project (`docs/reference/agentic-ai-project/`) is a correct *shape* wrapped around
seven defects that each survive because no test asserts against them. Reading it teaches the
architecture; running it teaches the failure modes. The goal here is to keep the shape — a
transport-neutral LLM client, a tool registry, a context manager, a TUI — and remove the failure
modes by construction, with a test that fails if they come back.

### 0.2 Goal

A local-first autonomous coding agent with:

1. **One loop.** A single `AgentLoop.run()` consumes an event stream, calls a model, executes
   tools, and yields typed events. No second loop for "tools" and a third for "chat".
2. **Tools as data.** Every tool declares a `ToolSpec`. The model sees generated JSON Schema; the
   runtime validates against the same schema. There is no hand-maintained parallel list.
3. **Durable memory.** The database is the source of truth for sessions and messages. Human-readable
   `MEMORY.md` / `USER.md` / `SOUL.md` are *rendered projections*, never the storage.
4. **Thin surfaces.** CLI, HTTP, and chat gateways are adapters over the same event stream. Business
   logic lives in `agent/`, never in a surface.
5. **Config is the only place environment facts live.** Model name, paths, timeouts, shell choice,
   plugin allowlist. Moving to a local model must be an edit to `config.yaml`, not a code change.

### 0.3 Non-goals

| Not building | Why | Consequence |
|---|---|---|
| Desktop GUI (`DesktopSurface`) | Out of scope by decision (Q3 = never for now) | No stub class. `Surface` ABC is the only door. |
| Bot mode / autonomous server persona | Same | No `BotMode`, no scheduler-driven persona loop. |
| Voice (`VoiceSurface`) | Same | No stub class. The ABC accepts a future `serve()`. |
| Plugin marketplace, signing, network install | Q2 = local allowlist only | `PluginPolicy.allow` + `--no-plugins`. `spec_version` reserved. |
| Multi-tenant control plane | Personal agent | Single-user local DB, single composition root. |
| Model training / fine-tuning | N/A | — |
| Host-side `execute_code` sandbox | Not a real sandbox | M7 runs it in Docker (or an explicit subprocess policy with an audit hook); no unsandboxed host execution (Q6). |
| Windows service / tray app | Not core | CLI entry point only. |

### 0.4 Definition of "in the same spirit"

Five properties, in priority order. A change that breaks one of these is out of scope even if it
matches Hermes.

1. **Streaming is the primary interface.** The agent produces events as it works; blocking calls are
   implemented on top of the stream, never the reverse.
2. **The model is replaceable.** No provider-specific type crosses `llm/transport.py`. Provider
   quirks live in transports, not in `agent/`.
3. **Failure is an event, not an exception.** Tool failures, parse failures, and context overflows
   appear in the stream with a typed payload; exceptions are reserved for programmer error.
4. **Budgeting is explicit.** Iterations, tokens, output bytes, and wall-clock time each have a
   named limit with a named stop reason.
5. **Recoverability beats cleverness.** A session can be replayed from its event log and resumed
   from its message rows.

### 0.5 Success criteria

| Gate | Criterion |
|---|---|
| M1 | `hermes chat "hi"` streams from the configured model; 3 tools; 1 surface; 16 Windows terminal cases pass; one live tool-call test passes. |
| M2 | Agent edits a file and runs a test command to green, unattended, on Windows, within the iteration budget. |
| M3 | Memory survives restart; `MEMORY.md` is reproducible byte-for-byte from the DB. |
| M4 | Context compaction triggers at a configured fraction and the session continues without losing tool-call pairing. |
| M5 | Two terminals (local + SSH) share one tool implementation contract; Docker backend gated by capability probe. |
| M6 | The same session is driveable from CLI and HTTP with identical events. |
| M7 | `execute_code` exists behind an isolated backend and cannot read outside its root. |

### 0.6 Guiding rules (binding on implementation)

1. **No module imports upward** (§1). Enforced by a test that parses imports.
2. **No `Any` in a public signature** without a `# noqa: ANN401` and a stated reason.
3. **No `dict[str, Any]` payloads.** Payloads are frozen dataclasses (§3).
4. **No network in unit tests.** `FakeTransport` is the default; `live` marker opts in (§11).
5. **No hard-coded model names, paths, or shell names** outside `config/` and tests.
6. **No `print()`** outside `surfaces/cli/`. Logging goes through `core/logging.py`.
7. **Every tool has a spec, and every spec has a test** that validates its schema.

---

## 1. Layer map

Layers exist to make the import graph acyclic *by construction* and to give the composition root a
single place to wire things.

```
L5  main.py .......................... composition root (the only importer of everything)
L4  surfaces/ ........................ CLI, HTTP, gateways (depend on agent + core)
L3  agent/ ........................... loop, state, stop rules, approval (depends on L2)
L2  llm/ tools/ context/ memory/ session/  (depend on L1 + core)
L1  config/ .......................... pydantic models + loader (depends on core)
L0  core/ ............................ events, results, errors, clock, ids, logging (no deps)
```

### 1.1 Layer table

| Layer | Modules | May import | Must not import |
|---|---|---|---|
| L0 | `core/` | stdlib, `pydantic` | anything in `hermes.*` except `core.*` |
| L1 | `config/` | `core`, `pydantic`, `dotenv` | `llm`, `tools`, `agent`, `surfaces` |
| L2 | `llm/` | `core`, `config`, `openai` (in transports only) | `agent`, `tools`, `context`, `session`, `memory`, `surfaces` |
| L2 | `tools/` | `core`, `config`, `memory` | `agent`, `llm` (specs are plain data), `session`, `surfaces` |
| L2 | `context/` | `core`, `config` | `agent`, `llm`, `tools`, `session`, `memory`, `surfaces` |
| L2 | `memory/` | `core`, `config` | `agent`, `llm`, `session`, `tools`, `surfaces` |
| L2 | `session/` | `core`, `config` | `agent`, `llm`, `tools`, `surfaces` |
| L3 | `agent/` | L0–L2 | `surfaces` |
| L4 | `surfaces/` | `agent`, `core`, `config` | `tools.builtin` (no direct tool imports) |
| L5 | `main.py` | everything | — |

Three deliberate choices:

- **`tools/` does not import `llm/`.** A tool spec is data (JSON Schema), not a provider type. This
  is what lets the same tool serve a local model with no native tool calling (§A0.5).
- **`agent/` is the only place that knows both `llm/` and `tools/`.** Orchestration is not a
  library concern, so it is not importable from the libraries.
- **`context/` does not import `tools/`.** Tool selection is orchestration, so `AgentLoop` calls
  `ToolsetResolver` and passes the resulting `Sequence[ToolSchema]` into `ContextManager.build()`.
  The manager assembles a prompt from what it is given and never reads the catalog (§5.4).
- **`tools/` imports `memory/` but not `session/`.** The `memory` tool needs the `MemoryStore`
  protocol, which is a data-layer contract; `session_search` needs the session database, so its
  protocol lives in `core/recall.py` — the same trade `core/receipts.py` makes for `process_manage`
  (§8.2).

The shared vocabulary is `core/messages.py`, not `llm/types.py`. `Message`, `ContentBlock` and
`ToolSchema` are what `context/` assembles and what `session/` persists, so putting them in `llm/`
would force two sideways imports that this table forbids. `llm/types.py` holds only the request and
stream types — `ChatRequest`, `StreamEvent`, `StreamKind`, `UsageStats` — and imports the rest from
`core`, which is downward. The same reasoning moves `TokenCounter` into `core/tokens.py`: `context/`
depends on the counting *interface*, while the concrete counters (and the optional `tiktoken`
dependency) stay in `llm/tokens.py` and arrive through the composition root.

### 1.2 Enforcement

```python
# tests/unit/test_layers.py
def test_no_upward_imports() -> None: ...
def test_no_layer_below_llm_imports_llm() -> None: ...   # config, tools, context, session
def test_context_does_not_import_tools() -> None: ...
def test_surfaces_do_not_import_business_layers() -> None: ...
def test_core_imports_nothing_above_it() -> None: ...
```

The tests parse `ast.Import` / `ast.ImportFrom` over `src/hermes/**/*.py`. A violation names the
file, the line, and the layer pair. No allowlist: if a layer edge is missing, the map changes in
this document first.

### 1.3 Runtime topology

```
        ┌──────────── surfaces/cli ────────────┐
        │  CliSurface                          │
        │   render(event) -> rich              │
        │   events() -> AsyncIterator[Inbound] │
        └───────────────┬──────────────────────┘
                        │  (events out, commands in)
        ┌───────────────▼──────────────────────┐
        │  AgentLoop                           │
        │   session.state, llm.transport,      │
        │   tools.catalog, context.manager,    │
        │   memory.store                       │
        └──┬──────────┬──────────┬─────────┬───┘
           │          │          │         │
      llm/       tools/     context/   session/ + memory/
    transport   catalog     manager     sqlite store
```

The arrow into `AgentLoop` is the only bidirectional boundary in the system: events flow out, and
inbound commands (`user_message`, `approve`, `deny`, `interrupt`) flow in. Everything else is a
one-way call.

---

## 2. Package layout

`src/hermes/` is fixed by the existing `pyproject.toml` (`[tool.hatch.build.targets.wheel] packages
= ["src/hermes"]`). The composition root is `src/hermes/main.py`, which `[project.scripts]` will
point at in M1.

```
hermes/
├── AGENTS.md                      # Style Contract + Mistakes Not To Repeat (binding)
├── pyproject.toml
├── docs/
│   ├── PLAN.md                    # this document
│   └── reference/                 # read-only source material
│       ├── Agentic-AI-Project.zip
│       ├── agentic-ai-project/    # extracted copy, for "same shape as tools/base.py" citations
│       ├── Improved Prompt Hermes-Style Agent Blueprint.pdf
│       └── Architecture Breakdown Agentic AI Project.pdf
├── src/hermes/
│   ├── __init__.py                # __version__ only
│   ├── main.py                    # composition root: build(), cli entry
│   │
│   ├── core/
│   │   ├── events.py              # AgentEvent envelope + payload dataclasses + EventType
│   │   ├── messages.py            # Role, Message, ContentBlock + block variants, ToolSchema
│   │   ├── tokens.py              # TokenCounter ABC (LRU cache in the base class)
│   │   ├── result.py              # Result[T], Ok, Err
│   │   ├── errors.py              # exception taxonomy (programmer error only)
│   │   ├── ids.py                 # new_session_id(), new_event_id(), new_call_id()
│   │   ├── clock.py               # Clock protocol + SystemClock + FakeClock
│   │   ├── receipts.py            # ProcessReceipt + ReceiptStore (so tools/ need not see session/)
│   │   ├── recall.py              # M3: RecallHit + SessionRecall (same reason as receipts.py)
│   │   ├── delegation.py          # M5: DelegationRequest/Outcome + DelegateFn (tools/ -> agent/)
│   │   └── logging.py             # configure_logging(), get_logger()
│   │
│   ├── config/
│   │   ├── models.py              # Config + nested models (§4.1, §7.5)
│   │   ├── loader.py              # load_config(path) -> Result[Config]
│   │   └── defaults.py            # DEFAULT_CONFIG_YAML string, written by `hermes init`
│   │
│   ├── llm/
│   │   ├── types.py               # ChatRequest, StreamEvent, StreamKind, UsageStats
│   │   ├── transport.py           # Transport ABC + TransportCapabilities
│   │   ├── openai_chat.py         # OpenAIChatTransport (streaming, tool calls)
│   │   ├── openrouter.py          # OpenRouterTransport(OpenAIChatTransport)
│   │   ├── fake.py                # FakeTransport (scripted responses, no network)
│   │   ├── retry.py               # RetryPolicy, retry_stream()
│   │   ├── errors.py              # TransportError and friends
│   │   ├── parse.py               # StreamAccumulator -> StreamEvent
│   │   ├── limits.py              # budget arithmetic (context, output, schema)
│   │   └── tokens.py              # Heuristic/Tiktoken/HF counters (implement core ABC)
│   │
│   ├── tools/
│   │   ├── spec.py                # ToolSpec, ToolRequires, ToolOutput, ToolFailure
│   │   ├── base.py                # Tool ABC (class attrs, resolve_path, run)
│   │   ├── catalog.py             # ToolCatalog: discover + validate + select
│   │   ├── resolver.py            # ToolsetResolver: profile x budget -> names
│   │   ├── presets.py             # named toolsets (readonly, coding, full)
│   │   ├── baseline.py            # tools that are always present
│   │   ├── sandbox.py             # RootedPathPolicy (+ DockerPolicy in M5)
│   │   ├── registry.py            # decorator-based registration for builtins
│   │   ├── builtin/
│   │   │   ├── __init__.py        # import side effects only (self-registration)
│   │   │   ├── read_file.py
│   │   │   ├── write_file.py      # M2
│   │   │   ├── apply_patch.py     # M2
│   │   │   ├── list_dir.py        # M2
│   │   │   ├── search_files.py    # M2 (rg + Python fallback)
│   │   │   ├── todo_list.py
│   │   │   ├── clarify.py
│   │   │   ├── terminal.py        # M2 wrapper over terminal backends
│   │   │   ├── process_manage.py  # M2
│   │   │   ├── memory.py          # M3 (read/write/list; write is approval-gated)
│   │   │   ├── session_search.py  # M3 (FTS5 over messages and events)
│   │   │   ├── web_fetch.py       # M4 (fetch-only, no JS)
│   │   │   ├── web_search.py      # M4 (provider from config; tier-gated)
│   │   │   ├── delegate.py        # M5 (bounded read-only sub-agent via ToolContext.delegate)
│   │   │   └── skill.py           # M5 (list/load skills/<name>/SKILL.md)
│   │   ├── skills.py              # M5: SKILL.md discovery + frontmatter parser
│   │   ├── web/
│   │   │   ├── fetch.py           # urllib in a worker thread; HTML -> text
│   │   │   └── search.py          # SearchProvider + DuckDuckGo HTML parser
│   │   └── terminal/
│   │       ├── base.py            # TerminalBackend ABC + TerminalResult + shared helpers
│   │       ├── local.py           # LocalTerminalBackend (PowerShell 5.1 baseline)
│   │       ├── remote.py          # M5: one lifecycle for ssh/docker clients
│   │       ├── ssh.py             # M5: BatchMode=yes, cd <cwd> && <command>
│   │       ├── docker.py          # M5: --rm --network none, host cwd at /workspace
│   │       └── factory.py         # M5: tools.terminal -> one backend for both tools
│   │
│   ├── context/
│   │   ├── manager.py             # ContextManager.build(messages, tools) -> ContextBuild
│   │   └── compact.py             # M4: fork-child compaction strategy
│   │
│   ├── memory/
│   │   ├── store.py               # MemoryStore protocol
│   │   ├── sqlite.py              # SqliteMemoryStore (source of truth)
│   │   └── render.py              # MEMORY.md / USER.md / SOUL.md projections
│   │
│   ├── session/
│   │   ├── store.py               # SessionStore + SessionIndex protocols, SessionSummary
│   │   ├── sqlite.py              # SqliteSessionStore (messages, events, FTS)
│   │   ├── schema.sql             # DDL (§3.6) + the `LIKE` fallback table
│   │   └── search.sql             # M3: FTS5 virtual table, executed separately
│   │
│   ├── agent/
│   │   ├── loop.py                # AgentLoop.run() -> AsyncIterator[AgentEvent]
│   │   ├── turn_state.py          # LoopPhase enum + transitions
│   │   ├── stop.py                # StopReason + should_stop()
│   │   └── approval.py            # ApprovalPolicy + ApprovalOutcome
│   │
│   ├── surfaces/
│   │   ├── base.py                # Surface ABC + InboundEvent
│   │   └── cli/
│   │       └── surface.py         # CliSurface (renders events; no separate render module)
│   │
│   └── extensions/                # M6+: plugins, entry points, allowlist loader
│       ├── loader.py
│       └── manifest.py
└── tests/
    ├── unit/
    ├── integration/
    ├── e2e/
    ├── snapshots/
    │   ├── prompts/          # one per profile: rendered tiers + token estimates
    │   ├── tools/            # one per tool: the JSON Schema the model sees
    │   ├── events/           # one per scenario: normalised event sequence (JSONL)
    │   └── shell_invocation.json  # argv + wrapper invariants
    ├── snapshot_support.py    # read/write helper keyed on --snapshot-update
    └── conftest.py
```

Files marked **M2**–**M7** are named here so the import graph and the triage table (§6) are complete
before code exists. Creating them early is allowed only if the module has a spec in this document.

---

## 3. Event model

### 3.1 What is rejected, and why

The reference project emits `Event(type: str, data: dict[str, Any])`
(`docs/reference/agentic-ai-project/agent/events.py`). Three consequences, all observed:

1. **No exhaustive handling.** A consumer cannot be made to handle a new event type; `data["txt"]`
   vs `data["text"]` is a runtime `KeyError` discovered by a user.
2. **No schema for the log.** `json.dumps` always succeeds, so a malformed event is indistinguishable
   from a valid one until something reads it.
3. **No static narrowing.** `if event.data.get("tool")` type-checks under any key.

Replacement: **one envelope + frozen dataclass payloads**. The envelope carries routing and
ordering; the payload carries the fact. `EventType` is a closed enum, so a new event type is a
compile-time-visible edit in one file.

### 3.2 `EventType`

```python
# core/events.py
class EventType(StrEnum):
    # session lifecycle
    SESSION_STARTED = "session.started"
    SESSION_RESUMED = "session.resumed"
    SESSION_ENDED = "session.ended"
    # turn lifecycle
    TURN_STARTED = "turn.started"
    TURN_FINISHED = "turn.finished"
    # model output
    REASONING_DELTA = "model.reasoning_delta"
    TEXT_DELTA = "model.text_delta"
    TEXT_COMPLETED = "model.text_completed"
    TOOL_CALL_READY = "model.tool_call_ready"
    # tool execution
    TOOL_STARTED = "tool.started"
    TOOL_PROGRESS = "tool.progress"
    TOOL_RESULT = "tool.result"
    TOOL_FAILED = "tool.failed"
    TOOL_DENIED = "tool.denied"
    # budget / context
    USAGE = "budget.usage"
    CONTEXT_COMPACTED = "context.compacted"
    CONTEXT_OVERFLOW = "context.overflow"
    # control
    APPROVAL_REQUESTED = "control.approval_requested"
    INTERRUPTED = "control.interrupted"
    ERROR = "error"
```

Payload classes are exactly one per `EventType`, with the same stem (`TextDelta` for
`TEXT_DELTA`). `EventType` → payload class is a `dict` in `events.py` validated by a test: every
enum member has an entry, and every entry's `type` attribute matches its key.

### 3.3 Envelope

```python
# core/events.py
@dataclass(frozen=True, slots=True)
class AgentEvent:
    event_id: str                 # "evt_" + 26-char ULID-ish monotonic
    session_id: str               # "ses_..."
    turn_id: str | None           # "trn_..." — None for session-level events
    seq: int                      # 1-based, monotonic per session, gap-free
    ts: datetime                  # UTC, aware
    type: EventType
    payload: EventPayload         # union of the frozen payload dataclasses

    def to_json(self) -> str: ...
    @classmethod
    def from_json(cls, raw: str) -> Result["AgentEvent", EventDecodeError]: ...
    def describe(self) -> str: ...   # one-line human summary, used by logs and CLI fallback
```

`EventPayload` is a `typing.Annotated` union of the payload classes, discriminated by the envelope's
`type`. Discriminating in the envelope rather than in the payload keeps payloads free of routing
metadata and keeps the JSON flat-ish and greppable.

### 3.4 Payloads

All are `@dataclass(frozen=True, slots=True)` with a classmethod factory. Factories validate
invariants and return the instance; there is no public `__init__` path that bypasses validation
(implementation detail: factories are thin, checks are `assert`-free and raise `ValueError`).

```python
@dataclass(frozen=True, slots=True)
class SessionStarted:
    model: str
    surface: str
    cwd: str
    config_hash: str
    type: ClassVar[EventType] = EventType.SESSION_STARTED
    @classmethod
    def create(cls, *, model: str, surface: str, cwd: str, config_hash: str) -> "SessionStarted": ...

@dataclass(frozen=True, slots=True)
class SessionResumed:
    messages: int
    last_seq: int
    compressed_from: str | None
    type: ClassVar[EventType] = EventType.SESSION_RESUMED

@dataclass(frozen=True, slots=True)
class SessionEnded:
    reason: StopReason
    iterations: int
    duration_ms: int
    total_tokens: int
    type: ClassVar[EventType] = EventType.SESSION_ENDED

@dataclass(frozen=True, slots=True)
class TurnStarted:
    iteration: int
    message_count: int
    tool_count: int
    prompt_tokens_estimate: int
    type: ClassVar[EventType] = EventType.TURN_STARTED
    @classmethod
    def create(cls, *, iteration: int, message_count: int, tool_count: int,
               prompt_tokens_estimate: int) -> "TurnStarted": ...

@dataclass(frozen=True, slots=True)
class TurnFinished:
    finish_reason: FinishReason      # "stop" | "length" | "tool_calls" | "content_filter" | "error"
    output_tokens: int
    type: ClassVar[EventType] = EventType.TURN_FINISHED

@dataclass(frozen=True, slots=True)
class ReasoningDelta:
    text: str
    index: int
    type: ClassVar[EventType] = EventType.REASONING_DELTA

@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str
    index: int                        # chunk index within the turn, 0-based
    type: ClassVar[EventType] = EventType.TEXT_DELTA
    @classmethod
    def create(cls, *, text: str, index: int) -> "TextDelta": ...

@dataclass(frozen=True, slots=True)
class TextCompleted:
    text: str                         # full accumulated text, not a delta
    type: ClassVar[EventType] = EventType.TEXT_COMPLETED

@dataclass(frozen=True, slots=True)
class ToolCallReady:
    call_id: str                      # "cal_..." — provider id if present, else generated
    name: str
    arguments: Mapping[str, object]   # parsed JSON object, never a str
    raw_arguments: str                # original string, preserved for replay/debug
    parse_error: str | None           # non-None => arguments == {} and tool fails fast
    type: ClassVar[EventType] = EventType.TOOL_CALL_READY
    @classmethod
    def create(cls, *, call_id: str, name: str, raw_arguments: str,
               parse_error: str | None = None,
               arguments: Mapping[str, object] | None = None) -> "ToolCallReady": ...

@dataclass(frozen=True, slots=True)
class ToolStarted:
    call_id: str
    name: str
    arguments_preview: str            # <= 200 chars, secrets redacted
    type: ClassVar[EventType] = EventType.TOOL_STARTED

@dataclass(frozen=True, slots=True)
class ToolProgress:
    call_id: str
    message: str
    fraction: float | None            # 0.0..1.0 when known
    type: ClassVar[EventType] = EventType.TOOL_PROGRESS

@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    name: str
    ok: bool
    content: str                      # model-visible text
    truncated: bool
    duration_ms: int
    artifacts: tuple[str, ...]        # file paths produced
    type: ClassVar[EventType] = EventType.TOOL_RESULT

@dataclass(frozen=True, slots=True)
class ToolFailed:
    call_id: str
    name: str
    error_code: str                   # ToolErrorCode value
    message: str                      # one sentence, user-facing
    retryable: bool
    type: ClassVar[EventType] = EventType.TOOL_FAILED

@dataclass(frozen=True, slots=True)
class ToolDenied:
    call_id: str
    name: str
    reason: str                       # ApprovalOutcome value or policy reason
    type: ClassVar[EventType] = EventType.TOOL_DENIED

@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float | None
    source: str                       # "provider" | "heuristic"
    type: ClassVar[EventType] = EventType.USAGE

@dataclass(frozen=True, slots=True)
class ContextCompacted:
    strategy: str                     # "fork_child" (M4)
    messages_before: int
    messages_after: int
    tokens_before: int
    tokens_after: int
    child_session_id: str
    type: ClassVar[EventType] = EventType.CONTEXT_COMPACTED

@dataclass(frozen=True, slots=True)
class ContextOverflow:
    budget_tokens: int
    requested_tokens: int
    action: str                       # "compact" | "refuse" | "truncate_tools"
    type: ClassVar[EventType] = EventType.CONTEXT_OVERFLOW

@dataclass(frozen=True, slots=True)
class ApprovalRequested:
    call_id: str
    name: str
    reason: str
    preview: str
    options: tuple[str, ...]          # ("approve", "approve_always", "deny")
    timeout_s: float | None
    type: ClassVar[EventType] = EventType.APPROVAL_REQUESTED

@dataclass(frozen=True, slots=True)
class Interrupted:
    by: str                           # "user" | "signal" | "budget"
    phase: str                        # LoopPhase value at interruption
    type: ClassVar[EventType] = EventType.INTERRUPTED

@dataclass(frozen=True, slots=True)
class Error:
    code: str                         # ErrorCode value
    message: str
    retryable: bool
    detail: str | None                # traceback id or provider request id
    type: ClassVar[EventType] = EventType.ERROR
```

`StopReason`, `FinishReason`, `ToolErrorCode`, `ErrorCode`, `ApprovalOutcome`, and `LoopPhase` are
`StrEnum`s defined in `agent/stop.py`, `llm/types.py`, `tools/spec.py`, and `core/errors.py`. Each
is a closed set with a `terminal: ClassVar[bool]` where relevant.

### 3.5 Invariants

| # | Invariant | Where enforced | Test |
|---|---|---|---|
| E1 | `seq` is gap-free and strictly increasing per session | `EventLog.append()` holds the only counter | `test_event_seq_is_gap_free` |
| E2 | `TEXT_DELTA.index` is contiguous from 0 within a turn | `StreamAccumulator` | `test_text_delta_indices_contiguous` |
| E3 | `TOOL_CALL_READY` precedes `TOOL_STARTED` for the same `call_id` | `AgentLoop` ordering | `test_tool_ordering` |
| E4 | Every `TOOL_CALL_READY` produces exactly one of `TOOL_RESULT`/`TOOL_FAILED`/`TOOL_DENIED` | `AgentLoop._execute` (single exit) | `test_every_call_terminates` |
| E5 | Payload is the class registered for `type` | `AgentEvent.from_json` | `test_payload_type_registry_complete` |
| E6 | `to_json` → `from_json` is identity on all fields | round-trip | `test_event_roundtrip` |
| E7 | No payload contains a secret: keys matching `api_key|token|secret|password` are redacted in `arguments_preview` | `redact()` in `core/logging.py` | `test_previews_are_redacted` |

E4 is the invariant the reference project lacks: it emits tool results but has no single exit point
tying a call to a terminal event, so a crash mid-tool leaves the model waiting for a result that
never arrives.

### 3.6 Event log

```python
# session/store.py (protocol; SQLite implementation in session/sqlite.py)
class EventLog(Protocol):
    async def append(self, event: AgentEvent) -> None: ...
    async def read(self, session_id: str, *, after_seq: int = 0) -> AsyncIterator[AgentEvent]: ...
    async def last_seq(self, session_id: str) -> int: ...
```

- One row per event in `events`: the full `event_json`, plus `type` and `ts` columns for indexing.
- `append` is the only writer. It re-reads `MAX(seq)` inside the transaction and rejects a sequence
  that is not gap-free, so two concurrent appends cannot silently reorder or duplicate an event; the
  loser gets a `ValueError` instead of a corrupt log. `next_seq()` is the caller's hint, not a
  reservation.
- `SqliteSessionStore` implements `SessionStore`, `EventLog`, and `ReceiptStore` in one class because
  they share a connection and a transaction boundary. `sqlite3` is synchronous, so every statement
  runs in `asyncio.to_thread` behind one lock; `start()`/`close()` are idempotent.
- Process receipts (one row per `process_manage` start) are pruned on every write to 64 rows, 7
  days, and 200 KB of total output. The newest row survives even when it alone exceeds the byte
  bound.
- Replay (`hermes replay <session>`) feeds `read()` back into a `Surface` and must produce the same
  rendered output as the live run — asserted by a snapshot test on a recorded session.

---

## 4. LLM layer

### 4.1 Provider-neutral types

Two modules, split by who needs them. `core/messages.py` holds the conversation vocabulary —
`Role`, `ContentBlock` and its three block variants, `Message`, `ToolSchema` — because `context/`
assembles messages and `session/` persists them, and neither may import `llm/` (§1.1). `llm/types.py`
holds the request and stream types that only a transport consumes. No provider object crosses the
transport boundary. The reference project leaks `openai.types.chat.ChatCompletionChunk` into its
agent (bug: hard-coded model + provider coupling); this layer prevents that by having a single
conversion point per transport.

```python
# core/messages.py
class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

class BlockKind(StrEnum):
    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    IMAGE = "image"          # accepted by the type, rejected by transports without support

@dataclass(frozen=True, slots=True)
class TextBlock:
    text: str
    kind: ClassVar[BlockKind] = BlockKind.TEXT

@dataclass(frozen=True, slots=True)
class ToolCallBlock:
    call_id: str
    name: str
    arguments: Mapping[str, object]
    raw_arguments: str
    kind: ClassVar[BlockKind] = BlockKind.TOOL_CALL

@dataclass(frozen=True, slots=True)
class ToolResultBlock:
    call_id: str
    name: str
    content: str
    ok: bool
    kind: ClassVar[BlockKind] = BlockKind.TOOL_RESULT

ContentBlock = TextBlock | ToolCallBlock | ToolResultBlock

@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    blocks: tuple[ContentBlock, ...]
    name: str | None = None           # tool name for role=TOOL
    @classmethod
    def user(cls, text: str) -> "Message": ...
    @classmethod
    def assistant(cls, blocks: Sequence[ContentBlock]) -> "Message": ...
    @classmethod
    def tool_result(cls, block: ToolResultBlock) -> "Message": ...
    def text(self) -> str: ...        # concatenated TextBlocks, "" if none
    def tool_calls(self) -> tuple[ToolCallBlock, ...]: ...
```

A message is a **list of blocks**, not `content: str | None` + `tool_calls: list | None`. This is
what makes tool-call pairing impossible to lose during compaction (§10) and what makes replay exact.

```python
# core/messages.py
@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    parameters: Mapping[str, object]   # JSON Schema, generated from ToolSpec
    strict: bool = True
```

```python
# llm/types.py
@dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...] = ()
    tool_choice: Literal["auto", "none", "required"] = "auto"
    temperature: float = 0.2
    top_p: float | None = None
    max_output_tokens: int = 4096
    seed: int | None = None
    stop: tuple[str, ...] = ()
    response_format: Literal["text", "json_object"] = "text"
    stream: bool = True
    metadata: Mapping[str, str] = field(default_factory=dict)   # provider-agnostic tagging
```

`ChatRequest` is frozen and hashable-by-value for the fields that matter, which lets
`FakeTransport` match on request shape and lets tests assert "the second request contained the tool
result".

### 4.2 Transport

```python
# llm/transport.py
@dataclass(frozen=True, slots=True)
class TransportCapabilities:
    native_tools: bool
    parallel_tool_calls: bool
    streaming: bool
    json_mode: bool
    reasoning: bool
    prompt_cache: Literal["none", "prefix", "auto"]
    max_context: int
    max_output: int
    tokenizer: str                    # "heuristic" | "cl100k_base" | "cohere" | ...

class Transport(ABC):
    name: ClassVar[str]
    capabilities: ClassVar[TransportCapabilities]

    @abstractmethod
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Yield provider-neutral events; raise TransportError only before the first yield."""

    @abstractmethod
    async def close(self) -> None: ...

    async def __aenter__(self) -> "Transport": ...
    async def __aexit__(self, *exc: object) -> None: ...
```

The docstring's second clause is a contract, not advice: **once `stream()` has yielded, it must not
raise `TransportError`**. Mid-stream failures are yielded as `StreamEvent(kind=ERROR)`, because the
retry policy (§4.5) is only allowed to retry before any token has reached the user. The reference
project violates this (`client/llm_client.py` retries inside the stream loop, so a retry can
duplicate tokens), which is why `llm/retry.py` exists as a separate module with a single owner.

```python
# llm/types.py
class StreamKind(StrEnum):
    TEXT = "text"
    REASONING = "reasoning"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_ARGS = "tool_call_args"
    TOOL_CALL_END = "tool_call_end"
    USAGE = "usage"
    FINISH = "finish"
    ERROR = "error"

@dataclass(frozen=True, slots=True)
class StreamEvent:
    kind: StreamKind
    index: int = 0
    text: str = ""
    call_id: str | None = None
    name: str | None = None
    args_fragment: str = ""
    usage: UsageStats | None = None
    finish_reason: FinishReason | None = None
    error: TransportError | None = None
```

Deliberately a **flat struct with a `kind` discriminator**, not a class hierarchy: transports
construct hundreds of these per turn, and the accumulator switches on `kind`. This is the one place
where a tagged union beats a sum type, because the producer is a parser and the consumer is a
switch.

### 4.3 OpenAI-compatible transport

```python
# llm/openai_chat.py
class OpenAIChatTransport(Transport):
    name: ClassVar[str] = "openai"

    def __init__(self, *, base_url: str | None, api_key: str, model: str,
                 timeout_s: float, max_retries: int = 0, extra_headers: Mapping[str, str] = ()) -> None: ...

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]: ...
    async def close(self) -> None: ...

    # conversion points — the only place provider types exist
    def _to_provider_messages(self, messages: Sequence[Message]) -> list[dict[str, object]]: ...
    def _to_provider_tools(self, tools: Sequence[ToolSchema]) -> list[dict[str, object]]: ...
    def _from_provider_chunk(self, chunk: object) -> list[StreamEvent]: ...
    def _map_error(self, exc: Exception) -> TransportError: ...
```

`max_retries=0` on the provider client is mandatory: the SDK's own retry would violate §4.5's
"retry only before first chunk" rule, because the SDK retries mid-request without the loop's
knowledge. All retrying is `llm/retry.py`.

### 4.4 OpenRouter transport

```python
# llm/openrouter.py
class OpenRouterTransport(OpenAIChatTransport):
    name: ClassVar[str] = "openrouter"
    BASE_URL: ClassVar[str] = "https://openrouter.ai/api/v1"
    HEADERS: ClassVar[Mapping[str, str]] = {
        "HTTP-Referer": "https://github.com/local/hermes",
        "X-Title": "hermes",
    }
```

Three behaviours differ, which is why it is a subclass rather than a flag:

1. **Reasoning deltas** arrive as `reasoning` on the delta object; mapped to `StreamKind.REASONING`.
2. **`usage` is opt-in** via `stream_options.include_usage`; the transport always sets it, because
   budget accounting (§4.8) has no fallback once a stream started.
3. **`seed` and `tool_choice` support varies per model.** The transport does not guess: the config
   profile declares `native_tool_calls` and `seed`, and `limits.validate_profile()` refuses a
   profile whose declared capabilities exceed `capabilities` (§4.7). M1's model is verified
   (§A0.9), so this check passes at startup rather than failing on the first turn.

### 4.5 Retry

```python
# llm/retry.py
@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 1.0
    max_delay_s: float = 20.0
    jitter: float = 0.2

    def delay_for(self, attempt: int) -> float: ...   # full jitter, capped
    def is_retryable(self, err: TransportError) -> bool: ...

async def retry_stream(transport: Transport, request: ChatRequest, *,
                       policy: RetryPolicy, clock: Clock,
                       on_retry: Callable[[int, TransportError, float], None] | None = None,
                       ) -> AsyncIterator[StreamEvent]:
    """Yield from transport.stream(); retry ONLY while nothing has been yielded."""
```

Rules, each with a test:

| Rule | Statement | Test |
|---|---|---|
| R1 | Retry allowed only if `yielded == 0` | `test_no_retry_after_first_token` |
| R2 | `429`, `500`, `502`, `503`, `504`, `timeout`, `connection_reset` are retryable | `test_retryable_codes` |
| R3 | `400`, `401`, `403`, `404`, `422`, `context_overflow` are terminal | `test_terminal_codes` |
| R4 | `Retry-After` header wins over computed delay when present and sane (`<= max_delay_s`) | `test_retry_after_honoured` |
| R5 | Attempts exhausted → yield `StreamEvent(FINISH, finish_reason=ERROR)` and a typed `Error` event upstream, never a raw exception | `test_exhausted_yields_error` |
| R6 | `asyncio.CancelledError` propagates, never retried | `test_cancel_propagates` |

Respecting `Retry-After` is the difference between a free-tier agent that backs off and one that
gets IP-banned; M1's model is free-tier, so R4 is not optional.

### 4.6 Errors

```python
# llm/errors.py
class LLMError(Exception):
    code: ClassVar[str]
    retryable: ClassVar[bool] = False

class TransportError(LLMError):
    code = "transport_error"
    def __init__(self, message: str, *, status: int | None = None,
                 retryable: bool = False, request_id: str | None = None,
                 retry_after_s: float | None = None) -> None: ...

class AuthError(TransportError):            code = "auth_error"
class RateLimitError(TransportError):       code = "rate_limit";  retryable = True
class ServerError(TransportError):          code = "server_error"; retryable = True
class TimeoutError_(TransportError):        code = "timeout";     retryable = True
class ConnectionError_(TransportError):     code = "connection";  retryable = True
class ContextOverflowError(TransportError): code = "context_overflow"
class ContentFilterError(TransportError):   code = "content_filter"
class ProtocolError(TransportError):        code = "protocol"     # malformed SSE, missing fields
```

(`TimeoutError_` / `ConnectionError_` avoid shadowing builtins; the trailing underscore is the
documented convention for this package and is Rule 13 in `AGENTS.md`.)

Two rules:

- **Errors carry the provider's `request_id`.** Support without a request id is guesswork.
- **`ProtocolError` is retryable at most once.** A malformed SSE chunk is usually a transient proxy
  issue; twice is a bug and should surface.

### 4.7 Capability validation

```python
# llm/limits.py
def validate_profile(profile: LLMProfile, caps: TransportCapabilities) -> list[ConfigProblem]:
    """Return problems, never raise. Called by `hermes doctor` and at startup."""

def effective_context(profile: LLMProfile, caps: TransportCapabilities) -> int:
    return min(profile.context_window, caps.max_context)

def effective_max_output(profile: LLMProfile, caps: TransportCapabilities) -> int:
    return max(1, min(profile.max_output_tokens, caps.max_output, effective_context(profile, caps) // 4))
```

The `// 4` guard is not arbitrary: a model that accepts a `max_tokens` equal to its context will
fail on the *first* call once a system prompt exists. Capping output at a quarter of context is the
cheapest way to make "context window" mean something usable.

### 4.8 Token accounting

```python
# core/tokens.py
class TokenCounter(ABC):
    """Provider-neutral counting interface. Lives in `core` so `context/` need not import `llm/`."""
    name: ClassVar[str]
    @abstractmethod
    def count(self, text: str) -> int: ...
    def count_messages(self, messages: Sequence[Message]) -> int: ...
    def count_tools(self, tools: Sequence[ToolSchema]) -> int: ...
```

```python
# llm/tokens.py
class HeuristicCounter(TokenCounter):
    """chars / ratio, ratio calibrated per tokenizer family. Deterministic, no deps."""
    def __init__(self, *, chars_per_token: float = 3.6) -> None: ...

class TiktokenCounter(TokenCounter):
    """cl100k_base / o200k_base via tiktoken. Optional dependency."""

class HFTokenizerCounter(TokenCounter):
    """transformers AutoTokenizer, local files only. Optional, M4+."""
```

`HFTokenizerCounter` is selected by `tokenizer: hf` plus `hf_model: <id>` on the profile, and loads
with `local_files_only=True`: a token count must never trigger a download mid-session. `transformers`
is an optional extra (`pip install 'hermes[hf]'`); a missing package raises at composition time with
that install line, never falls back silently to a different count.

The concrete classes live in `llm/` because they depend on tokenizer families, and `tiktoken` is an
optional transport-side dependency. `build_counter(profile.tokenizer)` is called by `main.py` and the
instance is injected into `ContextManager`, `ToolsetResolver`, and `AgentLoop` — `context/` never
imports `llm/`.

Caching is mandatory and lives in the base class (in `core/tokens.py`), not in the implementations:

```python
class TokenCounter(ABC):
    def __init__(self, *, max_entries: int = 4096) -> None:
        self._cache: OrderedDict[tuple[str, int], int] = OrderedDict()
    def count_cached(self, text: str) -> int: ...   # LRU, keyed by (text, len(text))
    def cache_stats(self) -> tuple[int, int]: ...   # (hits, misses) for `hermes doctor`
```

The reference project recomputes `tiktoken.encode()` on the full prompt for every turn
(`context/manager.py` calling `utils/text.py:count_tokens`), which is O(turns × prompt) work and the
single hottest path in a long session. The cache is LRU-bounded and keyed by hashable text, so
compaction and replay are cheap.

**Selection is driven by `capabilities.tokenizer`**, never by guesswork: `"cl100k_base"` →
`TiktokenCounter`, `"cohere"` → `HeuristicCounter(chars_per_token=3.6)` calibrated once, anything
unknown → `HeuristicCounter` with a logged warning. M1's model reports `Cohere`, so M1 ships
`HeuristicCounter` (§A0.7).

### 4.9 Configuration

```yaml
# config.yaml — the only place a model name appears
llm:
  default_profile: main
  profiles:
    main:
      transport: openrouter
      model: cohere/north-mini-code:free
      api_key_env: OPENROUTER_API_KEY
      context_window: 256000
      max_output_tokens: 4096
      temperature: 0.2
      top_p: null
      seed: 7
      native_tool_calls: true
      parallel_tool_calls: false
      prompt_cache: prefix
      json_mode: none
      tokenizer: cohere
      tier: hosted
  retry: { max_attempts: 4, base_delay_s: 1.0, max_delay_s: 20.0, jitter: 0.2 }

# Durable state. `session.db_path` is both the session database and the memory database: one file,
# two connections in WAL mode, because `memory/` may not import `session/` (§1.1).
session:
  db_path: "~/.hermes/hermes.db"
  cwd: "."

# The markdown projections of `memory/`. `project: false` keeps memory in the database only, so a
# watched project directory never gains a MEMORY.md.
memory:
  dir: "~/.hermes/memory"
  project: true
```

```python
# config/models.py
class LLMProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    transport: Literal["openrouter", "openai", "local", "fake"]
    model: str
    api_key_env: str | None = None
    base_url: str | None = None
    context_window: int = Field(ge=1024)
    max_output_tokens: int = Field(default=4096, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = None
    native_tool_calls: bool = True
    parallel_tool_calls: bool = False
    prompt_cache: Literal["none", "prefix", "auto"] = "none"
    json_mode: Literal["none", "object"] = "none"
    tokenizer: Literal["heuristic", "cl100k_base", "o200k_base", "cohere", "hf"] = "heuristic"
    hf_model: str | None = None          # required when tokenizer == "hf"; local files only
    tier: Literal["hosted", "local"] = "hosted"
    pricing: Pricing | None = None      # per-million USD, for cost in Usage

class Pricing(BaseModel):
    input_per_m: float = 0.0
    output_per_m: float = 0.0

class SessionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    db_path: Path = Path("~/.hermes/hermes.db")
    cwd: Path = Path(".")

class MemoryConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dir: Path = Path("~/.hermes/memory")
    project: bool = True

class WebConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    fetch_timeout_s: float = Field(default=20.0, gt=0.0, le=120.0)
    max_fetch_bytes: int = Field(default=2 * 1024 * 1024, ge=1024, le=16 * 1024 * 1024)
    user_agent: str = Field(default="hermes/0.1", min_length=1, max_length=200)
    search_provider: Literal["none", "duckduckgo"] = "duckduckgo"
    search_endpoint: str = Field(default="https://html.duckduckgo.com/html/", min_length=8, max_length=500)

class TerminalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    backend: Literal["local", "ssh", "docker"] = "local"
    ssh_target: str | None = None            # user@host; required when backend="ssh"
    ssh_port: int = Field(default=22, ge=1, le=65535)
    ssh_options: tuple[str, ...] = ()        # extra -o options, passed verbatim
    docker_image: str | None = None          # required when backend="docker"

    @model_validator(mode="after")
    def _backend_complete(self) -> TerminalConfig: ...   # ssh needs a target, docker an image

class SkillConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dir: Path = Path("skills")               # relative to the project root; sandbox-checked
    max_skill_bytes: int = Field(default=64 * 1024, ge=1024, le=1024 * 1024)

class ToolConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    max_output_bytes: int = Field(default=64 * 1024, ge=256)
    search_backend: Literal["auto", "rg", "python"] = "auto"
    shell: Literal["auto", "powershell", "pwsh", "bash"] = "auto"
    web: WebConfig = Field(default_factory=WebConfig)
    terminal: TerminalConfig = Field(default_factory=TerminalConfig)
    skills: SkillConfig = Field(default_factory=SkillConfig)
```

`extra="forbid"` on every config model: a typo in `config.yaml` must fail at load with the field
name, not be silently ignored. `LLMProfile` is frozen, so nothing in the runtime can mutate the
model after startup.

---

## 5. Agent loop

### 5.1 Vocabulary

| Term | Meaning |
|---|---|
| **Session** | One conversation with durable history. Has `session_id`, survives restarts. |
| **Turn** | One model call plus the tool calls it requests. Has `turn_id`. |
| **Iteration** | Alias for turn, counted against `max_iterations`. |
| **Step** | One tool execution inside a turn. |
| **Budget** | The tuple (`iterations`, `tokens`, `wall_clock_s`, `output_bytes`) checked before each turn. |

A session is a sequence of turns; a turn is one `stream()` plus N tool steps. The loop ends when a
turn requests no tools (natural completion), or a budget trips, or the user interrupts.

### 5.2 State machine

```python
# agent/turn_state.py
class LoopPhase(StrEnum):
    IDLE = "idle"
    BUILDING = "building"          # assembling messages + tools
    STREAMING = "streaming"        # awaiting/yielding model deltas
    TOOL_PENDING = "tool_pending"  # tool calls parsed, approval not yet resolved
    TOOL_RUNNING = "tool_running"
    FINISHED = "finished"
    FAILED = "failed"
    ABORTED = "aborted"
```

| From | To | Trigger |
|---|---|---|
| IDLE | BUILDING | `run()` called or `USER_MESSAGE` received |
| BUILDING | STREAMING | context fits, request built |
| BUILDING | FINISHED | budget already exhausted, or the session was interrupted before the first turn |
| BUILDING | FAILED | context overflow with `action=refuse`, or profile invalid |
| STREAMING | TOOL_PENDING | `finish_reason=tool_calls` and ≥1 call parsed |
| STREAMING | FINISHED | `finish_reason=stop` and no calls |
| STREAMING | FAILED | terminal transport error, budget trip |
| STREAMING | ABORTED | cancellation |
| TOOL_PENDING | TOOL_RUNNING | approval resolved (approved, or policy `auto`) |
| TOOL_PENDING | BUILDING | every call denied: the denial messages must go back to the model |
| TOOL_PENDING | FINISHED | all calls denied and no text to continue from |
| TOOL_RUNNING | BUILDING | ≥1 tool terminal event, iterations remain |
| TOOL_RUNNING | FAILED | iteration budget exhausted after a tool turn |
| any | ABORTED | `CancelledError` / interrupt |

`BUILDING → FINISHED` and `TOOL_PENDING → BUILDING` are the two edges the M1 implementation added to
the first draft of this table; both are required by a denied tool that still needs a model turn, and
by a budget check that runs before anything is streamed.


Transitions are a table, not `if` chains: `ALLOWED: dict[LoopPhase, frozenset[LoopPhase]]` and a
`_transition(next)` that raises `IllegalTransition` (a programmer-error exception, not an event) on
violation. `test_all_transitions_are_listed` asserts the table covers every enum member.

### 5.3 Stop reasons

```python
# agent/stop.py
class StopReason(StrEnum):
    COMPLETED = "completed"              # model stopped with text and no tool calls
    TOOL_BUDGET = "tool_budget"          # max_iterations reached
    TOKEN_BUDGET = "token_budget"
    TIME_BUDGET = "time_budget"
    OUTPUT_BUDGET = "output_budget"
    USER_INTERRUPT = "user_interrupt"
    CONTEXT_OVERFLOW = "context_overflow"
    PROVIDER_ERROR = "provider_error"
    EMPTY_RESPONSE = "empty_response"    # no text, no calls, finish_reason=stop
    TRUNCATED = "truncated"              # finish_reason=length with no calls

@dataclass(frozen=True, slots=True)
class Budget:
    max_iterations: int = 90
    max_total_tokens: int = 2_000_000
    max_wall_clock_s: float = 3600.0
    max_output_bytes: int = 4 * 1024 * 1024

def should_stop(*, phase: LoopPhase, reason: StopReason | None, budget: Budget,
                used: UsageTotals, started: datetime, now: datetime) -> StopReason | None: ...
```

`EMPTY_RESPONSE` and `TRUNCATED` are the two the reference project gets wrong: it loops forever on
an empty response (`agent/agent.py` has no `finish_reason` check) and silently accepts a truncated
tool-call JSON. Both are stop reasons here, with distinct user-facing messages.

### 5.4 The loop

```python
# agent/loop.py
class AgentLoop:
    def __init__(self, *, transport: Transport, catalog: ToolCatalog,
                 context: ContextManager, resolver: ToolsetResolver,
                 sessions: SessionStore, memory: MemoryStore | None,
                 approval: ApprovalPolicy, budget: Budget, clock: Clock,
                 logger: Logger, config: AgentConfig) -> None: ...

    async def run(self, session_id: str) -> AsyncIterator[AgentEvent]:
        """Yield events for one session until a StopReason is reached.

        Never raises for tool or provider failure: those appear as events.
        Raises only IllegalTransition / assertion-level programmer errors.
        """

    async def send(self, session_id: str, text: str) -> None:
        """Enqueue a user message (called by a surface; consumed by run())."""

    async def interrupt(self, session_id: str) -> None: ...
```

Per-turn sequence, in order, each bullet mapping to an event:

1. **Budget check** → `should_stop`; if tripped, `SESSION_ENDED(reason)` and return.
2. **Resolve tools, then build context** → `ToolsetResolver.resolve()` returns the names;
   `catalog.specs()` turns them into `Sequence[ToolSchema]`; `ContextManager.build(messages=…,
   tools=…)` returns `(messages, tools, estimate)`. Tool resolution is orchestration, so it lives in
   the loop — `context/` never imports `tools/` (§1.1). Emits
   `TURN_STARTED(iteration, message_count, tool_count, prompt_tokens_estimate)`.
3. **Stream** → `retry_stream(transport, request, policy=…)`; map `StreamEvent` →
   `REASONING_DELTA` / `TEXT_DELTA`; accumulate via `StreamAccumulator`.
4. **Finalize turn** → `TEXT_COMPLETED` if any text; one `TOOL_CALL_READY` per accumulated call;
   `USAGE`; `TURN_FINISHED(finish_reason, output_tokens)`.
5. **Persist** → append assistant `Message(blocks=[TextBlock?, ToolCallBlock*])` to the session
   store **after** `TURN_FINISHED`, so a crash cannot persist a message whose events were dropped.
6. **No calls** → `SESSION_ENDED(COMPLETED)`; return.
7. **Calls** → for each call: approval check → `TOOL_STARTED` → execute → exactly one of
   `TOOL_RESULT|TOOL_FAILED|TOOL_DENIED`. Append a `role=tool` message per call.
8. **Continue** → next iteration from step 1.

Ordering in step 5 is deliberate and is the fix for the reference project's crash window: it writes
the assistant message before the tool result exists, but only after the stream that produced it has
been fully emitted. Replay therefore never shows a tool result without the call that caused it.

### 5.5 Tool execution

```python
# agent/loop.py
@dataclass(frozen=True, slots=True)
class ToolExecution:
    """What the single exit point returns: exactly one terminal event payload plus what to persist."""
    payload: ToolResult | ToolFailed      # the event payload (core/events.py)
    content: str                          # already truncated, already rendered
    ok: bool

async def _execute(self, call: ToolCallReady, ctx: ToolContext) -> ToolExecution:
    """Single exit point (invariant E4). Returns exactly one terminal outcome."""
```

The method is structured as guard clauses and one `try/finally`:

1. `parse_error is not None` → `ToolFailed(INVALID_ARGUMENTS)` (no execution).
2. `catalog.get(name)` misses → `ToolFailed(UNKNOWN_TOOL)`, message lists up to 5 close matches by
   `difflib.get_close_matches`. **The loop continues**; the model gets the error as a tool result
   and may correct itself. This is bounded by `max_iterations`, not by a special-case counter.
3. Tool unavailable (missing binary, wrong platform) → `ToolFailed(UNAVAILABLE)` with the install
   hint from `ToolRequires`.
4. `approval.resolve(name=call.name, kind=spec.approval)` → `denied` → `ToolDenied`; `timeout` →
   `ToolDenied`.
5. `await tool.run(tool_ctx, args)` inside `asyncio.timeout(spec.timeout_s)`.
6. `ToolOutput` → truncate to `spec.max_output_bytes` → `TOOL_RESULT(truncated=True)`.
7. Any exception → `ToolFailed(TOOL_CRASHED)` with `detail=exception class`; never propagates.

Step 6 is where the reference project loses output: `tools/builtin/read_file.py` returns the full
file, and a 2 MB read poisons the next prompt. Truncation is a spec field, not a per-tool decision.

**Parallel tool calls.** `parallel_tool_calls: false` in M1 and M2. When enabled (M4+), the contract
is: calls are executed with `asyncio.gather` **only** if every call has
`spec.concurrency_safe = True`; otherwise sequential. Results are emitted in *request order*
regardless of completion order, so the transcript is deterministic. `test_parallel_results_ordered`.

### 5.6 Approval

```python
# agent/approval.py
class ApprovalOutcome(StrEnum):
    APPROVED = "approved"
    APPROVED_ALWAYS = "approved_always"   # adds (tool, pattern) to session allowlist
    DENIED = "denied"
    TIMEOUT = "timeout"

@dataclass(frozen=True, slots=True)
class ApprovalRule:
    tool: str
    pattern: str | None = None            # fnmatch on a tool-declared subject (e.g. command)
    outcome: Literal["allow", "deny", "ask"] = "ask"

class ApprovalPolicy:
    def __init__(self, rules: Sequence[ApprovalRule], *, default: Literal["allow", "deny", "ask"]) -> None: ...
    def resolve(self, *, name: str, kind: ApprovalKind,
                subject: str | None = None) -> Literal["allow", "deny", "ask"]: ...
```

`ToolSpec.approval` is an `ApprovalKind` (`never | always | destructive | network`, §7.1). The policy
maps that plus the rules to allow/deny/ask, keyed by tool name and the tool-declared `subject`; it
takes no event payload, so the policy is testable without an event. `ask` emits
`APPROVAL_REQUESTED` and awaits a surface callback with a timeout (default 120 s). Denial is a
**result**, not an abort: the model is told it was denied and may choose another approach. Aborting
the session on denial is what makes agents feel brittle.

Per-surface outcome mapping is fixed (§9.5): CLI maps keys to the four outcomes, HTTP maps a POST
body, and a non-interactive surface maps `ask` → `deny` with a logged reason.

### 5.7 Cancellation and exit codes

| Situation | Behaviour | Exit code |
|---|---|---|
| Ctrl+C during stream | `INTERRUPTED(by="signal")`, persist partial text, `SESSION_ENDED(USER_INTERRUPT)` | 130 |
| Ctrl+C during tool | Cancel the tool task, `taskkill` children (§A0, Windows), same as above | 130 |
| `--json` mode interrupted | Same events remain valid JSONL; no trailing partial line | 130 |
| Config error | One red line via surface, no traceback | 1 |
| Missing API key | One red line naming the env var | 1 |
| Budget exhausted | `SESSION_ENDED(reason)`, normal exit | 0 |

`main.py` converts `KeyboardInterrupt` at two points: inside a turn it calls
`loop.interrupt(session_id, by="signal")` and drains again so `INTERRUPTED` and `SESSION_ENDED` are
persisted before exit; at the `asyncio.run` boundary it maps a stray one to 130. A real `signal`
handler is not installed, because a handler that needs the runtime cannot be registered before the
runtime exists and `add_signal_handler` is unavailable on the Windows event loop. The CLI surface
never calls `sys.exit` outside its own `main`.

### 5.8 Dependencies

`AgentLoop` receives every collaborator as a constructor argument — no module-level singletons, no
`import hermes.config` at call time. This is what allows the whole loop to be tested with
`FakeTransport`, `FakeClock`, and an in-memory store, with zero monkeypatching. The composition root
(`main.py`) is the only file that reads `config.yaml`.

---

## A0. Local-model constraint set

M1 targets a hosted model, but every design choice here must still work when the model is a 7B
running at 8k context on the same laptop. This section is the contract that decides the shape of
the tool schema, the prompt assembly, and the token budget **before** local work starts (Q1 is
still open, so these are defaults in config, not code paths).

### A0.1 Premise

A local model differs from a hosted one in five ways that matter to architecture, not just
performance:

| Difference | Architectural consequence |
|---|---|
| Output is 5–50× slower | Timeouts are wall-clock and streamed; no "wait for full response" code path. |
| Context is 4k–32k, not 256k | Tool schema budget is a first-class constraint (§A0.4). |
| Tool-call reliability is lower | Parser must tolerate truncation and partial JSON; loop must allow self-correction. |
| Native tool calling may be absent | Text-mode tool protocol is a supported transport mode, not a fallback hack (§A0.5). |
| No prompt cache | Prompt tiers exist to keep the *prefix* byte-identical anyway (§A0.3), because local KV cache reuse depends on it. |

### A0.2 Tool budget by context window

`ToolsetResolver` (§7.4) is a pure function of (profile, context window, preset). The counts below
are the contract; the names come from §6.

| Effective context | Max tools | Toolset preset | Rationale |
|---|---|---|---|
| ≤ 8 192 | 6 | `minimal` | Schema + system prompt must fit in ~25% of context. |
| ≤ 16 384 | 10 | `minimal+` | |
| ≤ 32 768 | 12 | `coding` | |
| ≤ 65 536 | 16 | `coding+` | |
| ≥ 131 072 | 24 | `full` | |
| ≥ 262 144 | all | `full` | Hosted reference case. |

Hard rules, enforced by `ToolsetResolver` in `tools/resolver.py` (§7.4) and asserted in tests. The
resolver owns the budget arithmetic because it is a tool-layer concern: putting it in `llm/limits.py`
would make `llm/` import `tools/`, which the layer map forbids (§1.1).

1. **Schema tokens ≤ 20% of effective context.** Otherwise drop tools in reverse preset order and
   emit `ConfigProblem(tool_schema_over_budget, dropped=[...])`.
2. **A dropped tool is never silently dropped.** The system prompt lists available tool *names*
   only; the model must not hallucinate a tool it cannot call, and `UNKNOWN_TOOL` feedback names
   the nearest available tool.
3. **Baseline tools survive every preset.** `read_file` and `todo_list` are in `baseline.py` and
   cannot be dropped by budget; if they don't fit, the profile is invalid and the session refuses
   to start.

### A0.3 Prompt tiers

System prompt assembly has exactly three tiers, concatenated in this order, and the *stable* tier
must be byte-identical across turns or local KV-cache reuse is lost.

| Tier | Contents | Changes when | Budget |
|---|---|---|---|
| `stable` | Identity (`SOUL.md`), tool-use rules, output-format rules, safety rules | Config or `SOUL.md` changes | ≤ 1 200 tokens |
| `context` | cwd, platform, shell, date (ISO, day granularity), project files list (top 40), memory excerpts | New session, or day rollover | ≤ 800 tokens |
| `volatile` | Todo list state, iteration count, last error, remaining budget | Every turn | ≤ 300 tokens |

Rules: no clock time (only date) anywhere in `stable` or `context`; no absolute paths outside
`context`; no tool schemas in the prompt (they travel in the request's `tools` field); no
conversation history in any tier. A snapshot test (`tests/snapshots/prompts/{profile}.json`, one file
per synthetic profile in §10.1) asserts that two runs one minute apart produce identical `stable` +
`context` bytes.

### A0.4 Schema budget arithmetic

```
schema_tokens ≈ Σ over tools( name + description + json_schema ) / chars_per_token
```

Practical levers, in the order they are applied:

1. **Short descriptions for large schemas.** `ToolSpec.summary` (≤ 80 chars) is what the model sees
   when the toolset is `minimal`; `description` (≤ 600 chars) is used otherwise.
2. **`additionalProperties: false`** on every parameter object — smaller and stricter.
3. **Flat parameters.** No nested objects deeper than 2 in any builtin spec. Enforced by a test that
   walks generated schemas.
4. **Enum over free text** for fields with a closed set (`mode`, `encoding`).
5. **No examples in the schema.** Examples go in the description, and only when the field is
   ambiguous; they cost tokens once per tool, not once per property.

### A0.5 Text-mode tool calling

When `profile.native_tool_calls = false`, the agent uses a text protocol. This is a *mode of the
same loop*, not a second loop:

````text
# system prompt addition (stable tier, verbatim)
To call a tool, reply with exactly one fenced block and nothing else:

```tool
{"name": "<tool>", "arguments": { ... }}
```

After a tool runs you will receive a message beginning with `TOOL_RESULT <name>:`.
````

```python
# llm/parse.py
class TextToolParser:
    """Extracts the first fenced tool block; tolerates trailing prose and code fences."""
    def parse(self, text: str) -> ParsedToolCall | None: ...

@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    name: str
    raw_arguments: str
```

Constraints:

- **One call per turn** in text mode. Multi-call text protocols (numbered blocks) measurably reduce
  small-model accuracy; the loop's iteration budget absorbs the extra turns.
- **Truncated block → `INVALID_ARGUMENTS`**, not a repair attempt. Repair heuristics ("add the
  missing brace") produce silently wrong arguments, which is worse than one more turn.
- **`native_tool_calls` is a profile field, not a capability probe.** Probes lie; config is explicit
  and `hermes doctor` prints which mode is active.

### A0.6 Output and timeout defaults for local

```yaml
llm:
  profiles:
    local:
      transport: local              # OpenAI-compatible base_url, e.g. llama.cpp / vLLM / Ollama
      model: qwen2.5-coder-7b-instruct
      base_url: http://127.0.0.1:8080/v1
      api_key_env: null             # local servers usually ignore it
      context_window: 16384
      max_output_tokens: 1024       # generation speed, not capability
      temperature: 0.1
      native_tool_calls: false      # until proven otherwise for this exact model+template
      parallel_tool_calls: false
      prompt_cache: none
      tokenizer: heuristic
      tier: local
agent:
  max_iterations: 40                # more, smaller turns beat fewer, larger ones
  request_timeout_s: 300            # first token can take a while on CPU
```

`max_output_tokens: 1024` is the single most important local default: a small model asked for a
4 000-token answer will produce 4 000 tokens of drift. Short answers plus tool use is the pattern
that works.

### A0.7 Tokenizer strategy

| Model family | Tokenizer | Counter | Accuracy | Mode |
|---|---|---|---|---|
| OpenAI hosted | `o200k_base` | `TiktokenCounter` | exact | optional dep |
| Cohere (M1) | `cohere` | `HeuristicCounter(3.6)` | ±12% | default |
| Local GGUF | model-specific | `HeuristicCounter(3.6)` | ±15% | default |
| Local HF (M4+) | `AutoTokenizer` | `HFTokenizerCounter` | exact | optional extra |

Budgeting never relies on exact counts: thresholds are expressed as fractions of the window with a
safety margin (`compact_at: 0.80`, `refuse_at: 0.95`), so ±15% error cannot cause a hard overflow.

### A0.8 Local-first defaults (why they are already in the config schema)

| Field | Hosted default | Local default | Why it exists now |
|---|---|---|---|
| `native_tool_calls` | `true` | `false` | Text protocol must be designed before tools exist. |
| `max_iterations` | 90 | 40 | Local turns are cheap and numerous. |

The schema defaults above are the long-term ones. The *shipped* M1 config sets 30 because the
default profile is a free tier where 429s are expected (§A0.9); raise it when a paid profile becomes
the default, not before.
| `request_timeout_s` | 120 | 300 | CPU prefill is slow. |
| `compact_at` | 0.85 | 0.75 | Local windows are small; compact earlier. |
| `tool_budget` | preset `full` | preset `minimal` | §A0.2. |

### A0.9 M1 model verification record

`cohere/north-mini-code:free` via OpenRouter, verified against the live `/api/v1/models` payload on
2026-11-18:

| Field | Value |
|---|---|
| Context | 256 000 |
| Max completion | 64 000 |
| `supported_parameters` | `tools`, `tool_choice`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `max_tokens`, `reasoning`, `include_reasoning` |
| Price | $0 in / $0 out |
| Modality | text → text |
| Tokenizer | `Cohere` |
| Created | 2026-06-17 |

Consequences, already applied above:

1. `native_tool_calls: true` is justified by `tools` + `tool_choice` being advertised.
2. `seed: 7` is usable, so the live test can compare event *shape* across runs.
3. `HeuristicCounter` is the M1 counter (§A0.7); `TiktokenCounter` would be wrong.
4. `max_output_tokens: 4096` despite a 64k ceiling — capability is not permission.
5. Free tier ⇒ 429s are expected ⇒ R4 (`Retry-After`) and `max_iterations: 30` in M1.

---

## 6. Tool triage

66 candidate tools were considered. The original design split was **17 Build + 1 Defer + 12 Plugin
+ 36 Skip = 66**; M7 moved `execute_code` from Defer to Build, so the shipped totals are **18 Build +
0 Defer + 12 Plugin + 36 Skip = 66**. The counts matter because they bound the schema budget (§A0.4)
and the review surface; they are asserted by `test_triage_counts` against a machine-readable copy of
this table (`docs/triage.yaml`, generated later, not hand-maintained twice).

Definitions:

- **Build** — ships in core, has a spec, a preset entry, and tests. In scope for M1–M7.
- **Defer** — designed, not built; blocked on a prerequisite (here: a sandbox).
- **Plugin** — out of core, loadable only via `PluginPolicy.allow` (§7.5).
- **Skip** — not built. Listed so the decision is auditable, not because the code exists.

Row 17 is the dynamic MCP bridge. It counts as Build, but its schema is generated at runtime, so it
is described in §6.2 rather than in the table.

### 6.1 Build (17)

| # | Tool | Preset | Ship | Side effects | Approval | Why it is core |
|---|---|---|---|---|---|---|
| 1 | `read_file` | baseline | M1 | none | `never` | The one tool every test needs; path policy proves the sandbox. |
| 2 | `write_file` | coding | M2 | file write | `destructive` | Baseline in Hermes (`write_file` baseline rule); needed for end-to-end edits. |
| 3 | `apply_patch` | coding | M2 | file write | `destructive` | Better than `write_file` for edits: minimal diff, no whole-file retype. |
| 4 | `list_dir` | coding | M2 | none | `never` | Discovery; cheaper than `search_files` for shallow trees. |
| 5 | `search_files` | coding | M2 | none | `never` | `rg` when present, Python fallback otherwise (§A0, Windows audit). |
| 6 | `terminal` | coding | M2 | process | `destructive` | The agent's reason to exist. Backend-abstracted (§7.7). |
| 7 | `process_manage` | coding | M2 | process | `destructive` | Long-running commands: poll/wait/log/kill. Receipts bounded (64/7d/200k). |
| 8 | `todo_list` | baseline | M1 | session state | `never` | The cheapest planning scaffold; also the M1 loop's second tool. |
| 9 | `clarify` | baseline | M1 | none | `never` | The only way to ask a question; per-surface outcomes (§9.5). |
| 10 | `memory` | full | M3 | DB + projection | `destructive` | One tool, `action: read \| write \| list`; write is approval-gated, so a read-only profile is a policy rather than a second tool. |
| 11 | `session_search` | full | M3 | none | `never` | Past sessions are the agent's long-term recall; FTS5 over events/messages. |
| 12 | `web_fetch` | full | M4 | network | `network` | Reading docs is most of coding. Fetch-only, no JS. |
| 13 | `web_search` | full | M4 | network | `network` | Provider via config; disabled by default on `tier: local`. |
| 14 | `delegate` | full | M5 | subprocess/loop | `destructive` | Bounded sub-agent for read-only exploration. Depth 1, own iteration cap. |
| 15 | `skill` | full | M5 | none | `never` | Loads a markdown skill into context; the only prompt-extension mechanism. |
| 16 | `cronjob_manage` | full | M7 | scheduler | `destructive` | Confirmed to exist in Hermes. Scheduler loop is the prerequisite, so late. |
| 17 | MCP dynamic bridge | full | M6 | proxied | `destructive` | See §6.2. |

Row 13 is gated twice. `tools.web.search_provider: none` makes the tool report `unavailable`, and a
`tier: local` profile never sees it in the request at all (`LOCAL_TIER_TOOLS` in
`tools/resolver.py`), because a search needs the network while a fetch is an explicit, approval-gated
act. `web_fetch` survives both gates; it is the tool that must work when the model has one network
call to spend.

Row 15 is the prompt-extension mechanism, and it is deliberately a *reader*. A skill is
`<skills.dir>/<name>/SKILL.md` (default `skills/<name>/SKILL.md` under the project root), optionally
prefixed by YAML frontmatter with a `description`. `skill(action="list")` returns `name — description`
for discovery; `skill(action="load", name=...)` returns the body. Nothing executes and nothing is
installed: a skill is project content, reviewed like a file, and the sandbox checks the read path.

### 6.2 Build row 17 — the dynamic MCP bridge

Three endpoints (`tool_search`, `tool_describe`, `tool_call`) share one triage row and one trust
boundary, because the tool behind them is discovered at runtime and cannot be budgeted statically.

Dynamic tools are **never** in the request's `tools` field: on an 8k model that alone would consume
the schema budget. The model calls `tool_search(query)`, receives names plus one-line summaries,
then `tool_call(name, arguments)`. That is strictly worse per call and strictly better per token —
the correct trade at small context.

Prerequisites: `ToolCatalog.load_dynamic()` plus the same allowlist/`no_plugins` gate as §7.5. An
MCP server is untrusted code that produces tool calls; it gets no special trust for being a server.

### 6.3 Defer (1 — shipped in M7)

| # | Tool | Blocked on | Design already fixed |
|---|---|---|---|
| 18 | `execute_code` | An isolated backend. Running model-authored code on the host is not a sandbox; `RootedPathPolicy` does not stop `open("C:/Windows/win.ini")` inside Python. | M7, behind `DockerPolicy`/`SubprocessPolicy` with no network, read-only root, tmpfs workdir. Highest local-model value of any deferred tool, which is why it was deferred rather than skipped. |

`execute_code` shipped in M7 as designed and now joins the `coding_plus` and `full` presets (Q6).

### 6.4 Plugin (12)

Loadable only when named in `plugins.allow`. Each declares `spec_version`, `requires`, and an
entry point; each is untrusted by default (§7.5).

| # | Tool | Why not core |
|---|---|---|
| 19 | `messaging` | Confirmed as a real Hermes toolset. Needs gateway credentials and a product decision (Q3 says no bot mode). |
| 20 | `browser` | Playwright is a 300 MB dependency; only some tasks need it. |
| 21 | `image_gen` | Provider-specific, paid, and useless on a local text model. |
| 22 | `ssh_terminal` | A backend variant of `terminal`, not a separate tool in core. Ships as plugin until M5 promotes it. |
| 23 | `docker_terminal` | Same; gated by a capability probe (Docker is absent on this machine). |
| 24 | `git` | Convenience wrapper; `terminal` already covers it. Plugin so its approval rules can differ. |
| 25 | `db_query` | Needs per-project credentials and a read-only DSN convention. |
| 26 | `pdf_read` | A parser dependency (~20 MB); niche. |
| 27 | `audio_transcribe` | Model + binary; voice is out of scope (Q3). |
| 28 | `jupyter` | Kernel lifecycle is a scheduler problem; niche. |
| 29 | `notion` | SaaS integration; token management. |
| 30 | `github` | SaaS integration; auth + rate limits. |

### 6.5 Skip (36)

Grouped by theme; each row's count is part of the 36. Grouping is deliberate — these are not
candidates, they are decisions.

| Group | Count | Tools | Why skipped |
|---|---|---|---|
| Desktop GUI & input | 9 | `desktop_screenshot`, `desktop_click`, `desktop_type`, `desktop_hotkey`, `clipboard_read`, `clipboard_write`, `window_list`, `window_focus`, `app_launch` | Q3: no desktop surface. GUI automation is a product, not a primitive. |
| Voice & audio | 6 | `voice_listen`, `voice_speak`, `wake_word`, `mic_record`, `tts_speak`, `call_transcribe` | Q3: never, for now. `Surface` ABC keeps the door open. |
| Bot personas & mail | 5 | `telegram_bot`, `discord_bot`, `slack_app`, `whatsapp_bridge`, `email_inbox` | Q3: no bot mode. Gateways (§9) deliver messages into a session; they are not tools. |
| Media generation | 5 | `image_edit`, `video_gen`, `music_gen`, `avatar_gen`, `ocr_image` | Paid, slow, unused by a coding loop. |
| Enterprise integrations | 7 | `calendar_sync`, `crm_query`, `jira_manage`, `confluence_read`, `salesforce_query`, `google_drive`, `sharepoint` | Per-tenant OAuth; the plugin boundary exists for exactly this. |
| Hardware / OS extras | 4 | `usb_scan`, `serial_port`, `bluetooth_scan`, `service_manage` | Requires elevated privileges; Windows-first does not mean Windows-admin. |

### 6.6 Placement rules

1. A tool that needs a credential from an external service is **Plugin**, never core.
2. A tool that needs a UI to be useful is **Skip** (no surface will exist).
3. A tool that executes model-authored code is **Defer** until a sandbox exists.
4. A tool whose input is unbounded (files, command output) is core **only with a spec-level output
   cap**; otherwise Plugin.
5. A tool that is a *variant of a backend* (ssh, docker) is a backend, not a tool. It appears in
   §6.4 only because the backend ships later than the tool.

---

## 7. ToolSpec, manifest, catalog, resolver

### 7.1 `ToolSpec`

One frozen model describes a tool to three consumers: the model (schema), the runtime
(validation, budget), and the operator (`hermes tools`). There is no second declaration.

```python
# tools/spec.py
class ApprovalKind(StrEnum):
    NEVER = "never"
    ALWAYS = "always"
    DESTRUCTIVE = "destructive"
    NETWORK = "network"

class ToolErrorCode(StrEnum):
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_TOOL = "unknown_tool"
    UNAVAILABLE = "unavailable"
    DENIED = "denied"
    TIMEOUT = "timeout"
    PATH_DENIED = "path_denied"
    PATH_TOO_LONG = "path_too_long"
    NOT_FOUND = "not_found"
    TOOL_CRASHED = "tool_crashed"
    OUTPUT_TOO_LARGE = "output_too_large"
    NOT_INTERACTIVE = "not_interactive"
    INCOMPLETE = "incomplete"         # a nested run stopped before finishing (delegate, M5)

@dataclass(frozen=True, slots=True)
class ToolRequires:
    binaries: tuple[str, ...] = ()
    env: tuple[str, ...] = ()
    platforms: tuple[Literal["windows", "linux", "darwin"], ...] = ()
    python: tuple[str, ...] = ()

@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str                          # ^[a-z][a-z0-9_]{2,40}$
    summary: str                       # <= 80 chars, used under schema pressure
    description: str                   # <= 600 chars
    parameters: type[BaseModel]        # pydantic model -> JSON Schema
    spec_version: int = 1              # reserved for signed manifests (Q2)
    requires: ToolRequires = ToolRequires()
    approval: ApprovalKind = ApprovalKind.NEVER
    timeout_s: float = 30.0
    max_output_bytes: int = 64 * 1024
    concurrency_safe: bool = False
    idempotent: bool = False
    tags: frozenset[str] = frozenset()
    subject: str | None = None         # parameter name used for approval patterns

    def json_schema(self, *, detail: Literal["summary", "full"]) -> dict[str, object]: ...
    def fingerprint(self) -> str: ...  # sha256 over name+schema+version, for prompt snapshots
```

Why `parameters: type[BaseModel]` instead of a JSON Schema dict: it gives one source for validation,
schema generation, and typing, and it makes `Tool.run(args: SomeArgs)` type-checkable. The dict form
in the reference project (`tools/base.py` takes `**kwargs`) is the root of its silent
`TypeError`-as-tool-failure behaviour.

### 7.2 `Tool` ABC

```python
# tools/base.py
class Tool(ABC):
    spec: ClassVar[ToolSpec]                 # class attribute, not a method
    plugin: ClassVar[bool] = False

    @abstractmethod
    async def run(self, ctx: "ToolContext", args: BaseModel) -> ToolOutput: ...

    async def availability(self, probe: "PrerequisiteProbe") -> "Availability":
        """Default: all requirements present. Override only for runtime probes (docker)."""
```

Class attributes, not constructor state: a tool is a stateless adapter over `ToolContext` (cwd,
sandbox, session id, logger, clock, config). That is what lets `ToolCatalog` instantiate every tool
once at startup and share them across sessions.

`ToolContext.resolve_path` is the single chokepoint for the sandbox bug in the reference project
(§7.7). Rule: a tool that opens a path **must** call it, and `test_no_direct_path_construction` greps
tool sources for `Path(`, `open(`, and `os.path.*` outside `resolve_path` itself.

### 7.3 Catalog and discovery

```python
# tools/catalog.py
@dataclass(frozen=True, slots=True)
class Availability:
    ok: bool
    reason: str | None = None
    hint: str | None = None

@dataclass(frozen=True, slots=True)
class CatalogEntry:
    tool: Tool
    spec: ToolSpec
    availability: Availability
    source: Literal["builtin", "plugin", "dynamic"]

class ToolCatalog:
    @classmethod
    def discover(cls, probe: PrerequisiteProbe, *,
                 plugin_allowlist: Sequence[str] = (),
                 no_plugins: bool = False,
                 plugin_dirs: Sequence[Path] = (),
                 ) -> Result["ToolCatalog", CatalogError]:
        """Import builtins, then allowlisted plugins. Never imports an unlisted plugin."""

    def get(self, name: str) -> CatalogEntry | None: ...
    def names(self) -> frozenset[str]: ...
    def available(self) -> tuple[CatalogEntry, ...]: ...
    def specs(self, names: Sequence[str], *, detail: ...) -> tuple[ToolSchema, ...]: ...
    def problems(self) -> tuple[CatalogProblem, ...]: ...
```

Discovery order, each step failing loudly:

1. `import hermes.tools.builtin` — modules self-register via `@register` into a private dict
   (`tools/registry.py`). Import-time registration is what Hermes does; it is safe here because the
   registry is write-once (a duplicate name raises at import, not at call).
2. Read `plugin_dirs` (default `~/.hermes/plugins/`), for each directory read `plugin.yaml`, and
   **import only if** `name in plugin_allowlist`. Unknown plugin → `Availability(False, "not_allowlisted")`, logged at debug, never imported.
3. Entry points in group `hermes.tools`, same allowlist rule, loaded last so builtins cannot be
   shadowed.

Validation rules (each is a test, `test_catalog_rejects_*`):

| Rule | Check |
|---|---|
| V1 | `spec.name` matches `^[a-z][a-z0-9_]{2,40}$` |
| V2 | No duplicate names across builtin/plugin/entry-point sources |
| V3 | `spec.parameters` is a `BaseModel` subclass with `extra="forbid"` |
| V4 | Generated schema has `additionalProperties: false` at every object level |
| V5 | `summary` ≤ 80 chars, `description` ≤ 600 chars |
| V6 | `timeout_s` in `(0, 3600]`, `max_output_bytes` in `[1024, 4 MiB]` |
| V7 | `spec_version` equals a supported version (`SUPPORTED_SPEC_VERSIONS = {1}`) |
| V8 | A plugin declaring `requires.env` that is unset is *available=False*, not an import error |

V7 is the seam for Q2's deferred signing: when a signed registry exists, `spec_version: 2` adds
`signature` and `publisher`, and the catalog gains one more check without touching any tool.

### 7.4 Resolver, presets, baseline

```python
# tools/presets.py
class ToolPreset(StrEnum):
    MINIMAL = "minimal"
    MINIMAL_PLUS = "minimal_plus"
    CODING = "coding"
    CODING_PLUS = "coding_plus"
    FULL = "full"

PRESETS: Mapping[ToolPreset, frozenset[str]]   # names; validated against the catalog at startup
```

```python
# tools/baseline.py
BASELINE: frozenset[str] = frozenset({"read_file", "todo_list", "clarify"})
"""Cannot be removed by budget or preset. If these do not fit, the profile is invalid."""
```

```python
# tools/resolver.py
@dataclass(frozen=True, slots=True)
class Resolution:
    names: tuple[str, ...]
    dropped: tuple[str, ...]
    missing: tuple[str, ...]
    schema_tokens: int
    budget_tokens: int
    over_budget: bool

def tool_cap(context_tokens: int) -> int | None:
    """§A0.2 max tools for this window; None above the last row (unlimited)."""

class ToolsetResolver:
    """Pure function of (profile, context, preset). No I/O, no state, no clock."""

    def __init__(self, catalog: ToolCatalog, counter: TokenCounter,
                 *, schema_share: float = 0.20) -> None: ...

    def resolve(self, *, preset: ToolPreset, profile: LLMProfile,
                context_tokens: int, required: Sequence[str] = ()) -> Resolution: ...
```

Algorithm (deterministic, so it is snapshotted):

1. Start with `PRESETS[preset] ∪ BASELINE ∪ required`, filtered to available entries.
2. Measure `schema_tokens` with `counter.count_tools(specs)` and compute the §A0.2 `tool_cap`.
3. While over the schema budget **or** over the tool cap: drop the lowest-priority name. Priority is
   explicit — `full > coding_plus > coding > minimal_plus > minimal`, ties broken by name length
   descending (long schemas go first) and then by name, so set iteration order can never change the
   snapshot. Never drop a baseline name; if only baselines remain and it is still over, return
   `over_budget=True` and the loop refuses to start with a config problem.
4. Return names, dropped names, measured budget.

`test_resolver_is_pure` calls it twice with the same inputs and asserts equal output plus no I/O.
`test_resolver_budget_table` asserts the §A0.2 counts for 8k/16k/32k/128k fixtures;
`test_cap_drops_lowest_rank_and_keeps_baseline` pins the 8k cap at six tools.

### 7.5 Plugin policy

```python
# config/models.py
class PluginPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    allow: tuple[str, ...] = ()
    dirs: tuple[Path, ...] = (Path("~/.hermes/plugins"),)
    no_plugins: bool = False
    allow_entry_points: bool = False
```

Rules:

1. **Allowlist is exact-match on plugin name.** No globs, no prefixes: a typo must fail closed.
2. **No network at any point.** Discovery reads local directories only; nothing downloads,
   verifies against a remote, or resolves a dependency.
3. **`--no-plugins` wins over config**, including over `allow`, so an incident response does not
   need a config edit.
4. **A plugin is untrusted code.** It is imported in-process (no sandbox claim), so the allowlist is
   a *trust* boundary; `hermes doctor` prints the plugin paths and hashes.
5. **Signing is deferred.** `spec_version` exists; no signature requirement until a registry exists
   (Q2, §13).

Plugin manifest (`plugin.yaml`, schema frozen now so manifests do not churn):

```yaml
spec_version: 1
name: git
version: 0.1.0
entry_point: "hermes_plugin_git:tools"   # module:attribute, list[type[Tool]]
requires:
  binaries: [git]
  env: []
  platforms: [windows, linux, darwin]
description: "Git helpers layered over terminal."
```

MCP servers reuse the plugin allowlist and `--no-plugins`: an MCP server is untrusted code producing
tool calls, so it is never started unless its `name` appears in `plugins.allow`.

```python
# config/models.py
class McpServerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str                  # ^[a-z][a-z0-9_]{1,40}$; matched against plugins.allow
    command: str               # argv[0], spawned without a shell
    args: tuple[str, ...] = ()
    timeout_s: float = 30.0    # 0 < t <= 600, per JSON-RPC call
```

### 7.6 Schema generation

```python
# tools/schema.py
def to_json_schema(model: type[BaseModel], *, detail: Literal["summary", "full"]) -> dict[str, object]:
    """Pydantic -> provider-schema with three normalizations."""

def normalize(schema: dict[str, object]) -> dict[str, object]:
    """1. additionalProperties=false everywhere. 2. drop titles/descriptions deeper than 2.
       3. collapse anyOf[T, null] to T + nullable marker."""
```

`anyOf[T, null]` is the one conversion that has bitten every OpenAI-compatible provider
differently; collapsing it to a `nullable` note in the description is the portable form. A
snapshot per tool (`tests/snapshots/tools/<name>.json`) makes any schema drift a reviewable diff.

### 7.7 Context and sandbox

```python
# tools/base.py
@dataclass(frozen=True, slots=True)
class ToolContext:
    cwd: Path                      # already resolved, already validated
    sandbox: PathPolicy
    session_id: str
    turn_id: str | None
    call_id: str
    logger: Logger
    clock: Clock
    config: ToolConfig             # output caps, shell, network allowlist (config/models.py)
    state: MutableMapping[str, object] = field(default_factory=dict)   # per-session, per-tool
    clarify: ClarifyFn | None = None      # asks the surface a question; None when non-interactive
    progress: ProgressFn | None = None    # for TOOL_PROGRESS; must not block
    recall: SessionRecall | None = None   # session_search (M3)
    delegate: DelegateFn | None = None    # delegate; None is what makes depth 1 structural (M5)

    def resolve_path(self, raw: str, *, mode: Mode = "read") -> Result[Path, ToolFailure]:
        """The only sanctioned way for a tool to turn a string into a Path."""
```

```python
# tools/sandbox.py
class PathPolicy(Protocol):
    def check(self, candidate: Path, *, mode: Literal["read", "write", "exec"]) -> Result[Path, ToolFailure]: ...

class RootedPathPolicy:
    def __init__(self, root: Path, *, allow_outside_read: Sequence[Path] = (),
                 max_path_len: int = 240) -> None: ...
```

`RootedPathPolicy` handles the Windows audit findings directly: resolve → `os.path.commonpath` check
→ length check (warn 240, refuse 260 with `path_too_long`, never `OSError`) → symlink/reparse-point
check via `Path.resolve()`. `allow_outside_read` is how `read_file` can read a vendored doc outside
the project without weakening writes.

### 7.8 Tool output contract

```python
# tools/spec.py
@dataclass(frozen=True, slots=True)
class ToolOutput:
    ok: bool
    content: str                    # model-visible
    truncated: bool = False
    artifacts: tuple[str, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)   # never model-visible
    failure: ToolFailure | None = None

    @classmethod
    def success(cls, content: str, *, truncated: bool = False,
                artifacts: tuple[str, ...] = (),
                metadata: Mapping[str, str] | None = None) -> ToolOutput: ...

    @classmethod
    def failed(cls, failure: ToolFailure) -> ToolOutput: ...
```

`ToolOutput` is the value `Tool.run` returns; `ToolResult` is the `TOOL_RESULT` event payload; and
`ToolResultBlock` is the `role=tool` message block that carries the text back to the model. Three
names, three layers — they must not be conflated.

`failure` is the one field added beyond the first draft of this section. Without it, a tool that fails
for a normal reason (missing file, denied path) would have to raise, and the loop would need a
`try/except` around every `run()` to satisfy invariant E3 ("exactly one terminal event per call").
With it, `Tool.run` returns an `ok=False` output carrying a typed `ToolFailure`, and the loop's single
exit point converts that into `TOOL_FAILED` — no exception crosses the tool boundary, and the
`content` is already the rendered, model-visible explanation.

`content` is **rendered text**, not a dict. The reference project returns `str(result)` from dicts,
which produces Python reprs in the transcript and teaches the model to read Python syntax. Each
builtin owns its rendering; `read_file` prefixes line numbers, `search_files` emits `path:line:text`,
`terminal` emits stdout/stderr/exit separated by explicit markers. `test_tool_output_is_rendered`
asserts no `{'` appears in any tool's output for a fixture.

### 7.9 Registry (builtins)

```python
# tools/registry.py
_REGISTRY: dict[str, type[Tool]] = {}

def register(cls: type[Tool]) -> type[Tool]:
    """Import-time self-registration. Duplicate name raises DuplicateToolError."""

def registered() -> Mapping[str, type[Tool]]: ...   # read-only view
```

The reference project's `tools/registry.py` returns a dict from a function that awaits nothing and
is called without `await`, so registration silently no-ops (missing `return await`). Here the
registry is a module-level dict written only by a decorator, so there is no async call to forget.

---

## 8. Harness map

Two maps: the first says where every piece of the reference project goes; the second says which
verified Hermes behaviour shaped which module. "Same shape" citations point at
`docs/reference/agentic-ai-project/`.

### 8.1 Reference project → this package

| Reference file | New location | Kept | Changed |
|---|---|---|---|
| `agent/agent.py` | `agent/loop.py` | The single `while` turn loop and "yield events as you go" shape | Stop reasons, single-exit tool outcome, budget checks, no provider types |
| `agent/events.py` | `core/events.py` | Envelope with `type` + timestamp | `data: dict[str, Any]` → frozen payloads + `EventType` enum (§3.1) |
| `client/llm_client.py` | `llm/openai_chat.py` + `llm/retry.py` | Streaming tool-call assembly | Retry extracted and restricted to pre-first-chunk; model from config, not a literal |
| `client/response.py` | `llm/parse.py` | Accumulating delta chunks by index | Adds truncation detection, `INVALID_ARGUMENTS`, partial-JSON handling |
| `context/manager.py` | `context/manager.py` | Message list + system prompt assembly | Prompt tiers, cached counting, compaction seam (§10) |
| `prompts/system.py` | `context/prompt.py` (M4) | Templated system prompt | Tier ordering + byte-stability test (§A0.3) |
| `tools/base.py` | `tools/base.py` + `tools/spec.py` | ABC with `name`/`description`/`run` | Class-attr `ToolSpec`, typed args, `resolve_path`, output caps |
| `tools/registry.py` | `tools/registry.py` + `tools/catalog.py` | Decorator registration | Real `dict`, duplicate detection, availability, plugin allowlist |
| `tools/builtin/read_file.py` | `tools/builtin/read_file.py` | `read_file` name and line-numbered output | Sandbox via `ctx.resolve_path`, size cap, encoding fallback |
| `utils/paths.py` | `tools/sandbox.py` | "resolve then compare" idea | Becomes a policy object with modes, length limits, reparse-point checks |
| `utils/text.py` | `core/text.py` | Truncation helpers | Returns `(text, truncated)` instead of mutating |
| `ui/tui.py` | `surfaces/cli/surface.py` | rich-based rendering | Surface consumes typed events; no business logic in the UI; rendering stays in `surface.py` |
| `main.py` | `main.py` | Composition root | Explicit DI of every collaborator; config load returns `Result` |

### 8.2 Verified Hermes behaviour → module

Only behaviours confirmed in the public docs are listed. Anything unconfirmed is marked assumed and
has no module decision hanging on it.

| Verified behaviour | Module that implements it |
|---|---|
| Session lineage on compression (a compressed session points at its parent) | `SessionMeta.parent_session_id` in `session/store.py`, `context/compact.py` (§10.4) |
| `write_file` exists; here it is in the `coding` preset, not baseline (§6.1 row 2) | `tools/builtin/write_file.py` |
| Import-time tool self-registration | `tools/registry.py` |
| Prompt tiers `stable → context → volatile` | `context/prompt.py`, §A0.3 |
| Clarify has different outcomes per surface (buttons vs free text vs none) | `surfaces/base.py` (`ClarifyRequest`), §9.5 |
| Process receipts bounded by count/age/bytes (64 / 7 days / 200k) | `tools/builtin/process_manage.py`, `session/schema.sql` |
| 6+2 terminal backends (local, ssh, docker, …) | `tools/terminal/base.py` + backends; M5 ships 2, the rest are registry entries |
| `tool_search` / `tool_describe` / `tool_call` exist as a dynamic bridge | §6.2, `tools/catalog.py::load_dynamic()` |
| TUI exists as a first-class surface | `surfaces/cli/` (§9.4) |
| The tool count is reported inconsistently as 60+/70+/~85 | Why §6 is a numbered triage with an asserted total instead of a slogan |
| `messaging` is a real toolset | §6.4 row 19 (Plugin) |
| `cronjob_manage` exists | §6.1 row 16 (Build, M7) |
| `process_manage`, `todo_list` exist | §6.1 rows 7 and 8 |

### 8.3 Contract-over-zip decisions

Where the style contract and the reference project disagree, the contract wins. Recorded so the
divergence is intentional:

| Topic | Reference | Contract | Section |
|---|---|---|---|
| Async functions returning generators | `async def` returning a list, awaited twice | `async def` + `AsyncIterator` | §1, §3 |
| Retry ownership | Inside the stream loop | Pre-first-chunk only, separate module | §4.5 |
| Error surface | `except Exception: print(...)` | Typed exceptions + `Error` event | §4.6, §3.4 |
| Message storage | `_messages: list = []` annotation only | Per-session storage in the store | §3, `session/store.py` (M3; M1 proves the rule with `InMemorySessionStore`) |
| Model selection | Literal in two files | One config field | §4.9 |
| Path safety | `os.path.join` | `RootedPathPolicy` | §7.7 |
| Token counting | Re-encoded every turn | Cached `TokenCounter` | §4.8 |

---

## 9. Cross-harness rules and surfaces

### 9.1 The rules that hold for every surface

A surface is a **transport for events**, not a place where agent logic lives. Five rules, each with
a test in `tests/unit/test_surface_contract.py`:

| Rule | Statement |
|---|---|
| S1 | A surface receives `AgentEvent` and returns nothing from `render()`; it must not mutate session state. |
| S2 | A surface must render *every* event type or delegate to a documented default (`describe()`), never swallow one silently. |
| S3 | A surface must be able to express `clarify` and `approval`; if it cannot, it declares `capabilities.clarify = False` and the agent stops asking instead of guessing. |
| S4 | A surface must not call a tool, a transport, or a store. Its only collaborators are the loop's command methods. |
| S5 | A surface must be restartable: `start() → close() → start()` on the same instance is legal. |

S2 is enforced with a coverage test: a fixture emits one event of every `EventType`, and the test
asserts the surface produced a non-empty renderable for each (or explicitly logged "unsupported but
acknowledged").

### 9.2 `Surface` ABC

```python
# surfaces/base.py
class SurfaceCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True)
    streaming: bool = True
    clarify: bool = True
    approval: bool = True
    rich_markdown: bool = True
    max_message_chars: int = 4096
    interactive: bool = True

class InboundEvent(StrEnum):
    USER_MESSAGE = "user_message"
    APPROVE = "approve"
    APPROVE_ALWAYS = "approve_always"
    DENY = "deny"
    INTERRUPT = "interrupt"
    CLOSE = "close"

@dataclass(frozen=True, slots=True)
class Inbound:
    kind: InboundEvent
    text: str = ""
    call_id: str | None = None

class Surface(ABC):
    name: ClassVar[str]
    capabilities: ClassVar[SurfaceCapabilities]

    @abstractmethod
    async def start(self, session_id: str) -> None: ...

    @abstractmethod
    def render(self, event: AgentEvent) -> None: ...
    """Synchronous and non-blocking. Streaming surfaces append; batch surfaces buffer."""

    @abstractmethod
    def events(self) -> AsyncIterator[Inbound]: ...

    @abstractmethod
    async def request_clarify(self, request: ClarifyRequest) -> ClarifyAnswer: ...

    @abstractmethod
    async def request_approval(self, request: ApprovalRequested) -> ApprovalOutcome: ...

    @abstractmethod
    async def close(self) -> None: ...
```

`render()` is synchronous on purpose. An async renderer invites `await` inside the event loop's hot
path and produces backpressure bugs when a slow terminal blocks the model stream. Surfaces that need
async work (HTTP broadcast) buffer into a queue drained by `events()`/an internal task.

### 9.3 Wiring

```python
# main.py
async def chat(config: Config, surface: Surface, message: str) -> int:
    """Build deps, run one session, translate StopReason -> exit code."""
```

The composition root owns exactly one of each collaborator per process. Multi-session serving (M6)
uses one `AgentLoop` per session with shared transport/catalog, never a second wiring path.

### 9.4 CLI surface (M1)

```python
# surfaces/cli/surface.py
class CliSurface(Surface):
    name: ClassVar[str] = "cli"
    capabilities = SurfaceCapabilities()

    def __init__(self, console: Console, *, input_fn: Callable[[str], str] = input,
                 output_json: bool = False) -> None: ...
```

Rendering rules:

- Streaming text appends without re-rendering; markdown is applied on `TEXT_COMPLETED`, so long
  answers are not re-parsed per delta.
- Reasoning renders dim and collapsible; hidden entirely unless `--show-reasoning`.
- Tool calls render as one line `→ read_file(path=src/hermes/main.py)` at start, and one line
  `✓ 42 ms` or `✗ code: message` at the end.
- Errors render red, one line, no traceback unless `--debug`.
- `--json` emits one `AgentEvent` JSON per line on stdout and nothing else: no markup, no spinner, no
  trailing partial line. It is non-interactive by definition, so it requires `--message` and maps
  approval to `denied` and clarify to `NO_ANSWER` with reason `non_interactive` (§9.5). Diagnostics
  still go to stderr, so stdout stays machine-parsable.
- `surface.json_output: false` is the config default, and `--json` overrides it for one run. When
  either is on, `interactive` is forced off, so JSONL output can never sit behind a prompt.

`CliSurface` is the only file allowed to use `click`/`rich` for business output, and the only file
allowed to call `print`.

Every command is thin: it loads config, calls the same `discover_catalog()` / `build()` the loop uses,
and returns a code from §5.7. No command calls a model except `chat`.

| Command | Contract |
|---|---|
| `hermes chat` | one turn with `--message`, a REPL without; `--json` emits one event per line |
| `hermes doctor` | environment table; amber is informational, red fails the command |
| `hermes tools` | catalogue with approval kind; `--schema NAME` prints the exact schema the model sees |
| `hermes init` | writes `DEFAULT_CONFIG_YAML`; refuses to overwrite without `--force` |
| `hermes sessions list` | newest sessions with message and event counts |
| `hermes sessions show` | metadata plus the message transcript |
| `hermes sessions replay` | events as JSONL (default) or through the CLI renderer |

### 9.5 Clarify and approval per surface

The outcome space is fixed at four values (§5.6); a surface maps its native interaction onto them.
This is the documented Hermes behaviour that clarify resolves differently per surface, made explicit:

| Surface | clarify | approval |
|---|---|---|
| CLI (interactive) | prompt with free text, `Esc` cancels → `NO_ANSWER` | `y` / `a` / `n` → approved / approved_always / denied; timeout → denied |
| CLI (`--json`, non-interactive) | `NO_ANSWER` with reason `non_interactive` | denied |
| HTTP (M6) | 202 + pending id; answer via `POST /sessions/{id}/answers` | same, with `POST /approvals/{call_id}` |
| Gateway (M6) | reply message matched to a pending question | button/reaction, mapped to the same four |
| Replay | `NO_ANSWER` (replay never asks) | recorded outcome is replayed |

`ClarifyAnswer` carries `answered: bool`, `text: str`, `source: str`. The agent's system prompt tells
it that an unanswered clarify means "proceed with your best judgement and say so" — that sentence is
in the `stable` tier and is snapshot-tested, because it is the difference between a stuck agent and a
slightly wrong one.

### 9.6 Explicitly absent

| Absent | Reason | Door left open |
|---|---|---|
| `DesktopSurface` | Q3 = never for now | None. Not stubbed. |
| `BotMode` | Same | None. |
| `VoiceSurface` | Same | `Surface` ABC accepts a future `serve()`; no stub class. |
| Telegram/Discord/Slack classes | M6, after HTTP/WS | `surfaces/gateways/` is a documented future path, not a file. |

A future `VoiceSurface` needs no change to `agent/`: it implements the five methods and declares
`capabilities.clarify = False` if it cannot ask. That is the entire extension contract, which is why
no stub is needed.

---

## 10. Scaling test plan

Context handling is where agents fail silently, so it gets a plan with numbers instead of a
principle. Everything here is testable without a network.

### 10.1 The matrix

`tests/integration/test_scaling.py` is parameterized over four synthetic profiles that mimic real
targets:

| Profile | Window | Tool cap | Compact at | Refuse at | Tokenizer | Emulates |
|---|---|---|---|---|---|---|
| `tiny` | 8 192 | 6 | 0.70 | 0.95 | heuristic | 3B local at 8k |
| `small` | 16 384 | 10 | 0.75 | 0.95 | heuristic | 7B local at 16k |
| `medium` | 32 768 | 12 | 0.80 | 0.95 | heuristic | 13B local at 32k |
| `large` | 262 144 | all | 0.85 | 0.98 | heuristic | M1 hosted |

### 10.2 Scenarios

Each scenario is a scripted `FakeTransport` conversation with a fixed number of turns and a fixed
tool-call pattern, so the *only* variable is context size.

| # | Scenario | Asserts |
|---|---|---|
| S1 | 1 turn, no tools | request contains system prompt ≤ tier budget; no tool schemas when preset is `minimal` and schema share would exceed 20% |
| S2 | 3 turns, 1 tool each | tool schema count ≤ cap; result blocks present exactly once per call |
| S3 | 10 turns, growing outputs | prompt estimate stays under `compact_at` without compaction |
| S4 | 30 turns with 5 KB tool outputs | compaction fires exactly once; `CONTEXT_COMPACTED` has a `child_session_id` |
| S5 | tool output larger than remaining budget | output truncated **before** the next request, `truncated=True`, prompt fits |
| S6 | 60 turns | `max_iterations` stops the session with `TOOL_BUDGET`, not a crash |
| S7 | reasoning-heavy model | reasoning deltas never counted into prompt estimate |
| S8 | text-mode tool calling at 8k | fence parsed, one call per turn, no schema in request |

### 10.3 Assertions (exact, not approximate)

```python
# tests/integration/test_scaling.py
async def test_schema_budget_respected(profile: str) -> None: ...
async def test_prompt_tier_budgets(profile: str) -> None: ...
async def test_compaction_preserves_tool_pairing(profile: str) -> None: ...
async def test_truncation_precedes_overflow(profile: str) -> None: ...
async def test_no_unpaired_tool_messages(profile: str) -> None: ...
async def test_estimate_error_within_margin(profile: str) -> None: ...
```

`test_no_unpaired_tool_messages` is the important one. Invariant: for every `role=tool` message there
is a preceding assistant `ToolCallBlock` with the same `call_id`, and vice versa. Compaction and
truncation must never split a pair. The reference project cannot express this check because it
stores `content` and `tool_calls` as separate nullable fields with no link.

### 10.4 Compaction strategy (M4, specified now)

```python
# context/compact.py
class CompactionStrategy(ABC):
    @abstractmethod
    async def plan(
        self,
        history: Sequence[IndexedMessage],
        *,
        budget: int,
        counter: TokenCounter,
    ) -> CompactionPlan | None: ...

class ForkChildStrategy(CompactionStrategy):
    """Summarize the oldest N messages into a child session; parent keeps a pointer."""
    keep_recent_turns: int = 6
    summary_max_tokens: int = 800
```

Why fork instead of mutate: the DB stays append-only, the summary is itself a session that can be
inspected, and `parent_session_id` gives the lineage the docs describe. Mutation-in-place (the
reference approach) loses the ability to answer "what did the model actually see?".

Sequence: choose oldest turns that are *whole* (assistant + its tool results together) → summarize →
write the removed messages to the child session → append a single `role=system` summary message →
re-append the kept tail → move the compaction marker past the originals → emit `CONTEXT_COMPACTED`.
The store is append-only, so "prepend" is implemented as append-summary-then-kept-copies; the
marker is what makes the working set `[summary, *kept]`. If the preferred tail does not fit the
budget, keep fewer whole turns; never split, and never keep zero turns. If the pair cannot be split
cleanly, keep the whole turn and compact fewer turns.

### 10.5 Prompt budget assertions

`tests/snapshots/prompts/{profile}.json` stores the rendered tiers with their token estimates.
`test_prompt_snapshot` fails on any byte change to `stable`, and on any change to `context` that is
not a date rollover. Budget overruns fail with the measured number and the tier name:

```
stable tier 1187 tokens > budget 1200 ... FAIL (limit 1200, measured 1243)
```

### 10.6 Performance ceilings (documented, loosely enforced)

| Metric | `tiny` | `small` | `large` |
|---|---|---|---|
| Context build (no compaction) | < 15 ms | < 20 ms | < 60 ms |
| Token estimate for 100 messages | < 5 ms (cached) | < 5 ms | < 5 ms |
| Resolver (per session) | < 2 ms | < 2 ms | < 2 ms |

Measured with `pytest --durations`, not asserted in CI (a shared runner makes wall-clock assertions
flaky). They exist so a regression is visible in the test report.

---

## 11. Test strategy

### 11.1 Levels and markers

| Level | Directory | Network | Clock | Typical runtime |
|---|---|---|---|---|
| Unit | `tests/unit/` | forbidden | `FakeClock` | < 50 ms each |
| Integration | `tests/integration/` | forbidden | `FakeClock` | < 2 s each |
| E2E (scripted) | `tests/e2e/` | forbidden | `FakeClock` | < 10 s |
| Live | `tests/e2e/test_live_*.py` | required | real | manual / nightly |

Markers, registered in `pyproject.toml`:

| Marker | Meaning | CI |
|---|---|---|
| `live` | hits a real provider; needs a key | excluded |
| `slow` | > 5 s or spawns many processes | excluded by default |
| `windows` | Windows-only behaviour | run only on Windows |
| `flaky` | known timing tolerance; a quarantine label only — no automatic rerun (no `pytest-rerunfailures` dependency) | included, investigated |

Default invocation: `pytest -m "not live and not slow"`. CI runs that, plus `ruff check` and
`mypy src`. A `live` failure never blocks a merge; it blocks a release.

`slow` is where the process-level checks live. `tests/e2e/test_serve_uvicorn.py` starts the CLI as a
child process, binds a loopback port, and drives REST plus a real WebSocket — the uvicorn lifespan,
socket, and transport that `TestClient` bypasses. It uses real time and loopback sockets, hence the
marker. The Docker `execute_code` boundary is likewise `slow`; it runs where a Linux Docker engine
exists and is required (not skipped) on Linux CI.

### 11.2 Fixtures

```python
# tests/conftest.py
@pytest.fixture
def clock() -> FakeClock: ...
@pytest.fixture
def workspace(tmp_path: Path) -> Path: ...          # rooted sandbox with a few fixture files
@pytest.fixture
def catalog() -> ToolCatalog: ...                   # builtins only, no plugins
@pytest.fixture
def sessions() -> SessionStore: ...                 # in-memory SQLite
@pytest.fixture
def transport() -> FakeTransport: ...
@pytest.fixture
def loop(...) -> AgentLoop: ...                     # fully wired, zero network
```

No fixture reads `config.yaml` from the repo root. Tests construct `Config(...)` explicitly, so a
local edit cannot change test behaviour. `test_config_defaults` asserts the shipped
`defaults.DEFAULT_CONFIG_YAML` parses and matches `Config()` field for field.

### 11.3 `FakeTransport`

```python
# llm/fake.py
class FakeTransport(Transport):
    name: ClassVar[str] = "fake"
    capabilities = TransportCapabilities(native_tools=True, parallel_tool_calls=False,
                                         streaming=True, json_mode=False, reasoning=False,
                                         prompt_cache="none", max_context=1_000_000,
                                         max_output=8192, tokenizer="heuristic")

    def __init__(self, script: Sequence[TurnScript]) -> None: ...
    def requests(self) -> tuple[ChatRequest, ...]: ...   # for assertions


@dataclass(frozen=True, slots=True)
class TurnScript:
    text: str = ""
    reasoning: str = ""
    tool_calls: tuple[ScriptedCall, ...] = ()
    finish_reason: FinishReason = FinishReason.STOP
    error: TransportError | None = None
    usage: UsageStats | None = None
    chunk_size: int = 8                                  # exercises delta accumulation
    delay_s: float = 0.0                                 # via FakeClock, never real sleep
```

Capabilities: scripted error before first chunk (`error` + `error_before_tokens=True`) to test
retry; malformed JSON arguments to test `INVALID_ARGUMENTS`; a call to an unknown tool; a `length`
finish with a half-written call. These are the seven failure modes from the reference project,
encoded as scripts.

### 11.4 Snapshots

| Snapshot | Path | Fails when |
|---|---|---|
| Event sequence | `tests/snapshots/events/<scenario>.jsonl` | any event type, order, or payload field changes |
| Prompt tiers | `tests/snapshots/prompts/<profile>.json` | `stable` bytes change; `context` changes without a date rollover |
| Tool schemas | `tests/snapshots/tools/<name>.json` | any schema drift |
| Shell invocation | `tests/snapshots/shell_invocation.json` | argv shape or wrapper invariants change |

Update policy: `pytest --snapshot-update` rewrites, and the diff must be reviewed in the PR. The
shell snapshot exists specifically so that changing `powershell.exe -File` to `-Command` is a
visible, reviewable diff rather than a subtle quoting bug.

### 11.5 Windows terminal acceptance (16 cases)

`tests/integration/test_windows_terminal.py`, marked `windows`. These run inside M1 because the
terminal *backend* lands in M1 even though the terminal *tool* lands in M2.

| # | Case | Expected |
|---|---|---|
| 1 | `Write-Output hello` | stdout `hello`, exit 0 |
| 2 | `exit 3` | exit 3, no exception |
| 3 | `cmd /c exit 5` | exit 5 (proves `$LASTEXITCODE` propagation) |
| 4 | `Write-Output "héllo ✓"` | decoded UTF-8, no `UnicodeDecodeError` |
| 5 | `Write-Output "a b"` + spaced cwd | exact output, no arg splitting |
| 6 | `Get-Location` in a unicode + spaced temp dir | path equals `cwd` |
| 7 | `Start-Sleep 10`, `timeout_s=1` | `timed_out=True` within +1 s, no orphan child |
| 8 | background `Start-Sleep 3; Write-Output done` | session id; `poll`→`wait`→`log`→`kill` |
| 9 | 1 MB output | `truncated=True`, full text persisted |
| 10 | `..\..\Windows\win.ini` | refused by `RootedPathPolicy` before spawn |
| 11 | ANSI-coloured output | escapes stripped |
| 12 | `rg` present vs absent | tool available / Python fallback returns identical hits |
| 13 | 250-char path vs 262-char path | allowed + warning; readable `path_too_long` |
| 14 | CRLF file read → patch | EOL preserved, minimal diff |
| 15 | `$PROFILE` writing a banner | no banner (proves `-NoProfile`) |
| 16 | 100 sequential runs | no `hermes-*.ps1` left in temp |

Cases 7 and 16 are the flaky ones: both carry the `flaky` quarantine marker with a documented
tolerance (case 7: `+1.0 s`; case 16: allow zero files matching `hermes-*.ps1` in the temp root after
each run). The marker is a label, not a retry: `pytest-rerunfailures` is deliberately not a
dependency, so a failure here is investigated rather than masked.
Case 14 is written in M1 and asserted in M2 when `apply_patch` exists.

`hermes doctor` is the manual counterpart: shell path + version, `rg` path + version, code page,
long-path setting, docker/ssh presence, DB writability, active tokenizer, selected preset, plugin
paths. Output is a table with a green/amber/red status and a copy-pasteable fix line.

### 11.6 Determinism rules

1. No `time.sleep`; waiting is `FakeClock.advance()`.
2. No `datetime.now()` outside `Clock`; a grep test enforces it.
3. No `random` without a seeded instance.
4. No network outside `live`; a `socket` guard fixture raises on connect.
5. No test depends on another's order; `pytest-randomly` is deliberately *not* used (it hides
   ordering bugs during development and costs more than it finds), but tests must not share state.

---

## 12. Roadmap

Seven milestones, each ending in a demo that a human can watch. No milestone ships half a feature:
if a tool is in a preset, its spec, tests, and approval rule exist.

### M1 — Foundation (the walking skeleton)

**Build:** `core/*`, `config/*`, `llm/{types,transport,openai_chat,openrouter,fake,retry,errors,parse,limits,tokens}`, `agent/{loop,turn_state,stop,approval}`, `tools/{spec,base,catalog,resolver,presets,baseline,sandbox,registry}`, 3 builtins (`read_file`, `todo_list`, `clarify`), `surfaces/base.py`, `surfaces/cli/*`, `main.py`, `tools/terminal/{base,local}.py`.

**Ships:** 3 tools, 1 surface, 1 live smoke test, 1 terminal backend (not yet exposed as a tool).

**Done when:**

1. `hermes chat "hi"` streams from `cohere/north-mini-code:free`; the model name exists only in `config.yaml`.
2. `pytest -m live` passes once: the model asks for `read_file` when told to read `README.md`, and a `TOOL_CALL_READY` with `name == "read_file"` and parseable arguments appears.
3. All 16 Windows terminal cases pass on PowerShell 5.1; `rg` detected; no temp-file or child-process leaks after 100 runs.
4. `parallel_tool_calls=false`, `max_iterations=30`, `HeuristicCounter` selected from `tokenizer: cohere`.
5. Ctrl+C → exit 130; missing key → one red line, exit 1, no traceback.
6. `ruff` and `mypy src` clean; `tests/snapshots/prompts/{profile}.json` shows no clock in
   `stable`/`context`.
7. `hermes doctor` prints a green Windows block.

**Risks:** PowerShell quoting (mitigated by `-File` + BOM), free-tier rate limits (mitigated by R4),
`pydantic` schema quirks for tool args (mitigated by the schema snapshot).

### M2 — Editing and execution (the agent becomes useful)

**Build:** `write_file`, `apply_patch`, `list_dir`, `search_files` (+ `PythonSearchBackend`), `terminal` tool, `process_manage`, `session/sqlite.py` (sessions, messages, events, bounded process receipts), approval rules for destructive tools.

**Done when:** given "make the failing test pass", the agent reads, edits, runs `pytest`, and reaches
green in ≤ 12 iterations on Windows, with one approval prompt for the first destructive action and
none thereafter in the session.

**Risks:** patch application on CRLF (case 14), `rg` absence, orphan processes (case 7).

### M3 — Memory and sessions

**Build:** `session/sqlite.py` (FTS5 indexes over the M2 events and messages), `memory/{store,sqlite,render}.py`, `memory` (read/write/list), `session_search`, `hermes sessions list|show|replay`.

**Ships:** two tools (`memory`, `session_search`), one projection writer (`memory/render.py`), one
read-side CLI group, and `core/recall.py` — the protocol that lets `tools/` query sessions without
importing `session/`.

**Decisions made while building it:**

1. **The database is the only store.** `MEMORY.md` / `USER.md` / `SOUL.md` are rendered from
   `memory_entries` after every successful write and carry a generated-file header. Nothing reads
   them back, so an edit to the markdown is overwritten by the next write rather than silently
   diverging (§0.5).
2. **`memory` is one tool with `action: read | write | list`.** A read-only profile is an approval
   policy (`ApprovalKind.DESTRUCTIVE` on the tool), not a second tool (§6.1 row 10).
3. **`session_search` indexes a projection, not the event JSON.** `core/recall.py` decides which
   payloads carry a durable fact (`TEXT_COMPLETED`, `TOOL_RESULT`, `TOOL_FAILED`, `ERROR`) and
   extracts the text; deltas are skipped because `TEXT_COMPLETED` already holds the whole message.
4. **FTS5 is optional at runtime.** `session/search.sql` is executed separately from `schema.sql`;
   a Python build without FTS5 sets `_fts = False` and `search()` falls back to a `LIKE` query over
   `search_fallback`, which the base schema always creates. The tool never learns which answered.
5. **A miss is a success.** `session_search` returns `0 match(es)` with zero hits; `not_found` would
   invite the model to retry the same query.
6. **`memory/` opens its own connection** to `session.db_path` (WAL) instead of borrowing the session
   store's, because the layer table forbids `memory/ → session/`.
7. **`hermes sessions replay` defaults to `--format json`**, one `event.to_json()` per line, so its
   output is byte-comparable with an event snapshot; `--format text` goes through `CliSurface`'s
   renderer instead.

**Done when:** restart preserves a session; `MEMORY.md` regenerates byte-identically from the DB;
`session_search` finds a fact stated five sessions ago; replay of a recorded session matches its
event snapshot.

**Acceptance:** `tests/integration/test_m3_acceptance.py` states all four claims against the real
composition root and the real SQLite store; only the model is scripted.

### M4 — Context, compaction, web

**Build:** `context/prompt.py` (tiers), `context/compact.py` (`ForkChildStrategy`), `web_fetch`,
`web_search`, parallel tool calls behind the concurrency-safety rule, `HFTokenizerCounter` optional
extra.

**Ships:** two network tools (`web_fetch`, `web_search`), the compaction strategy plus its loop
integration, tier-aware tool resolution, `WebConfig`, and the `tokenizer: hf` counter.

**Decisions made while building it:**

1. **`web_fetch` uses the stdlib, not an HTTP client.** `urllib.request` inside
   `asyncio.to_thread`, GET only, no redirect to a different scheme, `WebConfig.fetch_timeout_s`
   and `max_fetch_bytes` enforced. Any HTTP status is a *successful* fetch (the body is the
   answer); only transport failure is a tool failure. That keeps a 404 explaining itself instead of
   becoming an opaque error the model retries.
2. **HTML becomes text with `html.parser`.** No JS, no readability heuristic, no third-party parser:
   `script`/`style` are dropped, block elements become newlines, entities are resolved. Good enough
   for docs pages, and it cannot execute anything.
3. **`web_search` is provider-configurable and tier-gated.** `tools.web.search_provider: none`
   answers `unavailable`; `duckduckgo` scrapes the HTML endpoint from `search_endpoint`. A
   `tier: local` profile never receives the schema (`LOCAL_TIER_TOOLS`), because search presumes
   network access that local-only deployments do not have. `web_fetch` is not gated.
4. **A compaction unit is an assistant step plus its tool results, not a user turn.** The reference
   split only at user messages, so a long tool loop had no whole unit to remove. `_split_turns`
   breaks at both user and assistant-start messages (the assistant message and the `tool` results
   that follow it are one unit), which is exactly what keeps tool-call pairing intact (§10.4).
5. **Compaction is append-only and repeatable.** The summary is appended, the kept messages are
   re-appended, then the marker moves past the originals. A session may therefore compact more than
   once; `ContextOverflow(action="compact")` is emitted only when a turn needed compaction and none
   happened, which is the signal that something is wrong rather than the normal path.
6. **System messages are a removable prefix; the newest user message is never summarized.** Kept
   tail shrinks to fit the budget, down to zero recent steps, before the plan gives up.
7. **`HFTokenizerCounter` is opt-in and offline.** `tokenizer: hf` requires `hf_model` and loads
   with `local_files_only=True`; `transformers>=4.40,<5` lives in the optional `hf` extra. The
   heuristic counter remains the default, so no install grows by default.
8. **Parallel calls are opt-in by declaration.** `_parallel_eligible` requires every call in the
   batch to be `concurrency_safe`; results are emitted in request order regardless of completion
   order, so the transcript is deterministic. `web_fetch` qualifies; `terminal` does not.

**Done when:** the §10 matrix passes; a 60-turn session compacts once and finishes; no unpaired tool
messages in any snapshot; prompt tier budgets hold at 8k.

**Acceptance:** `tests/integration/test_m4_acceptance.py` drives a 60-turn tool loop at an 8k window
through the real loop and asserts that compaction fired, the session finished, and every tool call
kept its result; `tests/integration/test_scaling.py` covers the §10 matrix; `test_live_web.py`
(`-m live`) makes one real fetch of `https://example.com/`.

### M5 — Delegation, skills, remote terminals

**Build:** `delegate` (depth 1), `skill`, `ssh.py` backend, `docker.py` backend behind capability
probe, `tools/terminal` backend selection from config.

**Ships:** one delegation type module (`core/delegation.py`) plus the `delegate` tool, the `skill`
tool with a directory convention, a shared remote-backend implementation, and one backend factory
used by both `terminal` and `process_manage`.

**Decisions made while building it:**

1. **Delegation is a callback, not an import.** `tools/` may not import `agent/`, so
   `core/delegation.py` declares `DelegationRequest`, `DelegationOutcome` and `DelegateFn`;
   `ToolContext.delegate` carries the function and `main.py` supplies it. This is the same shape as
   `clarify` and `recall`.
2. **Depth 1 is structural, not a flag.** The child loop is constructed with `delegate=None`, so a
   delegate has no `delegate` tool to call. That is Q5's recommendation enforced by construction
   rather than by a counter someone can forget to decrement.
3. **A delegate is read-only.** The child loop always resolves the `readonly` preset regardless of
   the parent's preset, and its approval policy is `deny`; a destructive call is never presented
   because the tool is not in the child's schema. `clarify` has no handler, so the child returns the
   documented unanswered outcome instead of blocking the parent.
4. **The child is a real session.** It is recorded with `parent_session_id`, so
   `hermes sessions list` shows `parent: ...` and `replay` works on the child. The parent's tool
   result carries the child's id, which is what makes "what did the delegate actually see?"
   answerable.
5. **The child gets its own iteration cap, not a shared token budget.** `max_iterations` is an
   argument (default 12, max 30) and the child's `Budget` uses it. Q5 names the missing global
   budget; depth 1 is what keeps that gap bounded.
6. **The summary is the child's last completed assistant text**, capped at 4 000 characters. If the
   child stops for a non-success reason, the tool returns a failure naming the stop reason instead of
   pretending a partial exploration is an answer.
7. **A skill is project content, not an install.** `skills/<name>/SKILL.md`, optional YAML
   frontmatter with `description`; `list` renders `name — description`, `load` returns the body with
   frontmatter stripped. A malformed frontmatter is a normal failure naming the file, and a missing
   skill failure lists what exists.
8. **`skill` is never approval-gated because it only reads.** The sandbox still checks the path, so
   a `skills.dir` that escapes the project is refused like any other read.
9. **Backend selection is one factory.** `tools/terminal/factory.py` builds the configured backend;
   `terminal` and `process_manage` both call it, so they cannot disagree about which host a command
   runs on. `TerminalConfig` refuses `ssh` without `ssh_target` and `docker` without `docker_image`
   at load time.
10. **SSH and Docker share `RemoteTerminalBackend`; local keeps its own wrapper.** The local backend's
    argv, BOM, `$LASTEXITCODE` and `taskkill /T` are pinned by the 16-case matrix; remote backends
    share one process lifecycle instead. SSH runs with `BatchMode=yes`, an explicit port, and a
    `cd <absolute remote cwd> && <command>` prefix, and its background sessions are local `ssh`
    processes whose kill closes the channel. Docker runs `--rm -i --network none` with the host cwd
    mounted at `/workspace`.
11. **An absent binary is `unavailable`, not a crash.** With Docker missing (this machine), the
    `terminal` tool reports `docker not found` and `process_manage` reports the same reason; the
    tests skip rather than fail.
12. **Availability is a default-backend probe; the factory is authoritative.** The catalog is built
    before a tool can see config, so `Tool.availability` can only answer "is the platform shell
    present?". A configured `ssh`/`docker` client that is missing is therefore reported at run time
    by the factory (one shared failure for both tools), and `hermes doctor` asks the factory's
    question instead of the shell question so the two cannot disagree.
13. **The resolved tool set is enforced at execution time, not only in the schema.** `AgentLoop`
    refuses a catalogued-but-not-enabled call with `UNAVAILABLE` ("… is not enabled for this preset"),
    skips approval for it, and never batches it in parallel. Without that gate, "the child cannot
    write" would be a statement about a schema the model could simply ignore.

**Done when:** a delegate explores a repo read-only and returns a summary within its own iteration
cap; the SSH backend passes the backend-contract cases (exit code, non-zero exit, timeout,
background session, truncation, cwd) against a localhost target — the §11.5 wrapper cases stay
local-only because they are about `.ps1`, `$LASTEXITCODE` and `taskkill`; Docker tests skip cleanly
when Docker is absent.

**Acceptance:** `tests/integration/test_m5_acceptance.py` drives a scripted parent whose `delegate`
call must fail to write and must return a summary; `tests/integration/test_ssh_terminal.py` runs the
matrix against `localhost` when an SSH daemon is reachable and skips otherwise;
`tests/unit/test_terminal_factory.py` pins the ssh and docker argv with a fake `which`, and
`tests/unit/test_remote_backend.py` exercises the shared lifecycle without either daemon.

### M6 — Surfaces and plugins

**Build:** `ApiServerSurface` (HTTP + WS), `TelegramGateway`, `DiscordGateway`, `SlackGateway` (in
that order), `extensions/{loader,manifest}.py`, `PluginPolicy` wiring, MCP dynamic bridge.

**Ships:** the §9.2 surface contract with a second implementation behind it, one harness that both
the CLI and the server build from, three gateways over a client protocol so their translation is
testable without a network, a manifest-driven plugin loader, and the three dynamic MCP tools.

**Decisions made while building it:**

1. **The surface ABC grows to §9.2 instead of growing a parallel HTTP type.** M1 shipped `render`,
   `approve` and `ask`; M6 adds `capabilities`, `start`, `events`, `request_clarify`,
   `request_approval` and `close`. `approve`/`ask` remain as thin adapters, so the loop's
   `ApprovalHandler`/`ClarifyHandler` signatures and the `clarify` tool do not change.
2. **Rendering stays synchronous; HTTP buffers.** `ApiServerSurface.render` serializes and appends
   to bounded per-connection queues with `put_nowait`. A slow client cannot block the model stream.
   The durable `EventLog` remains the replay source, so a queue overflow costs live frames, never
   the session's record. A connection that overflows is closed with code 1013 rather than silently
   dropping an arbitrary middle frame.
3. **One harness, one loop per session.** `build` becomes a thin wrapper over `build_harness` +
   `Harness.new_runtime(surface, session_id)`. The transport, catalog, resolver, stores and sandbox
   are opened once; `AgentLoop` is per session because clarify/approval routing and
   `approved_always` are loop state. The CLI and `hermes serve` call the same two functions, so
   there is no second wiring path (Rule 7, §9.3).
4. **`hermes serve` is localhost-only and unauthenticated by default.** It binds `127.0.0.1:8765`;
   a non-loopback bind requires `--host` and is the operator's trust decision, the same kind as the
   plugin allowlist. There is no CORS and no cookie auth: the process is the boundary.
5. **Clarify is a surface frame, not a new `AgentEvent`.** A clarify is a tool call in progress, not
   a fact about the session; adding a request/response pair to the event stream would force the CLI
   to render a question it already asks synchronously. HTTP therefore sends
   `{"frame": "clarify", "id": ..., "question": ..., "options": [...]}` on the WS and accepts
   `POST /sessions/{id}/answers`. If the session closes or the client disconnects, the pending
   question resolves to `NO_ANSWER` with source `http`, which is the documented outcome for a
   surface that could ask but did not receive an answer.
6. **Approvals reuse the event they already have.** `ApprovalRequested` is in the event stream, so
   the client answers `POST /sessions/{id}/approvals/{call_id}` with one of the four outcomes. A
   disconnected client is a denial, never a default yes. The loop yields `ApprovalRequested`
   *before* it awaits the approval handler; a push surface learns a question is pending only from
   that event, so awaiting first would deadlock the surface that has to answer. `_approve` is an
   async generator for that reason, and `ToolDenied` is the signal that the call was refused.
7. **Gateways are adapters over a `GatewayClient` protocol.** Telegram, Discord and Slack each
   translate their native update into `Inbound` and their `send` into the client's call; the
   gateway itself never imports a vendor SDK. Clients use pinned stdlib HTTP (`urllib` in a worker
   thread) and polling, so a gateway is one process with no webhook listener and no new dependency.
   The round-trip test drives a fake client, not the network.
8. **A gateway answers a clarify from the next message in the same channel.** The pending question
   carries the channel and its id; the next user message is the answer, and an explicit `/skip`
   resolves it unanswered. An approval becomes a reply with `y`, `a` or `n`, mapped onto the four
   outcomes; an unrelated message while an approval is pending re-prompts once.
9. **Plugin trust is exactly Q2.** `plugins.allow` is an exact-match allowlist of manifest names;
   `plugins.dirs` is scanned for `plugin.yaml`; `--no-plugins` wins over both. A plugin's tools are
   imported in-process and enter the catalog with `source="plugin"`. A manifest error or import
   error is a catalog problem shown by `doctor`, never a crash, and a plugin tool cannot shadow a
   builtin name.
10. **`doctor` prints plugin paths and spec fingerprints.** That is the honest form of "untrusted
    code": the operator can see exactly which file was loaded and compare it to what they reviewed.
11. **MCP is three tools, not N tools.** `tool_search`, `tool_describe` and `tool_call` proxy one
    stdio JSON-RPC server set configured under `mcp.servers`. Dynamic tools never enter the
    request's `tools` field (§6.2); they exist only behind `tool_call`. The same allowlist and
    `--no-plugins` gate applies to a server, because a server is untrusted code producing tool
    calls. With no servers configured, the three tools report `unavailable` and say so. `tool_search`
    and `tool_describe` are read-only (`never`); `tool_call` is `destructive`, because it runs an
    external server's code on the model's behalf.

**Done when:** the same session is driveable from CLI and HTTP with identical event sequences;
a gateway round-trip answers a clarify; an allowlisted plugin's tool appears and an unlisted one
does not; `--no-plugins` removes both; and an MCP server's tool is discoverable and callable without
appearing in the request schema.

**Acceptance:** `tests/integration/test_m6_acceptance.py` records one scripted session through the
CLI surface and through the HTTP surface and compares the event sequences; it drives a fake gateway
client through a `clarify` call and asserts the answer reached the model; and it loads a temporary
plugin directory where one manifest is allowlisted and one is not, then repeats with
`--no-plugins`. `tests/unit/test_http_surface.py` covers the REST/WS protocol and disconnect
outcomes, `tests/unit/test_gateways.py` the three translations, `tests/unit/test_plugin_loader.py`
the manifest and allowlist rules, and `tests/unit/test_mcp_bridge.py` the JSON-RPC proxy against a
scripted server.

### M7 — Code execution and scheduling

**Build:** `execute_code` behind `SubprocessPolicy`/`DockerPolicy` (no network, read-only root,
tmpfs workdir), `cronjob_manage` + a single-process scheduler.

**Decisions made while building `execute_code`:**

1. **The policy is the plugin point, not the tool.** `tools/code/policy.py` defines
   `CodePolicy.run(CodeRequest) -> CodeResult`; the tool resolves `cwd`, builds the policy lazily
   into `ToolContext.state`, and renders the result. `AgentLoop.close()` closes any policy it finds
   there, so a session cannot leak a Docker client or a temp tree.
2. **Docker is the default and the only real boundary.** `DockerPolicy` runs
   `docker run --rm --network none --read-only --tmpfs /tmp …` with the program mounted read-only at
   `/code` and the requested project subtree read-only at `/workspace`; `/tmp` is the writable
   workdir. The image defaults to `python:3.12-slim` under `tools.code.docker_image`.
3. **`subprocess` is an explicit opt-in, never a fallback.** It runs
   `python -I -B guard.py main.py <root> <allowed>`; the audit hook refuses opens outside the root
   (except read-only stdlib/venv paths), socket events, process spawns, and native-extension loads.
   Native code can bypass an audit hook, so the config comment and `hermes doctor` both say it is
   defence in depth, not a sandbox.
4. **A non-zero exit and a timeout are normal results.** They are `ToolOutput.success`, exactly as
   with `terminal`; the model needs the traceback, the exit code, and `timed_out: true`.
5. **`execute_code` ships in `coding_plus` and `full`, not the smaller presets.** Q6 closed once the
   traversal matrix went green on both platforms; because the tool needs Docker or an explicit
   subprocess opt-in, it stays out of the default `coding` preset. Operators can still name it
   explicitly.
6. **A missing Docker client is an `unavailable` failure naming the binary.** `build_code_policy`
   returns `Result`; it never silently degrades from Docker to subprocess.

**Decisions made while building `cronjob_manage` and the scheduler:**

7. **The tool writes a record; it never sleeps.** `cronjob_manage` supports `create`, `list`,
   `delete`, `pause`, `resume`, and `receipts`. Schedules are `every:<n><s|m|h|d>` or five-field
   cron (`*`, lists, ranges, `/step`; Sunday is 0 or 7) with the usual `@hourly`/`@daily` aliases.
   A bad expression is an `invalid_arguments` failure, so the model gets a correction it can act on.
8. **Jobs and receipts are durable and session-scoped.** `cron_jobs` and `cron_receipts` live in the
   session database; `list` shows only the creating session's jobs and another session's id answers
   `not_found`, never leaking the name. Deleting a job deletes its receipts, and receipts are pruned
   to 64 per job.
9. **The scheduler records the receipt before it fires.** `agent/scheduler.py` is one process-wide
   loop; a tick writes the receipt, calls the fire callback, records the outcome, then advances
   `next_run_at`. A crash therefore leaves a receipt with no `finished_at` — the difference between
   "never started" and "started and died" is on disk, not inferred.
10. **A fire error is data, not a stopped scheduler.** The error is stored on the receipt, the
    schedule still advances, and the next job runs. A malformed stored schedule disables the job
    rather than re-firing it forever.
11. **`hermes serve` owns the scheduler.** The CLI run does not start a background loop; `serve`
    creates the `Scheduler` task and cancels it with the hub on shutdown. A fired job runs its
    prompt in a fresh child session parented to the creating session, with `NullSurface`, so an
    approval request while nobody is watching is denied rather than auto-approved.
12. **`cronjob_manage` ships in `coding_plus` and `full`, not the smaller presets.** Creating a
    schedule is useful to a coding agent; it is not baseline, and the scheduler only exists under
    `serve`. `execute_code` ships with the same two presets (decision 5); the smaller presets stay
    without it.

**Done when:** `execute_code` cannot read outside its root (tested with a traversal matrix) and
cannot reach the network (tested with a socket guard); a cron job fires once and records a receipt.

**Acceptance:** `tests/unit/test_execute_code.py` pins the spec, the adapter's normal-result
handling, the factory's `Result` outcomes, the Docker argv flags, and a real subprocess traversal
matrix (absolute and `..` reads, an outside write, a socket lookup, and a process spawn) plus the
timeout kill. Docker-backed execution tests skip locally, where Docker is absent, and skip on Windows
(Windows containers reject the Linux flags); Linux CI requires a real daemon, so a green run proves
the boundary executed.
`tests/unit/test_cron.py` covers the schedule grammar (intervals, steps, ranges, Sunday 7, aliases,
and eight rejected forms), the SQLite round-trip and cascade delete, a due job firing exactly once
with a receipt and advanced deadline, a fire error recorded while the schedule advances, and every
tool action including cross-session `not_found`. `tests/integration/test_m7_acceptance.py` drives
the same claim through the composition root: `cronjob_manage` creates a job, `Scheduler.tick` calls
the real `fire_cron_job`, and the resulting child session is parented to its creator, contains the
prompt, and has a finished receipt whose second tick does nothing.

### 12.1 Not in any milestone

Desktop, bot mode, voice, plugin signing, hosted multi-tenant, model training. If one of these
appears in a PR, the correct response is to point at §0.3 rather than to review the code.

---

## 13. Open questions

### Q1 — Which local model, at what context? *(open)*

Everything in §A0 is a default, not a commitment. The decision is needed before M4's compaction
tuning, not before M1.

| Option | Window | Notes |
|---|---|---|
| Qwen2.5-Coder-7B-Instruct (GGUF, Q4) | 32k | Best tool-following at 7B in my experience; needs 8–10 GB. |
| Llama-3.2-3B-Instruct | 8k | Runs anywhere; `minimal` preset only; likely too weak for multi-step edits. |
| Qwen2.5-Coder-14B (Q4) | 32k | Better, ~16 GB; still `coding` preset. |
| Hosted-only | 256k | M1's status quo; defers the question again. |

**Decision rule:** pick the largest model whose 4-bit weights fit in half of available VRAM/RAM with
a 16k window, then run the §10 matrix against its real tokenizer. Do not tune prompts before this.
**Recommendation:** Qwen2.5-Coder-7B at 16k for the first local pass, because 16k is the smallest
window where the `coding` preset (12 tools) fits with room for a file.

### Q2 — Plugin trust *(closed)*

Local allowlist in config (`plugins.allow`), `--no-plugins` override, no network installs, no
signing until a registry exists. `ToolSpec.spec_version` reserved for the signed-manifest case.
Rationale: a signature without a publisher registry authenticates nothing; an allowlist is honest
about being a trust decision made by the operator.

### Q3 — Desktop, bot mode, voice *(closed)*

Never, for now. No stub classes. The `Surface` ABC is the only extension point reserved for voice.
Rationale: those are product surfaces with product constraints (permissions, latency, wake words);
building them into the core would make the loop harder to test without making it more capable.

### Q4 — Parallel tool calls: when? *(open, low risk)*

Specified (§5.5) but off. Turn on after M4 when `FakeTransport` can express two concurrent calls.
Trigger: measured latency win > 20% on a 5-tool turn, or a provider that batches reliably.
Recommendation: leave off for local models; small models rarely emit well-formed parallel calls.

### Q5 — Delegation depth *(open, low risk)*

M5 ships depth 1 (a delegate cannot delegate). Raising it needs a global token budget shared by the
parent and all children, otherwise a delegate storm is unbounded spend. Recommendation: depth 1
until a shared budget exists.

### Q6 — `execute_code` backend *(closed)*

Subprocess-with-restrictions vs Docker vs a WASM runtime. Resolved: Docker is the default backend and
subprocess is an explicit, documented non-sandbox opt-in. Docker is absent on this machine, so the
boundary is proven in CI instead: the Linux job runs `tests/integration/test_docker_execute_code.py`
against a real daemon and fails, rather than skips, when none answers; the subprocess traversal matrix
runs in the fast suite on both Windows and Linux. Windows runners have Docker but run Windows
containers, which reject the Linux flags (`--read-only`, `tmpfs`), so those tests skip there. CI on
`014de98` is green on both platforms, which satisfies the gate. `execute_code` now ships in
`coding_plus` and `full`; the smaller presets stay without it.

### Q7 — Provider fallback *(open, low risk)*

M1 has no fallback chain by design (§A0.9). If a second provider is added later, fallback must not
change the model mid-session (it silently changes tool-calling behaviour). Recommendation: fallback
at session start only, logged as `SESSION_STARTED(model=…)`.

### Q8 — Plugin manifest signing *(deferred)*

Needs a registry, a publisher identity story, and a key-rotation policy. Not a code question.
Revisit only if plugins are shared across machines.

---

## Appendix A. Glossary

| Term | Definition |
|---|---|
| **AgentEvent** | The envelope every consumer sees (§3.3). |
| **Baseline tool** | A tool that no preset or budget may drop (§7.4). |
| **Budget** | The four limits checked each turn (§5.3). |
| **Catalog** | The validated set of all known tools (§7.3). |
| **Capability** | A declared property of a transport or surface (`native_tools`, `clarify`). |
| **Compaction** | Replacing old turns with a summary that points at a child session (§10.4). |
| **Effective context** | `min(profile.context_window, transport.capabilities.max_context)` (§4.7). |
| **Envelope** | Routing + ordering metadata around a payload (§3.3). |
| **Harness** | The loop plus its collaborators; the thing a surface drives. |
| **Iteration** | One model call and the tool calls it requested (§5.1). |
| **Payload** | The frozen dataclass carrying an event's fact (§3.4). |
| **Preset** | A named toolset (`minimal`…`full`) resolved against a budget (§7.4). |
| **Projection** | A human-readable file rendered from the DB (`MEMORY.md`) (§8.2). |
| **Surface** | An adapter that renders events and produces inbound commands (§9.2). |
| **ToolOutput** | The value `Tool.run` returns. Distinct from `ToolResult` (the `TOOL_RESULT` event payload) and from `ToolResultBlock` (the `role=tool` message block) (§7.8). |
| **Toolset** | A set of tools selected together by the resolver. |
| **Transport** | A provider adapter that turns `ChatRequest` into `StreamEvent`s (§4.2). |

## Appendix B. File index

| Module | Section | Milestone |
|---|---|---|
| `core/events.py` | §3 | M1 |
| `core/result.py`, `errors.py`, `ids.py`, `clock.py`, `logging.py`, `text.py` | §3.5, §11.6 | M1 |
| `config/models.py`, `loader.py`, `defaults.py` | §4.9, §7.5 | M1 |
| `core/messages.py` | §4.1 | M1 |
| `llm/types.py`, `transport.py` | §4.1–4.2 | M1 |
| `llm/openai_chat.py`, `openrouter.py`, `fake.py` | §4.3–4.4, §11.3 | M1 |
| `llm/retry.py`, `errors.py` | §4.5–4.6 | M1 |
| `llm/parse.py`, `limits.py` | §4.7, §4.9 | M1 |
| `core/tokens.py`, `llm/tokens.py` | §4.8 | M1 |
| `agent/loop.py`, `turn_state.py`, `stop.py`, `approval.py` | §5 | M1 |
| `tools/spec.py`, `base.py`, `catalog.py`, `resolver.py`, `presets.py`, `baseline.py`, `sandbox.py`, `registry.py`, `schema.py` | §7 | M1 |
| `tools/builtin/read_file.py`, `todo_list.py`, `clarify.py` | §6.1 | M1 |
| `tools/terminal/base.py`, `local.py` | §11.5 | M1 |
| `surfaces/base.py`, `surfaces/cli/*` | §9 | M1 |
| `main.py` | §9.3 | M1 |
| `tools/builtin/{write_file,apply_patch,list_dir,search_files,terminal,process_manage}.py` | §6.1 | M2 |
| `session/{store,sqlite}.py`, `schema.sql` | §3.6 | M2–M3 |
| `memory/{store,sqlite,render}.py` | §8.2 | M3 |
| `context/{manager,prompt,compact}.py` | §10 | M2, M4 |
| `tools/builtin/{web_fetch,web_search,memory,session_search}.py` | §6.1 | M3–M4 |
| `tools/builtin/{delegate,skill}.py`, `tools/terminal/{ssh,docker}.py` | §6.1 | M5 |
| `surfaces/http/*`, `surfaces/gateways/*`, `extensions/*` | §9.6 | M6 |
| `tools/builtin/{execute_code,cronjob_manage}.py` | §6.3 | M7 |
