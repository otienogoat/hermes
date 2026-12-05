# AGENTS.md — Binding Contract

This file is the contract for anyone (human or agent) changing this repository. It outranks
`docs/PLAN.md` when they disagree. If a rule here blocks a change, change the rule in a separate
commit with a reason — do not work around it silently.

Authority order: **this file** → `docs/PLAN.md` → `docs/reference/` (the old project, kept only for
shape, never for correctness).

---

## 1. Style Contract

Fourteen rules. Each has a reason and a failure it prevents. Code snippets are **signatures**, not
implementations: the shape is binding, the bodies are not.

### Rule 1 — Async generators for anything that produces a sequence over time

Model output, tool output, and agent progress are `AsyncIterator`s. Never accumulate into a list and
return it "when done" — that is how a 30-second silence becomes a bug report.

```python
async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]: ...
async def run(self, session_id: str) -> AsyncIterator[AgentEvent]: ...
```

**Prevents:** the reference project's `async def chat()` that builds a string and returns it, forcing
the UI to wait and making cancellation impossible.

### Rule 2 — Typed events, never payload dicts

If something crosses a module boundary as a fact about what happened, it is a frozen dataclass in
`core/events.py` with a classmethod factory. `dict[str, Any]` is banned in event payloads, tool
results, and config.

```python
@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    name: str
    ok: bool
    content: str
    truncated: bool
    duration_ms: int
    type: ClassVar[EventType] = EventType.TOOL_RESULT
```

**Prevents:** `event.data["txt"]` vs `["text"]` — a `KeyError` in production that no type checker
could see.

### Rule 3 — Provider-neutral types at every boundary above `llm/`

`core/messages.py` defines the conversation vocabulary — `Role`, `Message`, `ContentBlock` and its
block variants, `ToolSchema` — because `context/`, `session/` and `tools/` must use it without
importing `llm/`. `llm/types.py` defines only `ChatRequest`, `StreamEvent`, `StreamKind`,
`UsageStats` and imports the rest from `core/`; it does not re-export them. No `openai.*` object may
appear in `agent/`, `tools/`, `context/`, or `surfaces/`. Provider types exist only inside
`llm/openai_chat.py` and its subclasses.

```python
# allowed
def _to_provider_messages(self, messages: Sequence[Message]) -> list[dict[str, object]]: ...
# forbidden anywhere else
from openai.types.chat import ChatCompletionChunk
```

**Prevents:** the model name and provider quirks leaking into two files, so changing providers means
editing the agent.

### Rule 4 — ABC + class attributes for the plugin surface

Every extension point is an ABC with abstract methods, and static metadata is a `ClassVar`, not a
constructor argument or a property. An implementation declares what it is; it does not ask.

```python
class Transport(ABC):
    name: ClassVar[str]
    capabilities: ClassVar[TransportCapabilities]
    @abstractmethod
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]: ...

class Tool(ABC):
    spec: ClassVar[ToolSpec]
    plugin: ClassVar[bool] = False
    @abstractmethod
    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput: ...
```

**Prevents:** registries that need an instance to answer "what is this?", which forces eager
construction and makes availability checks impossible.

### Rule 5 — Pydantic v2 is the single schema source

One `BaseModel` per tool arguments object, per config block, and per durable record. JSON Schema is
*generated* from it; nothing else declares field names. `model_config = ConfigDict(extra="forbid")`
on every model that parses user or model input.

```python
class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(description="Path relative to the project root.")
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
```

**Prevents:** the doc-drift and validation-drift of hand-written JSON Schema, and silent acceptance
of `{"path": ..., "extra": ...}` typos.

### Rule 6 — `Result` for expected failure, exceptions for programmer error

Functions that can fail for a *normal* reason (bad path, missing config, unavailable tool) return
`Result[T, E]`. Exceptions are for invariants that should never break (illegal state transition,
duplicate tool name).

```python
# core/result.py
@dataclass(frozen=True, slots=True)
class Ok(Generic[T]):
    value: T
@dataclass(frozen=True, slots=True)
class Err(Generic[E]):
    error: E
Result = Ok[T] | Err[E]

def load_config(path: Path) -> Result[Config, ConfigProblem]: ...
def resolve_path(self, raw: str, *, mode: Mode = "read") -> Result[Path, ToolFailure]: ...
```

**Prevents:** `try: ... except Exception: pass` as the only error strategy, and tools that crash the
loop because a file did not exist.

### Rule 7 — Registry, factory, composition root

Tools self-register at import time via a decorator. Long-lived objects are built by a factory. All
wiring happens in `main.py` — exactly one place, no module-level singletons, no import-time I/O.

```python
# tools/registry.py
def register(cls: type[Tool]) -> type[Tool]: ...

# main.py
async def build(config: Config) -> Result[Harness, BuildProblem]: ...
```

**Prevents:** the "works in tests, not in the CLI" class of bug caused by two different wiring paths.

### Rule 8 — Dependency injection, no ambient lookups

Collaborators arrive through `__init__` or an explicit `build()` argument. No `import hermes.config`
inside a function body, no `os.environ` outside `config/`, no `Path.cwd()` outside the CLI surface.

```python
class AgentLoop:
    def __init__(self, *, transport: Transport, catalog: ToolCatalog,
                 context: ContextManager, sessions: SessionStore,
                 approval: ApprovalPolicy, budget: Budget, clock: Clock,
                 logger: Logger, config: AgentConfig) -> None: ...
```

**Prevents:** monkeypatch-heavy tests, and the impossibility of running two sessions in one process.

### Rule 9 — Lazy initialization with async context managers

Nothing opens a socket, file, or DB connection in `__init__`. Resources are acquired in `start()` /
`__aenter__` and released in `close()` / `__aexit__`. Both are idempotent.

```python
async def start(self) -> None: ...
async def close(self) -> None: ...
async def __aenter__(self) -> Self: ...
async def __aexit__(self, *exc: object) -> None: ...
```

**Prevents:** an import that opens the SQLite file, and leaked child processes when a session ends
abruptly.

### Rule 10 — Guard clauses, shallow nesting

Validate and return early. Maximum nesting depth inside a function is 2 (`if` inside `for` is fine;
`if` inside `for` inside `try` inside `if` is not). Happy path stays at one indentation level.

```python
entry = self.catalog.get(call.name)
if entry is None:
    return ToolFailed.unknown_tool(call, self.catalog.names())
if not entry.availability.ok:
    return ToolFailed.unavailable(call, entry.availability)
...
```

**Prevents:** the reference project's 60-line tool handler where the error path and happy path are
indistinguishable.

### Rule 11 — Full typing and structured logging

Every public function has annotations, including `-> None`. No `Any` without a `# noqa: ANN401` and
a reason. Logging is `structlog`-style key/value through `core/logging.py`; `print()` is forbidden
outside `surfaces/cli/`.

```python
logger.info("tool.finished", tool=spec.name, call_id=call_id,
            ok=True, duration_ms=ms, truncated=truncated)
```

**Prevents:** `print(f"DEBUG {x}")` in library code, and log lines that cannot be filtered by tool or
session.

### Rule 12 — UI separation

`surfaces/` renders; it does not decide. No surface may import a tool, a transport, or a store.
Business rules live in `agent/`. Rendering is synchronous (§9.2 of the plan).

```python
def render(self, event: AgentEvent) -> None: ...
```

**Prevents:** a TUI rewrite being required to add an HTTP surface, and approval logic living in the
CLI.

### Rule 13 — Never shadow a builtin or stdlib name

Never shadow a builtin or stdlib name. Where our domain name collides (e.g. `TimeoutError`), use a
trailing underscore (`TimeoutError_`) and do not alias on import.

```python
class TimeoutError_(TransportError):    # not `TimeoutError`, not `TimeoutError as TE`
    code = "timeout"
    retryable = True
```

**Prevents:** `except TimeoutError:` in a module that also imports our `TimeoutError`, which silently
catches the wrong exception; and the reader having to check every import to know which `X` this `X` is.

### Rule 14 — Pinned stack

| Concern | Choice |
|---|---|
| CLI | `click` |
| Terminal UI | `rich` |
| Schemas / config | `pydantic` v2 |
| LLM transport | `openai` SDK, `max_retries=0` |
| Env loading | `python-dotenv` (`.env` read only in `config/`) |
| Config format | `pyyaml` — `config.yaml` is the documented interface, so a YAML parser is required |
| Token counting | `tiktoken` optional; `transformers` optional extra; heuristic default |
| HTTP server (M6) | `starlette` + `uvicorn` + `websockets` (uvicorn's WS transport) |
| Tests | `pytest`, `pytest-asyncio`, `pytest-timeout` |
| Lint / types | `ruff`, `mypy --strict` on `src/hermes` |

Adding a dependency requires a line in this table and a reason. Prefer stdlib.

**Prevents:** three HTTP clients, two CLI frameworks, and a schema library nobody can upgrade.

---

## 2. Mistakes Not To Repeat

Seven defects in `docs/reference/agentic-ai-project/`. Each has a preventing module and a test that
fails if it returns. When touching the preventing module, run its test first.

| # | Defect in the reference project | Preventing module | Test |
|---|---|---|---|
| 1 | Retry loop wraps the stream and can re-emit tokens after a partial success; `except` swallows the reason. | `llm/retry.py` + `llm/errors.py` — retry allowed only while `yielded == 0`; every error carries `status`, `retryable`, `request_id`. | `test_no_retry_after_first_token` |
| 2 | `SessionState._messages: list = []` is an annotation with no assignment, so writes create a class attribute and state leaks across instances. | `session/store.py` — per-session message storage; the store owns each list, so there is no shared class attribute, and `ruff` rule RUF012 bans class-level mutable defaults. | `test_state_does_not_share_messages` |
| 3 | `tools/registry.py` calls an async registration function without `await`, so tools silently never register. | `tools/registry.py` — synchronous decorator writing a module-level dict; duplicate names raise at import. | `test_builtins_register_at_import` |
| 4 | The model name is a literal in two files, so switching models breaks one path. | `config/models.py` — `LLMProfile.model`; nothing else may contain a model id (grep test). | `test_no_model_literals_outside_config` |
| 5 | No path sandbox: a tool joins user input onto a root and opens it. | `tools/sandbox.py` — `RootedPathPolicy`, reachable only through `ToolContext.resolve_path`. | `test_no_direct_path_construction`, Windows case 10 |
| 6 | The loop ignores tool calls when `finish_reason` is unexpected, and never detects truncated tool JSON. | `llm/parse.py` + `agent/stop.py` — `TRUNCATED` and `INVALID_ARGUMENTS` are explicit outcomes; `TOOL_CALL_READY` always fires or a stop reason does. | `test_truncated_tool_call_is_reported` |
| 7 | `tiktoken.encode()` re-runs on the entire prompt every turn. | `core/tokens.py` — LRU-cached `count()` in the base class; `context/` consumes the ABC, never `llm/`. | `test_repeated_turn_reuses_every_entry` |

Also banned, because they caused defects 1–7 and are cheap to forbid:

- `except Exception:` without re-raise or a typed conversion (use `except SomeError as exc:`).
- Mutable default arguments of any kind.
- `os.environ[...]` outside `config/loader.py`.
- `datetime.now()` outside `core/clock.py`.
- `time.sleep()` outside tests (use `asyncio.sleep`, and prefer `Clock`).

---

## 3. Platform invariants (Windows first)

This machine was audited; these are facts, not preferences.

| Fact | Consequence |
|---|---|
| PowerShell **5.1** only (`pwsh` absent) | Baseline is `powershell.exe`. Invoke via a temp `.ps1` written **UTF-8 with BOM**, run with `-NoProfile -NonInteractive -ExecutionPolicy Bypass -File`, then delete. |
| `-Command` + nested quotes breaks on 5.1 | Never build a command string. Never pass a script over stdin. |
| PowerShell exits 0 on native command failure | Every generated wrapper ends with `exit $LASTEXITCODE`; backend falls back to `1` if the script itself fails. |
| Console code page **437** | Decode child output as UTF-8 with `errors="replace"`; strip ANSI; never assume the console encoding. |
| Long paths **disabled** | `RootedPathPolicy` warns at 240 chars, refuses at 260 with `path_too_long` — never let `OSError` escape. |
| `rg` **absent** by default | `search_files` is capability-gated; `PythonSearchBackend` must produce identical hits. |
| Docker **absent** | Docker backend tests are `skipif`; M5 acceptance is local + SSH. |
| `python` on PATH is the venv shim | Use `sys.executable` inside the app; never assume a fresh process has the same interpreter. |
| Kill semantics | Timeout → `taskkill /PID <pid> /T /F`; `proc.kill()` leaves grandchildren alive. `taskkill` exit 128 means "already gone" and is success. |
| CRLF | Patch application must preserve EOLs and produce minimal diffs. |

Install prerequisite for `search_files` (needs network + admin, not done by the agent):

```powershell
winget install --id BurntSushi.ripgrep.MSVC -e
```

---

## 4. Commands

```powershell
# setup (already done in .venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# fast loop
ruff check src tests
mypy src
# CI also type-checks on Linux; this catches Windows-only imports before a push
mypy --platform linux src
pytest -m "not live and not slow"

# one live provider call (needs OPENROUTER_API_KEY in .env)
pytest -m live

# diagnostics
hermes doctor
```

CI equivalent is the commands under "fast loop". A PR that needs `-m live` to pass is a PR that
touches a transport contract and must say so in its description.

---

## 5. Definition of done

A change is done when all of these are true:

1. `ruff check src tests` is clean and `mypy src` is clean.
2. New behaviour has a test at the lowest level that can express it (unit > integration > e2e).
3. Any new tool has a `ToolSpec`, a schema snapshot, an availability rule, and an approval kind.
4. Any new event type is added to `EventType`, has a payload class, a registry entry, and a render
   case in `CliSurface` (or a documented default).
5. Any new config field has a default, a validation rule, and a line in `docs/PLAN.md`.
6. No new dependency without a row in Rule 14's table.
7. If a decision contradicts `docs/PLAN.md`, the plan is updated in the same commit.
