# AI Coding Agent

A terminal-based AI coding assistant built on the OpenRouter API.

## Project structure

```
AI-Coding-Agent/
├── agent/
│   ├── agent.py          # Agent loop and lifecycle
│   └── events.py         # Agent event types
├── client/
│   ├── llm_client.py     # OpenRouter / OpenAI-compatible client
│   └── response.py       # Stream/response data models
├── context/
│   └── manager.py        # Conversation context management
├── prompts/
│   └── system.py         # System prompt construction
├── tools/
│   ├── base.py           # Tool base classes
│   ├── registry.py       # Tool registry
│   └── builtin/
│       ├── __init__.py
│       └── read_file.py  # read_file tool
├── ui/
│   └── tui.py            # Rich-based terminal UI
├── utils/
│   ├── paths.py          # Path helpers
│   └── text.py           # Token counting / truncation
├── main.py               # Application entry point
├── requirements.txt
├── .env.example
└── README.md
```

## Requirements

- Python 3.10+ (developed with Python 3.11)
- An OpenRouter API key: https://openrouter.ai/keys

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
# Copy .env.example to .env and set OPENROUTER_API_KEY
```

## Usage

```bash
python main.py "Explain what this project does"
```

The prompt argument is optional; running without it prints usage information.

## Environment variables

| Variable | Required | Description |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Yes | API key used to authenticate with OpenRouter. |

## Known issues

- `prompts/system.py` imports `config.config.Config`, but no `config/` package
  exists in this project, so importing `prompts.system` (and therefore running
  `main.py`) currently fails.
- `context/manager.py` calls `get_system_prompt()` without the required `config`
  argument and never initializes `self._messages`.
- `client/llm_client.py` references `kwargs` before it is defined when tools are
  supplied.
- `tools/registry.py` iterates over `get_all_builtin_tools` without calling it
  and does not return successful tool results.
