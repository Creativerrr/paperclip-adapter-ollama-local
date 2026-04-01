# @paperclipai/adapter-ollama-local

**Agentic Ollama adapter for [Paperclip](https://github.com/paperclipai/paperclip)** — turns any local Ollama model into an autonomous agent with file I/O, shell access, and Paperclip API integration.

Unlike a basic LLM completion adapter, this runs a **multi-turn tool loop**: the model calls tools, the adapter executes them, feeds results back, and repeats — until the task is done or the turn limit is reached. Zero cloud cost.

## What it does

- **Multi-turn agentic loop** — up to 50 tool rounds per run (default 25)
- **4 built-in tools** every agent gets automatically:
  - `read_file` — read any file in the workspace
  - `write_file` — create or overwrite files
  - `bash` — run shell commands (curl, python3, ffmpeg, any CLI tool)
  - `paperclip_api` — call the Paperclip REST API (update issues, post comments, create subtasks)
- **Small model compatibility** — text-embedded tool call extraction when models write JSON in content instead of using native `tool_calls`
- **JSON brace repair** — auto-fixes truncated JSON from small models (appends up to 5 closing braces)
- **Parameter aliases** — accepts `cmd`/`command`, `path`/`file_path`/`filepath`, `content`/`text` for models that use alternate names
- **Thinking field extraction** — `<think>...</think>` blocks are logged separately, keeping output clean
- **Session persistence** — last 40 messages saved across heartbeats for multi-run continuity
- **Issue pre-fetch** — when triggered for a specific task, fetches issue details server-side and injects into the prompt (eliminates discovery turns)
- **Skill injection** — Paperclip skill docs are injected into the system prompt automatically

## Configuration

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | string | `qwen3.5:0.8b` | Ollama model tag |
| `baseUrl` | string | `http://127.0.0.1:11434` | Ollama API endpoint |
| `enableToolLoop` | boolean | `true` | Enable agentic tool loop (false = single-shot) |
| `maxToolTurns` | number | `25` | Max tool rounds per run (1-50) |
| `timeoutSec` | number | `600` | Wall-clock timeout in seconds |
| `instructionsFilePath` | string | — | Path to agent AGENTS.md/SOUL.md |
| `promptTemplate` | string | — | Jinja-style template for user turn |
| `bootstrapPromptTemplate` | string | — | Extra prompt for first run only |
| `cwd` | string | — | Working directory for file/shell ops |
| `env` | object | — | Extra environment variables |

## Model recommendations

For reliable tool calling:
- **`llama3.1:8b`** — good native function calling, solid for most tasks
- **`qwen2.5:7b`** — strong tool use, good instruction following
- **`mistral-nemo`** — capable alternative

Smaller models (`qwen3.5:0.8b`, `phi3:mini`) can work with the text extraction fallback, but tool reliability drops significantly.

## Installation

This adapter is designed to be installed into a [Paperclip](https://github.com/paperclipai/paperclip) instance.

### As a monorepo package
```bash
# Clone into your Paperclip packages/adapters/ directory
cd your-paperclip/packages/adapters/
git clone https://github.com/Creativerrr/paperclip-adapter-ollama-local.git ollama-local

# Install dependencies and build
pnpm install
pnpm --filter @paperclipai/adapter-ollama-local build
```

### Register in Paperclip
Add the adapter to your Paperclip server's adapter registry (`server/src/adapters/registry.ts`).

## Prerequisites

- [Ollama](https://ollama.ai) installed and running (`ollama serve`)
- A model pulled (`ollama pull llama3.1:8b`)
- Paperclip instance with `@paperclipai/adapter-utils`

## How the tool loop works

```
User/Heartbeat triggers agent
        │
        ▼
┌─ Adapter builds prompt ─────────────────┐
│  system: instructions + skills           │
│  user: template + issue context          │
│  (restores session history if resuming)  │
└──────────────────────────────────────────┘
        │
        ▼
┌─ Tool Loop (up to maxToolTurns) ────────┐
│  1. POST /api/chat to Ollama            │
│  2. Extract tool calls (native or text) │
│  3. Execute tools (file/bash/api)       │
│  4. Feed results back as tool messages  │
│  5. Repeat until no more tool calls     │
└─────────────────────────────────────────┘
        │
        ▼
  Save session history → Return result
```

## License

MIT
