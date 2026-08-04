export const type = "ollama_local";
export const label = "Ollama (local)";
export const DEFAULT_OLLAMA_LOCAL_MODEL = "qwen3.5:0.8b";
export const DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434";

export const models = [{ id: DEFAULT_OLLAMA_LOCAL_MODEL, label: `${DEFAULT_OLLAMA_LOCAL_MODEL} (default)` }];

export const agentConfigurationDoc = `# ollama_local agent configuration

Adapter: ollama_local

Use when:
- You want a **fully autonomous local agent** powered by Ollama — reads files, runs commands, calls the Paperclip API, completes tasks without human copy-paste
- Your host runs \`ollama serve\` with a capable model (llama3.1:8b, qwen2.5:7b, or larger recommended for tool use)
- You want zero cloud cost for LLM inference while keeping full agentic capability

How it works:
- Builds a system prompt from agent instructions + Paperclip skill documentation
- Runs a **multi-turn tool loop**: model calls tools → adapter executes them → results fed back → repeat until done
- Built-in tools available to every agent:
  - **read_file** — read any file in the workspace
  - **write_file** — write or create files
  - **bash** — execute shell commands (curl, python3, ffmpeg, etc.)
  - **paperclip_api** — call Paperclip REST API (update issues, post comments, create subtasks)
- Session history persisted across heartbeats (resumable multi-turn memory)
- Thinking field extraction: \`<think>...</think>\` blocks are logged separately, not polluting output

Core fields:
- **model** (string, required): Ollama model tag. For tool use: \`llama3.1:8b\`, \`qwen2.5:7b\`, \`mistral-nemo\`. Lightweight: \`qwen3.5:0.8b\` (limited tool reliability)
- **baseUrl** (string, optional): Ollama API root, default \`http://127.0.0.1:11434\`. For LiteLLM use \`http://127.0.0.1:8000\`. For llama-server use \`http://127.0.0.1:8080\`.
- **apiKey** (string, optional): API Key or Master Key for proxies like LiteLLM.
- **instructionsFilePath** (string, optional): absolute path to agent AGENTS.md / SOUL.md, injected as system message
- **promptTemplate** (string, optional): Jinja-style template for the user turn
- **bootstrapPromptTemplate** (string, optional): extra prompt prepended on the first (non-resumed) run only
- **cwd** (string, optional): working directory for file operations and shell commands
- **env** (object, optional): extra env vars (e.g. \`OLLAMA_HOST\`, API keys for bash tools)

Tool loop fields:
- **enableToolLoop** (boolean, optional): enable agentic tool loop (default true). Set false for single-shot completion only.
- **maxToolTurns** (number, optional): max tool-call rounds per run, 1–50 (default 25)
- **timeoutSec** (number, optional): total wall-clock timeout for the entire run (default 600)

Notes:
- Tool calling reliability depends heavily on the model. \`llama3.1:8b\` and \`qwen2.5:7b\` have good native tool support. Smaller models may ignore tools.
- Session history is stored in \`sessionParams\` (last 40 messages) and restored on the next heartbeat.
- **billingType** is \`fixed\` with **zero** cloud cost.
- List installed models: \`GET {baseUrl}/api/tags\` or \`ollama list\`
`;

export function createServerAdapter() {
  return {
    type,
    label,
    models,
    agentConfigurationDoc,
    async execute(context: any) {
      const { execute } = await import("./server/execute.js");
      return execute(context);
    },
    async testEnvironment(config: any) {
      const { testEnvironment } = await import("./server/test.js");
      return testEnvironment(config);
    },
  };
}
