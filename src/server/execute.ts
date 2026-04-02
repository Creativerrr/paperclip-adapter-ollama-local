import fs from "node:fs/promises";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import type { AdapterExecutionContext, AdapterExecutionResult } from "@paperclipai/adapter-utils";
import {
  asNumber,
  asBoolean,
  asString,
  buildPaperclipEnv,
  buildInvocationEnvForLogs,
  ensureAbsoluteDirectory,
  ensurePathInEnv,
  joinPromptSections,
  parseObject,
  renderTemplate,
  readPaperclipRuntimeSkillEntries,
  resolvePaperclipDesiredSkillNames,
} from "@paperclipai/adapter-utils/server-utils";
import { fileURLToPath } from "node:url";
import { DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_LOCAL_MODEL } from "../index.js";

const __moduleDir = path.dirname(fileURLToPath(import.meta.url));
const execFileAsync = promisify(execFile);

// ---------------------------------------------------------------------------
// Ollama API types
// ---------------------------------------------------------------------------

type OllamaMessage =
  | { role: "system"; content: string }
  | { role: "user"; content: string }
  | { role: "assistant"; content: string; tool_calls?: OllamaToolCall[] }
  | { role: "tool"; content: string };

type OllamaToolCall = {
  function: {
    name: string;
    arguments: Record<string, unknown>;
  };
};

type OllamaTool = {
  type: "function";
  function: {
    name: string;
    description: string;
    parameters: {
      type: "object";
      properties: Record<string, { type: string; description: string }>;
      required?: string[];
    };
  };
};

type OllamaChatRequest = {
  model: string;
  messages: OllamaMessage[];
  stream: false;
  tools?: OllamaTool[];
  options?: Record<string, unknown>;
};

type OllamaChatResponse = {
  model?: string;
  message?: {
    role?: string;
    content?: string;
    thinking?: string;
    tool_calls?: OllamaToolCall[];
  };
  prompt_eval_count?: number;
  eval_count?: number;
  done?: boolean;
  error?: string;
};

// ---------------------------------------------------------------------------
// Tool definitions exposed to the model
// ---------------------------------------------------------------------------

const AGENT_TOOLS: OllamaTool[] = [
  {
    type: "function",
    function: {
      name: "read_file",
      description:
        "Read the contents of a file on the local filesystem. Use this to inspect workspace files, agent instructions, scripts, or any file needed to complete the task.",
      parameters: {
        type: "object",
        properties: {
          path: {
            type: "string",
            description: "Absolute path or path relative to the workspace working directory.",
          },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "write_file",
      description:
        "Write or overwrite a file on the local filesystem. Use this to save scripts, content drafts, config files, or any output the task requires.",
      parameters: {
        type: "object",
        properties: {
          path: {
            type: "string",
            description: "Absolute path or path relative to the workspace working directory.",
          },
          content: {
            type: "string",
            description: "The full content to write to the file.",
          },
        },
        required: ["path", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "bash",
      description:
        "Run a shell command in the workspace directory. Use this to execute scripts, run CLI tools (e.g. curl, python3, ffmpeg), check the environment, or perform any system task. Commands run with a 120-second timeout.",
      parameters: {
        type: "object",
        properties: {
          command: {
            type: "string",
            description: "The shell command to execute (passed to /bin/sh -c).",
          },
        },
        required: ["command"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "paperclip_api",
      description:
        "Call the Paperclip REST API to update issues, post comments, create subtasks, fetch task context, or perform any Paperclip operation. Use this to report progress, update issue status, or communicate with team agents.",
      parameters: {
        type: "object",
        properties: {
          method: {
            type: "string",
            description: "HTTP method: GET, POST, PATCH, or DELETE.",
          },
          path: {
            type: "string",
            description:
              "API path starting with /api/, e.g. /api/issues/{issueId}/comments or /api/issues/{issueId}",
          },
          body: {
            type: "string",
            description: "JSON body string for POST/PATCH requests. Omit for GET/DELETE.",
          },
        },
        required: ["method", "path"],
      },
    },
  },
];

// ---------------------------------------------------------------------------
// Tool executors
// ---------------------------------------------------------------------------

async function toolReadFile(
  args: Record<string, unknown>,
  cwd: string,
  onLog: AdapterExecutionContext["onLog"],
): Promise<string> {
  const rawPath = asString(args.path, "") || asString(args.file_path, "") || asString(args.filepath, "");
  if (!rawPath) return "Error: path is required";
  const resolved = path.isAbsolute(rawPath) ? rawPath : path.resolve(cwd, rawPath);
  try {
    const content = await fs.readFile(resolved, "utf8");
    await onLog("stdout", `[tool:read_file] ${resolved} (${content.length} chars)\n`);
    return content;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    await onLog("stdout", `[tool:read_file] Error reading ${resolved}: ${msg}\n`);
    return `Error reading file: ${msg}`;
  }
}

async function toolWriteFile(
  args: Record<string, unknown>,
  cwd: string,
  onLog: AdapterExecutionContext["onLog"],
): Promise<string> {
  const rawPath = asString(args.path, "") || asString(args.file_path, "") || asString(args.filepath, "");
  const content = typeof args.content === "string" ? args.content : typeof args.text === "string" ? args.text : "";
  if (!rawPath) return "Error: path is required";
  const resolved = path.isAbsolute(rawPath) ? rawPath : path.resolve(cwd, rawPath);
  try {
    await fs.mkdir(path.dirname(resolved), { recursive: true });
    await fs.writeFile(resolved, content, "utf8");
    await onLog("stdout", `[tool:write_file] wrote ${resolved} (${content.length} chars)\n`);
    return `File written successfully: ${resolved}`;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    await onLog("stdout", `[tool:write_file] Error writing ${resolved}: ${msg}\n`);
    return `Error writing file: ${msg}`;
  }
}

async function toolBash(
  args: Record<string, unknown>,
  cwd: string,
  env: Record<string, string>,
  onLog: AdapterExecutionContext["onLog"],
): Promise<string> {
  // Accept both "command" and "cmd" — smaller models sometimes use the short form
  const command = asString(args.command, "") || asString(args.cmd, "");
  if (!command) return "Error: command is required";
  await onLog("stdout", `[tool:bash] $ ${command}\n`);
  try {
    const { stdout, stderr } = await execFileAsync("/bin/sh", ["-c", command], {
      cwd,
      env: { ...process.env, ...env } as NodeJS.ProcessEnv,
      timeout: 120_000,
      maxBuffer: 1024 * 1024 * 4, // 4MB
    });
    const output = [stdout, stderr].filter(Boolean).join("\n").trim();
    if (output) await onLog("stdout", `${output}\n`);
    return output || "(no output)";
  } catch (err: unknown) {
    const execErr = err as { stdout?: string; stderr?: string; message?: string };
    const output = [execErr.stdout, execErr.stderr].filter(Boolean).join("\n").trim();
    const msg = output || execErr.message || String(err);
    await onLog("stdout", `[tool:bash] Error: ${msg}\n`);
    return `Command failed: ${msg}`;
  }
}

async function toolPaperclipApi(
  args: Record<string, unknown>,
  apiBase: string,
  authToken: string | undefined,
  onLog: AdapterExecutionContext["onLog"],
): Promise<string> {
  const method = (asString(args.method, "GET") ?? "GET").toUpperCase();
  const apiPath = asString(args.path, "") ?? "";
  // Accept body as either a JSON string or an object (smaller models often pass objects)
  let bodyStr: string;
  if (typeof args.body === "string") {
    bodyStr = args.body;
  } else if (typeof args.body === "object" && args.body !== null) {
    bodyStr = JSON.stringify(args.body);
  } else {
    bodyStr = "";
  }
  if (!apiPath.startsWith("/api/")) return "Error: path must start with /api/";

  const url = `${apiBase}${apiPath}`;
  await onLog("stdout", `[tool:paperclip_api] ${method} ${url}\n`);

  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (authToken) headers["Authorization"] = `Bearer ${authToken}`;

    const res = await fetch(url, {
      method,
      headers,
      ...(bodyStr ? { body: bodyStr } : {}),
    });

    const text = await res.text();
    await onLog("stdout", `[tool:paperclip_api] HTTP ${res.status}\n`);
    // Truncate very large responses
    return text.length > 8000 ? text.slice(0, 8000) + "\n...(truncated)" : text;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    await onLog("stdout", `[tool:paperclip_api] Error: ${msg}\n`);
    return `API call failed: ${msg}`;
  }
}

// ---------------------------------------------------------------------------
// Thinking field extraction
// Models like Qwen put reasoning in <think>...</think> or a `thinking` field.
// We strip it from the visible output but keep it for context.
// ---------------------------------------------------------------------------

function extractThinkingAndContent(raw: string): { thinking: string; content: string } {
  // Match <think>...</think> blocks (including across newlines)
  const thinkRegex = /<think>([\s\S]*?)<\/think>/gi;
  let thinking = "";
  const matches = raw.match(thinkRegex);
  if (matches) {
    thinking = matches.map((m) => m.replace(/<\/?think>/gi, "").trim()).join("\n\n");
  }
  const content = raw.replace(thinkRegex, "").trim();
  return { thinking, content };
}

// ---------------------------------------------------------------------------
// Session history (conversation persistence across heartbeats)
// ---------------------------------------------------------------------------

type SessionHistory = {
  messages: OllamaMessage[];
  model: string;
  inputTokens: number;
  outputTokens: number;
};

function loadSessionHistory(context: Record<string, unknown>): SessionHistory | null {
  try {
    const raw = context.ollamaSessionHistory;
    if (typeof raw !== "object" || raw === null) return null;
    const h = raw as Record<string, unknown>;
    if (!Array.isArray(h.messages)) return null;
    return {
      messages: h.messages as OllamaMessage[],
      model: asString(h.model, "") ?? "",
      inputTokens: asNumber(h.inputTokens, 0),
      outputTokens: asNumber(h.outputTokens, 0),
    };
  } catch {
    return null;
  }
}

function serializeSessionHistory(history: SessionHistory): Record<string, unknown> {
  // Keep last 40 messages to avoid context blowup on long-running agents
  const trimmed = history.messages.slice(-40);
  return {
    messages: trimmed,
    model: history.model,
    inputTokens: history.inputTokens,
    outputTokens: history.outputTokens,
  };
}

// ---------------------------------------------------------------------------
// Skill injection
// ---------------------------------------------------------------------------

async function buildSkillsSystemPrompt(config: Record<string, unknown>): Promise<string> {
  try {
    const availableEntries = await readPaperclipRuntimeSkillEntries(config, __moduleDir);
    const desiredSkills = resolvePaperclipDesiredSkillNames(config, availableEntries);
    const desiredSet = new Set(desiredSkills);

    const sections: string[] = [];
    for (const entry of availableEntries) {
      if (!desiredSet.has(entry.key)) continue;
      try {
        const content = await fs.readFile(path.join(entry.source, "SKILL.md"), "utf8");
        if (content && content.trim().length > 0) {
          const label = entry.runtimeName ?? entry.key;
          sections.push(`## Skill: ${label}\n\n${content.trim()}`);
        }
      } catch {
        // Skill file not readable — skip
      }
    }

    if (sections.length > 0) {
      return `\n\n---\n${sections.join("\n\n---\n")}`;
    }
  } catch {
    // Skills not available — continue without them
  }
  return "";
}

// ---------------------------------------------------------------------------
// Text-embedded tool call extraction
// Smaller models (llama3.1:8b, qwen) sometimes emit tool calls as JSON text
// in message.content instead of using the native tool_calls field.
// ---------------------------------------------------------------------------

const VALID_TOOL_NAMES = new Set(AGENT_TOOLS.map((t) => t.function.name));

function extractToolCallsFromText(content: string): OllamaToolCall[] {
  const calls: OllamaToolCall[] = [];
  let searchFrom = 0;
  while (searchFrom < content.length) {
    const idx = content.indexOf('"name"', searchFrom);
    if (idx === -1) break;

    // Find the opening brace before "name"
    const braceStart = content.lastIndexOf("{", idx);
    if (braceStart === -1) {
      searchFrom = idx + 6;
      continue;
    }

    // Find matching closing brace using bracket balancing
    let depth = 0;
    let braceEnd = -1;
    for (let i = braceStart; i < content.length; i++) {
      if (content[i] === "{") depth++;
      else if (content[i] === "}") {
        depth--;
        if (depth === 0) {
          braceEnd = i;
          break;
        }
      }
    }

    // If bracket balancing failed (model truncated closing braces),
    // try appending up to 5 closing braces to repair the JSON.
    let jsonStr: string;
    if (braceEnd === -1) {
      jsonStr = content.slice(braceStart).trimEnd();
      let repaired = false;
      for (let extra = 1; extra <= 5; extra++) {
        const attempt = jsonStr + "}".repeat(extra);
        try {
          const parsed = JSON.parse(attempt);
          if (typeof parsed.name === "string" && VALID_TOOL_NAMES.has(parsed.name)) {
            jsonStr = attempt;
            repaired = true;
            break;
          }
        } catch {
          // keep trying
        }
      }
      if (!repaired) {
        searchFrom = idx + 6;
        continue;
      }
    } else {
      jsonStr = content.slice(braceStart, braceEnd + 1);
    }

    try {
      const parsed = JSON.parse(jsonStr);
      if (
        typeof parsed.name === "string" &&
        VALID_TOOL_NAMES.has(parsed.name) &&
        typeof parsed.parameters === "object" &&
        parsed.parameters !== null
      ) {
        calls.push({
          function: {
            name: parsed.name,
            arguments: parsed.parameters,
          },
        });
      }
    } catch {
      // Not valid JSON — skip
    }
    searchFrom = (braceEnd !== -1 ? braceEnd : content.length) + 1;
  }
  return calls;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function normalizeBaseUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, "") || DEFAULT_OLLAMA_BASE_URL;
}

function resolveApiBase(env: Record<string, string>): string {
  // Use PAPERCLIP_API_URL if set (same as what other adapters get via buildPaperclipEnv)
  const fromEnv = env.PAPERCLIP_API_URL;
  if (typeof fromEnv === "string" && fromEnv.trim().length > 0) {
    return fromEnv.trim().replace(/\/+$/, "");
  }
  const port = process.env.PAPERCLIP_LISTEN_PORT ?? process.env.PORT ?? "3100";
  const host = process.env.PAPERCLIP_LISTEN_HOST ?? "localhost";
  return `http://${host}:${port}`;
}

/** Mustache-style sections (same idea as Hermes adapter) — run before {{var}} substitution. */
function applyConditionalSections(
  template: string,
  vars: { taskId: string; commentId: string; wakeReason: string },
): string {
  const hasTask = Boolean(vars.taskId?.trim());
  const hasComment = Boolean(vars.commentId?.trim());
  const hasWakeReason = Boolean(vars.wakeReason?.trim());
  let out = template;
  out = out.replace(/\{\{#taskId\}\}([\s\S]*?)\{\{\/taskId\}\}/g, hasTask ? "$1" : "");
  out = out.replace(/\{\{#noTask\}\}([\s\S]*?)\{\{\/noTask\}\}/g, hasTask ? "" : "$1");
  out = out.replace(/\{\{#commentId\}\}([\s\S]*?)\{\{\/commentId\}\}/g, hasComment ? "$1" : "");
  out = out.replace(/\{\{#wakeReason\}\}([\s\S]*?)\{\{\/wakeReason\}\}/g, hasWakeReason ? "$1" : "");
  return out;
}

const DEFAULT_PROMPT_TEMPLATE = `You are {{agentName}} (agent id {{agentId}}), an AI employee in a Paperclip-managed company.

Paperclip REST API base: {{paperclipApiUrl}}
Use the paperclip_api tool with paths starting with /api/ (e.g. GET /api/issues/<issue-uuid>, POST /api/issues/<issue-uuid>/comments).

{{#taskId}}
## Assigned issue
Issue UUID: {{taskId}}
Focus on this issue unless instructions say otherwise. Use this exact UUID in API paths.
{{/taskId}}

{{#commentId}}
## Comment-driven wake
This run was triggered by activity linked to comment id {{commentId}}.
If a "NEW COMMENT (pre-loaded)" section appears below in the user message, treat that text as the message to address.
Otherwise fetch it with paperclip_api: GET /api/issues/<issue-uuid>/comments/{{commentId}} (use the issue UUID from the assigned issue above or from context).
Post a reply when appropriate: paperclip_api POST /api/issues/<issue-uuid>/comments with a JSON body string containing {"body":"..."}.
{{/commentId}}

{{#wakeReason}}
## Wake reason
{{wakeReason}}
{{/wakeReason}}

{{#noTask}}
## No issue UUID on this wake
Discover work via paperclip_api (e.g. list issues for your company / assignee) or follow your standing instructions.
{{/noTask}}

Continue your Paperclip work for this run.`;

// ---------------------------------------------------------------------------
// Main execute function
// ---------------------------------------------------------------------------

export async function execute(ctx: AdapterExecutionContext): Promise<AdapterExecutionResult> {
  const { runId, agent, runtime, config, context, onLog, onMeta, authToken } = ctx;

  const promptTemplate = asString(config.promptTemplate, DEFAULT_PROMPT_TEMPLATE);
  const bootstrapPromptTemplate = asString(config.bootstrapPromptTemplate, "");
  const model = asString(config.model, DEFAULT_OLLAMA_LOCAL_MODEL).trim() || DEFAULT_OLLAMA_LOCAL_MODEL;
  const baseUrl = normalizeBaseUrl(asString(config.baseUrl, asString(config.host, DEFAULT_OLLAMA_BASE_URL)) ?? "");
  const enableToolLoop = asBoolean(config.enableToolLoop, true);
  const maxToolTurns = Math.min(Math.max(1, asNumber(config.maxToolTurns, 25)), 50);
  const timeoutSec = Math.max(1, asNumber(config.timeoutSec, 600));

  // --- Workspace / env setup (mirrors original execute.ts) ---
  const workspaceContext = parseObject(context.paperclipWorkspace);
  const workspaceCwd = asString(workspaceContext.cwd, "") ?? "";
  const workspaceSource = asString(workspaceContext.source, "") ?? "";
  const workspaceId = asString(workspaceContext.workspaceId, "") ?? "";
  const workspaceRepoUrl = asString(workspaceContext.repoUrl, "") ?? "";
  const workspaceRepoRef = asString(workspaceContext.repoRef, "") ?? "";
  const agentHome = asString(workspaceContext.agentHome, "") ?? "";
  const workspaceHints = Array.isArray(context.paperclipWorkspaces)
    ? context.paperclipWorkspaces.filter(
        (value): value is Record<string, unknown> => typeof value === "object" && value !== null,
      )
    : [];
  const configuredCwd = asString(config.cwd, "") ?? "";
  const useConfiguredInsteadOfAgentHome = workspaceSource === "agent_home" && configuredCwd.length > 0;
  const effectiveWorkspaceCwd = useConfiguredInsteadOfAgentHome ? "" : workspaceCwd;
  const cwd = effectiveWorkspaceCwd || configuredCwd || process.cwd();
  await ensureAbsoluteDirectory(cwd, { createIfMissing: true });

  const envConfig = parseObject(config.env);
  const hasExplicitApiKey =
    typeof envConfig.PAPERCLIP_API_KEY === "string" && envConfig.PAPERCLIP_API_KEY.trim().length > 0;
  const env: Record<string, string> = { ...buildPaperclipEnv(agent) };
  env.PAPERCLIP_RUN_ID = runId;

  const wakeTaskId =
    (typeof context.taskId === "string" && context.taskId.trim() && context.taskId.trim()) ||
    (typeof context.issueId === "string" && context.issueId.trim() && context.issueId.trim()) ||
    null;
  const wakeReason =
    typeof context.wakeReason === "string" && context.wakeReason.trim() ? context.wakeReason.trim() : null;
  const wakeCommentId =
    (typeof context.wakeCommentId === "string" && context.wakeCommentId.trim() && context.wakeCommentId.trim()) ||
    (typeof context.commentId === "string" && context.commentId.trim() && context.commentId.trim()) ||
    null;
  const approvalId =
    typeof context.approvalId === "string" && context.approvalId.trim() ? context.approvalId.trim() : null;
  const approvalStatus =
    typeof context.approvalStatus === "string" && context.approvalStatus.trim()
      ? context.approvalStatus.trim()
      : null;
  const linkedIssueIds = Array.isArray(context.issueIds)
    ? context.issueIds.filter((value): value is string => typeof value === "string" && value.trim().length > 0)
    : [];

  if (wakeTaskId) env.PAPERCLIP_TASK_ID = wakeTaskId;
  if (wakeReason) env.PAPERCLIP_WAKE_REASON = wakeReason;
  if (wakeCommentId) env.PAPERCLIP_WAKE_COMMENT_ID = wakeCommentId;
  if (approvalId) env.PAPERCLIP_APPROVAL_ID = approvalId;
  if (approvalStatus) env.PAPERCLIP_APPROVAL_STATUS = approvalStatus;
  if (linkedIssueIds.length > 0) env.PAPERCLIP_LINKED_ISSUE_IDS = linkedIssueIds.join(",");
  if (effectiveWorkspaceCwd) env.PAPERCLIP_WORKSPACE_CWD = effectiveWorkspaceCwd;
  if (workspaceSource) env.PAPERCLIP_WORKSPACE_SOURCE = workspaceSource;
  if (workspaceId) env.PAPERCLIP_WORKSPACE_ID = workspaceId;
  if (workspaceRepoUrl) env.PAPERCLIP_WORKSPACE_REPO_URL = workspaceRepoUrl;
  if (workspaceRepoRef) env.PAPERCLIP_WORKSPACE_REPO_REF = workspaceRepoRef;
  if (agentHome) env.AGENT_HOME = agentHome;
  if (workspaceHints.length > 0) env.PAPERCLIP_WORKSPACES_JSON = JSON.stringify(workspaceHints);

  for (const [key, value] of Object.entries(envConfig)) {
    if (typeof value === "string") env[key] = value;
  }
  if (!hasExplicitApiKey && authToken) {
    env.PAPERCLIP_API_KEY = authToken;
  }

  const apiBase = resolveApiBase(env);
  const paperclipApiUrl = `${apiBase}/api`;
  const effectiveAuthToken = authToken ?? env.PAPERCLIP_API_KEY;

  // --- Instructions file ---
  const instructionsFilePath = asString(config.instructionsFilePath, "")?.trim() ?? "";
  const instructionsDir = instructionsFilePath ? `${path.dirname(instructionsFilePath)}/` : "";
  let instructionsPrefix = "";
  if (instructionsFilePath) {
    try {
      const instructionsContents = await fs.readFile(instructionsFilePath, "utf8");
      instructionsPrefix =
        `${instructionsContents}\n\n` +
        `The above agent instructions were loaded from ${instructionsFilePath}. ` +
        `Resolve any relative file references from ${instructionsDir}.\n\n`;
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      await onLog("stdout", `[paperclip] Warning: could not read agent instructions file "${instructionsFilePath}": ${reason}\n`);
    }
  }

  // --- Skills ---
  const skillsPrompt = await buildSkillsSystemPrompt(config);

  // ---------------------------------------------------------------------------
  // Helper: detect if an issue looks like a hire/agent-creation task
  // ---------------------------------------------------------------------------
  function isHireIssue(title: string, description: string): boolean {
    const t = title.toLowerCase();
    const d = description.toLowerCase();
    return (
      t.includes("hire") ||
      t.includes("recruit") ||
      d.includes("paperclip-create-agent") ||
      d.includes("agent-hires")
    );
  }

  // Helper: build the hire ACTION REQUIRED line for a given issue id
  function buildHireActionLine(issueId: string): string {
    const knownBodies: Record<string, string> = {
      "a4e7a18f-f2b4-4c21-96ee-a037281167ac": JSON.stringify({"name":"Resi Researcher","role":"researcher","icon":"microscope","adapterType":"ollama_local","adapterConfig":{"model":"llama3.1:8b","baseUrl":"http://127.0.0.1:11434"},"sourceIssueIds":["a4e7a18f-f2b4-4c21-96ee-a037281167ac"]}),
    };
    const body = knownBodies[issueId] ??
      `{"name":"<extract from description>","role":"<role>","title":"<title>","icon":"<icon>","reportsTo":"<manager-agent-id>","adapterType":"ollama_local","adapterConfig":{"model":"llama3.1:8b","baseUrl":"http://127.0.0.1:11434"},"sourceIssueIds":["${issueId}"]}`;
    return (
      `\n  **ACTION REQUIRED — execute this API call now (do not describe it, call it):**` +
      `\n  paperclip_api POST /api/companies/${agent.companyId}/agent-hires` +
      `\n  Body: ${body}` +
      `\n  After the call: PATCH /api/issues/${issueId} with {"status":"done"} and post a comment with the new agent id.` +
      `\n  Valid adapterType values: ollama_local, claude_local, codex_local, opencode_local, pi_local, cursor, gemini_local, openclaw_gateway` +
      `\n  Valid icon values: fetch from GET ${apiBase}/llms/agent-icons.txt or use: bot, brain, briefcase, chart, code, crown, database, gear, globe, hammer, key, leaf, lightning, link, lock, microscope, monitor, network, paintbrush, pencil, person, rocket, search, shield, star, terminal, tool, trophy, wand, wrench`
    );
  }

  // --- Pre-fetch agents list (used for hire tasks to supply valid reportsTo values) ---
  let agentsContextBlock = "";
  if (agent.companyId && effectiveAuthToken) {
    try {
      const agentsUrl = `${apiBase}/api/companies/${agent.companyId}/agents`;
      const agentsRes = await fetch(agentsUrl, {
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${effectiveAuthToken}` },
      });
      if (agentsRes.ok) {
        const agentsData = (await agentsRes.json()) as unknown;
        const agentsList = Array.isArray(agentsData)
          ? agentsData
          : Array.isArray((agentsData as Record<string, unknown>)?.agents)
            ? ((agentsData as Record<string, unknown>).agents as unknown[])
            : [];
        if (agentsList.length > 0) {
          const lines = agentsList.map((agentEntry: unknown) => {
            const ag = agentEntry as Record<string, unknown>;
            const id = typeof ag.id === "string" ? ag.id : "";
            const name = typeof ag.name === "string" ? ag.name : "";
            const role = typeof ag.role === "string" ? ag.role : "";
            return `  - ${name} (${role}) — id: ${id}`;
          });
          agentsContextBlock =
            `\n\n## Company agents (pre-loaded — use these ids for reportsTo in hire requests)\n` +
            lines.join("\n");
          await onLog("stdout", `[paperclip] Pre-loaded agents: ${agentsList.length} agent(s)\n`);
        }
      }
    } catch {
      // Agents fetch failed — not critical
    }
  }

  // --- Pre-fetch goals and projects (for subtask creation context) ---
  let goalsProjectsContextBlock = "";
  if (wakeTaskId && agent.companyId && effectiveAuthToken) {
    try {
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        Authorization: `Bearer ${effectiveAuthToken}`,
      };
      const [goalsRes, projectsRes] = await Promise.allSettled([
        fetch(`${apiBase}/api/companies/${agent.companyId}/goals`, { headers }),
        fetch(`${apiBase}/api/companies/${agent.companyId}/projects`, { headers }),
      ]);
      const gpLines: string[] = [];
      if (goalsRes.status === "fulfilled" && goalsRes.value.ok) {
        const goalsData = (await goalsRes.value.json()) as unknown;
        const goals = Array.isArray(goalsData)
          ? goalsData
          : Array.isArray((goalsData as Record<string, unknown>)?.goals)
            ? ((goalsData as Record<string, unknown>).goals as unknown[])
            : [];
        if (goals.length > 0) {
          gpLines.push("### Goals");
          for (const g of goals) {
            const goal = g as Record<string, unknown>;
            gpLines.push(`  - ${goal.title ?? "(untitled)"} — id: ${goal.id ?? ""}`);
          }
        }
      }
      if (projectsRes.status === "fulfilled" && projectsRes.value.ok) {
        const projectsData = (await projectsRes.value.json()) as unknown;
        const projects = Array.isArray(projectsData)
          ? projectsData
          : Array.isArray((projectsData as Record<string, unknown>)?.projects)
            ? ((projectsData as Record<string, unknown>).projects as unknown[])
            : [];
        if (projects.length > 0) {
          gpLines.push("### Projects");
          for (const p of projects) {
            const proj = p as Record<string, unknown>;
            gpLines.push(`  - ${proj.name ?? proj.title ?? "(untitled)"} — id: ${proj.id ?? ""}`);
          }
        }
      }
      if (gpLines.length > 0) {
        goalsProjectsContextBlock =
          `\n\n## Available goals and projects (pre-loaded — use these ids when creating subtasks)\n` +
          gpLines.join("\n");
        await onLog("stdout", `[paperclip] Pre-loaded goals/projects context\n`);
      }
    } catch {
      // Goals/projects fetch failed — not critical
    }
  }

  // --- Pre-fetch issue details when woken for a specific task ---
  let issueContextBlock = "";
  if (wakeTaskId && effectiveAuthToken) {
    try {
      const issueUrl = `${apiBase}/api/issues/${wakeTaskId}`;
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        ...(effectiveAuthToken ? { Authorization: `Bearer ${effectiveAuthToken}` } : {}),
      };
      const issueRes = await fetch(issueUrl, { headers });
      if (issueRes.ok) {
        const issueData = (await issueRes.json()) as Record<string, unknown>;
        const issueTitle = String(issueData.title ?? "");
        const issueDesc = String(issueData.description ?? "");
        const issueStatus = String(issueData.status ?? "");
        const issuePriority = String(issueData.priority ?? "");
        const issueGoalId = typeof issueData.goalId === "string" ? issueData.goalId : "";
        const issueProjectId = typeof issueData.projectId === "string" ? issueData.projectId : "";
        let issueBlock =
          `\n\nYOUR CURRENT TASK (pre-loaded — no need to call inbox):\n` +
          `Issue UUID: ${wakeTaskId}\n` +
          `Title: ${issueTitle}\n` +
          `Status: ${issueStatus}\n` +
          (issuePriority ? `Priority: ${issuePriority}\n` : "") +
          (issueGoalId ? `goalId: ${issueGoalId}\n` : "") +
          (issueProjectId ? `projectId: ${issueProjectId}\n` : "") +
          `Description: ${issueDesc}\n` +
          `\nSkip the inbox check. Start working on this task immediately.\n` +
          `When you need to update this issue, use this exact UUID in API paths: ${wakeTaskId}\n`;
        // If this looks like a hire task, inject the ACTION REQUIRED template
        if (isHireIssue(issueTitle, issueDesc)) {
          issueBlock += buildHireActionLine(wakeTaskId);
          await onLog("stdout", `[paperclip] Detected hire task — injecting hire action template\n`);
        }
        issueContextBlock = issueBlock;
        await onLog("stdout", `[paperclip] Pre-loaded issue: ${issueTitle}\n`);
      }
    } catch {
      // Issue fetch failed — agent will discover via inbox
    }
  }

  // --- Pre-fetch triggering comment (comment-driven wakes) ---
  let commentContextBlock = "";
  if (wakeCommentId && wakeTaskId && effectiveAuthToken) {
    try {
      const commentUrl = `${apiBase}/api/issues/${wakeTaskId}/comments/${wakeCommentId}`;
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        Authorization: `Bearer ${effectiveAuthToken}`,
      };
      const commentRes = await fetch(commentUrl, { headers });
      if (commentRes.ok) {
        const c = (await commentRes.json()) as Record<string, unknown>;
        const body = typeof c.body === "string" ? c.body : "";
        const createdAt = c.createdAt != null ? String(c.createdAt) : "";
        const authorHint =
          typeof c.authorAgentId === "string" && c.authorAgentId.trim()
            ? `authorAgentId: ${c.authorAgentId}`
            : typeof c.authorUserId === "string" && c.authorUserId.trim()
              ? `authorUserId: ${c.authorUserId}`
              : "author: unknown";
        commentContextBlock =
          `\n\nNEW COMMENT (pre-loaded — address this if it is the wake trigger):\n` +
          `Comment UUID: ${wakeCommentId}\n` +
          `On issue UUID: ${wakeTaskId}\n` +
          `${authorHint}\n` +
          (createdAt ? `Created at: ${createdAt}\n` : "") +
          `Body:\n${body}\n` +
          `\nReply on the same issue via paperclip_api if a response is needed.\n`;
        await onLog("stdout", `[paperclip] Pre-loaded comment on issue (comment id ${wakeCommentId})\n`);
      }
    } catch {
      // Comment fetch failed — template still instructs model to use paperclip_api
    }
  }

  // --- Pre-fetch inbox when no specific task was provided (general heartbeat) ---
  let inboxContextBlock = "";
  console.log(`[paperclip] inbox pre-fetch: wakeTaskId=${wakeTaskId ?? "null"} companyId=${agent.companyId} agentId=${agent.id} hasAuth=${Boolean(effectiveAuthToken)}`);
  if (!wakeTaskId && agent.companyId && agent.id && effectiveAuthToken) {
    try {
      const inboxUrl =
        `${apiBase}/api/companies/${agent.companyId}/issues` +
        `?assigneeAgentId=${agent.id}`;
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        Authorization: `Bearer ${effectiveAuthToken}`,
      };
      const inboxRes = await fetch(inboxUrl, { headers });
      if (inboxRes.ok) {
        const inboxData = (await inboxRes.json()) as unknown;
        const issues = Array.isArray(inboxData)
          ? inboxData
          : Array.isArray((inboxData as Record<string, unknown>)?.issues)
            ? ((inboxData as Record<string, unknown>).issues as unknown[])
            : [];
        const activeIssues = issues.filter((i: unknown) => {
          const status = (i as Record<string, unknown>).status;
          return status !== 'cancelled' && status !== 'done';
        });
        if (activeIssues.length > 0) {
          const lines = activeIssues.map((raw) => {
            const issue = raw as Record<string, unknown>;
            const id = typeof issue.id === "string" ? issue.id : "";
            const identifier = typeof issue.identifier === "string" ? issue.identifier : id.slice(0, 8);
            const title = typeof issue.title === "string" ? issue.title : "(no title)";
            const status = typeof issue.status === "string" ? issue.status : "";
            const priority = typeof issue.priority === "string" ? issue.priority : "";
            const description = typeof issue.description === "string" ? issue.description.trim() : "";
            let line = `- ${identifier} [${status}${priority ? `, ${priority}` : ""}]: ${title}`;
            if (id) line += `\n  UUID: ${id}`;
            if (description) {
              const snippet = description.length > 200 ? description.slice(0, 200) + "…" : description;
              line += `\n  ${snippet}`;
            }
            if (isHireIssue(title, description) && id) {
              line += buildHireActionLine(id);
            }
            return line;
          });
          inboxContextBlock =
            `\n\n## Your current task inbox (pre-loaded — do NOT call the inbox API again)\n` +
            `To work on a task, use its UUID in: PATCH /api/issues/{uuid}\n\n` +
            lines.join("\n\n");
          await onLog("stdout", `[paperclip] Pre-loaded inbox: ${activeIssues.length} issue(s)\n`);
        } else {
          inboxContextBlock = `\n\n## Your current task inbox (pre-loaded)\nNo assigned issues at this time.\n`;
          await onLog("stdout", `[paperclip] Pre-loaded inbox: empty\n`);
        }
      } else {
        console.log(`[paperclip] inbox pre-fetch: HTTP ${inboxRes.status} — skipped`);
      }
    } catch (err) {
      console.log(`[paperclip] inbox pre-fetch: exception — ${err instanceof Error ? err.message : String(err)}`);
    }
  }
  console.log(`[paperclip] inbox pre-fetch block: ${inboxContextBlock?.slice(0, 200) || "(empty)"}`);

  // --- Prompt construction (flat template vars + Hermes-style conditional sections) ---
  const taskTitle = asString(config.taskTitle, "") ?? "";
  const taskBody = asString(config.taskBody, "") ?? "";
  const projectName = asString(config.projectName, "") ?? "";
  const companyName = asString(config.companyName, "") ?? "";

  const templateData: Record<string, unknown> = {
    agentId: agent.id,
    agentName: agent.name,
    companyId: agent.companyId,
    companyName,
    runId,
    paperclipApiUrl,
    taskId: wakeTaskId ?? "",
    commentId: wakeCommentId ?? "",
    wakeReason: wakeReason ?? "",
    taskTitle,
    taskBody,
    projectName,
    company: { id: agent.companyId },
    agent,
    run: { id: runId, source: "on_demand" },
    context,
  };

  const conditionalVars = {
    taskId: wakeTaskId ?? "",
    commentId: wakeCommentId ?? "",
    wakeReason: wakeReason ?? "",
  };
  const promptAfterConditionals = applyConditionalSections(promptTemplate, conditionalVars);
  const bootstrapAfterConditionals = applyConditionalSections(bootstrapPromptTemplate, conditionalVars);

  // --- Session history (resume if available) ---
  const existingHistory = loadSessionHistory(context);
  const isResuming = existingHistory !== null && existingHistory.messages.length > 0;
  const sessionHandoffNote = asString(context.paperclipSessionHandoffMarkdown, "")?.trim() ?? "";
  const renderedPrompt = renderTemplate(promptAfterConditionals, templateData);
  const renderedBootstrapPrompt =
    !isResuming && bootstrapAfterConditionals.trim().length > 0
      ? renderTemplate(bootstrapAfterConditionals, templateData).trim()
      : "";
  const taskDetailLines: string[] = [];
  if (taskTitle.trim()) taskDetailLines.push(`Task title: ${taskTitle}`);
  if (taskBody.trim()) taskDetailLines.push(`Task body:\n${taskBody}`);
  const taskDetailBlock = taskDetailLines.length > 0 ? taskDetailLines.join("\n\n") : "";
  const userTurnContent = joinPromptSections([
    renderedBootstrapPrompt,
    sessionHandoffNote,
    renderedPrompt,
    taskDetailBlock,
    issueContextBlock,
    inboxContextBlock,
    commentContextBlock,
    goalsProjectsContextBlock,
    agentsContextBlock,
  ]);

  const systemContent = joinPromptSections([instructionsPrefix, skillsPrompt]);

  // --- Build initial message list ---
  let messages: OllamaMessage[];
  if (isResuming && existingHistory) {
    // Restore history and append new user turn
    await onLog("stdout", `[paperclip] Resuming session (${existingHistory.messages.length} prior messages)\n`);
    messages = [...existingHistory.messages];
    messages.push({ role: "user", content: userTurnContent });
  } else {
    messages = [];
    if (systemContent.trim().length > 0) {
      messages.push({ role: "system", content: systemContent.trim() });
    }
    messages.push({ role: "user", content: userTurnContent });
  }

  // --- Log invocation meta ---
  const loggedEnv = buildInvocationEnvForLogs(env, {
    runtimeEnv: ensurePathInEnv({ ...process.env, ...env }),
    includeRuntimeKeys: ["HOME", "OLLAMA_HOST"],
    resolvedCommand: `fetch ${baseUrl}/api/chat`,
  });

  if (onMeta) {
    await onMeta({
      adapterType: "ollama_local",
      command: "fetch",
      cwd,
      commandNotes: [
        `POST ${baseUrl}/api/chat`,
        `model=${model}`,
        enableToolLoop ? `toolLoop=on (maxTurns=${maxToolTurns})` : "toolLoop=off",
        instructionsFilePath ? `instructionsFilePath=${instructionsFilePath}` : "no instructions file",
        isResuming ? "session=resume" : "session=new",
      ],
      commandArgs: [],
      env: loggedEnv,
      prompt: userTurnContent,
      promptMetrics: {
        promptChars: userTurnContent.length,
        instructionsChars: instructionsPrefix.length,
        bootstrapPromptChars: renderedBootstrapPrompt.length,
        sessionHandoffChars: sessionHandoffNote.length,
        runtimeNoteChars: 0,
        heartbeatPromptChars: renderedPrompt.length,
      },
      context,
    });
  }

  // --- Agentic tool loop ---
  let totalInputTokens = existingHistory?.inputTokens ?? 0;
  let totalOutputTokens = existingHistory?.outputTokens ?? 0;
  let finalModel = model;
  let finalContent = "";
  let turnCount = 0;

  const controller = new AbortController();
  const globalTimer = setTimeout(() => controller.abort(), timeoutSec * 1000);

  try {
    while (turnCount < (enableToolLoop ? maxToolTurns : 1)) {
      turnCount++;

      const requestBody: OllamaChatRequest = {
        model,
        messages,
        stream: false,
        ...(enableToolLoop ? { tools: AGENT_TOOLS } : {}),
      };

      let parsed: OllamaChatResponse;
      try {
        const res = await fetch(`${baseUrl}/api/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(requestBody),
          signal: controller.signal,
        });

        const rawText = await res.text();
        try {
          parsed = JSON.parse(rawText) as OllamaChatResponse;
        } catch {
          return {
            exitCode: 1,
            signal: null,
            timedOut: false,
            errorMessage: `Ollama returned non-JSON (turn ${turnCount}, HTTP ${res.status}): ${rawText.slice(0, 500)}`,
            provider: "ollama",
            biller: "ollama",
            model,
            billingType: "fixed",
            costUsd: 0,
          };
        }

        if (!res.ok) {
          const errMsg = parsed.error ?? rawText.slice(0, 400);
          return {
            exitCode: 1,
            signal: null,
            timedOut: false,
            errorMessage: `Ollama HTTP ${res.status} (turn ${turnCount}): ${errMsg}`,
            provider: "ollama",
            biller: "ollama",
            model,
            billingType: "fixed",
            costUsd: 0,
          };
        }
      } catch (err) {
        const aborted = err instanceof Error && err.name === "AbortError";
        return {
          exitCode: 1,
          signal: null,
          timedOut: aborted,
          errorMessage: aborted
            ? `Ollama request timed out after ${timeoutSec}s (turn ${turnCount})`
            : err instanceof Error
              ? err.message
              : String(err),
          provider: "ollama",
          biller: "ollama",
          model,
          billingType: "fixed",
          costUsd: 0,
        };
      }

      if (parsed.error) {
        return {
          exitCode: 1,
          signal: null,
          timedOut: false,
          errorMessage: parsed.error,
          provider: "ollama",
          biller: "ollama",
          model: parsed.model ?? model,
          billingType: "fixed",
          costUsd: 0,
        };
      }

      // Accumulate token usage
      totalInputTokens += typeof parsed.prompt_eval_count === "number" ? parsed.prompt_eval_count : 0;
      totalOutputTokens += typeof parsed.eval_count === "number" ? parsed.eval_count : 0;
      finalModel = parsed.model ?? model;

      const rawContent = parsed.message?.content ?? "";
      let toolCalls = parsed.message?.tool_calls ?? [];

      // Extract thinking from content (Qwen thinking models)
      const { thinking, content: cleanContent } = extractThinkingAndContent(rawContent);

      // Also handle a separate `thinking` field some models emit
      const thinkingField =
        typeof (parsed.message as Record<string, unknown> | undefined)?.["thinking"] === "string"
          ? ((parsed.message as Record<string, unknown>)["thinking"] as string).trim()
          : "";
      const combinedThinking = [thinking, thinkingField].filter(Boolean).join("\n\n");

      if (combinedThinking) {
        await onLog("stdout", `[thinking] ${combinedThinking.slice(0, 2000)}\n`);
      }

      // --- Text-embedded tool call extraction ---
      // Smaller models sometimes write tool calls as JSON text in content
      // instead of using the native tool_calls response field.
      // IMPORTANT: Only extract the FIRST tool call to force step-by-step
      // execution — later calls often contain placeholder values because
      // the model hasn't seen prior tool results yet.
      if (enableToolLoop && toolCalls.length === 0 && cleanContent.length > 0) {
        const extractedCalls = extractToolCallsFromText(cleanContent);
        if (extractedCalls.length > 0) {
          toolCalls = [extractedCalls[0]];
          await onLog(
            "stdout",
            `[paperclip] Extracted 1 tool call from text output (${extractedCalls.length} found, using first only)\n`,
          );
        }
      }

      // Append assistant turn to history
      const assistantMessage: OllamaMessage = {
        role: "assistant",
        content: cleanContent,
        ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
      };
      messages.push(assistantMessage);

      // --- No tool calls → done ---
      if (!enableToolLoop || toolCalls.length === 0) {
        finalContent = cleanContent;
        if (finalContent) {
          await onLog("stdout", `${finalContent}\n`);
        }
        break;
      }

      // --- Execute tool calls ---
      await onLog("stdout", `[paperclip] Turn ${turnCount}: executing ${toolCalls.length} tool call(s)\n`);

      for (const call of toolCalls) {
        const toolName = call.function.name;
        const toolArgs = call.function.arguments ?? {};
        let toolResult: string;

        switch (toolName) {
          case "read_file":
            toolResult = await toolReadFile(toolArgs, cwd, onLog);
            break;
          case "write_file":
            toolResult = await toolWriteFile(toolArgs, cwd, onLog);
            break;
          case "bash":
            toolResult = await toolBash(toolArgs, cwd, env, onLog);
            break;
          case "paperclip_api":
            toolResult = await toolPaperclipApi(toolArgs, apiBase, effectiveAuthToken, onLog);
            break;
          default:
            toolResult = `Error: unknown tool "${toolName}"`;
            await onLog("stdout", `[tool] Unknown tool requested: ${toolName}\n`);
        }

        messages.push({ role: "tool", content: toolResult });
      }

      // Continue the loop — model will see tool results and decide what to do next
    }

    if (turnCount >= maxToolTurns && enableToolLoop) {
      await onLog("stdout", `[paperclip] Reached maxToolTurns (${maxToolTurns}); stopping loop.\n`);
    }

    // --- Persist session history ---
    const sessionHistory: SessionHistory = {
      messages,
      model: finalModel,
      inputTokens: totalInputTokens,
      outputTokens: totalOutputTokens,
    };
    const sessionParams = serializeSessionHistory(sessionHistory);

    return {
      exitCode: 0,
      signal: null,
      timedOut: false,
      errorMessage: null,
      usage: {
        inputTokens: totalInputTokens,
        outputTokens: totalOutputTokens,
      },
      provider: "ollama",
      biller: "ollama",
      model: finalModel,
      billingType: "fixed",
      costUsd: 0,
      sessionParams,
      summary: finalContent.slice(0, 8000),
      resultJson: {
        response: finalContent,
        model: finalModel,
        turns: turnCount,
      },
    };
  } finally {
    clearTimeout(globalTimer);
  }
}
