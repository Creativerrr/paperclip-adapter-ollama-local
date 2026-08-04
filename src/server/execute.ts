import fs from "node:fs/promises";
import path from "node:path";
import { execFile, execFileSync } from "node:child_process";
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

// ── Concurrency guard: serializa las requests al modelo, pero POR (baseUrl+model). ──
// Antes existía un lock GLOBAL de 1 request para TODOS los agentes/modelos con timeout de
// 300s. Cuando varios agentes compartían el modelo lento de PC2 la cola crecía, los que
// esperaban reventaban con "Model lock timeout" y el host RE-ENCOLABA el run → una pila que
// no drenaba (churn de heartbeats). Ahora:
//   1. El lock es POR-MODELO (key = baseUrl+model): agentes en backends distintos no se pisan.
//   2. Si no se adquiere dentro de la ventana NO lanza error: el llamador devuelve un no-op
//      exitoso (exitCode 0) para que el heartbeat termine limpio y el host NO re-encole.
const MAX_MODEL_CONCURRENT = 1;

class ModelLockBusyError extends Error {
  constructor(key: string, waitedMs: number) {
    super(`Model lock busy for ${key} after ${waitedMs}ms`);
    this.name = "ModelLockBusyError";
  }
}

type ModelLockSlot = { active: number; queue: Array<() => void> };
const modelLocks = new Map<string, ModelLockSlot>();

function acquireModelLock(
  key: string,
  timeoutMs: number,
  onLog: AdapterExecutionContext["onLog"],
): Promise<void> {
  let slot = modelLocks.get(key);
  if (!slot) {
    slot = { active: 0, queue: [] };
    modelLocks.set(key, slot);
  }
  const s = slot;
  return new Promise<void>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout>;
    const acquire = () => {
      if (s.active < MAX_MODEL_CONCURRENT) {
        s.active++;
        clearTimeout(timer);
        void onLog("stdout", `[model-lock] ${key} acquired (${s.active}/${MAX_MODEL_CONCURRENT})\n`);
        resolve();
      } else {
        void onLog("stdout", `[model-lock] ${key} queued (${s.queue.length + 1} waiting)\n`);
        s.queue.push(acquire);
      }
    };
    timer = setTimeout(() => {
      const idx = s.queue.indexOf(acquire);
      if (idx >= 0) s.queue.splice(idx, 1);
      reject(new ModelLockBusyError(key, timeoutMs));
    }, timeoutMs);
    acquire();
  });
}

function releaseModelLock(key: string, onLog: AdapterExecutionContext["onLog"]): void {
  const slot = modelLocks.get(key);
  if (!slot) return;
  slot.active = Math.max(0, slot.active - 1);
  void onLog(
    "stdout",
    `[model-lock] ${key} released (${slot.active}/${MAX_MODEL_CONCURRENT}, ${slot.queue.length} queued)\n`,
  );
  const next = slot.queue.shift();
  if (next) next();
}

/** Sentinela que marca un comentario como mensaje-para-el-cliente. Debe coincidir con el plugin de WhatsApp. */
const WA_SENTINEL = "⟦wa⟧";

/** Secretos ya resueltos: leerlos cuesta un exec y no cambian en caliente. */
const secretCache = new Map<string, string>();

/**
 * Lee un secreto del Llavero de macOS por el nombre de su "service".
 *
 * Para que la master key de LiteLLM no viva en texto plano en la columna `adapter_config` de la
 * tabla `agents` (ni en sus backups). Los agentes apuntan al secreto por nombre
 * (`llmApiKeySecret`), no al valor.
 *
 * Si el secreto no existe o el llavero está bloqueado devuelve "" y el llamador cae al
 * `llmApiKey` de siempre, así que un fallo aquí nunca deja al agente sin key.
 */
function keychainSecret(service: string): string {
  if (!service) return "";
  const cached = secretCache.get(service);
  if (cached !== undefined) return cached;

  let value = "";
  try {
    value = execFileSync("security", ["find-generic-password", "-s", service, "-w"], {
      encoding: "utf8",
      timeout: 5000,
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
  } catch {
    value = "";
  }
  secretCache.set(service, value);
  return value;
}

// ---------------------------------------------------------------------------
// Ollama API types
// ---------------------------------------------------------------------------

type OllamaMessage =
  | { role: "system"; content: string }
  | { role: "user"; content: string }
  | { role: "assistant"; content: string; tool_calls?: OllamaToolCall[] }
  | { role: "tool"; content: string; tool_call_id?: string };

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
      name: "load_skill",
      description:
        "Load the full playbook of one of your skills. Your system prompt lists only the NAME and WHEN-TO-USE of each skill; the actual instructions, data (prices, policies, templates) and examples live inside and are NOT loaded until you call this. If a skill looks relevant to the task, call load_skill FIRST, before answering. Never guess the content of a skill.",
      parameters: {
        type: "object",
        properties: {
          name: {
            type: "string",
            description: "The skill name, exactly as listed in the AVAILABLE SKILLS section.",
          },
        },
        required: ["name"],
      },
    },
  },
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
      timeout: 900_000,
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
  env: Record<string, string>, // Add env to access PAPERCLIP_TASK_ID
): Promise<string> {
  let method = (asString(args.method, "GET") ?? "GET").toUpperCase();
  let apiPath = asString(args.path, "") ?? "";

  const currentTaskId = env.PAPERCLIP_TASK_ID;
  const companyId = env.PAPERCLIP_COMPANY_ID;
  const agentId = env.PAPERCLIP_AGENT_ID;

  // --- Resolve template placeholders in PATH (double and single curly) ---
  if (currentTaskId) {
    apiPath = apiPath.replace(/\{\{taskId\}\}/g, currentTaskId);
    apiPath = apiPath.replace(/\{taskId\}/g, currentTaskId);
    apiPath = apiPath.replace(/\{issueId\}/g, currentTaskId);
    apiPath = apiPath.replace(/\{\{issueId\}\}/g, currentTaskId);
    apiPath = apiPath.replace(/<issue-uuid>/g, currentTaskId);
  }
  if (companyId) {
    apiPath = apiPath.replace(/\{\{companyId\}\}/g, companyId);
    apiPath = apiPath.replace(/\{companyId\}/g, companyId);
    apiPath = apiPath.replace(/<company-uuid>/g, companyId);
  }
  if (agentId) {
    apiPath = apiPath.replace(/\{\{agentId\}\}/g, agentId);
    apiPath = apiPath.replace(/\{agentId\}/g, agentId);
  }

  // --- Fix: GET /api/agents (missing /companies/{cid}) ---
  if (apiPath === "/api/agents" && companyId) {
    apiPath = `/api/companies/${companyId}/agents`;
    await onLog("stdout", `[tool:paperclip_api] Fixed path /api/agents → ${apiPath}\n`);
  }

  // --- Resolve human-readable identifier (e.g. ONEA-31) to UUID in path ---
  // Handles: /api/issues/ONEA-31, /api/issues/ONEA-31/comments, /api/issues/ONEA-31/subtasks, etc.
  const identifierInPath = apiPath.match(/^(\/api\/issues\/)([A-Z]+-\d+)(\/.*)?$/);
  if (identifierInPath) {
    const prefix = identifierInPath[1];
    const identifier = identifierInPath[2];
    const suffix = identifierInPath[3] ?? "";
    let resolvedUuid: string | null = null;

    const currentTaskKey = env.PAPERCLIP_TASK_KEY;
    if (currentTaskKey && identifier === currentTaskKey && currentTaskId) {
      // Fast path: identifier is the current task
      resolvedUuid = currentTaskId;
    } else if (companyId) {
      // Slow path: search by identifier via API
      try {
        const searchHeaders: Record<string, string> = { "Content-Type": "application/json" };
        if (authToken) searchHeaders["Authorization"] = `Bearer ${authToken}`;
        const searchRes = await fetch(
          `${apiBase}/api/companies/${companyId}/issues?identifier=${encodeURIComponent(identifier)}&limit=1`,
          { headers: searchHeaders },
        );
        if (searchRes.ok) {
          const data = await searchRes.json() as unknown;
          const items: Record<string, unknown>[] = Array.isArray(data)
            ? (data as Record<string, unknown>[])
            : Array.isArray((data as Record<string, unknown[]>).issues)
            ? ((data as Record<string, unknown[]>).issues as Record<string, unknown>[])
            : [];
          for (const item of items) {
            if (item.identifier === identifier || item.key === identifier) {
              resolvedUuid = item.id as string;
              break;
            }
          }
        }
      } catch { /* keep original path */ }
    }

    if (resolvedUuid) {
      apiPath = `${prefix}${resolvedUuid}${suffix}`;
      await onLog("stdout", `[tool:paperclip_api] Resolved identifier ${identifier} → ${resolvedUuid}\n`);
    }
  }

  // --- Intercept /subtasks (non-existent endpoint) → rewrite to correct endpoint ---
  // Catches both:
  //   POST /api/issues/{id}/subtasks
  //   POST /api/companies/{cid}/issues/{id}/subtasks
  const subtasksInPath = method === "POST" && (
    apiPath.match(/^\/api\/issues\/([^/]+)\/subtasks$/) ||
    apiPath.match(/^\/api\/companies\/[^/]+\/issues\/([^/]+)\/subtasks$/)
  );

  // Accept body as either a JSON string or an object (smaller models often pass objects)
  let bodyStr: string;
  if (typeof args.body === "string") {
    bodyStr = args.body;
  } else if (typeof args.body === "object" && args.body !== null) {
    bodyStr = JSON.stringify(args.body);
  } else {
    bodyStr = "";
  }

  if (subtasksInPath) {
    const parentId = subtasksInPath[1];
    let parsedBody: Record<string, unknown> = {};
    try { parsedBody = JSON.parse(bodyStr) as Record<string, unknown>; } catch { /* ignore */ }
    if (!parsedBody.parentId) parsedBody.parentId = parentId;
    bodyStr = JSON.stringify(parsedBody);
    apiPath = `/api/companies/${companyId}/issues`;
    await onLog("stdout", `[tool:paperclip_api] Rewrote /subtasks → POST ${apiPath} (parentId=${parentId})\n`);
  }

  // --- Intercept hallucinated blocker/block endpoints → rewrite to PATCH /api/issues/{id} ---
  // Models sometimes hallucinate: PATCH /api/issues/{id}/blockers, /api/issues/{id}/actions/block, etc.
  const blockersMatch = apiPath.match(/^(\/api\/issues\/[^/]+)\/(blockers|block|actions\/block|set-blocked)$/);
  if (blockersMatch && (method === "PATCH" || method === "POST")) {
    const correctPath = blockersMatch[1];
    let parsedBody: Record<string, unknown> = {};
    try { parsedBody = JSON.parse(bodyStr) as Record<string, unknown>; } catch { /* ignore */ }
    // Normalize body to correct PATCH /api/issues/{id} shape
    const blockerIds: string[] = [];
    if (Array.isArray(parsedBody.blockedByIssueIds)) blockerIds.push(...parsedBody.blockedByIssueIds as string[]);
    if (Array.isArray(parsedBody.subtasks)) blockerIds.push(...parsedBody.subtasks as string[]);
    if (typeof parsedBody.blocking_issue_id === "string") blockerIds.push(parsedBody.blocking_issue_id);
    if (typeof parsedBody.subtask_id === "string") blockerIds.push(parsedBody.subtask_id);
    bodyStr = JSON.stringify({ status: "blocked", blockedByIssueIds: blockerIds });
    apiPath = correctPath;
    method = "PATCH";
    await onLog("stdout", `[tool:paperclip_api] Rewrote ${blockersMatch[0]} → PATCH ${correctPath} blocked\n`);
  }

  // --- Substitute template placeholders in BODY ---
  if (bodyStr) {
    if (currentTaskId) {
      bodyStr = bodyStr.replace(/\{\{taskId\}\}/g, currentTaskId);
      bodyStr = bodyStr.replace(/\{taskId\}/g, currentTaskId);
      bodyStr = bodyStr.replace(/\{\{issueId\}\}/g, currentTaskId);
      bodyStr = bodyStr.replace(/\{issueId\}/g, currentTaskId);
    }
    if (companyId) {
      bodyStr = bodyStr.replace(/\{\{companyId\}\}/g, companyId);
      bodyStr = bodyStr.replace(/\{companyId\}/g, companyId);
    }
    if (agentId) {
      bodyStr = bodyStr.replace(/\{\{agentId\}\}/g, agentId);
      bodyStr = bodyStr.replace(/\{agentId\}/g, agentId);
    }
  }

  // --- Always force correct parentId when creating subtasks ---
  // The model sometimes hallucinates a stale/wrong parentId from prior session history.
  // Since subtasks must always belong to the current active task, override unconditionally.
  if (method === "POST" && apiPath === `/api/companies/${companyId}/issues` && currentTaskId && bodyStr) {
    try {
      const parsedBody = JSON.parse(bodyStr) as Record<string, unknown>;
      if (parsedBody.parentId !== currentTaskId) {
        const old = parsedBody.parentId;
        parsedBody.parentId = currentTaskId;
        bodyStr = JSON.stringify(parsedBody);
        await onLog("stdout", `[tool:paperclip_api] Corrected parentId: ${old ?? "(missing)"} → ${currentTaskId}\n`);
      }
    } catch { /* ignore */ }
  }

  // --- Normalize comment body field ---
  // Paperclip requires {"body": "..."} for comments, but qwen2.5 frequently emits
  // {"text": ...}, {"content": ...}, or {"message": ...}, causing HTTP 400.
  // Rewrite any of those to "body" transparently so comments never fail on field name.
  if (method === "POST" && /\/comments\/?$/.test(apiPath) && bodyStr) {
    try {
      const parsedBody = JSON.parse(bodyStr) as Record<string, unknown>;
      if (typeof parsedBody.body !== "string" || parsedBody.body.trim().length === 0) {
        const alt = parsedBody.text ?? parsedBody.content ?? parsedBody.message ?? parsedBody.comment;
        if (typeof alt === "string" && alt.trim().length > 0) {
          parsedBody.body = alt;
          delete parsedBody.text;
          delete parsedBody.content;
          delete parsedBody.message;
          delete parsedBody.comment;
          bodyStr = JSON.stringify(parsedBody);
          await onLog("stdout", `[tool:paperclip_api] Normalized comment field → "body"\n`);
        }
      }
    } catch { /* ignore */ }
  }

  if (!apiPath.startsWith("/api/")) return "Error: path must start with /api/";

  const url = `${apiBase}${apiPath}`;
  await onLog("stdout", `[tool:paperclip_api] ${method} ${url}\n`);

  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (authToken) headers["Authorization"] = `Bearer ${authToken}`;
    if (env.PAPERCLIP_RUN_ID) headers["X-Paperclip-Run-Id"] = env.PAPERCLIP_RUN_ID;

    const res = await fetch(url, {
      method,
      headers,
      ...(bodyStr ? { body: bodyStr } : {}),
    });

    const text = await res.text();
    await onLog("stdout", `[tool:paperclip_api] HTTP ${res.status}\n`);
    if (res.status >= 400 && bodyStr) {
      const preview = bodyStr.length > 300 ? bodyStr.slice(0, 300) + "…" : bodyStr;
      await onLog("stdout", `[tool:paperclip_api] Request body was: ${preview}\n`);
    }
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
  const trimmed = history.messages.slice(-10);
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

/** Una skill disponible para el agente, ya resuelta a disco. */
interface SkillEntry {
  /** Nombre corto con el que el agente la invoca (el del directorio, o el `name:` del frontmatter). */
  name: string;
  /** Cuándo usarla. Es lo ÚNICO que viaja en el prompt junto al nombre. */
  description: string;
  /** Directorio de la skill (contiene SKILL.md y, opcionalmente, otros archivos). */
  dir: string;
}

/**
 * Extrae `name` y `description` del frontmatter YAML de un SKILL.md.
 * Si no hay frontmatter, cae al primer encabezado y al primer párrafo.
 */
function parseSkillFrontmatter(markdown: string, fallbackName: string): { name: string; description: string; body: string } {
  const fm = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?/.exec(markdown);
  if (fm) {
    const block = fm[1];
    const pick = (key: string): string => {
      const m = new RegExp(`^${key}\\s*:\\s*(.+)$`, "im").exec(block);
      return m ? m[1].trim().replace(/^["']|["']$/g, "") : "";
    };
    return {
      name: pick("name") || fallbackName,
      description: pick("description"),
      body: markdown.slice(fm[0].length).trim(),
    };
  }

  const firstPara = markdown
    .split(/\r?\n\s*\r?\n/)
    .map((p) => p.trim())
    .find((p) => p && !p.startsWith("#")) ?? "";
  return { name: fallbackName, description: firstPara.slice(0, 200), body: markdown.trim() };
}

/** Lee del disco las skills que este agente tiene asignadas (config `paperclipSkillSync.desiredSkills`). */
async function loadSkillEntries(config: Record<string, unknown>): Promise<SkillEntry[]> {
  try {
    const availableEntries = await readPaperclipRuntimeSkillEntries(config, __moduleDir);
    const desiredSet = new Set(resolvePaperclipDesiredSkillNames(config, availableEntries));

    const skills: SkillEntry[] = [];
    for (const entry of availableEntries) {
      if (!desiredSet.has(entry.key)) continue;
      try {
        const raw = await fs.readFile(path.join(entry.source, "SKILL.md"), "utf8");
        if (!raw.trim()) continue;
        const fallbackName = entry.runtimeName ?? entry.key.split("/").pop() ?? entry.key;
        const parsed = parseSkillFrontmatter(raw, fallbackName);
        skills.push({ name: parsed.name, description: parsed.description, dir: entry.source });
      } catch {
        // Skill ilegible — se omite
      }
    }
    return skills;
  } catch {
    return [];
  }
}

/**
 * Construye el bloque de skills del system prompt.
 *
 * DIVULGACIÓN PROGRESIVA: por defecto solo se inyecta un ÍNDICE (nombre + cuándo usarla). El
 * cuerpo de cada skill —que es lo caro: precios, políticas, plantillas, ejemplos— se carga bajo
 * demanda con la herramienta `load_skill`. Así el AGENTS.md deja de crecer sin límite y el agente
 * paga tokens solo por lo que de verdad necesita en esa tarea.
 *
 * Con `config.eagerSkills = true` se vuelve al comportamiento antiguo (inyectar todo el contenido),
 * útil para un agente con una única skill pequeña que siempre aplica.
 */
async function buildSkillsSystemPrompt(config: Record<string, unknown>): Promise<string> {
  const skills = await loadSkillEntries(config);
  if (skills.length === 0) return "";

  const eager = asBoolean(config.eagerSkills, false);
  if (eager) {
    const sections: string[] = [];
    for (const skill of skills) {
      try {
        const raw = await fs.readFile(path.join(skill.dir, "SKILL.md"), "utf8");
        const { body } = parseSkillFrontmatter(raw, skill.name);
        sections.push(`## Skill: ${skill.name}\n\n${body}`);
      } catch { /* omitir */ }
    }
    return sections.length ? `\n\n---\n${sections.join("\n\n---\n")}` : "";
  }

  const index = skills
    .map((s) => `- **${s.name}** — ${s.description || "(sin descripción)"}`)
    .join("\n");

  return (
    `\n\n---\n# AVAILABLE SKILLS\n\n` +
    `These are your specialized playbooks. Only their names and when-to-use are shown here — ` +
    `the actual instructions and data (prices, policies, templates, examples) are NOT loaded yet.\n\n` +
    `${index}\n\n` +
    `**How to use them:** if a skill is relevant to the task, call the \`load_skill\` tool with its ` +
    `name BEFORE answering. It returns the full playbook. Do NOT guess or invent the content of a ` +
    `skill: if the answer should come from a skill, load it first. If none is relevant, just proceed.\n`
  );
}

/**
 * Herramienta `load_skill`: entrega el cuerpo completo de una skill bajo demanda.
 *
 * El system prompt solo llevaba el índice (nombre + cuándo usarla); aquí es donde el agente paga
 * los tokens del contenido, y solo de la skill que realmente necesita.
 */
async function toolLoadSkill(
  args: Record<string, unknown>,
  available: SkillEntry[],
  loadedThisRun: Set<string>,
  onLog: (stream: "stdout" | "stderr", chunk: string) => Promise<void>,
): Promise<string> {
  const requested = (asString(args.name, "") ?? "").trim();
  const names = available.map((s) => s.name);

  if (!requested) {
    return `Error: "name" is required. Available skills: ${names.join(", ") || "(none)"}`;
  }

  const norm = (s: string) => s.trim().toLowerCase();
  const skill =
    available.find((s) => norm(s.name) === norm(requested)) ??
    // Tolerante: los modelos pequeños a veces escriben "Skill: precios" o el nombre con guiones bajos.
    available.find((s) => norm(s.name) === norm(requested).replace(/^skill:\s*/, "").replace(/_/g, "-"));

  if (!skill) {
    await onLog("stdout", `[paperclip] load_skill: "${requested}" no existe\n`);
    return `Error: skill "${requested}" not found. Available skills: ${names.join(", ") || "(none)"}. Use the exact name.`;
  }

  if (loadedThisRun.has(skill.name)) {
    return `Skill "${skill.name}" is already loaded earlier in this conversation. Scroll up and use it — do not load it again.`;
  }

  try {
    const raw = await fs.readFile(path.join(skill.dir, "SKILL.md"), "utf8");
    const { body } = parseSkillFrontmatter(raw, skill.name);
    loadedThisRun.add(skill.name);

    // Los archivos auxiliares (plantillas, datos, scripts) no se inyectan: se listan para que el
    // agente los lea con read_file solo si los necesita. Misma idea de divulgación progresiva.
    let extras = "";
    try {
      const files = (await fs.readdir(skill.dir)).filter((f) => f !== "SKILL.md");
      if (files.length > 0) {
        extras =
          `\n\n---\nBundled files of this skill (read them with read_file ONLY if needed):\n` +
          files.map((f) => `- ${path.join(skill.dir, f)}`).join("\n");
      }
    } catch { /* sin extras */ }

    console.log(`[paperclip] load_skill: "${skill.name}" cargada (${body.length} chars)`);
    return `# Skill: ${skill.name}\n\n${body}${extras}`;
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    return `Error: could not read skill "${skill.name}": ${reason}`;
  }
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
      // Support both "parameters" (legacy) and "arguments" (OpenAI standard)
      const args = parsed.parameters ?? parsed.arguments;
      if (
        typeof parsed.name === "string" &&
        VALID_TOOL_NAMES.has(parsed.name) &&
        typeof args === "object" &&
        args !== null
      ) {
        calls.push({
          function: {
            name: parsed.name,
            arguments: args,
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

function detectApiFormat(baseUrl: string): "ollama" | "openai" {
  if (baseUrl.includes(":8080") || baseUrl.includes(":8000") || baseUrl.includes(":8090")) return "openai";
  return "ollama";
}

function toOpenAIMessages(messages: OllamaMessage[]): unknown[] {
  return messages.map((m) => {
    if (m.role === "assistant" && "tool_calls" in m && m.tool_calls && m.tool_calls.length > 0) {
      return {
        role: "assistant",
        content: m.content ?? null,
        tool_calls: m.tool_calls.map((tc, i) => ({
          id: `call_${i}`,
          type: "function",
          function: { name: tc.function.name, arguments: JSON.stringify(tc.function.arguments) },
        })),
      };
    }
    if (m.role === "tool") return { role: "tool", tool_call_id: m.tool_call_id ?? "call_0", content: m.content };
    return { role: m.role, content: m.content };
  });
}

function toOpenAITools(tools: OllamaTool[]): unknown[] {
  return tools.map((t) => ({ type: "function", function: t.function }));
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
Your Company UUID: {{companyId}} (use this in API paths, e.g. POST /api/companies/{{companyId}}/issues)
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

Continue your Paperclip work for this run.

{{#taskId}}
## MANDATORY HEARTBEAT CLOSE
Before finishing, verify both steps are done:
1. Did you complete the main action (comment, delegate, verify)?
2. Did you PATCH /api/issues/{{taskId}} with {"status":"done"} (or "blocked" if waiting on a subtask)?
You MUST execute step 2 before ending. Never finish a heartbeat without this PATCH.
{{/taskId}}`;

// ---------------------------------------------------------------------------
// Main execute function
// ---------------------------------------------------------------------------

export async function execute(ctx: AdapterExecutionContext): Promise<AdapterExecutionResult> {
  const { runId, agent, runtime, config, context, onLog, onMeta, authToken } = ctx;

  const promptTemplate = asString(config.promptTemplate, DEFAULT_PROMPT_TEMPLATE);
  const bootstrapPromptTemplate = asString(config.bootstrapPromptTemplate, "");
  const model = asString(config.model, DEFAULT_OLLAMA_LOCAL_MODEL).trim() || DEFAULT_OLLAMA_LOCAL_MODEL;
  const baseUrl = normalizeBaseUrl(asString(config.baseUrl, asString(config.host, DEFAULT_OLLAMA_BASE_URL)) ?? "");
  const apiKey = asString(config.apiKey, "");
  // Separate key for the LLM endpoint. Paperclip API auth uses the board token (apiKey),
  // but LiteLLM requires its own key (sk-...). Ollama endpoints ignore auth, so falling
  // back to apiKey there is harmless.
  //
  // Preferred: set config.llmApiKeySecret to the name of a macOS Keychain item, so the key
  // never lives in the agents table. config.llmApiKey still works as a fallback.
  const llmApiKey =
    keychainSecret(asString(config.llmApiKeySecret, "")) ||
    asString(config.llmApiKey, "") ||
    asString(config.ollamaApiKey, "") ||
    apiKey;
  const enableToolLoop = asBoolean(config.enableToolLoop, true);
  const maxToolTurns = Math.min(Math.max(1, asNumber(config.maxToolTurns, 25)), 50);
  const disableBash = asBoolean(config.disableBash, false);
  // Workers execute assigned tasks and report to superior — they don't create subtasks
  const disableSubtaskCreation = asBoolean(config.disableSubtaskCreation, false);
  const timeoutSec = Math.max(1, asNumber(config.timeoutSec, 600));
  const ollamaOptions: Record<string, unknown> = parseObject(config.ollamaOptions) ?? {};
  const enablePromptCaching = asBoolean(config.enablePromptCaching, false);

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
  const envApiKey = envConfig.PAPERCLIP_API_KEY;
  const hasExplicitApiKey =
    (typeof envApiKey === "string" && envApiKey.trim().length > 0) ||
    (envApiKey && typeof envApiKey === "object" && typeof (envApiKey as Record<string, unknown>).value === "string" && ((envApiKey as Record<string, unknown>).value as string).trim().length > 0);
  const env: Record<string, string> = { ...buildPaperclipEnv(agent) };
  env.PAPERCLIP_RUN_ID = runId;
  await onLog("stdout", `[paperclip] DEBUG context keys: ${JSON.stringify(Object.keys(context))}\n`);
  await onLog("stdout", `[paperclip] DEBUG context.taskId=${JSON.stringify(context.taskId)}\n`);
  await onLog("stdout", `[paperclip] DEBUG context.issueId=${JSON.stringify(context.issueId)}\n`);
  await onLog("stdout", `[paperclip] DEBUG envConfig.PAPERCLIP_TASK_ID=${JSON.stringify(envConfig.PAPERCLIP_TASK_ID)}\n`);

  const wakeTaskId =
    (typeof context.taskId === "string" && context.taskId.trim() && context.taskId.trim()) ||
    (typeof context.issueId === "string" && context.issueId.trim() && context.issueId.trim()) ||
    (typeof envConfig.PAPERCLIP_TASK_ID === "string" && envConfig.PAPERCLIP_TASK_ID.trim()) ||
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

  const wakeTaskKey =
    typeof context.taskKey === "string" && context.taskKey.trim() ? context.taskKey.trim() : null;

  if (wakeTaskId) env.PAPERCLIP_TASK_ID = wakeTaskId;
  if (wakeTaskKey) env.PAPERCLIP_TASK_KEY = wakeTaskKey;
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

  // Patch: Fix hardcoded /home/user pathing for local agents
  env.AGENT_HOME = agentHome || cwd;

  if (workspaceHints.length > 0) env.PAPERCLIP_WORKSPACES_JSON = JSON.stringify(workspaceHints);

  for (const [key, value] of Object.entries(envConfig)) {
    if (typeof value === "string") {
      env[key] = value;
    } else if (value && typeof value === "object" && typeof (value as Record<string, unknown>).value === "string") {
      // Paperclip stores env secrets as {type: "plain", value: "..."} — unwrap.
      // Ojo: {type:"secret_ref"|"user_secret_ref"} llegan SIN resolver (el host no los materializa
      // para este adapter), así que no traen `.value` y se ignoran aquí a propósito. Para la
      // credencial de la API de Paperclip usa `apiKeySecret` (ver abajo), no `env`.
      env[key] = (value as Record<string, unknown>).value as string;
    }
  }
  if (!hasExplicitApiKey && authToken) {
    env.PAPERCLIP_API_KEY = authToken;
  }

  const apiBase = resolveApiBase(env);
  const paperclipApiUrl = `${apiBase}/api`;
  // Precedence: an explicitly-configured env token (e.g. board token) wins over
  // ctx.authToken, because the auto-injected run JWT is rejected (401) for this
  // external adapter. Fall back to ctx.authToken, then the raw apiKey field.
  let effectiveAuthToken: string | undefined;
  let authTokenSource: string;
  // `apiKeySecret` (gemelo de `llmApiKeySecret`): nombre de un item del Llavero con la CLAVE DE
  // AGENTE de este agente. Tiene máxima prioridad porque es la única forma de que el agente firme
  // sus llamadas como él mismo: con el board token compartido, `author_agent_id` llega null y
  // Paperclip no lo reconoce como participante de las etapas de revisión (executionPolicy).
  // Va aquí y no en `env` porque el host valida `env` contra envBindingSchema y descarta lo que no
  // conoce; el resto de adapter_config pasa tal cual.
  const apiKeyFromKeychain = keychainSecret(asString(config.apiKeySecret, ""));
  if (apiKeyFromKeychain) {
    effectiveAuthToken = apiKeyFromKeychain;
    authTokenSource = "config.apiKeySecret(keychain)";
  } else if (hasExplicitApiKey && typeof env.PAPERCLIP_API_KEY === "string" && env.PAPERCLIP_API_KEY.length > 0) {
    effectiveAuthToken = env.PAPERCLIP_API_KEY;
    authTokenSource = "env.PAPERCLIP_API_KEY(explicit)";
  } else if (authToken) {
    effectiveAuthToken = authToken;
    authTokenSource = "ctx.authToken";
  } else if (typeof env.PAPERCLIP_API_KEY === "string" && env.PAPERCLIP_API_KEY.length > 0) {
    effectiveAuthToken = env.PAPERCLIP_API_KEY;
    authTokenSource = "env.PAPERCLIP_API_KEY";
  } else if (apiKey) {
    effectiveAuthToken = apiKey;
    authTokenSource = "config.apiKey";
  } else {
    effectiveAuthToken = undefined;
    authTokenSource = "NONE";
  }
  await onLog("stdout", `[paperclip] auth source=${authTokenSource} hasToken=${Boolean(effectiveAuthToken)}\n`);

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

    // Inject all extra *.md files from the instructions directory (TOOLS.md, etc.)
    if (instructionsDir) {
      const extraFiles = ["TOOLS.md", "CONTEXT.md", "MEMORY.md"];
      for (const extraFile of extraFiles) {
        const extraPath = `${instructionsDir}${extraFile}`;
        if (extraPath === instructionsFilePath) continue; // skip if same as main instructions
        try {
          const extraContents = await fs.readFile(extraPath, "utf8");
          instructionsPrefix += `---\n# ${extraFile}\n${extraContents}\n\n`;
          await onLog("stdout", `[paperclip] Loaded ${extraFile} from ${extraPath}\n`);
        } catch {
          // extra files are optional
        }
      }
    }
  }

  // --- Skills (divulgación progresiva: el prompt lleva el índice; el cuerpo se carga con load_skill) ---
  const skillsPrompt = await buildSkillsSystemPrompt(config);
  const availableSkills = await loadSkillEntries(config);
  const loadedSkillsThisRun = new Set<string>();
  if (availableSkills.length > 0) {
    // console.log → log del servidor (onLog va solo al log del run, que no se consulta fácil).
    console.log(
      `[paperclip] skills disponibles para ${agent.name} (${availableSkills.length}): ${availableSkills.map((s) => s.name).join(", ")}`,
    );
  }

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
      "a4e7a18f-f2b4-4c21-96ee-a037281167ac": JSON.stringify({ "name": "Resi Researcher", "role": "researcher", "icon": "microscope", "adapterType": "ollama_local", "adapterConfig": { "model": "llama3.1:8b", "baseUrl": "http://127.0.0.1:11434" }, "sourceIssueIds": ["a4e7a18f-f2b4-4c21-96ee-a037281167ac"] }),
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

  // --- Pre-fetch agents list ---
  let agentsContextBlock = "";
  const knownAgentIds = new Set<string>();
  type AgentRecord = { id: string; name: string; role: string };
  const knownAgentsList: AgentRecord[] = [];

  if (agent.companyId) {
    try {
      const agentsUrl = `${apiBase}/api/companies/${agent.companyId}/agents`;
      const agentsHeaders: Record<string, string> = { "Content-Type": "application/json" };
      if (effectiveAuthToken) agentsHeaders["Authorization"] = `Bearer ${effectiveAuthToken}`;
      const agentsRes = await fetch(agentsUrl, { headers: agentsHeaders });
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
            if (id) {
              knownAgentIds.add(id);
              knownAgentsList.push({ id, name, role });
            }
            return `  - ${name} (${role}) — assigneeAgentId: "${id}"`;
          });
          agentsContextBlock =
            `\n\n## VALID AGENTS — You MUST use ONLY these exact UUIDs as \`assigneeAgentId\` when creating subtasks. Any other UUID will fail with 404.\n` +
            `Company UUID: ${agent.companyId}\n` +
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
  // WhatsApp tasks (title starts with "[WhatsApp]") follow a special protocol: single-thread
  // reassign, worker responds in-thread with WhatsApp formatting, no parent notification.
  let isWhatsAppTask = false;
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
        isWhatsAppTask = issueTitle.startsWith("[WhatsApp]");
        const issueDesc = String(issueData.description ?? "");
        const issueStatus = String(issueData.status ?? "");
        const issuePriority = String(issueData.priority ?? "");
        const issueGoalId = typeof issueData.goalId === "string" ? issueData.goalId : "";
        const issueProjectId = typeof issueData.projectId === "string" ? issueData.projectId : "";
        const issueParentId = typeof issueData.parentId === "string" ? issueData.parentId : "";
        if (issueParentId) env.PAPERCLIP_PARENT_TASK_ID = issueParentId;
        let issueBlock =
          `\n\nYOUR CURRENT TASK (pre-loaded — no need to call inbox):\n` +
          `Issue UUID: ${wakeTaskId}\n` +
          `Title: ${issueTitle}\n` +
          `Status: ${issueStatus}\n` +
          (issuePriority ? `Priority: ${issuePriority}\n` : "") +
          (issueGoalId ? `goalId: ${issueGoalId}\n` : "") +
          (issueProjectId ? `projectId: ${issueProjectId}\n` : "") +
          // For WhatsApp tasks, hide the parent UUID: the worker must answer the customer in
          // THIS issue, not post to the parent (that caused responses landing on the wrong issue).
          (issueParentId && !isWhatsAppTask ? `Parent issue UUID: ${issueParentId}\n` : "") +
          `Description: ${issueDesc}\n` +
          `\nSkip the inbox check. Start working on this task immediately.\n` +
          `When you need to update this issue, use this exact UUID in API paths: ${wakeTaskId}\n` +
          (issueStatus === "todo" || issueStatus === "in_progress"
            ? `\nIMPORTANT: This issue is NOT done yet (status: ${issueStatus}). ` +
            `The description contains PENDING ACTIONS that must be executed. ` +
            `Do NOT mark it as done without first completing or delegating every listed action.\n`
            : "") +
          (disableSubtaskCreation && issueParentId && !isWhatsAppTask
            ? `\nWORKER PROTOCOL: When you finish this task:\n` +
              `1. POST /api/issues/${wakeTaskId}/comments — summary of what you did\n` +
              `2. PATCH /api/issues/${wakeTaskId} — {"status":"done"}\n` +
              `3. POST /api/issues/${issueParentId}/comments — notify superior that this subtask is complete\n`
            : "") +
          (isWhatsAppTask
            ? `\nWHATSAPP PROTOCOL: Responde al cliente en ESTE mismo issue y termina:\n` +
              `1. POST /api/issues/${wakeTaskId}/comments — {"body":"<respuesta natural al cliente, formato WhatsApp: *negrita* con UN asterisco>"}\n` +
              `2. PATCH /api/issues/${wakeTaskId} — {"status":"done"}\n` +
              `NO notifiques a ningún superior ni a ningún issue padre. Tu respuesta + el done es TODO.\n`
            : "");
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

  // --- Auto-checkout task at run start ---
  if (wakeTaskId && effectiveAuthToken) {
    // Guard: never reopen a task that is already in a terminal state. Paperclip fires
    // automatic continuation heartbeats after each comment (liveness=advanced); if the
    // auto-checkout reopened a done/cancelled task, the agent would comment again and
    // loop forever. Check the current status first and exit the heartbeat if terminal.
    try {
      const statusRes = await fetch(`${apiBase}/api/issues/${wakeTaskId}`, {
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${effectiveAuthToken}`,
        },
      });
      if (statusRes.ok) {
        const issue = await statusRes.json() as Record<string, unknown>;
        const currentStatus = typeof issue.status === "string" ? issue.status : "";
        if (currentStatus === "done" || currentStatus === "cancelled") {
          await onLog("stdout", `[paperclip] issue ${wakeTaskId} already ${currentStatus} — skipping checkout and ending heartbeat (no reopen)\n`);
          return {
            exitCode: 0,
            signal: null,
            timedOut: false,
            errorMessage: null,
            provider: "ollama",
            biller: "ollama",
            model,
            billingType: "fixed",
            costUsd: 0,
            summary: `Issue already ${currentStatus}; nothing to do.`,
          };
        }
      }
    } catch (err) {
      await onLog("stdout", `[paperclip] status pre-check failed: ${err instanceof Error ? err.message : String(err)}\n`);
    }
    try {
      const checkoutRes = await fetch(`${apiBase}/api/issues/${wakeTaskId}/checkout`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${effectiveAuthToken}`,
          "X-Paperclip-Run-Id": runId,
        },
        body: JSON.stringify({
          agentId: agent.id,
          expectedStatuses: ["todo", "in_progress", "blocked", "in_review"],
        }),
      });
      await onLog("stdout", `[paperclip] auto-checkout issue ${wakeTaskId}: HTTP ${checkoutRes.status}\n`);
    } catch (err) {
      await onLog("stdout", `[paperclip] auto-checkout failed: ${err instanceof Error ? err.message : String(err)}\n`);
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
    // Re-inject system prompt with fresh taskId on every resume
    if (systemContent.trim().length > 0) {
      if (messages[0]?.role === "system") {
        messages[0] = { role: "system", content: systemContent.trim() };
      } else {
        messages.unshift({ role: "system", content: systemContent.trim() });
      }
    }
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
    resolvedCommand: `fetch ${baseUrl}/${detectApiFormat(baseUrl) === "openai" ? "v1/chat/completions" : "api/chat"}`,
  });

  if (onMeta) {
    await onMeta({
      adapterType: "ollama_local",
      command: "fetch",
      cwd,
      commandNotes: [
        `POST ${baseUrl}/${detectApiFormat(baseUrl) === "openai" ? "v1/chat/completions" : "api/chat"}`,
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
  let subtasksCreatedThisRun = 0;
  // Mensajes-al-cliente (⟦wa⟧) ya posteados en este run. Invariante: como máximo UNO.
  let waRepliesThisRun = 0;

  const controller = new AbortController();
  const globalTimer = setTimeout(() => controller.abort(), timeoutSec * 1000);

  try {
    while (turnCount < (enableToolLoop ? maxToolTurns : 1)) {
      turnCount++;

      const apiFormat = detectApiFormat(baseUrl);
      const chatUrl = apiFormat === "openai"
        ? `${baseUrl}/v1/chat/completions`
        : `${baseUrl}/api/chat`;

      const effectiveTools = disableBash
        ? AGENT_TOOLS.filter(t => t.function.name !== "bash")
        : AGENT_TOOLS;

      const requestBody: OllamaChatRequest = {
        model,
        messages,
        stream: false,
        ...(enableToolLoop ? { tools: effectiveTools } : {}),
        ...(Object.keys(ollamaOptions).length > 0 ? { options: ollamaOptions } : {}),
      };

      const openAIMessages = toOpenAIMessages(messages) as Record<string, unknown>[];
      if (enablePromptCaching && apiFormat === "openai" && openAIMessages.length > 0 && openAIMessages[0]["role"] === "system") {
        const sysText = typeof openAIMessages[0]["content"] === "string"
          ? openAIMessages[0]["content"]
          : String(openAIMessages[0]["content"]);
        openAIMessages[0]["content"] = [
          { type: "text", text: sysText, cache_control: { type: "ephemeral" } },
        ];
      }

      const openAIMaxTokens = typeof ollamaOptions.num_predict === "number" && ollamaOptions.num_predict > 0
        ? ollamaOptions.num_predict
        : 4096;

      const requestBodyFinal: unknown = apiFormat === "openai"
        ? {
          model,
          messages: openAIMessages,
          stream: false,
          max_tokens: openAIMaxTokens,
          ...(enableToolLoop ? { tools: toOpenAITools(effectiveTools) } : {}),
        }
        : requestBody;

      // Lock POR-MODELO. Si otro agente tiene tomado este mismo (baseUrl+model), esperamos
      // una ventana acotada; si no se libera, cortamos el heartbeat LIMPIO (exitCode 0) en
      // vez de reventar → el host no re-encola y el agente reintenta en el próximo ciclo.
      const modelLockKey = `${baseUrl}::${model}`;
      const modelLockWaitMs = asNumber(config.modelLockWaitMs, 90_000);
      try {
        await acquireModelLock(modelLockKey, modelLockWaitMs, onLog);
      } catch (lockErr) {
        if (lockErr instanceof ModelLockBusyError) {
          await onLog(
            "stdout",
            `[model-lock] ${modelLockKey} ocupado — heartbeat omitido limpio (turn ${turnCount})\n`,
          );
          return {
            exitCode: 0, signal: null, timedOut: false,
            provider: "ollama", biller: "ollama", model, billingType: "fixed", costUsd: 0,
          };
        }
        throw lockErr;
      }

      let parsed: OllamaChatResponse;
      try {
        const headers: Record<string, string> = { "Content-Type": "application/json" };
        if (llmApiKey) {
          headers["Authorization"] = `Bearer ${llmApiKey}`;
        }

        const res = await fetch(chatUrl, {
          method: "POST",
          headers,
          body: JSON.stringify(requestBodyFinal),
          signal: controller.signal,
        });


        const rawText = await res.text();
        let rawParsed: unknown;
        try {
          rawParsed = JSON.parse(rawText);
        } catch {
          return {
            exitCode: 1, signal: null, timedOut: false,
            errorMessage: `Server returned non-JSON (turn ${turnCount}, HTTP ${res.status}): ${rawText.slice(0, 500)}`,
            provider: "ollama", biller: "ollama", model, billingType: "fixed", costUsd: 0,
          };
        }

        if (apiFormat === "openai") {
          const oai = rawParsed as Record<string, unknown>;
          const choice = (oai.choices as Record<string, unknown>[])?.[0];
          const msg = choice?.message as Record<string, unknown> | undefined;
          const oaiToolCalls = Array.isArray(msg?.tool_calls)
            ? (msg!.tool_calls as Record<string, unknown>[]).map((tc) => ({
              function: {
                name: (tc.function as Record<string, unknown>).name as string,
                arguments: typeof (tc.function as Record<string, unknown>).arguments === "string"
                  ? JSON.parse((tc.function as Record<string, unknown>).arguments as string)
                  : (tc.function as Record<string, unknown>).arguments,
              },
            }))
            : undefined;
          parsed = {
            model: oai.model as string ?? model,
            message: {
              role: "assistant",
              content: msg?.content as string ?? "",
              ...(oaiToolCalls ? { tool_calls: oaiToolCalls } : {}),
            },
            prompt_eval_count: (oai.usage as Record<string, unknown>)?.prompt_tokens as number ?? 0,
            eval_count: (oai.usage as Record<string, unknown>)?.completion_tokens as number ?? 0,
            done: true,
          };
        } else {
          parsed = rawParsed as OllamaChatResponse;
        }

        if (!res.ok) {
          const errMsg = parsed.error ?? rawText.slice(0, 400);
          return {
            exitCode: 1, signal: null, timedOut: false,
            errorMessage: `Server HTTP ${res.status} (turn ${turnCount}): ${errMsg}`,
            provider: "ollama", biller: "ollama", model, billingType: "fixed", costUsd: 0,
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
      } finally {
        releaseModelLock(modelLockKey, onLog);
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

      for (const [callIdx, call] of toolCalls.entries()) {
        const toolCallId = (call as { id?: string }).id ?? `call_${callIdx}`;
        const toolName = call.function.name;
        let toolArgs = call.function.arguments ?? {};
        let toolResult: string;

        switch (toolName) {
          case "load_skill":
            toolResult = await toolLoadSkill(toolArgs, availableSkills, loadedSkillsThisRun, onLog);
            break;
          case "read_file":
            toolResult = await toolReadFile(toolArgs, cwd, onLog);
            break;
          case "write_file":
            toolResult = await toolWriteFile(toolArgs, cwd, onLog);
            break;
          case "bash":
            if (disableBash) {
              await onLog("stdout", `[paperclip] bash blocked (disableBash=true for this agent)\n`);
              toolResult =
                `Error: bash is disabled for this agent.\n` +
                `You are a strategic agent — do NOT execute commands directly.\n` +
                `Delegate technical work via paperclip_api: POST /api/companies/${agent.companyId}/issues\n` +
                `Assign the task to the appropriate agent using their UUID from the VALID AGENTS list.`;
            } else {
              toolResult = await toolBash(toolArgs, cwd, env, onLog);
            }
            break;
          case "paperclip_api": {
            const patchMethod = (asString(toolArgs.method, "") ?? "").toUpperCase();
            const patchPath = asString(toolArgs.path, "") ?? "";
            let patchBodyRaw = toolArgs.body;
            let patchBodyStr = typeof patchBodyRaw === "string"
              ? patchBodyRaw
              : typeof patchBodyRaw === "object" && patchBodyRaw !== null
                ? JSON.stringify(patchBodyRaw)
                : "";

            // Intercept premature PATCH done on the agent's own task
            const isOwnTaskPatch =
              patchMethod === "PATCH" &&
              wakeTaskId &&
              patchPath.includes(wakeTaskId);

            let patchBody: Record<string, unknown> = {};
            try { patchBody = JSON.parse(patchBodyStr); } catch { /* ignore */ }

            const isMarkingDone = patchBody.status === "done";


            // --- Validate & auto-correct assigneeAgentId before POST /issues ---
            if (
              patchMethod === "POST" &&
              agent.companyId &&
              patchPath.endsWith("/issues") &&
              patchBodyStr &&
              knownAgentIds.size > 0
            ) {
              let postBody: Record<string, unknown> = {};
              try { postBody = JSON.parse(patchBodyStr); } catch { /* ignore */ }
              const assigneeId = typeof postBody.assigneeAgentId === "string" ? postBody.assigneeAgentId : "";
              if (assigneeId && !knownAgentIds.has(assigneeId)) {
                // Try to auto-correct by matching task title/description against agent names
                const taskTitle = typeof postBody.title === "string" ? postBody.title.toLowerCase() : "";
                const taskDesc = typeof postBody.description === "string" ? postBody.description.toLowerCase() : "";
                const searchText = `${taskTitle} ${taskDesc}`;
                const searchTokens = searchText.split(/\s+/).filter(t => t.length > 2);

                let bestMatch: AgentRecord | null = null;
                let bestScore = 0;
                for (const ag of knownAgentsList) {
                  if (ag.id === agent.id) continue; // skip self
                  const agTokens = [...ag.name.toLowerCase().split(/[\s+_\-+]+/), ag.role.toLowerCase()].filter(k => k.length > 2);
                  // Substring match in both directions: agent keyword in text OR text token in agent keyword
                  const score = agTokens.reduce((s, kw) =>
                    s + (searchText.includes(kw) || searchTokens.some(t => kw.includes(t)) ? 1 : 0), 0);
                  if (score > bestScore) { bestScore = score; bestMatch = ag; }
                }

                if (bestMatch && bestScore > 0) {
                  await onLog("stdout", `[paperclip] Auto-corrected assigneeAgentId "${assigneeId}" → "${bestMatch.id}" (${bestMatch.name})\n`);
                  postBody.assigneeAgentId = bestMatch.id;
                  patchBodyStr = JSON.stringify(postBody);
                  toolArgs = { ...toolArgs, body: patchBodyStr };
                } else {
                  await onLog("stdout", `[paperclip] BLOCKED hallucinated assigneeAgentId: ${assigneeId}\n`);
                  const validList = knownAgentsList.map(ag => `  - "${ag.id}" → ${ag.name}`).join("\n");
                  toolResult =
                    `Error: assigneeAgentId "${assigneeId}" does not exist.\n` +
                    `Could not auto-correct — the task title/description did not match any agent name.\n` +
                    `Choose the correct agent from this list and retry:\n${validList}`;
                  messages.push({ role: "tool", content: toolResult, tool_call_id: toolCallId });
                  continue;
                }
              }
            }

            // --- WhatsApp: block duplicate subtask creation (exactly ONE per follow-up run) ---
            if (
              isWhatsAppTask &&
              patchMethod === "POST" &&
              patchPath.endsWith("/issues") &&
              subtasksCreatedThisRun >= 1
            ) {
              await onLog("stdout", `[paperclip] WhatsApp: blocked duplicate subtask (already created ${subtasksCreatedThisRun} this run)\n`);
              toolResult =
                `Ya creaste la subtarea para esta conversación de WhatsApp en este run. ` +
                `NO crees otra. Cierra tu tarea de intake ahora: PATCH /api/issues/${wakeTaskId} {"status":"done"}.`;
              messages.push({ role: "tool", content: toolResult, tool_call_id: toolCallId });
              continue;
            }

            // --- WhatsApp: normalizar el cuerpo de los comentarios ---
            // (1) **negrita** (markdown) → *negrita* (WhatsApp).
            // (2) Prefijo ⟦wa⟧ en las respuestas de los WORKERS. El plugin solo envía al cliente
            //     los comentarios que empiezan con ese sentinela, y los modelos locales (qwen) lo
            //     olvidan a menudo: sin esto, la respuesta se pierde y el cliente se queda con el
            //     acuse y nada más. Solo aplica a workers (disableSubtaskCreation === true): los
            //     comentarios del CCO son instrucciones internas y NO deben salir al cliente.
            if (isWhatsAppTask && patchMethod === "POST" && /\/comments\/?$/.test(patchPath) && patchBodyStr) {
              try {
                const cb = JSON.parse(patchBodyStr) as Record<string, unknown>;
                let changed = false;
                for (const f of ["body", "text", "content", "message"]) {
                  if (typeof cb[f] !== "string") continue;
                  let value = cb[f] as string;

                  if (value.includes("**")) {
                    value = value.replace(/\*\*(.+?)\*\*/g, "*$1*");
                    changed = true;
                    await onLog("stdout", `[paperclip] WhatsApp: normalized **bold** → *bold*\n`);
                  }

                  if (disableSubtaskCreation && !value.trimStart().startsWith(WA_SENTINEL)) {
                    value = `${WA_SENTINEL} ${value.trimStart()}`;
                    changed = true;
                    await onLog("stdout", `[paperclip] WhatsApp: added missing ${WA_SENTINEL} prefix to worker reply\n`);
                  }

                  if (changed) cb[f] = value;
                }
                if (changed) {
                  patchBodyStr = JSON.stringify(cb);
                  toolArgs = { ...toolArgs, body: patchBodyStr };
                }

                // --- Un solo mensaje al cliente por run ---
                // Cada comentario ⟦wa⟧ se convierte en un WhatsApp real. Los modelos tienden a
                // repetir el acuse (visto: el CCO posteaba el saludo dos veces), y el cliente
                // recibía el mismo mensaje duplicado. Bloqueamos el segundo.
                const bodyOut = String(cb.body ?? cb.text ?? cb.content ?? cb.message ?? "");
                if (bodyOut.trimStart().startsWith(WA_SENTINEL)) {
                  if (waRepliesThisRun >= 1) {
                    await onLog("stdout", `[paperclip] WhatsApp: blocked duplicate ⟦wa⟧ reply (already sent 1 this run)\n`);
                    toolResult =
                      `Ya enviaste tu mensaje al cliente en este run. NO envíes otro (el cliente recibiría un duplicado). ` +
                      `Cierra la tarea ahora: PATCH /api/issues/${wakeTaskId} {"status":"done"}.`;
                    messages.push({ role: "tool", content: toolResult, tool_call_id: toolCallId });
                    continue;
                  }
                  waRepliesThisRun++;
                }
              } catch { /* ignore */ }
            }

            toolResult = await toolPaperclipApi(toolArgs, apiBase, effectiveAuthToken, onLog, env);

            // Track subtask creation: POST /api/companies/{id}/issues (only count HTTP 2xx)
            if (
              patchMethod === "POST" &&
              agent.companyId &&
              patchPath === `/api/companies/${agent.companyId}/issues` &&
              !toolResult.startsWith("Error") &&
              !toolResult.startsWith("API call failed") &&
              toolResult.includes('"id"') &&
              !toolResult.includes('"error"')
            ) {
              subtasksCreatedThisRun++;
              await onLog("stdout", `[paperclip] Subtask created (total this run: ${subtasksCreatedThisRun})\n`);
            }
            // --- Auto-release REMOVED ---
            // Previously, when an agent marked its own task done we called
            // POST /api/issues/{id}/release. That endpoint (svc.release) UNCONDITIONALLY
            // resets the issue to { status: "todo", assigneeAgentId: null, executionRunId: null },
            // ignoring the {disposition:"done"} body. So the release reverted the just-completed
            // task back to "todo" and unassigned it, which made Paperclip's assignment recovery
            // re-wake the agent → checkout → done → release → todo … an infinite reopen loop.
            // The agent's PATCH {status:"done"} already completes the task and Paperclip clears
            // the execution lock at run end, so no release is needed. Do NOT release on done.

            // --- Worker: after marking own task done, inject "notify superior" prompt ---
            // Skipped for WhatsApp tasks: the worker answers the customer in-thread and stops,
            // it must NOT notify any superior/parent.
            if (
              disableSubtaskCreation &&
              !isWhatsAppTask &&
              isOwnTaskPatch &&
              isMarkingDone &&
              !toolResult.startsWith("Error") &&
              !toolResult.startsWith("API call failed") &&
              !toolResult.includes('"error"')
            ) {
              const parentTaskId = env.PAPERCLIP_PARENT_TASK_ID;
              if (parentTaskId) {
                await onLog("stdout", `[paperclip] Worker marked done — injecting parent notification prompt\n`);
                messages.push({
                  role: "user",
                  content:
                    `Your task is now marked done. Your final required step is to notify your superior.\n` +
                    `Post a completion report on the parent issue:\n` +
                    `  paperclip_api POST /api/issues/${parentTaskId}/comments\n` +
                    `  body: {"body": "## ✅ Subtask completed\\n\\n**Task:** ${wakeTaskId}\\n\\n**What was done:** [brief summary of your work]\\n\\n**Result:** [outcome, files, or deliverable]\\n\\nYou can now close this subtask from the parent view."}\n` +
                    `Execute this POST call now.`,
                });
              }
            }

            break;
          }
          default:
            toolResult = `Error: unknown tool "${toolName}"`;
            await onLog("stdout", `[tool] Unknown tool requested: ${toolName}\n`);
        }

        messages.push({ role: "tool", content: toolResult, tool_call_id: toolCallId });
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
