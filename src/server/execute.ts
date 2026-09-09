import fs from "node:fs/promises";
import path from "node:path";
import crypto from "node:crypto";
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
        "Read the contents of a file on the local filesystem, with line numbers prefixed as \"N→\". " +
        "The \"N→\" prefix is NOT part of the file — never copy it into content you write. " +
        "Use the line numbers to target edits precisely (sed, python) instead of rewriting the whole file. " +
        "Reading the same unchanged file twice in one run returns a short notice instead of the content: " +
        "it is already earlier in your context. To re-check a specific part, use bash (grep -n, sed -n).",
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
        "Run a shell command in the workspace directory. Use this to execute scripts, run CLI tools (e.g. curl, python3, ffmpeg), check the environment, or perform any system task. Commands run with a 40-minute timeout, so long jobs (image or video generation, which queue on a shared GPU) are expected to take several minutes — wait for them instead of giving up or retrying.",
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

/**
 * Estado de lecturas de un run: ruta absoluta -> huella del contenido leído.
 * Sirve para no reinyectar el mismo archivo en el contexto una y otra vez.
 */
type ReadState = { hash: string; turn: number; lines: number };

function hashContent(s: string): string {
  return crypto.createHash("sha1").update(s).digest("hex").slice(0, 12);
}

/**
 * Numera las líneas para que el modelo tenga contenido Y coordenadas en la misma
 * respuesta. Sin esto tiene que alternar `grep -n` (da la línea) con `read_file`
 * (da el texto), y termina releyendo el archivo entero varias veces por run.
 * El separador `→` no aparece en código normal: hace evidente que el número no
 * es parte del archivo.
 */
function numberLines(content: string): string {
  const lines = content.split("\n");
  const width = String(lines.length).length;
  return lines.map((l, i) => `${String(i + 1).padStart(width, " ")}→${l}`).join("\n");
}

async function toolReadFile(
  args: Record<string, unknown>,
  cwd: string,
  onLog: AdapterExecutionContext["onLog"],
  readState?: Map<string, ReadState>,
  currentTurn?: number,
): Promise<string> {
  const rawPath = asString(args.path, "") || asString(args.file_path, "") || asString(args.filepath, "");
  if (!rawPath) return "Error: path is required";
  const resolved = path.isAbsolute(rawPath) ? rawPath : path.resolve(cwd, rawPath);
  try {
    const content = await fs.readFile(resolved, "utf8");
    const hash = hashContent(content);
    const prev = readState?.get(resolved);

    // Ya lo leyó en este run y NO cambió: devolver un aviso corto en vez de
    // reinyectar el archivo. Releer 50 KB siete veces llena la ventana de
    // contexto sin aportar un solo dato nuevo.
    if (prev && prev.hash === hash) {
      await onLog(
        "stdout",
        `[tool:read_file] ${resolved} SIN CAMBIOS desde el turno ${prev.turn} — no se reinyecta (${content.length} chars ahorrados)\n`,
      );
      return (
        `Ya leíste este archivo en el turno ${prev.turn} de este run y NO cambió desde entonces ` +
        `(${prev.lines} líneas, huella ${hash}).\n\n` +
        `El contenido sigue en tu contexto más arriba: buscalo ahí en vez de volver a leerlo.\n\n` +
        `Si necesitás ubicar algo puntual, usá bash sobre líneas concretas:\n` +
        `  grep -n "loQueBuscás" ${rawPath}\n` +
        `  sed -n '120,150p' ${rawPath}\n\n` +
        `Si ya lo editaste y querés confirmar el cambio, pedí un veredicto en vez del archivo:\n` +
        `  node --check ${rawPath}\n` +
        `  git diff --stat -- ${rawPath}`
      );
    }

    const numbered = numberLines(content);
    readState?.set(resolved, {
      hash,
      turn: currentTurn ?? 0,
      lines: content.split("\n").length,
    });
    await onLog("stdout", `[tool:read_file] ${resolved} (${content.length} chars)\n`);
    return (
      `[Las líneas van numeradas como "N→". El "N→" NO es parte del archivo: ` +
      `no lo copies si escribís contenido.]\n\n${numbered}`
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    await onLog("stdout", `[tool:read_file] Error reading ${resolved}: ${msg}\n`);
    return `Error reading file: ${msg}`;
  }
}

// ── Guardia de workspace ───────────────────────────────────────────
// Cuando el agente corre en un worktree aislado, tiene PROHIBIDO tocar el
// checkout principal: ese árbol lo comparten el humano y los demás agentes, y
// el daño sobrevive entre runs (si el run topa el límite de turnos y lo
// despiertan, relee el archivo que ya rompió y le apila otro intento encima).
//
// La prohibición ya estaba escrita en AGENTS.md y en la descripción de la
// tarea. No alcanzó: el 27-ago-2026 el worker de ONEA-774 escribió a mano
// `<raíz>/src/db.js` en cuatro runs seguidos, aun con la regla recién
// actualizada. El motivo es que para prohibir la ruta hay que NOMBRARLA, y en
// un modelo de atención lineal el token de la ruta sobrevive mejor que la
// negación que lo acompaña. Prohibir por prosa enseña la ruta.
//
// Por eso el límite es mecánico: el comando no llega a ejecutarse.
function escaparRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Raíz del checkout principal, o null si el cwd no es un worktree de Paperclip. */
function checkoutPrincipalDe(cwd: string): string | null {
  const marca = "/.paperclip/worktrees/";
  const i = cwd.indexOf(marca);
  return i === -1 ? null : cwd.slice(0, i);
}

/**
 * Devuelve el mensaje de rechazo si `texto` nombra el checkout principal, o
 * null si está limpio. Las rutas que apuntan a un worktree son legítimas.
 */
function violaWorkspace(texto: string, cwd: string): string | null {
  const raiz = checkoutPrincipalDe(cwd);
  if (!raiz) return null; // fuera de un worktree no hay nada que aislar
  // La raíz seguida de cualquier cosa que NO sea el segmento de worktrees.
  const re = new RegExp(`${escaparRegExp(raiz)}(?!/\\.paperclip/worktrees/)(/[^\\s"'\`;|&)]*)?`, "g");
  const encontrado = texto.match(re);
  if (!encontrado?.length) return null;

  const ofensor = encontrado[0];
  const relativa = ofensor.startsWith(`${raiz}/`) ? ofensor.slice(raiz.length + 1) : ".";
  return [
    "RECHAZADO por el guardia de workspace: el comando apunta al checkout principal,",
    "que comparten el humano y los demás agentes. No se ejecutó nada.",
    "",
    `Tu workspace es: ${cwd}`,
    "",
    `Escribiste una ruta absoluta a otro árbol. Usá la ruta RELATIVA: ${relativa}`,
    "",
    "El nombre del archivo que trae la tarea te dice CUÁL archivo es, no DÓNDE",
    "escribirlo. El dónde siempre es tu directorio actual.",
  ].join("\n");
}

/**
 * Fraccion del tamaño original por debajo de la cual una sobrescritura se
 * considera truncamiento y no edicion. 0.6 deja pasar un reformateo o un
 * recorte legitimo, y corta el caso real: 8.185 sobre 91.315 es 9%.
 */
const FRACCION_MINIMA = 0.6;

async function toolWriteFile(
  args: Record<string, unknown>,
  cwd: string,
  onLog: AdapterExecutionContext["onLog"],
): Promise<string> {
  const rawPath = asString(args.path, "") || asString(args.file_path, "") || asString(args.filepath, "");
  const content = typeof args.content === "string" ? args.content : typeof args.text === "string" ? args.text : "";
  if (!rawPath) return "Error: path is required";
  const resolved = path.isAbsolute(rawPath) ? rawPath : path.resolve(cwd, rawPath);
  const fueraDelWorkspace = violaWorkspace(resolved, cwd);
  if (fueraDelWorkspace) {
    await onLog("stdout", `[tool:write_file] RECHAZADO (fuera del workspace): ${resolved}\n`);
    return fueraDelWorkspace;
  }
  // ── Guardia de truncamiento ────────────────────────────────────────
  // AGENTS.md lo dice en una tabla, en negrita, como REGLA DURA: archivo nuevo
  // → write_file; archivo que YA EXISTE → bash con sed o python. Y aun asi:
  //   - 26-ago-2026: un worker dejo api.js en 670 chars. Tenia 51.879.
  //   - 09-sep-2026 (ONEA-828): leyo src/db.js (91.315 chars), gasto once
  //     turnos en `git status`/`git log` sin editar nada, y en el turno 13 lo
  //     sobrescribio con 8.185 chars. Perdio los 2017 renglones del medio,
  //     reporto "seis inserciones aplicadas, sigue compilando" y marco `done`.
  //     La guardia de integridad no lo vio porque el resto SI compilaba.
  //
  // Por eso el umbral es de TAMAÑO y no de sintaxis: un archivo truncado puede
  // ser JavaScript perfectamente valido. Solo se rechaza el encogimiento
  // brusco: reescribir un archivo a un tamaño parecido sigue permitido, y
  // crear uno nuevo no toca esta guardia.
  let previo: string | null = null;
  try { previo = await fs.readFile(resolved, "utf8"); } catch { previo = null; }
  if (previo !== null && previo.length > 0 && content.length < previo.length * FRACCION_MINIMA) {
    const pct = Math.round((content.length / previo.length) * 100);
    await onLog(
      "stdout",
      `[tool:write_file] RECHAZADO (truncaria ${resolved}: ${previo.length} → ${content.length} chars, ${pct}%)\n`,
    );
    return (
      `RECHAZADO: no se escribio nada.\n\n` +
      `${path.relative(cwd, resolved) || resolved} tiene ${previo.length} caracteres y ` +
      `estabas por dejarlo en ${content.length} (${pct}%). Eso borra el resto del archivo.\n\n` +
      `write_file SOBRESCRIBE todo: para modificar un archivo que ya existe hay que editarlo ` +
      `en el lugar, con bash. Reemplazar un texto puntual:\n` +
      `  sed -i '' "s/textoViejo/textoNuevo/" ${path.relative(cwd, resolved) || resolved}\n\n` +
      `Insertar un bloque por anclaje (idempotente), o cualquier cambio mas grande: usa el ` +
      `script de python de tu AGENTS.md, seccion "Editar un archivo que YA EXISTE".\n\n` +
      `Si de verdad querias vaciar el archivo, no es esta tarea: pará y comentalo en el issue.`
    );
  }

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

// ── Guardia de integridad ──────────────────────────────────────────
// Enumerar comandos prohibidos es un juego que no se gana. Le prohibimos `>>`,
// le prohibimos `write_file` sobre archivos existentes, le prohibimos las rutas
// absolutas — y el 27-ago-2026 inventó una cuarta forma que ninguna regla cubría:
//
//   head -n 724 src/db.js > p1 && tail -n +821 src/db.js > p2 && cat p1 blq p2 > nuevo
//
// Las líneas 725-820 se evaporaron: 122 líneas, 5 funciones completas, SyntaxError.
// Corrió `node --check` dos veces, lo vio fallar las dos, y siguió cortando el mismo
// archivo roto. Nunca se le ocurrió `git checkout --` para recuperarse.
//
// Así que no enumeramos técnicas: hacemos cumplir un INVARIANTE. Después de cada
// comando, todo archivo .js/.jsx rastreado que haya cambiado tiene que seguir
// parseando. Si no parsea, lo restauramos desde git y se lo decimos. Esto cubre
// también las técnicas que todavía no inventó.
const EXT_PARSEABLE = /\.(js|jsx|cjs|mjs)$/;

function ejecutar(cmd: string, cwd: string): string | null {
  try {
    return execFileSync("/bin/sh", ["-c", cmd], { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
  } catch {
    return null;
  }
}

/** Archivos .js rastreados por git que difieren de HEAD. */
function jsModificados(cwd: string): string[] {
  const salida = ejecutar("git diff --name-only HEAD --", cwd);
  if (salida === null) return []; // sin git: no hay red de seguridad que ofrecer
  return salida.split("\n").filter((f) => f && EXT_PARSEABLE.test(f));
}

/**
 * Restaura los archivos que el comando dejó sin parsear y devuelve el aviso,
 * o null si todo quedó sano.
 */
function restaurarRotos(cwd: string, antesRotos: Set<string>): string | null {
  const rotos: string[] = [];
  for (const archivo of jsModificados(cwd)) {
    // Un archivo que YA estaba roto antes de este comando no es culpa de este
    // comando: puede estar arreglándolo a medias. Solo actuamos sobre lo nuevo.
    if (antesRotos.has(archivo)) continue;
    const abs = path.resolve(cwd, archivo);
    if (ejecutar(`node --check ${JSON.stringify(abs)}`, cwd) === null) rotos.push(archivo);
  }
  if (!rotos.length) return null;

  const restaurados: string[] = [];
  for (const archivo of rotos) {
    if (ejecutar(`git checkout -- ${JSON.stringify(archivo)}`, cwd) !== null) restaurados.push(archivo);
  }
  return [
    "⚠️ TU COMANDO DEJÓ UN ARCHIVO QUE NO COMPILA. Lo restauré desde git.",
    "",
    `Archivos: ${rotos.join(", ")}`,
    restaurados.length === rotos.length
      ? "Estado: revertidos al contenido de HEAD. Tus cambios en ellos SE PERDIERON."
      : `Estado: revertí ${restaurados.join(", ") || "ninguno"}; los demás siguen rotos.`,
    "",
    "Casi siempre es cirugía por número de línea: `head -n N`, `tail -n +M`, `sed -n 'a,bp'`",
    "y después `cat` para rearmar. Si los números no encajan exactamente, el pedazo del",
    "medio desaparece sin que nada te avise.",
    "",
    "Insertá por ANCLAJE (el script de python de tu AGENTS.md): busca un texto único y",
    "escribe alrededor. No depende de números de línea, así que no puede perder nada.",
  ].join("\n");
}

/**
 * Verbos que solo LEEN. La lista es corta a proposito: ante la duda, no se
 * cachea. Un falso positivo aca significa devolverle al modelo una salida
 * vieja de algo que si cambio, que es mucho peor que dejarlo repetir.
 */
const VERBOS_LECTURA = new Set([
  "grep", "rg", "cat", "bat", "head", "tail", "wc", "ls", "eza", "pwd", "find", "fd", "echo", "stat",
]);

/**
 * `read_file` ya evita reinyectar un archivo sin cambios, pero el modelo esquiva
 * esa guardia yendo por bash: en ONEA-816 releyo las MISMAS cuatro lineas once
 * veces con `sed -n`. La huella tiene que cubrir tambien este camino.
 *
 * Conservador por diseño: cualquier redireccion, sustitucion, encadenamiento o
 * bandera de escritura descarta el comando. Solo se cachea lo que es
 * inequivocamente de lectura.
 */
function esSoloLectura(cmd: string): boolean {
  if (/[>;&]|\$\(|`|\bsudo\b/.test(cmd)) return false;
  const segmentos = cmd.split("|").map((s) => s.trim()).filter(Boolean);
  if (segmentos.length === 0) return false;
  return segmentos.every((seg) => {
    const partes = seg.split(/\s+/);
    const verbo = partes[0];
    if (verbo === "sed") return partes.includes("-n") && !seg.includes("-i");
    if (verbo === "git") return ["diff", "status", "log", "show"].includes(partes[1] ?? "");
    if (verbo === "node") return partes.includes("--check");
    return VERBOS_LECTURA.has(verbo ?? "");
  });
}

type BashCache = Map<string, { salida: string; turno: number }>;

/**
 * Umbral de borrado a partir del cual un diff deja de parecer una edicion
 * dirigida. Debajo de esto, revertir destruye trabajo bueno.
 */
const BORRADAS_SOSPECHOSAS = 50;

/**
 * AGENTS.md le da `git checkout -- <archivo>` como red de seguridad para cuando
 * reescribio un archivo entero sin querer. El modelo la dispara con diffs SANOS:
 * el 08-sep-2026 lo hizo con `4 4` (ONEA-816) y con `3 0` (ONEA-817), los dos
 * exactamente lo pedido. Se borro su propio trabajo y lo rehizo — unos cinco
 * turnos por run tirados por una regla de seguridad mal aplicada.
 *
 * La prosa no puede decidir esto porque el umbral depende del diff real, que
 * solo se conoce en el momento. Aca si se puede: se mide y se rechaza.
 * Un diff grande de verdad SI se revierte: la guardia protege el trabajo sano,
 * no impide la recuperacion.
 */
function revertirDestructiva(command: string, cwd: string): string | null {
  const m = command.match(/^\s*git\s+checkout\s+(?:--\s+)?(?!-)(\S+)\s*$/);
  if (!m) return null;
  const archivo = m[1].replace(/^["']|["']$/g, "");
  if (archivo === "." || archivo === "--") return null;

  const salida = ejecutar(`git diff --numstat -- ${JSON.stringify(archivo)}`, cwd);
  if (salida === null) return null;             // no es git, o no se pudo medir

  // Diff vacio: o el archivo no tiene cambios, o el argumento era una rama y no
  // un archivo. En los dos casos el checkout es inofensivo — no se bloquea.
  const linea = salida.trim().split("\n")[0] ?? "";
  if (!linea) return null;

  const campos = linea.split("\t");
  const borradas = Number(campos[1]);
  if (!Number.isFinite(borradas)) return null;  // sin datos, no se bloquea
  if (borradas >= BORRADAS_SOSPECHOSAS) return null;  // reescritura real: dejalo revertir

  return (
    `RECHAZADO: no se ejecuto el checkout.\n\n` +
    `Tu diff de ${archivo} es "${campos[0]} insertadas, ${campos[1]} borradas". ` +
    `Eso es una edicion dirigida, no una reescritura accidental: revertirla te borra ` +
    `trabajo bueno y te obliga a rehacerlo desde cero.\n\n` +
    `El checkout es para cuando reescribiste el archivo sin querer, que se ve como ` +
    `cientos de lineas borradas (el umbral es ${BORRADAS_SOSPECHOSAS}).\n\n` +
    `Si querias comprobar que el cambio quedo bien, pedí un veredicto:\n` +
    `  git diff -- ${archivo}\n` +
    `  node --check ${archivo}`
  );
}

async function toolBash(
  args: Record<string, unknown>,
  cwd: string,
  env: Record<string, string>,
  onLog: AdapterExecutionContext["onLog"],
  cache?: BashCache,
  turnoActual?: number,
): Promise<string> {
  // Accept both "command" and "cmd" — smaller models sometimes use the short form
  const command = asString(args.command, "") || asString(args.cmd, "");
  if (!command) return "Error: command is required";
  await onLog("stdout", `[tool:bash] $ ${command}\n`);

  const soloLectura = esSoloLectura(command);
  if (cache) {
    if (soloLectura) {
      const previo = cache.get(command);
      if (previo) {
        await onLog(
          "stdout",
          `[tool:bash] IDENTICO al turno ${previo.turno} y nada se modifico desde entonces — no se re-ejecuta\n`,
        );
        return (
          `Ya corriste este comando EXACTO en el turno ${previo.turno} de esta corrida, y desde ` +
          `entonces no modificaste nada. La salida fue:\n\n${previo.salida}\n\n` +
          `Repetirlo no puede darte un resultado distinto. Si estabas verificando algo, ya lo ` +
          `verificaste: decidí y seguí. Si necesitás otro dato, pedí OTRA cosa.`
        );
      }
    } else {
      // Algo pudo cambiar: toda lectura previa queda sospechosa.
      cache.clear();
    }
  }
  const fueraDelWorkspace = violaWorkspace(command, cwd);
  if (fueraDelWorkspace) {
    await onLog("stdout", "[tool:bash] RECHAZADO (apunta al checkout principal)\n");
    return fueraDelWorkspace;
  }

  const revertida = revertirDestructiva(command, cwd);
  if (revertida) {
    await onLog("stdout", `[tool:bash] RECHAZADO (revertiria un cambio sano)\n`);
    return revertida;
  }
  // Foto de qué estaba roto ANTES, para no culpar a este comando de daño ajeno.
  const rotosAntes = new Set(
    jsModificados(cwd).filter((f) => ejecutar(`node --check ${JSON.stringify(path.resolve(cwd, f))}`, cwd) === null),
  );
  try {
    const { stdout, stderr } = await execFileAsync("/bin/sh", ["-c", command], {
      cwd,
      env: { ...process.env, ...env } as NodeJS.ProcessEnv,
      // 40 min. ComfyUI es un recurso compartido y encola: un run_producto_escena.sh
      // espera turno para DOS trabajos (escena + armonizado). Con 15 min se cortaba
      // a mitad y el agente reportaba un fallo que no existia.
      timeout: 2_400_000,
      maxBuffer: 1024 * 1024 * 4, // 4MB
    });
    const output = [stdout, stderr].filter(Boolean).join("\n").trim();
    if (output) await onLog("stdout", `${output}\n`);
    const aviso = restaurarRotos(cwd, rotosAntes);
    if (aviso) {
      // Hubo restauracion: el arbol cambio, la cache ya no vale.
      cache?.clear();
      await onLog("stdout", "[tool:bash] INTEGRIDAD: archivo sin compilar, restaurado desde git\n");
      return `${output || "(no output)"}\n\n${aviso}`;
    }
    const salida = output || "(no output)";
    // Solo se cachea lo que salio BIEN: un fallo puede ser transitorio y el
    // reintento es legitimo.
    if (cache && soloLectura) cache.set(command, { salida, turno: turnoActual ?? 0 });
    return salida;
  } catch (err: unknown) {
    const execErr = err as { stdout?: string; stderr?: string; message?: string };
    const output = [execErr.stdout, execErr.stderr].filter(Boolean).join("\n").trim();
    const msg = output || execErr.message || String(err);
    await onLog("stdout", `[tool:bash] Error: ${msg}\n`);
    // Un comando que falla igual puede haber dejado el archivo a medio escribir.
    const aviso = restaurarRotos(cwd, rotosAntes);
    if (aviso) {
      await onLog("stdout", "[tool:bash] INTEGRIDAD: archivo sin compilar, restaurado desde git\n");
      return `Command failed: ${msg}\n\n${aviso}`;
    }
    return `Command failed: ${msg}`;
  }
}

// Directorio donde aterrizan las piezas terminadas. Es el unico lugar que esta
// verificacion mira: no intenta validar rutas arbitrarias.
const DIR_ENTREGABLES = "/Users/marthariveros/marca-onedigital/generadas";

// Nombres de salida de ComfyUI: instagram_post_00025_.png, armonizada_00012_.png
const RE_SALIDA_COMFY = /\b[A-Za-z0-9_-]+_\d{4,6}_\.(?:png|jpe?g|webp)\b/g;
const RE_RUTA_ABS = /\/Users\/[A-Za-z0-9._/-]+\.(?:png|jpe?g|webp|mp4)\b/g;

/**
 * Detecta entregables INVENTADOS.
 *
 * El agente declaro dos veces "el script se ejecuto con exito y la pieza fue
 * generada" citando `instagram_post_00025_.png` —un archivo de cinco dias
 * antes— sin haber ejecutado nada: cero llamadas a bash en toda la corrida.
 * Incluso agrego una critica visual de una imagen que nunca miro. Solo se
 * detecto comparando fechas de archivo a mano.
 *
 * Regla: si el cuerpo afirma haber generado una pieza, tiene que existir al
 * menos un archivo en el directorio de entregables modificado DURANTE esta
 * corrida. Y toda ruta absoluta citada tiene que existir de verdad.
 *
 * Devuelve null si esta todo bien, o el texto del rechazo.
 */
async function verificarEntregables(
  cuerpo: string,
  inicioCorrida: number,
): Promise<string | null> {
  const citadas = [
    ...(cuerpo.match(RE_SALIDA_COMFY) ?? []),
    ...(cuerpo.match(RE_RUTA_ABS) ?? []),
  ];
  if (citadas.length === 0) return null;   // no afirma nada: no hay que verificar

  // 1. Rutas citadas que no existen: se AVISA, no se rechaza.
  //
  //    Rechazar por esto fue un error caro. Un reporte largo llega truncado, el
  //    reparador lo cierra, y queda una ruta cortada que no existe. La guardia lo
  //    leyo como entregable inventado, rechazo un reporte legitimo, y el agente
  //    entendio que su trabajo no valia: se puso a REGENERAR dos piezas que ya
  //    estaban bien.
  //
  //    Una ruta cortada no es una fabricacion. El unico sintoma que de verdad
  //    distingue el invento es el de abajo: no se produjo NADA durante la tarea.
  const inexistentes: string[] = [];
  for (const ruta of cuerpo.match(RE_RUTA_ABS) ?? []) {
    try { await fs.stat(ruta); } catch { inexistentes.push(ruta); }
  }

  // 2. Algo tiene que haberse producido DURANTE esta corrida.
  let masReciente = 0;
  let nombreReciente = "";
  try {
    for (const nombre of await fs.readdir(DIR_ENTREGABLES)) {
      if (!/\.(?:png|jpe?g|webp)$/i.test(nombre)) continue;
      const st = await fs.stat(path.join(DIR_ENTREGABLES, nombre));
      if (st.mtimeMs > masReciente) { masReciente = st.mtimeMs; nombreReciente = nombre; }
    }
  } catch {
    return null;   // no se puede leer el directorio: no bloquear por eso
  }

  if (masReciente >= inicioCorrida) {
    // Hubo produccion real: el reporte es legitimo aunque cite alguna ruta
    // cortada por el truncado.
    return null;
  }

  {
    const hs = ((inicioCorrida - masReciente) / 3_600_000).toFixed(1);
    return `Estas reportando una pieza generada, pero durante esta tarea NO SE PRODUJO NINGUN ARCHIVO.\n`
      + `El mas reciente en ${DIR_ENTREGABLES} es "${nombreReciente}", de ${hs} horas ANTES de que empezaras.\n\n`
      + `Archivos que citaste: ${citadas.slice(0, 4).join(", ")}\n`
      + (inexistentes.length ? `Y estos ni siquiera existen: ${inexistentes.slice(0, 3).join(", ")}\n` : "")
      + `\n`
      + `No inventes resultados. Ejecuta el script de verdad, o reporta el fallo y deja la tarea\n`
      + `bloqueada: un fallo reportado con honestidad es un resultado util, una entrega inventada\n`
      + `hace que no se pueda confiar en ninguna otra.`;
  }
  return null;
}

/**
 * Repara JSON con saltos de linea o tabs CRUDOS dentro de las cadenas.
 *
 * El modelo escribe reportes multilinea y mete el salto literal en vez de \\n,
 * lo que produce JSON invalido. El servidor de Paperclip responde **HTTP 500 en
 * vez de 400**, asi que el modelo no entiende que el cuerpo esta mal: reintenta
 * el mismo cuerpo una y otra vez. Medido en una tarea real: el trabajo estuvo
 * listo en 2 turnos y se gastaron 16 mas en ese bucle.
 *
 * Recorre la cadena sabiendo si esta dentro de un literal y escapa los caracteres
 * de control que encuentra ahi. No intenta adivinar comillas sin escapar: eso es
 * ambiguo. Devuelve null si no habia nada que reparar o si sigue sin parsear.
 */
function repararJsonCrudo(cuerpo: string): string | null {
  try { JSON.parse(cuerpo); return null; } catch { /* hay que repararlo */ }

  let salida = "";
  let dentro = false;
  let escapado = false;
  for (const ch of cuerpo) {
    if (escapado) { salida += ch; escapado = false; continue; }
    if (ch === "\\") { salida += ch; escapado = true; continue; }
    if (ch === '"') { dentro = !dentro; salida += ch; continue; }
    if (dentro && (ch === "\n" || ch === "\r" || ch === "\t")) {
      salida += ch === "\n" ? "\\n" : ch === "\r" ? "\\r" : "\\t";
      continue;
    }
    salida += ch;
  }
  try { JSON.parse(salida); return salida; } catch { /* probar el cierre */ }

  // Segundo intento: el cuerpo llega CORTADO a mitad de camino. Pasa cuando el
  // modelo se queda sin salida escribiendo un reporte largo — medido: 482 bytes
  // terminando en "run_producto_escena.sh \". Sin esto el modelo reintenta el
  // mismo cuerpo incompleto para siempre; con esto al menos el reporte llega
  // recortado y la tarea avanza.
  let cerrado = salida;
  if (escapado || cerrado.endsWith("\\")) cerrado = cerrado.slice(0, -1);
  let enCadena = false, esc = false, llaves = 0, corchetes = 0;
  for (const ch of cerrado) {
    if (esc) { esc = false; continue; }
    if (ch === "\\") { esc = true; continue; }
    if (ch === '"') { enCadena = !enCadena; continue; }
    if (enCadena) continue;
    if (ch === "{") llaves++; else if (ch === "}") llaves--;
    else if (ch === "[") corchetes++; else if (ch === "]") corchetes--;
  }
  if (enCadena) cerrado += '…"';
  cerrado += "]".repeat(Math.max(0, corchetes)) + "}".repeat(Math.max(0, llaves));
  try { JSON.parse(cerrado); return cerrado; } catch { return null; }
}

/**
 * Comentarios ya publicados CON EXITO en esta corrida, por issue.
 *
 * El modelo no verifica si su comentario anterior funciono antes de reintentar:
 * medido en una tarea real, publico el MISMO reporte 6 veces, los seis con
 * HTTP 200. De 13 turnos, 2 fueron trabajo y 11 reintentos de reporte.
 *
 * Solo se registra lo que se publico bien. Si el envio fallo, el reintento es
 * legitimo y tiene que pasar.
 */
const comentariosPublicados = new Map<string, Set<string>>();

/**
 * Comentarios en los que el agente AFIRMO haber modificado archivos, por issue.
 * Guarda un extracto para poder devolverselo cuando la afirmacion no cuadre.
 */
const afirmoEdicion = new Map<string, string>();

/**
 * Valores que solo existen como EJEMPLO dentro de AGENTS.md. Si aparecen en un
 * comentario, no salieron de ninguna corrida: fueron copiados del documento.
 *
 * EVIDENCIA (ONEA-832, 09-sep-2026): el Frontend informo "4 lineas modificadas
 * (4 4 src/db.js)" y "Huella: b7e4a449b3d0". Su diff real era `2 1` y habia
 * dejado una linea duplicada. Esa huella es, textual, la del bloque "Esta bien
 * asi" de su propio AGENTS.md, linea 524. La seccion que le enseña a pegar
 * evidencia real le estaba sirviendo una evidencia falsa lista para copiar.
 *
 * El ejemplo ya se reemplazo por marcadores `<...>` en los AGENTS.md, pero el
 * literal sigue vivo en el historial de sesiones y en los backups, asi que la
 * herramienta lo bloquea igual.
 */
const EVIDENCIA_DE_EJEMPLO = ["b7e4a449b3d0"];

/** Verbo de edicion + mencion de archivo. Las dos condiciones, no una. */
const RE_AFIRMA_EDICION =
  /\b(modifiqu|agregu|añad|anad|inser|edit|apliqu|reemplac|prefij|cambi)\w*/i;
/**
 * Un NOMBRE DE ARCHIVO concreto, no la palabra "archivo".
 *
 * La primera version aceptaba el sustantivo suelto y se comio una negacion:
 * el brief del PM (ONEA-836) decia "no hay que editar ningun archivo" — matcheo
 * `editar` + `archivo`, quedo marcado como tarea de edicion, y la guardia le
 * rechazo un `done` perfectamente legitimo dos veces. La tarea termino
 * `blocked` por culpa de la guardia, no del agente.
 *
 * Exigir la extension resuelve la negacion sin tener que interpretarla: quien
 * de verdad manda editar, nombra el archivo.
 */
const RE_MENCIONA_ARCHIVO =
  /[\w./-]+\.(js|jsx|ts|tsx|mjs|cjs|json|md|py|sh|css|html?|ya?ml|sql)\b/i;

/**
 * Huella del arbol de trabajo: commit actual + cambios sin commitear.
 * Se toma al arrancar el run y se vuelve a medir al cerrar. Compararla contra
 * `git status` a secas no alcanza: si el agente commitea, el status queda
 * limpio y pareceria que no hizo nada.
 */
function huellaWorkspace(cwd: string): string | null {
  const head = ejecutar("git rev-parse HEAD", cwd);
  if (head === null) return null;               // no es un repo git
  const estado = ejecutar("git status --porcelain", cwd) ?? "";
  return `${head.trim()} ${estado.trim()}`;
}

/**
 * Huella del cuerpo COMPLETO, con las claves ordenadas.
 *
 * Primero se deduplicaban solo los comentarios; el modelo dejo de repetir el
 * comentario y empezo a repetir el PATCH de estado — diez veces, todas con
 * HTTP 200. El problema no es que repita comentarios: es que **no reconoce el
 * exito**. Recibe 200 y sigue igual, asi que hay que mirar la peticion entera.
 */
function huellaCuerpo(bodyStr: string): string | null {
  try {
    const b = JSON.parse(bodyStr) as Record<string, unknown>;
    const orden: Record<string, unknown> = {};
    for (const k of Object.keys(b).sort()) {
      const v = b[k];
      orden[k] = typeof v === "string" ? v.trim().replace(/\s+/g, " ").toLowerCase() : v;
    }
    return crypto.createHash("sha1").update(JSON.stringify(orden)).digest("hex");
  } catch { return null; }
}

function describeCuerpo(bodyStr: string): string {
  try {
    const b = JSON.parse(bodyStr) as Record<string, unknown>;
    const partes: string[] = [];
    if (typeof b.status === "string") partes.push(`status: ${b.status}`);
    if (b.body ?? b.comment) partes.push("un comentario");
    return partes.length ? partes.join(" y ") : "esa misma peticion";
  } catch { return "esa misma peticion"; }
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

  // --- Fix: prefijo /api faltante ---
  // El modelo a veces emite la ruta sin el prefijo /api (p.ej. `/issues/{id}` o
  // `/issues/{id}/comments`) en vez de `/api/issues/...`. Como TODAS las rutas del
  // server viven bajo /api, eso devolvía 404 y el agente NO podía comentar ni cerrar
  // su tarea (quedaba en "needs a disposition"). Se lo agregamos cuando la ruta
  // arranca con un recurso conocido de la API pero sin el prefijo.
  if (
    apiPath.startsWith("/") &&
    !apiPath.startsWith("/api/") &&
    apiPath !== "/api" &&
    /^\/(issues|companies|agents|approvals|attachments|execution-workspaces)(\/|$)/.test(apiPath)
  ) {
    const fixed = `/api${apiPath}`;
    await onLog("stdout", `[tool:paperclip_api] Normalizado prefijo /api faltante: ${apiPath} → ${fixed}\n`);
    apiPath = fixed;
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

  // --- Comentarios: forzar la ruta canonica /api/issues/{id}/comments ---
  // El endpoint de comentarios NO esta anidado bajo la compania. La forma
  // company-scoped no existe y devuelve 404.
  //
  // EVIDENCIA (run 5de403b5, ONEA-816, 08-sep-2026): el worker abrio el run
  // usando la ruta correcta en el turno 1, y al cerrar invento
  // `/api/companies/{cid}/issues/{id}/comments` y la repitio TRES veces contra
  // tres 404 seguidos; despues mando el projectId en el lugar del issueId sobre
  // esa misma ruta mala. Trece de los cincuenta turnos del run se fueron ahi, y
  // el run murio en maxToolTurns. La ruta correcta ya estaba en la descripcion
  // de la herramienta y en AGENTS.md: tenerla escrita no alcanzo. Por eso la
  // correccion vive aca y no en el prompt.
  const comentarioAnidado = apiPath.match(
    /^\/api\/companies\/[^/]+\/issues\/([^/]+)\/comments(\/.*)?$/,
  );
  if (comentarioAnidado) {
    const original = apiPath;
    apiPath = `/api/issues/${comentarioAnidado[1]}/comments${comentarioAnidado[2] ?? ""}`;
    await onLog("stdout", `[tool:paperclip_api] Reescrito ${original} → ${apiPath}\n`);
  }

  // El id que quedo en la ruta de comentarios puede no ser un issue: en el mismo
  // run el modelo puso ahi el companyId y el projectId. El companyId se detecta
  // sin consultar al servidor, asi que se corrige antes de gastar la peticion.
  const idEnComentario = apiPath.match(/^\/api\/issues\/([^/]+)\/comments(?:\/|$)/);
  if (idEnComentario && companyId && idEnComentario[1] === companyId && currentTaskId) {
    apiPath = apiPath.replace(`/api/issues/${companyId}/`, `/api/issues/${currentTaskId}/`);
    await onLog(
      "stdout",
      `[tool:paperclip_api] El id de la ruta era el companyId → corregido a la tarea actual ${currentTaskId}\n`,
    );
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

  // --- Inject unblockDescriptor when transitioning an issue to "blocked" ---
  // Paperclip rejects that transition with HTTP 422 unless the body carries
  // unresolved blockers, a pending approval, or an unblockDescriptor. The correct
  // shape needs BOTH owner and action ({"action":"resolve_manually"} alone is a 400).
  //
  // The shape is documented in AGENTS.md and the model still omits it: it burns a
  // turn on the 422, then retries without the comment, so the explanation of WHY
  // the task is blocked is lost and the issue lands blocked and mute. This has to
  // be enforced here, not asked for in prose.
  if (method === "PATCH" && /\/api\/issues\/[^/]+\/?$/.test(apiPath) && bodyStr && agentId) {
    try {
      const parsedBody = JSON.parse(bodyStr) as Record<string, unknown>;
      const hasBlockers = Array.isArray(parsedBody.blockedByIssueIds)
        && (parsedBody.blockedByIssueIds as unknown[]).length > 0;
      if (parsedBody.status === "blocked" && !parsedBody.unblockDescriptor && !hasBlockers) {
        parsedBody.unblockDescriptor = { owner: { agentId }, action: "resolve_manually" };
        bodyStr = JSON.stringify(parsedBody);
        await onLog("stdout", `[tool:paperclip_api] Added missing unblockDescriptor (owner=${agentId})\n`);
      }
    } catch { /* ignore */ }
  }

  // --- Reparar JSON con saltos de linea crudos ---
  // Va PRIMERO: todo lo que sigue hace JSON.parse del cuerpo y fallaria en silencio.
  if (bodyStr) {
    const reparado = repararJsonCrudo(bodyStr);
    if (reparado) {
      bodyStr = reparado;
      await onLog("stdout", `[tool:paperclip_api] JSON reparado: saltos de linea crudos escapados\n`);
    }
  }

  // --- Comentario mandado como markdown pelado, sin envolver en JSON ---
  // `repararJsonCrudo` arregla un JSON roto; esto es otra cosa: el cuerpo NO es
  // JSON en absoluto, es el texto del comentario tal cual. El servidor devuelve
  // 500 y el comentario SE PIERDE.
  //
  // EVIDENCIA (run 047a2247, ONEA-827): en el turno 18 el worker mando 865 bytes
  // que empezaban con "## ✅ Subtarea completada"; 500. En el turno 19 marco la
  // tarea `done` igual. Quedo cerrada SIN la evidencia que ella misma pedia:
  // exactamente el "done falso" contra el que advierte AGENTS.md, pero causado
  // por un hueco de la herramienta, no por el modelo.
  if (bodyStr && method === "POST" && /\/comments\/?$/.test(apiPath)) {
    let esJson = true;
    try { JSON.parse(bodyStr); } catch { esJson = false; }
    if (!esJson) {
      bodyStr = JSON.stringify({ body: bodyStr });
      await onLog(
        "stdout",
        `[tool:paperclip_api] El cuerpo no era JSON: se envolvio como {"body": ...}\n`,
      );
    }
  }

  // --- Evidencia copiada del ejemplo de AGENTS.md ---
  // Se corta ANTES de publicar: un comentario con un valor de ejemplo es un
  // reporte falso, y una vez publicado ya contamino el historial del issue.
  if (method === "POST" && /\/comments\/?$/.test(apiPath) && bodyStr) {
    let texto = bodyStr;
    try { texto = String((JSON.parse(bodyStr) as Record<string, unknown>).body ?? bodyStr); } catch { /* queda el crudo */ }
    const citado = EVIDENCIA_DE_EJEMPLO.find((v) => texto.includes(v));
    if (citado) {
      await onLog("stdout", `[tool:paperclip_api] RECHAZADO: cita evidencia de ejemplo (${citado})\n`);
      return (
        `RECHAZADO: el comentario NO se publico.\n\n` +
        `Incluiste "${citado}", que es un valor de EJEMPLO de tu AGENTS.md. No salio de ` +
        `ninguna corrida tuya: lo copiaste del documento.\n\n` +
        `La evidencia se pega de la salida REAL de tus comandos. Corre los que pide la tarea ` +
        `y pega, tal cual, lo que imprimio tu terminal:\n` +
        `  git diff --numstat -- <archivo>\n  node --check <archivo>\n\n` +
        `Si el comando no te devolvio lo que esperabas, eso es el resultado y hay que ` +
        `reportarlo asi. Un numero inventado es peor que un \`blocked\` honesto.`
      );
    }
  }

  // --- `done` sin un solo cambio en el arbol ---
  // Cierra el circulo de los dos peores fallos: el que destruyo el archivo
  // (ONEA-828) y el que no toco nada (ONEA-829) terminaron IGUAL, en un `done`
  // sin respaldo.
  //
  // En ONEA-829 el agente corrio `git diff --stat`, vio la salida vacia, y
  // escribio: "No se detectaron lineas modificadas, lo que indica que ya se
  // aplico este cambio". Miro la prueba de que no habia hecho nada y la
  // interpreto al reves. Por eso la comparacion la hace la herramienta.
  //
  // Se exige que ANTES haya afirmado editar archivos: hay tareas legitimas que
  // no tocan el repo (coordinar, consultar, responderle a un cliente) y esas
  // tienen que poder cerrarse igual.
  if (
    method === "PATCH" &&
    /\/api\/issues\/[^/]+\/?$/.test(apiPath) &&
    /"status"\s*:\s*"(?:done|in_review)"/.test(bodyStr ?? "")
  ) {
    const cwdRun = env.PAPERCLIP_WORKSPACE_CWD;
    const huellaInicial = env.PAPERCLIP_WORKSPACE_HUELLA;
    const idDelPatch = (apiPath.match(/\/api\/issues\/([^/]+)/) ?? [])[1] ?? "";
    const afirmacion = idDelPatch ? afirmoEdicion.get(idDelPatch) : undefined;
    const tareaEdita = env.PAPERCLIP_TAREA_EDITA === "1";
    if (cwdRun && huellaInicial && (afirmacion || tareaEdita)) {
      const huellaAhora = huellaWorkspace(cwdRun);
      if (huellaAhora !== null && huellaAhora === huellaInicial) {
        await onLog("stdout", `[tool:paperclip_api] RECHAZADO: done sin ningun cambio en el arbol\n`);
        return (
          `RECHAZADO: la tarea NO se marco.\n\n` +
          (afirmacion
            ? `Dijiste que habias editado archivos:\n  "${afirmacion}"\n\n`
            : `Esta tarea pide modificar archivos.\n\n`) +
          `Pero el arbol de trabajo esta EXACTAMENTE igual que cuando empezo esta corrida: ` +
          `mismo commit y ni un archivo modificado. Comprobalo vos:\n` +
          `  git status --short\n  git diff --numstat\n\n` +
          `Un diff vacio NO significa "ya estaba hecho": significa que el cambio no se aplico. ` +
          `Si creias que ya estaba, verificalo buscando el texto que tenias que dejar; ` +
          `si no aparece, todavia falta hacerlo.\n\n` +
          `Volve a editar el archivo con bash (sed o el script de anclaje de tu AGENTS.md), ` +
          `confirma con \`git diff --numstat\` que el numero da lo que pide la tarea, y recien ` +
          `ahi cerra. Si no podes hacerlo, marca \`blocked\` explicando que te falta.`
        );
      }
    }
  }

  // --- Verificacion de entregables inventados ---
  // Se aplica solo cuando el agente AFIRMA un resultado: al comentar o al pasar
  // la tarea a done/in_review. Ver verificarEntregables().
  const afirmaResultado =
    (method === "POST" && /\/comments\/?$/.test(apiPath)) ||
    (method === "PATCH" && /\/api\/issues\/[^/]+\/?$/.test(apiPath) && /"status"\s*:\s*"(?:done|in_review)"/.test(bodyStr ?? ""));
  if (afirmaResultado && bodyStr) {
    const inicio = Number(env.PAPERCLIP_RUN_STARTED_AT);
    if (Number.isFinite(inicio) && inicio > 0) {
      const problema = await verificarEntregables(bodyStr, inicio);
      if (problema) {
        await onLog("stdout", `[tool:paperclip_api] RECHAZADO: entregable no verificable\n`);
        return `Error: ${problema}`;
      }
    }
  }

  // --- Cortar el comentario repetido ---
  // Si este texto ya se publico con exito en esta corrida, no se manda de nuevo.
  const idIssue = (apiPath.match(/\/api\/issues\/([^/]+)/) ?? [])[1] ?? "";
  const esMutacion = (method === "PATCH" || method === "POST") && Boolean(bodyStr);
  const huella = esMutacion && bodyStr ? huellaCuerpo(bodyStr) : null;

  // El anti-duplicado indexa por el id que viene en la ruta, pero el reintento
  // por 404 publica en la tarea actual. Si solo se mirara el id de la ruta, un
  // comentario redirigido queda registrado bajo la tarea y la repeticion —que
  // vuelve a llegar con el id malo— no coincide con nada y pasa.
  //
  // EVIDENCIA (run 7b737439, ONEA-819): el mismo comentario se publico TRES
  // veces. El reintento funciono las tres, y las tres esquivaron el corte.
  // Por eso el destino del reintento tambien cuenta como clave.
  const clavesDedupe = [idIssue];
  if (currentTaskId && idIssue !== currentTaskId && /^\/api\/issues\/[^/]+\/comments$/.test(apiPath)) {
    clavesDedupe.push(currentTaskId);
  }
  const yaPublicado = huella
    ? clavesDedupe.some((k) => k && comentariosPublicados.get(k)?.has(huella))
    : false;
  if (yaPublicado) {
    await onLog("stdout", `[tool:paperclip_api] RECHAZADO: peticion duplicada\n`);
    return `Error: ya enviaste ${describeCuerpo(bodyStr!)} en esta tarea y se guardó correctamente.\n`
      + "El servidor respondió 200: funcionó. Repetirlo no cambia nada.\n\n"
      + "Si ya terminaste el trabajo y reportaste, la tarea está lista: TERMINÁ.\n"
      + "Si te falta algo, hacelo con una petición DISTINTA (otro comentario, otro estado).";
  }

  if (!apiPath.startsWith("/api/")) return "Error: path must start with /api/";

  const url = `${apiBase}${apiPath}`;
  await onLog("stdout", `[tool:paperclip_api] ${method} ${url}\n`);

  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (authToken) headers["Authorization"] = `Bearer ${authToken}`;
    if (env.PAPERCLIP_RUN_ID) headers["X-Paperclip-Run-Id"] = env.PAPERCLIP_RUN_ID;

    let res = await fetch(url, {
      method,
      headers,
      ...(bodyStr ? { body: bodyStr } : {}),
    });

    let text = await res.text();
    await onLog("stdout", `[tool:paperclip_api] HTTP ${res.status}\n`);

    // Un comentario contra un id que no es un issue da 404. El modelo no lo lee
    // como "id equivocado" sino como "ruta equivocada", y se pone a probar rutas:
    // en el run 5de403b5 mando el projectId aca y quemo turnos hasta el limite.
    // El destino correcto casi siempre es la tarea asignada, y a diferencia del
    // companyId el projectId no se puede descartar sin preguntarle al servidor.
    // Por eso el reintento va aca: una sola vez, solo en 404, y solo cuando hay
    // otra tarea a la que apuntar.
    const comentarioFallido =
      res.status === 404 &&
      method === "POST" &&
      currentTaskId &&
      apiPath.match(/^\/api\/issues\/([^/]+)\/comments$/);
    if (comentarioFallido && comentarioFallido[1] !== currentTaskId) {
      const rutaCorregida = `/api/issues/${currentTaskId}/comments`;
      await onLog(
        "stdout",
        `[tool:paperclip_api] 404 sobre un id que no es un issue → reintento unico en ${rutaCorregida}\n`,
      );
      res = await fetch(`${apiBase}${rutaCorregida}`, {
        method,
        headers,
        ...(bodyStr ? { body: bodyStr } : {}),
      });
      text = await res.text();
      await onLog("stdout", `[tool:paperclip_api] HTTP ${res.status} (reintento)\n`);
      if (res.ok) {
        apiPath = rutaCorregida;
        // El comentario quedo publicado en la tarea actual: el anti-duplicado
        // tiene que registrarlo ahi, no bajo el id que fallo.
        if (huella) {
          let vistos = comentariosPublicados.get(currentTaskId);
          if (!vistos) { vistos = new Set(); comentariosPublicados.set(currentTaskId, vistos); }
          vistos.add(huella);
        }
        return (
          `${text}\n\n[adapter] El comentario se publico en ${rutaCorregida}. ` +
          `El id que mandaste no era un issue.\n` +
          `La ruta de comentarios es SIEMPRE /api/issues/<issue-uuid>/comments: ` +
          `nunca lleva /companies/, y el id es el del issue, no el del proyecto ni el de la compania.\n` +
          `Ya quedo publicado: NO lo vuelvas a mandar.`
        );
      }
    }

    // Registrar el comentario SOLO si se publico bien: si fallo, el reintento
    // es legitimo y tiene que poder pasar.
    if (res.ok && idIssue && huella) {
      let vistos = comentariosPublicados.get(idIssue);
      if (!vistos) { vistos = new Set(); comentariosPublicados.set(idIssue, vistos); }
      vistos.add(huella);
    }

    // Si el comentario que acaba de publicar AFIRMA haber editado archivos, se
    // anota: al cerrar la tarea se contrasta contra el arbol de trabajo real.
    if (res.ok && idIssue && method === "POST" && /\/comments\/?$/.test(apiPath) && bodyStr) {
      let texto = "";
      try { texto = String((JSON.parse(bodyStr) as Record<string, unknown>).body ?? ""); } catch { texto = bodyStr; }
      if (RE_AFIRMA_EDICION.test(texto) && RE_MENCIONA_ARCHIVO.test(texto)) {
        const extracto = texto.replace(/\s+/g, " ").trim().slice(0, 160);
        afirmoEdicion.set(idIssue, extracto);
      }
    }
    if (res.status >= 400 && bodyStr) {
      const preview = bodyStr.length > 300 ? bodyStr.slice(0, 300) + "…" : bodyStr;
      await onLog("stdout", `[tool:paperclip_api] Request body was: ${preview}\n`);
      // En un 5xx el cuerpo recortado no alcanza para diagnosticar: hace falta
      // saber que dijo el SERVIDOR y como termina el cuerpo. Un 500 que se repite
      // en bucle cuesta decenas de turnos, asi que conviene dejar el rastro.
      if (res.status >= 500) {
        await onLog("stdout", `[tool:paperclip_api] Respuesta del servidor: ${text.slice(0, 600)}\n`);
        await onLog("stdout", `[tool:paperclip_api] Cuerpo: ${bodyStr.length} bytes · final: ${JSON.stringify(bodyStr.slice(-200))}\n`);
        let valido = true;
        try { JSON.parse(bodyStr); } catch (e) {
          valido = false;
          await onLog("stdout", `[tool:paperclip_api] El cuerpo NO es JSON valido: ${e instanceof Error ? e.message : String(e)}\n`);
        }
        if (valido) await onLog("stdout", `[tool:paperclip_api] El cuerpo SI es JSON valido — el 500 viene de otra parte\n`);
      }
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
  const maxToolTurns = Math.min(Math.max(1, asNumber(config.maxToolTurns, 25)), 60);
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
  // Marca de inicio: la usa la verificacion de entregables para distinguir un
  // archivo producido en esta corrida de uno viejo que el modelo cito de memoria.
  env.PAPERCLIP_RUN_STARTED_AT = String(Date.now());
  // Foto del arbol al arrancar: al cerrar la tarea se compara contra esta para
  // detectar un `done` que no dejo ni un cambio. Si no es un repo git, no se
  // setea y la guardia queda inactiva.
  {
    const huellaInicio = huellaWorkspace(cwd);
    if (huellaInicio !== null) {
      env.PAPERCLIP_WORKSPACE_CWD = cwd;
      env.PAPERCLIP_WORKSPACE_HUELLA = huellaInicio;
    }
  }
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
  // Archivos ya leídos en este run: evita reinyectar el mismo contenido sin cambios.
  const readFilesThisRun = new Map<string, ReadState>();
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
        // ¿La TAREA pide tocar archivos? Es mejor discriminador que lo que el
        // agente diga de si mismo: en ONEA-830 fue derecho a `done` en el turno
        // 4 sin comentar nada, y la guardia que dependia de su afirmacion no
        // llego a mirar. La tarea, en cambio, se conoce antes de empezar.
        if (RE_AFIRMA_EDICION.test(issueDesc) && RE_MENCIONA_ARCHIVO.test(issueDesc)) {
          env.PAPERCLIP_TAREA_EDITA = "1";
        }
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
          //
          // Cuando NO hay padre hay que decirlo, no callarlo. AGENTS.md marca el Paso 5
          // (notificar al superior) como REQUIRED y ademas prohibe saltearlo; si la linea
          // simplemente falta, el modelo queda con un paso obligatorio sin destino y lo
          // rellena adivinando. En ONEA-816 (parentId=null) agarro el projectId, que era el
          // UUID mas cercano en su contexto, y quemo 13 de sus 50 turnos contra 404.
          // El silencio es lo que el modelo completa: la ausencia se declara.
          (isWhatsAppTask
            ? `Parent issue UUID: NO APLICA — respondele al cliente en ESTE issue (${wakeTaskId}). ` +
              `No notifiques a ningun otro issue.\n`
            : issueParentId
              ? `Parent issue UUID: ${issueParentId}\n`
              : `Parent issue UUID: NINGUNO — esta tarea no tiene padre. ` +
                `Omiti el paso de notificar al superior y cerra normalmente. ` +
                `NO uses el projectId, el goalId ni ningun otro UUID en su lugar.\n`) +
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

  // Umbrales de presupuesto ya avisados en esta corrida (uno por umbral).
  const avisosTurnoDados = new Set<string>();
  // Salidas de comandos bash de SOLO LECTURA ya ejecutados en esta corrida.
  const bashCache: BashCache = new Map();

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

      // Concurrencia gestionada por el propio llama-server de PC2 (--parallel 2 + cola interna).
      // Sin lock en el adapter: los requests van directo y PC2 los encola/procesa sin abandonarlos.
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
            toolResult = await toolReadFile(toolArgs, cwd, onLog, readFilesThisRun, turnCount);
            break;
          case "write_file":
            toolResult = await toolWriteFile(toolArgs, cwd, onLog);
            // Escribio: cualquier lectura cacheada puede haber quedado vieja.
            bashCache.clear();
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
              toolResult = await toolBash(toolArgs, cwd, env, onLog, bashCache, turnCount);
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

      // ── Presupuesto de turnos: decirselo, no pedirle que lo cuente ──────
      // AGENTS.md le pide "tenes ~50 llamadas, contalas", pero el numero de
      // turno solo existe aca: el modelo nunca lo ve. Contar sus propias
      // llamadas hacia atras en un historial largo es justo lo que peor hace.
      // ONEA-816 murio en maxToolTurns con ~2 turnos productivos: no fue
      // desobediencia, fue ceguera. El aviso va una sola vez por umbral para
      // no volverse ruido de fondo que deje de leer.
      if (enableToolLoop) {
        const quedan = maxToolTurns - turnCount;
        const umbral = avisosTurnoDados.has("cierre") ? null
          : quedan <= Math.max(2, Math.floor(maxToolTurns * 0.1)) ? "cierre"
          : avisosTurnoDados.has("mitad") ? null
          : quedan <= Math.floor(maxToolTurns / 2) ? "mitad"
          : null;
        if (umbral) {
          avisosTurnoDados.add(umbral);
          const texto = umbral === "cierre"
            ? `[presupuesto] Turno ${turnCount} de ${maxToolTurns}: te quedan ${quedan}. ` +
              `CERRA AHORA con lo que tengas. Comenta el avance y marca la tarea ` +
              `(done si esta lista, in_review si hay revision, blocked si te falto algo). ` +
              `Si el run se corta sin cerrar, se pierde todo el trabajo de esta corrida.`
            : `[presupuesto] Turno ${turnCount} de ${maxToolTurns}: te quedan ${quedan}. ` +
              `Si el trabajo ya esta hecho, cerra ahora en vez de seguir verificando. ` +
              `Si te falta, priorizá lo que falta y dejá de explorar.`;
          messages.push({ role: "user", content: texto });
          await onLog("stdout", `[paperclip] ${texto}\n`);
        }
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
