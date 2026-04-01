import type {
  AdapterEnvironmentCheck,
  AdapterEnvironmentTestContext,
  AdapterEnvironmentTestResult,
} from "@paperclipai/adapter-utils";
import { asString, parseObject } from "@paperclipai/adapter-utils/server-utils";
import { DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_LOCAL_MODEL } from "../index.js";
import { listOllamaModelsFromHost } from "./models.js";

function summarizeStatus(checks: AdapterEnvironmentCheck[]): AdapterEnvironmentTestResult["status"] {
  if (checks.some((check) => check.level === "error")) return "fail";
  if (checks.some((check) => check.level === "warn")) return "warn";
  return "pass";
}

export async function testEnvironment(ctx: AdapterEnvironmentTestContext): Promise<AdapterEnvironmentTestResult> {
  const checks: AdapterEnvironmentCheck[] = [];
  const config = parseObject(ctx.config);
  const baseUrl = asString(config.baseUrl, asString(config.host, DEFAULT_OLLAMA_BASE_URL)).trim() || DEFAULT_OLLAMA_BASE_URL;
  const model = asString(config.model, DEFAULT_OLLAMA_LOCAL_MODEL).trim() || DEFAULT_OLLAMA_LOCAL_MODEL;

  try {
    const versionRes = await fetch(`${baseUrl.replace(/\/+$/, "")}/api/version`, { method: "GET" });
    if (!versionRes.ok) {
      checks.push({
        code: "ollama_version_unreachable",
        level: "error",
        message: `Ollama server not reachable at ${baseUrl} (HTTP ${versionRes.status}).`,
        hint: "Start Ollama (`ollama serve`) or set baseUrl / OLLAMA_HOST correctly.",
      });
    } else {
      const ver = (await versionRes.json()) as { version?: string };
      checks.push({
        code: "ollama_version_ok",
        level: "info",
        message: `Ollama server responded.`,
        detail: ver.version ? `version ${ver.version}` : baseUrl,
      });
    }
  } catch (err) {
    checks.push({
      code: "ollama_connection_failed",
      level: "error",
      message: err instanceof Error ? err.message : "Failed to connect to Ollama",
      detail: baseUrl,
      hint: "Ensure `ollama serve` is running and baseUrl matches (default http://127.0.0.1:11434).",
    });
  }

  const tags = await listOllamaModelsFromHost(baseUrl);
  if (tags.length === 0) {
    checks.push({
      code: "ollama_no_models",
      level: "warn",
      message: "Could not list models from /api/tags (empty or unreachable).",
      hint: "Run `ollama pull " + model + "` if your model is missing.",
    });
  } else {
    const names = new Set(tags.map((t) => t.id));
    const hasModel = names.has(model);
    checks.push({
      code: hasModel ? "ollama_model_present" : "ollama_model_missing",
      level: hasModel ? "info" : "warn",
      message: hasModel
        ? `Configured model "${model}" is available locally.`
        : `Configured model "${model}" not found in ollama list. Installed: ${tags.map((t) => t.id).join(", ")}`,
      ...(hasModel ? {} : { hint: `Run: ollama pull ${model}` }),
    });
  }

  return {
    adapterType: ctx.adapterType,
    status: summarizeStatus(checks),
    checks,
    testedAt: new Date().toISOString(),
  };
}
