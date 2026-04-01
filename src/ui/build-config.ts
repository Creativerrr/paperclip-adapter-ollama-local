import type { CreateConfigValues } from "@paperclipai/adapter-utils";
import { DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_LOCAL_MODEL } from "../index.js";

export function buildOllamaLocalConfig(v: CreateConfigValues): Record<string, unknown> {
  const ac: Record<string, unknown> = {};
  if (v.cwd) ac.cwd = v.cwd;
  if (v.instructionsFilePath) ac.instructionsFilePath = v.instructionsFilePath;
  if (v.promptTemplate) ac.promptTemplate = v.promptTemplate;
  ac.model = v.model?.trim() || DEFAULT_OLLAMA_LOCAL_MODEL;
  ac.baseUrl = DEFAULT_OLLAMA_BASE_URL;
  ac.timeoutSec = 600;
  return ac;
}
