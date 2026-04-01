import { DEFAULT_OLLAMA_BASE_URL } from "../index.js";

export type OllamaTagsResponse = {
  models?: Array<{ name?: string; model?: string }>;
};

function normalizeBaseUrl(raw: string): string {
  const t = raw.trim().replace(/\/+$/, "");
  return t.length > 0 ? t : DEFAULT_OLLAMA_BASE_URL;
}

/**
 * List models from a running Ollama server (GET /api/tags).
 */
export async function listOllamaModelsFromHost(baseUrl: string): Promise<Array<{ id: string; label: string }>> {
  const url = `${normalizeBaseUrl(baseUrl)}/api/tags`;
  const res = await fetch(url, { method: "GET" });
  if (!res.ok) {
    return [];
  }
  const data = (await res.json()) as OllamaTagsResponse;
  const out: Array<{ id: string; label: string }> = [];
  for (const m of data.models ?? []) {
    const id = (m.name ?? m.model ?? "").trim();
    if (id) out.push({ id, label: id });
  }
  return out;
}
