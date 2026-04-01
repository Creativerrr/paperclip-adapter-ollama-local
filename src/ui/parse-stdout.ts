import type { TranscriptEntry } from "@paperclipai/adapter-utils";

/**
 * Ollama adapter logs plain assistant text to stdout (no JSONL stream).
 */
export function parseOllamaLocalStdoutLine(line: string, ts: string): TranscriptEntry[] {
  const trimmed = line.trimEnd();
  if (!trimmed) return [];
  if (trimmed.startsWith("[paperclip]")) {
    return [{ kind: "system", ts, text: trimmed }];
  }
  return [{ kind: "assistant", ts, text: trimmed }];
}
