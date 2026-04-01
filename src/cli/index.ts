/**
 * Ollama runs do not emit JSONL; treat each stdout line as plain text.
 */
export function printOllamaLocalStreamEvent(line: string, _debug: boolean): void {
  console.log(line);
}
