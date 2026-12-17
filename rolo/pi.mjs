// Pi runs the actual loop and validates the tool calls. All side effects go through the sandbox.
import { readFileSync } from "node:fs";
import { runAgentLoop } from "@earendil-works/pi-agent-core";
import { streamSimple } from "@earendil-works/pi-ai/api/openai-completions";

const cfg = JSON.parse(readFileSync(0, "utf8"));
const model = {
  api: "openai-completions", provider: "rolo-local", id: cfg.model, name: cfg.model,
  baseUrl: cfg.url + "/v1", reasoning: false, input: ["text"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: cfg.context_window ?? 8192, maxTokens: cfg.max_tokens,
  compat: { supportsDeveloperRole: false, supportsStore: false, supportsStrictMode: false,
            supportsUsageInStreaming: true, maxTokensField: "max_tokens" },
};
let seq = 0, turns = 0, lastAction, repeated = 0, failures = 0;
const tools = cfg.tools.map(tool => ({
  ...tool, label: tool.name,
  async execute(call_id, args) {
    const response = await fetch(cfg.url + "/tool", {
      method: "POST",
      headers: { Authorization: "Bearer " + cfg.auth, "Content-Type": "application/json" },
      body: JSON.stringify({ call_id, name: tool.name, args })
    });
    if (!response.ok) throw new Error("Sandbox unavailable");
    const res = await response.json();
    return { content: [{ type: "text", text: res.text }], details: { exitCode: res.exit_code } };
  }
}));
const options = {
  model, apiKey: cfg.auth, temperature: cfg.temperature, maxTokens: cfg.max_tokens,
  maxRetries: 0, convertToLlm: messages => messages, toolExecution: "sequential",
  onPayload(payload) {
    const body = { ...payload, top_p: cfg.top_p, top_k: cfg.top_k };
    delete body.max_tokens;
    delete body.max_completion_tokens;
    body[cfg.max_tokens_field ?? "max_tokens"] = cfg.max_tokens;
    // A routing decision can explicitly skip every guide. No target name is supplied.
    if (cfg.routing_tools?.length) {
      body.tools = body.tools.filter(t => cfg.routing_tools.includes(t.function.name) === (turns === 0));
    }
    // Keep Pi's original receipt intact. Only the outgoing model context is ablated.
    const mask = cfg.observation_mask;
    if (mask && turns + 1 >= mask.from_turn) {
      let found = 0;
      body.messages = body.messages.map(m => {
        if (m.role !== "tool" || m.tool_call_id !== mask.call_id) return m;
        found++;
        return { ...m, content: "" };
      });
      if (found !== 1) throw new Error("Missing or ambiguous observation");
    }
    return body;
  },
  finishTurn({ message, toolResults }) {
    const action = JSON.stringify([
      message.content.filter(c => c.type === "toolCall").map(c => [c.name, c.arguments]),
      toolResults.map(r => r.content)
    ]);
    repeated = action === lastAction ? repeated + 1 : 1;
    lastAction = action;
    const failed = toolResults.some(r => r.isError || r.details?.exitCode > 0);
    failures = failed ? failures + 1 : 0;
    if (++turns >= cfg.max_turns || repeated >= 3 ||
        (cfg.max_consecutive_failures && failures >= cfg.max_consecutive_failures)) {
      return { action: "end" };
    }
  }
};
const messages = [
  { role: "system", content: cfg.system, timestamp: Date.now() },
  { role: "user", content: cfg.prompt, timestamp: Date.now() }
];
await runAgentLoop(messages, { messages: [], tools }, options, event => {
  // Streaming deltas are already captured at the HTTP boundary. Keep final Pi messages.
  if (event.type === "message_update") return;
  process.stdout.write(JSON.stringify({ source_id: "pi", source_seq: ++seq, at: Date.now(), event }) + "\n");
}, AbortSignal.timeout(cfg.timeout_ms), streamSimple);
process.stdout.write(JSON.stringify({ end: true, emitted: seq }) + "\n");
