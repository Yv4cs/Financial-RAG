// Ask finrag from JavaScript (Node 18+ or a server-side route; never put the API key in a browser page).
//   FINRAG_URL=http://localhost:8000 FINRAG_API_KEY=fr_... node examples/ask.mjs
const URL = process.env.FINRAG_URL ?? "http://localhost:8000";
const KEY = process.env.FINRAG_API_KEY;

// 1. One JSON answer.
async function ask(question, { conversationId, docIds } = {}) {
  const r = await fetch(`${URL}/ask`, {
    method: "POST",
    headers: { "X-API-Key": KEY, "Content-Type": "application/json" },
    body: JSON.stringify({ question, conversation_id: conversationId, doc_ids: docIds }),
  });
  if (!r.ok) throw new Error(`${r.status}: ${(await r.json()).detail} (Retry-After: ${r.headers.get("retry-after")})`);
  return r.json();
}

// 2. The same answer word by word (Server-Sent Events), for a chat screen.
async function askStreaming(question, onText) {
  const h = { "X-API-Key": KEY, "Content-Type": "application/json" };
  const conv = await (await fetch(`${URL}/conversations`, { method: "POST", headers: h, body: "{}" })).json();
  const r = await fetch(`${URL}/conversations/${conv.id}/messages`, { method: "POST", headers: h,
                                                                       body: JSON.stringify({ question }) });
  if (!r.ok) throw new Error(`${r.status}: ${(await r.json()).detail}`);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", done = null;
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    buffer += value;
    let i;
    while ((i = buffer.indexOf("\n\n")) >= 0) {            // one event per blank-line-separated block
      const block = buffer.slice(0, i); buffer = buffer.slice(i + 2);
      const event = block.match(/^event: (.*)$/m)[1], data = JSON.parse(block.match(/^data: (.*)$/m)[1]);
      if (event === "text") onText(data.text);
      else if (event === "done") done = data;
      else if (event === "error") throw new Error(data.message);
    }
  }
  return done;
}

const a = await ask("What was Best Buy's merchandise inventory at the end of FY2019?");
console.log("Answer:", a.answer, a.pages.map((p) => `${p.title} p.${p.page}`));
const s = await askStreaming("What was 3M's capital expenditure in FY2018?", (t) => process.stdout.write(t));
console.log("\nFinal:", s.final_answer, `$${s.cost_usd}`);
