// finrag chat UI: plain JavaScript, no build step, no third-party code.
// Everything the server sends is put on the page as text (textContent / createElement),
// never as HTML, so a document or an answer cannot inject markup or scripts.

"use strict";

const $ = (id) => document.getElementById(id);
const state = { token: sessionStorage.getItem("finrag.token"), me: null, docs: [], conv: null, busy: false };

// ------------------------------------------------------------------ API helpers

async function api(path, { method = "GET", json, form, raw } = {}) {
  const headers = {};
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  let body;
  if (json !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(json); }
  if (form !== undefined) body = form;
  const res = await fetch(path, { method, headers, body });
  if (res.status === 401 && path !== "/auth/login") { signOut(); throw new Error("Your session has ended. Please sign in again."); }
  if (raw) return res;
  if (!res.ok) throw new Error(await errorText(res));
  return res.json();
}

async function errorText(res) {
  try {
    const data = await res.json();
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) return data.detail.map((d) => d.msg).join("; ");
  } catch { /* not JSON */ }
  return `Request failed (${res.status}).`;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c !== null && c !== undefined) node.append(c);
  return node;
}

const money = (x) => `$${Number(x || 0).toFixed(4)}`;

// ---------------------------------------------------------------------- sign in

$("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const err = $("login-error");
  err.hidden = true;
  const form = new URLSearchParams({ username: $("login-email").value, password: $("login-password").value });
  try {
    const res = await fetch("/auth/login", { method: "POST", body: form });
    if (!res.ok) throw new Error(await errorText(res));
    state.token = (await res.json()).access_token;
    sessionStorage.setItem("finrag.token", state.token);
    $("login-password").value = "";
    await start();
  } catch (ex) {
    err.textContent = ex.message;
    err.hidden = false;
  }
});

function signOut() {
  state.token = null;
  sessionStorage.removeItem("finrag.token");
  $("app-view").hidden = true;
  $("login-view").hidden = false;
}
$("logout").addEventListener("click", signOut);

// --------------------------------------------------------------------- start-up

async function start() {
  if (!state.token) { $("login-view").hidden = false; return; }
  try {
    state.me = await api("/auth/me");
  } catch { signOut(); return; }
  $("login-view").hidden = true;
  $("app-view").hidden = false;
  $("ws-name").textContent = state.me.workspace.name;
  $("ws-badge").hidden = !state.me.workspace.is_demo;
  $("who").textContent = `${state.me.name} · ${state.me.role}`;
  $("upload-box").hidden = state.me.workspace.is_demo || state.me.role === "viewer";
  await Promise.all([loadDocuments(), loadConversations(), loadUsage()]);
  newChat();
}

async function loadUsage() {
  const u = await api("/usage");
  $("usage").textContent = `${money(u.spent_today_usd)} of $${Number(u.daily_budget_usd).toFixed(2)} today`;
}

// -------------------------------------------------------------------- documents

let docTimer = null;
async function loadDocuments() {
  state.docs = await api("/documents");
  renderDocuments();
  renderScope();
  clearTimeout(docTimer);
  if (state.docs.some((d) => d.status === "queued" || d.status === "processing")) docTimer = setTimeout(loadDocuments, 4000);
}

const docLabel = (d) => d.title && d.title !== d.id ? d.title : d.id;
const docById = (id) => state.docs.find((d) => d.id === id);

function renderDocuments() {
  const q = $("doc-filter").value.trim().toLowerCase();
  const list = $("documents");
  list.replaceChildren();
  const shown = state.docs.filter((d) => !q || `${d.id} ${d.title || ""} ${d.company}`.toLowerCase().includes(q));
  for (const d of shown) {
    const title = el("span", { class: "doc-title", title: `${d.company} · ${d.doc_type} · FY${d.fiscal_year}` },
      d.status === "ready" ? el("button", { onclick: () => openPage(d.id, 1) }, docLabel(d)) : docLabel(d));
    const status = el("span", { class: `status ${d.status}`, title: d.error || "" }, d.status);
    list.append(el("li", {}, title, status));
  }
  $("doc-count").textContent = `(${state.docs.length})`;
}
$("doc-filter").addEventListener("input", renderDocuments);

function renderScope() {
  const sel = $("scope");
  const current = sel.value;
  sel.replaceChildren(el("option", { value: "" }, "All documents (automatic)"));
  for (const d of state.docs.filter((x) => x.status === "ready")) sel.append(el("option", { value: d.id }, docLabel(d)));
  sel.value = current;
}

$("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = new FormData(e.target);
  if (!form.get("quarter")) form.delete("quarter");
  const msg = $("upload-msg");
  msg.textContent = "Uploading…";
  try {
    const doc = await api("/documents", { method: "POST", form });
    msg.textContent = `Queued: ${docLabel(doc)}. It is ready to ask about when its status disappears.`;
    e.target.reset();
    await loadDocuments();
  } catch (ex) {
    msg.textContent = ex.message;
  }
});

// Citations open the PDF in the browser's viewer at the cited page. The tab is opened at
// once (so the click is not treated as a pop-up), then pointed at a short-lived file link.
async function openPage(docId, page) {
  const tab = window.open("about:blank", "_blank");
  try {
    const link = await api(`/documents/${encodeURIComponent(docId)}/file-link`, { method: "POST" });
    if (tab) { tab.opener = null; tab.location.href = `${link.url}#page=${page}`; }
    else window.location.assign(`${link.url}#page=${page}`);
  } catch (ex) {
    if (tab) tab.close();
    alert(ex.message);
  }
}

// ------------------------------------------------------------------ conversations

async function loadConversations() {
  const convs = await api("/conversations");
  const list = $("conversations");
  list.replaceChildren();
  for (const c of convs) {
    list.append(el("li", { class: state.conv && state.conv.id === c.id ? "active" : "", title: c.title || "",
                           onclick: () => openConversation(c.id) }, c.title || "New chat"));
  }
}

function newChat() {
  state.conv = null;
  $("messages").replaceChildren($("empty") || emptyState());
  $("empty").hidden = false;
  $("scope").hidden = false;
  $("scope-locked").hidden = true;
  $("question").focus();
  loadConversations();
}
$("new-chat").addEventListener("click", newChat);

const emptyTemplate = $("empty").cloneNode(true);
function emptyState() { return emptyTemplate.cloneNode(true); }
document.addEventListener("click", (e) => {
  if (e.target.classList.contains("example")) { $("question").value = e.target.textContent; $("question").focus(); }
});

async function openConversation(id) {
  const conv = await api(`/conversations/${id}`);
  state.conv = conv;
  lockScope(conv);
  const box = $("messages");
  box.replaceChildren();
  let lastQuestion = "";
  for (const m of conv.messages) {
    if (m.role === "user") { box.append(userMessage(m.content)); lastQuestion = m.content; continue; }
    const view = answerView();
    box.append(view.root);
    view.finish({ blocks: m.citations || [{ text: m.content, cites: [] }], final_answer: m.final_answer,
                  not_found: m.not_found, flag: m.flag, cost_usd: m.cost_usd,
                  pages: pagesOf(m.citations || []) },
                m.search_query && m.search_query !== lastQuestion ? m.search_query : null);
  }
  box.scrollTop = box.scrollHeight;
  loadConversations();
}

function lockScope(conv) {
  const picked = conv.doc_ids && conv.doc_ids.length;
  $("scope").hidden = true;
  $("scope-locked").hidden = false;
  $("scope-locked").textContent = picked ? conv.doc_ids.map((id) => docLabel(docById(id) || { id })).join(", ")
                                          : "All documents (automatic)";
}

function pagesOf(blocks) {
  const seen = new Map();
  for (const b of blocks) for (const c of b.cites || []) {
    const key = `${c.doc}|${c.page}`;
    if (!seen.has(key)) seen.set(key, { doc: c.doc, title: c.title, page: c.page });
  }
  return [...seen.values()];
}

// ------------------------------------------------------------------------ asking

function userMessage(text) {
  return el("div", { class: "msg user" }, el("div", { class: "bubble" }, text));
}

// Light formatting of Claude's text: **bold**, "# " headings shown as bold lines. Built from
// text nodes only.
function formatted(text) {
  const frag = document.createDocumentFragment();
  const lines = text.split("\n");
  lines.forEach((line, i) => {
    const heading = line.match(/^#{1,4}\s+(.*)$/);
    if (heading) frag.append(el("strong", {}, heading[1]));
    else {
      for (const part of line.split(/(\*\*[^*\n]+\*\*)/)) {
        if (part.startsWith("**") && part.endsWith("**") && part.length > 4) frag.append(el("strong", {}, part.slice(2, -2)));
        else if (part) frag.append(document.createTextNode(part));
      }
    }
    if (i < lines.length - 1) frag.append("\n");
  });
  return frag;
}

function answerView() {
  const searched = el("div", { class: "searched" });
  searched.hidden = true;
  const body = el("div", { class: "body streaming" });
  const extra = el("div");
  const root = el("div", { class: "msg assistant" }, el("div", { class: "answer" }, searched, body, extra));
  let streamed = "";
  return {
    root,
    status(text) { searched.hidden = false; searched.textContent = text; },
    append(text) { streamed += text; body.textContent = streamed; },
    error(message) { body.classList.remove("streaming"); root.classList.add("error"); body.textContent = message; },
    finish(done, searchQuery) {
      body.classList.remove("streaming");
      if (searchQuery) { searched.hidden = false; searched.textContent = `Searched for: ${searchQuery}`; }
      else searched.hidden = true;
      // Number the cited pages in order of first use: [1] [2] …
      const numbers = new Map();
      (done.pages || []).forEach((p, i) => numbers.set(`${p.doc}|${p.page}`, i + 1));
      body.replaceChildren();
      for (const b of done.blocks || []) {
        body.append(formatted(b.text.replace(/\n*Final answer:[\s\S]*$/i, "")));
        const marks = new Set();
        for (const c of b.cites || []) {
          const n = numbers.get(`${c.doc}|${c.page}`);
          if (!n || marks.has(n)) continue;
          marks.add(n);
          body.append(el("button", { class: "cite", title: `${c.title}, page ${c.page}\n“${(c.quote || "").slice(0, 200)}”`,
                                     onclick: () => openPage(c.doc, c.page) }, String(n)));
        }
      }
      extra.replaceChildren();
      if (done.final_answer) {
        extra.append(el("div", { class: `final ${done.not_found ? "notfound" : ""}` },
          el("span", { class: "label" }, done.not_found ? "Not found in the reports" : "Answer"),
          el("span", { class: "value" }, done.final_answer)));
      }
      if (done.flag) extra.append(el("div", { class: "flag", role: "note" }, `⚠ ${done.flag}`));
      if ((done.pages || []).length) {
        const src = el("div", { class: "sources" }, el("span", { class: "label" }, "Sources:"));
        done.pages.forEach((p, i) => src.append(el("button", { class: "source", onclick: () => openPage(p.doc, p.page) },
                                                   `[${i + 1}] ${p.title} · p. ${p.page}`)));
        extra.append(src);
      }
      extra.append(el("div", { class: "meta" }, `Cost ${money(done.cost_usd)}`));
    },
  };
}

// Server-Sent Events over a POST: fetch + a stream reader (EventSource only does GET).
async function* sseEvents(res) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      let event = "message", data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      yield { event, data: data ? JSON.parse(data) : null };
    }
  }
}

$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask-form").requestSubmit(); }
});

$("ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (!question || state.busy) return;
  state.busy = true;
  $("ask").disabled = true;
  const box = $("messages");
  const empty = $("empty");
  if (empty) empty.remove();
  box.append(userMessage(question));
  const view = answerView();
  box.append(view.root);
  view.status("Searching the reports…");
  box.scrollTop = box.scrollHeight;
  $("question").value = "";
  try {
    if (!state.conv) {
      const scope = $("scope").value;
      state.conv = await api("/conversations", { method: "POST", json: scope ? { doc_ids: [scope] } : {} });
      lockScope(state.conv);
    }
    const res = await api(`/conversations/${state.conv.id}/messages`, { method: "POST", json: { question }, raw: true });
    if (!res.ok) throw new Error(await errorText(res));
    let searchQuery = null;
    for await (const { event, data } of sseEvents(res)) {
      if (event === "sources") {
        searchQuery = data.rewritten ? data.search_query : null;
        const n = data.pages.length;
        view.status(n ? `Reading ${n} passages${searchQuery ? ` for: ${searchQuery}` : ""}…` : "No passages to read.");
      } else if (event === "text") {
        view.append(data.text);
      } else if (event === "done") {
        view.finish(data, searchQuery);
      } else if (event === "error") {
        view.error(data.message);
      }
      box.scrollTop = box.scrollHeight;
    }
  } catch (ex) {
    view.error(ex.message);
  } finally {
    state.busy = false;
    $("ask").disabled = false;
    loadConversations();
    loadUsage().catch(() => {});
  }
});

start();
