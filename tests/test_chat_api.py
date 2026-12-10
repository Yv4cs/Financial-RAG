"""M5.5: conversations and the streamed answer endpoint, with a fake Claude client ($0).

Needs the local Postgres; skipped if it is not running. One workspace gets a small uploaded
report (fake embedder), another stays empty. The fake client returns a message shaped like the
real API's: text blocks with search_result_location citations and a "Final answer:" line.
"""

import json
import os
import secrets
import uuid
from types import SimpleNamespace

import psycopg
import pytest

os.environ.setdefault("FINRAG_JWT_SECRET", secrets.token_urlsafe(48))

from fastapi.testclient import TestClient  # noqa: E402

from finrag.db import connect  # noqa: E402
from finrag.workspaces import create_workspace  # noqa: E402
from test_documents_api import FakeEmbedder, make_pdf  # noqa: E402

PASSWORD = "correct horse battery"


class FakeEmbedderWithQueries(FakeEmbedder):
    def queries(self, texts):
        return self.passages(texts)


class FakeStream:
    def __init__(self, message: dict):
        self.message = message
        self.text_stream = iter([b["text"] for b in message["content"] if b["type"] == "text"])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return SimpleNamespace(to_dict=lambda: self.message)


class FakeClaude:
    """Answers with the first source's number, cited, unless told to fail."""

    def __init__(self):
        self.calls = []
        self.rewrites = []
        self.fail = False
        self.rewrite_reply = None   # None: "<question> (Northwind, FY2019)"; or a raw text to return
        self.messages = SimpleNamespace(stream=self.stream, create=self.create)

    def create(self, **req):
        """The follow-up rewriter's call (structured output: a JSON text block)."""
        self.rewrites.append(req)
        prompt = req["messages"][0]["content"]
        last = prompt.split("<last_question>\n")[1].split("\n</last_question>")[0]
        text = self.rewrite_reply or json.dumps({"question": f"{last} (Northwind, FY2019)"})
        message = {"id": "msg_rw", "stop_reason": "end_turn", "content": [{"type": "text", "text": text}],
                   "usage": {"input_tokens": 600, "output_tokens": 40}}
        return SimpleNamespace(to_dict=lambda: message)

    def stream(self, **req):
        self.calls.append(req)
        if self.fail:
            raise RuntimeError("overloaded")
        first = req["messages"][0]["content"][0]   # the first search_result block
        return FakeStream({
            "id": "msg_fake", "model": req["model"], "stop_reason": "end_turn",
            "usage": {"input_tokens": 5000, "output_tokens": 300, "cache_read_input_tokens": 0},
            "content": [
                {"type": "text", "text": "Inventories were 5,409 million.",
                 "citations": [{"type": "search_result_location", "search_result_index": 0,
                                "cited_text": first["content"][0]["text"][:80],
                                "source": first["source"], "title": first["title"],
                                "start_block_index": 0, "end_block_index": 0}]},
                {"type": "text", "text": "\n\nFinal answer: 5,409", "citations": None},
            ]})


def events(response) -> list[tuple[str, dict]]:
    out = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    try:
        owner = connect(autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("local Postgres is not running")
    from finrag import api
    fake = FakeClaude()
    tag = uuid.uuid4().hex[:8]
    spaces = {}
    with pytest.MonkeyPatch.context() as mp:
        storage = tmp_path_factory.mktemp("storage")
        mp.setattr(api, "STORAGE", storage)
        mp.setattr(api.worker, "storage", storage)
        mp.setattr(api.worker, "embedder", lambda: FakeEmbedderWithQueries())
        mp.setattr(api, "get_embedder", lambda: FakeEmbedderWithQueries())
        mp.setattr(api, "client_factory", lambda: fake)
        try:
            for name in ("A", "B"):
                email = f"chat-{name.lower()}-{tag}@test.example"
                ws, _ = create_workspace(owner, f"chat {name} {tag}", email, PASSWORD)
                spaces[name] = {"ws": ws, "admin": email}
            with TestClient(api.app) as client:
                h = login(client, spaces["A"]["admin"])
                report = make_pdf([f"Page {i}. Consolidated Balance Sheets. Merchandise inventories 5,409. " * 40
                                   for i in range(4)])   # several pages, so more than one chunk
                doc = client.post("/documents", headers=h, files={"file": ("northwind.pdf", report, "application/pdf")},
                                  data={"company": "Northwind", "doc_type": "10k", "fiscal_year": "2019"}).json()
                assert api.worker.idle.wait(30)
                spaces["A"]["doc"] = doc["id"]
                yield client, fake, spaces, tag, owner
        finally:
            for s in spaces.values():
                owner.execute("DELETE FROM audit_log WHERE workspace_id = %s", (s["ws"],))
                owner.execute("DELETE FROM workspaces WHERE id = %s", (s["ws"],))   # cascades
            owner.close()


def login(client, email):
    r = client.post("/auth/login", data={"username": email, "password": PASSWORD})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def ask(client, h, conv, question="What were Northwind's inventories in FY2019?"):
    return client.post(f"/conversations/{conv}/messages", headers=h, json={"question": question})


def test_answer_streams_and_is_saved(env):
    client, fake, spaces, _, _ = env
    h = login(client, spaces["A"]["admin"])
    conv = client.post("/conversations", headers=h, json={}).json()
    r = ask(client, h, conv["id"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = events(r)
    kinds = [k for k, _ in ev]
    assert kinds[0] == "sources" and kinds[-1] == "done" and "text" in kinds
    sources = ev[0][1]
    assert sources["how"] == "filter" and sources["documents"] == [spaces["A"]["doc"]]   # "Northwind" was recognised
    n = len(sources["pages"])
    assert 1 < n <= 10 and all(p["page"] >= 1 for p in sources["pages"])                 # 1-based for the viewer
    done = ev[-1][1]
    assert done["final_answer"] == "5,409" and done["not_found"] is False and done["flag"] is None
    assert done["pages"] == [{k: sources["pages"][0][k] for k in ("doc", "title", "page")}]
    assert done["cost_usd"] > 0
    assert "".join(d["text"] for k, d in ev if k == "text").endswith("Final answer: 5,409")
    # What Claude was sent: the M4 settings.
    req = fake.calls[-1]
    assert req["model"] == "claude-haiku-5-5" and len(req["messages"][0]["content"]) == n + 1   # sources + question
    saved = client.get(f"/conversations/{conv['id']}", headers=h).json()
    assert saved["title"].startswith("What were Northwind")
    user, answer = saved["messages"]
    assert user["role"] == "user" and answer["role"] == "assistant"
    assert answer["final_answer"] == "5,409" and answer["citations"][0]["cites"][0]["page"] == sources["pages"][0]["page"]
    assert client.get("/usage", headers=h).json()["spent_today_usd"] > 0


def test_nothing_to_search_costs_nothing(env):
    client, fake, spaces, _, _ = env
    h = login(client, spaces["B"]["admin"])   # workspace B has no documents
    conv = client.post("/conversations", headers=h, json={}).json()
    calls = len(fake.calls)
    done = events(ask(client, h, conv["id"]))[-1][1]
    assert done["not_found"] is True and done["cost_usd"] == 0
    assert len(fake.calls) == calls


def test_picked_documents_and_unknown_ones(env):
    client, _, spaces, _, _ = env
    h = login(client, spaces["A"]["admin"])
    assert client.post("/conversations", headers=h, json={"doc_ids": ["u_nope"]}).status_code == 404
    conv = client.post("/conversations", headers=h, json={"doc_ids": [spaces["A"]["doc"]]}).json()
    sources = events(ask(client, h, conv["id"], "How did revenue change?"))[0][1]
    assert sources["how"] == "picked" and sources["documents"] == [spaces["A"]["doc"]]


def test_conversations_are_private(env):
    client, _, spaces, tag, _ = env
    ha = login(client, spaces["A"]["admin"])
    conv = client.post("/conversations", headers=ha, json={}).json()
    client.post("/users", headers=ha, json={"email": f"chat-viewer-{tag}@test.example", "password": PASSWORD,
                                            "role": "viewer"})
    hv = login(client, f"chat-viewer-{tag}@test.example")
    hb = login(client, spaces["B"]["admin"])
    for h in (hv, hb):   # a colleague in the same workspace, and another workspace
        assert client.get(f"/conversations/{conv['id']}", headers=h).status_code == 404
        assert ask(client, h, conv["id"]).status_code == 404
        assert conv["id"] not in {c["id"] for c in client.get("/conversations", headers=h).json()}
    # A viewer may ask in their own conversation.
    own = client.post("/conversations", headers=hv, json={}).json()
    assert events(ask(client, hv, own["id"]))[-1][0] == "done"


def test_failure_is_reported_in_the_stream(env):
    client, fake, spaces, _, owner = env
    h = login(client, spaces["A"]["admin"])
    conv = client.post("/conversations", headers=h, json={}).json()
    fake.fail = True
    try:
        ev = events(ask(client, h, conv["id"]))
    finally:
        fake.fail = False
    assert ev[-1][0] == "error" and "overloaded" not in ev[-1][1]["message"]   # no internals leaked
    roles = [m["role"] for m in client.get(f"/conversations/{conv['id']}", headers=h).json()["messages"]]
    assert roles == ["user"]


def test_daily_budget_stops_before_the_call(env):
    client, fake, spaces, _, owner = env
    h = login(client, spaces["A"]["admin"])
    conv = client.post("/conversations", headers=h, json={}).json()
    # Today's spend is raised past the budget by one expensive message (0 would mean "no limit").
    spend = owner.execute("INSERT INTO messages (conversation_id, workspace_id, role, content, cost_usd)"
                          " VALUES (%s, %s, 'assistant', 'expensive', 2) RETURNING id",
                          (conv["id"], spaces["A"]["ws"])).fetchone()[0]
    calls = len(fake.calls)
    try:
        r = ask(client, h, conv["id"])
    finally:
        owner.execute("DELETE FROM messages WHERE id = %s", (spend,))
    assert r.status_code == 429 and len(fake.calls) == calls


def test_follow_up_is_rewritten_before_searching(env):
    client, fake, spaces, _, _ = env
    h = login(client, spaces["A"]["admin"])
    conv = client.post("/conversations", headers=h, json={}).json()
    events(ask(client, h, conv["id"]))                       # first question: no rewrite
    n = len(fake.rewrites)
    ev = events(ask(client, h, conv["id"], "And its operating income?"))
    assert len(fake.rewrites) == n + 1
    prompt = fake.rewrites[-1]["messages"][0]["content"]
    assert "What were Northwind's inventories in FY2019?" in prompt and "5,409" in prompt   # question + answer
    sources, done = ev[0][1], ev[-1][1]
    assert sources["rewritten"] and sources["search_query"] == "And its operating income? (Northwind, FY2019)"
    assert fake.calls[-1]["messages"][0]["content"][-1]["text"].endswith("(Northwind, FY2019)")   # answered too
    saved = client.get(f"/conversations/{conv['id']}", headers=h).json()["messages"][-1]
    assert saved["search_query"] == sources["search_query"]
    assert done["cost_usd"] == pytest.approx(float(saved["cost_usd"]), abs=1e-6)
    # A third turn sees the earlier turns by their standalone questions.
    events(ask(client, h, conv["id"], "And the year before?"))
    assert "And its operating income? (Northwind, FY2019)" in fake.rewrites[-1]["messages"][0]["content"]


def test_a_failed_rewrite_falls_back_to_the_question(env):
    client, fake, spaces, _, _ = env
    h = login(client, spaces["A"]["admin"])
    conv = client.post("/conversations", headers=h, json={}).json()
    events(ask(client, h, conv["id"]))
    fake.rewrite_reply = "not json"
    try:
        ev = events(ask(client, h, conv["id"], "And its operating income?"))
    finally:
        fake.rewrite_reply = None
    assert ev[0][1]["search_query"] == "And its operating income?" and not ev[0][1]["rewritten"]
    assert ev[-1][0] == "done"

def test_another_workspaces_documents_cannot_be_picked(env):
    client, _, spaces, _, _ = env
    hb = login(client, spaces["B"]["admin"])
    r = client.post("/conversations", headers=hb, json={"doc_ids": [spaces["A"]["doc"]]})
    assert r.status_code == 404   # A's document does not exist as far as B can tell


# ------------------------------------------------------------- M7: POST /ask (JSON, API key)

def api_key(client, spaces, ws="A", role="viewer"):
    h = login(client, spaces[ws]["admin"])
    key = client.post("/api-keys", headers=h, json={"name": f"integration-{role}", "role": role}).json()["key"]
    return {"X-API-Key": key}


def conversation_count(owner, ws_id):
    return owner.execute("SELECT count(*) FROM conversations WHERE workspace_id = %s", (ws_id,)).fetchone()[0]


def test_ask_with_api_key_returns_json_with_citations(env):
    client, fake, spaces, _, owner = env
    k = api_key(client, spaces)   # a viewer key is enough to ask
    r = client.post("/ask", headers=k, json={"question": "What were Northwind's inventories in FY2019?"})
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    body = r.json()
    assert body["answer"] == "5,409" and body["not_found"] is False and body["warning"] is None
    assert body["text"].endswith("Final answer: 5,409")
    cite = body["parts"][0]["citations"][0]
    assert cite["doc"] == spaces["A"]["doc"] and cite["page"] >= 1 and cite["quote"]
    assert body["pages"] == [{k: cite[k] for k in ("doc", "title", "page")}]
    assert body["search"] == {"query": "What were Northwind's inventories in FY2019?", "rewritten": False,
                              "how": "filter", "documents": [spaces["A"]["doc"]]}
    assert body["cost_usd"] > 0
    # Saved like a chat: budget, audit (marked as API use), and the conversation can be read back.
    row = owner.execute("SELECT detail FROM audit_log WHERE workspace_id = %s AND action = 'ask'"
                        " ORDER BY id DESC LIMIT 1", (spaces["A"]["ws"],)).fetchone()[0]
    assert row["via"] == "api" and row["conversation"] == body["conversation_id"]
    saved = client.get(f"/conversations/{body['conversation_id']}", headers=k).json()
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert saved["messages"][1]["id"] == body["message_id"]


def test_ask_follow_up_with_conversation_id(env):
    client, fake, spaces, _, _ = env
    k = api_key(client, spaces)
    first = client.post("/ask", headers=k, json={"question": "What were Northwind's inventories in FY2019?"}).json()
    r = client.post("/ask", headers=k, json={"question": "And its operating income?",
                                             "conversation_id": first["conversation_id"]}).json()
    assert r["conversation_id"] == first["conversation_id"]
    assert r["search"]["rewritten"] and r["search"]["query"] == "And its operating income? (Northwind, FY2019)"


def test_ask_with_picked_documents(env):
    client, _, spaces, _, owner = env
    k = api_key(client, spaces)
    r = client.post("/ask", headers=k, json={"question": "How did revenue change?", "doc_ids": [spaces["A"]["doc"]]})
    assert r.json()["search"]["how"] == "picked"
    before = conversation_count(owner, spaces["A"]["ws"])
    assert client.post("/ask", headers=k, json={"question": "x", "doc_ids": ["u_nope"]}).status_code == 404
    assert conversation_count(owner, spaces["A"]["ws"]) == before   # a refused call leaves nothing behind


def test_ask_refusals(env):
    client, fake, spaces, _, owner = env
    question = {"question": "What were Northwind's inventories in FY2019?"}
    assert client.post("/ask", json=question).status_code == 401
    assert client.post("/ask", headers={"X-API-Key": "fr_not-a-key"}, json=question).status_code == 401
    assert client.post("/ask", headers=api_key(client, spaces), json={"question": ""}).status_code == 422
    # Workspace B's key cannot continue (or see) a conversation of workspace A, nor pick A's document.
    ka, kb = api_key(client, spaces), api_key(client, spaces, "B")
    conv = client.post("/ask", headers=ka, json=question).json()["conversation_id"]
    assert client.post("/ask", headers=kb, json={**question, "conversation_id": conv}).status_code == 404
    assert client.post("/ask", headers=kb, json={**question, "doc_ids": [spaces["A"]["doc"]]}).status_code == 404


def test_ask_model_failure_is_502_without_internals(env):
    client, fake, spaces, _, _ = env
    k = api_key(client, spaces)
    fake.fail = True
    try:
        r = client.post("/ask", headers=k, json={"question": "What were Northwind's inventories in FY2019?"})
    finally:
        fake.fail = False
    assert r.status_code == 502 and "overloaded" not in r.text


def test_ask_budget_stops_before_the_call(env):
    client, fake, spaces, _, owner = env
    k = api_key(client, spaces)
    conv = client.post("/ask", headers=k, json={"question": "What were Northwind's inventories in FY2019?"}).json()
    spend = owner.execute("INSERT INTO messages (conversation_id, workspace_id, role, content, cost_usd)"
                          " VALUES (%s, %s, 'assistant', 'expensive', 2) RETURNING id",
                          (conv["conversation_id"], spaces["A"]["ws"])).fetchone()[0]
    calls, before = len(fake.calls), conversation_count(owner, spaces["A"]["ws"])
    try:
        r = client.post("/ask", headers=k, json={"question": "What were Northwind's inventories in FY2019?"})
    finally:
        owner.execute("DELETE FROM messages WHERE id = %s", (spend,))
    assert r.status_code == 429 and len(fake.calls) == calls
    assert conversation_count(owner, spaces["A"]["ws"]) == before


def test_openapi_documents_ask_with_api_key():
    from finrag import api
    spec = api.app.openapi()
    op = spec["paths"]["/ask"]["post"]
    assert {"API key": []} in op["security"]
    assert spec["components"]["securitySchemes"]["API key"] == {
        "type": "apiKey", "in": "header", "name": "X-API-Key", "description": "For integrations: a key from POST /api-keys"}
    assert {"401", "404", "429", "502"} <= set(op["responses"])
