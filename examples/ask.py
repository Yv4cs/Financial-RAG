"""Ask finrag a question from another Python app. Standard library only.

    set FINRAG_URL=http://localhost:8000      (PowerShell: $env:FINRAG_URL = "...")
    set FINRAG_API_KEY=fr_...                 a key from POST /api-keys (a viewer key is enough)
    python examples/ask.py "What was Best Buy's merchandise inventory at the end of FY2019?"
"""

import json
import os
import sys
import urllib.error
import urllib.request

URL = os.environ.get("FINRAG_URL", "http://localhost:8000")
KEY = os.environ["FINRAG_API_KEY"]


def ask(question: str, conversation_id: str | None = None, doc_ids: list[str] | None = None) -> dict:
    body = {"question": question, "conversation_id": conversation_id, "doc_ids": doc_ids}
    req = urllib.request.Request(f"{URL}/ask", data=json.dumps(body).encode(), method="POST",
                                 headers={"X-API-Key": KEY, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:   # an answer takes a few seconds
            return json.load(r)
    except urllib.error.HTTPError as e:
        # 401 bad key, 404 unknown document/conversation, 429 rate limit or daily budget
        # (wait Retry-After seconds), 502 the model failed (retry later).
        detail = json.load(e).get("detail")
        raise SystemExit(f"{e.code}: {detail} (Retry-After: {e.headers.get('Retry-After')})") from None


if __name__ == "__main__":
    a = ask(sys.argv[1] if len(sys.argv) > 1 else "What was Best Buy's merchandise inventory at the end of FY2019?")
    print("Answer:", a["answer"])
    for p in a["pages"]:
        print(f"  source: {p['title']}, page {p['page']}")
    if a["warning"]:
        print("  check by hand:", a["warning"])
    # A follow-up keeps the context: pass the conversation id back.
    b = ask("And the year before?", conversation_id=a["conversation_id"])
    print(f"Follow-up (searched as: {b['search']['query']!r}):", b["answer"])
    print(f"Cost: ${a['cost_usd'] + b['cost_usd']:.4f}")
