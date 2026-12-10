# Calling finrag from another app

One endpoint, `POST /ask`, answers a question from the workspace's reports and returns JSON with the page each sentence relies on. Full reference with a "Try it out" button: `http://<host>/docs` (OpenAPI; click **Authorize** and paste the key).

**1. Get an API key.** A workspace admin creates one (shown once, stored only as a hash). A `viewer` key can ask; a `member` key can also upload documents.

```bash
curl -X POST http://localhost:8000/api-keys -H "Authorization: Bearer <admin sign-in token>" \
     -H "Content-Type: application/json" -d '{"name": "crm-integration", "role": "viewer"}'
```

**2. Ask.**

```bash
curl -X POST http://localhost:8000/ask -H "X-API-Key: fr_..." -H "Content-Type: application/json" \
     -d '{"question": "What was Best Buy'"'"'s merchandise inventory at the end of FY2019?"}'
```

```json
{
  "conversation_id": "9b3e...", "message_id": 412,
  "answer": "$5,409 million", "not_found": false,
  "text": "Best Buy's merchandise inventories were $5,409 million ... Final answer: $5,409 million",
  "parts": [{"text": "Best Buy's merchandise inventories were $5,409 million", "citations": [
             {"doc": "BESTBUY_2019_10K", "title": "Best Buy 10-K FY2019", "page": 52, "quote": "Merchandise inventories 5,409 5,209"}]}],
  "pages": [{"doc": "BESTBUY_2019_10K", "title": "Best Buy 10-K FY2019", "page": 52}],
  "warning": null,
  "search": {"query": "What was Best Buy's merchandise inventory at the end of FY2019?", "rewritten": false,
             "how": "filter", "documents": ["BESTBUY_2019_10K"]},
  "cost_usd": 0.0013
}
```

- `answer` is the short final answer; `"NOT FOUND"` (with `not_found: true`) when the documents do not contain it. The app says so instead of guessing.
- `pages` are 1-based, as a PDF viewer shows them. `GET /documents/{doc}/file` returns the PDF.
- `warning` is set when a number in the answer was not found in the cited text: show it to the user or check by hand.
- Optional request fields: `doc_ids` (search only these documents, ids from `GET /documents`) and `conversation_id` (a follow-up such as "and the year before?", rewritten into a full question before the search).

**Errors:** `401` bad key · `404` unknown document or conversation · `422` invalid body · `429` rate limit (30 questions/min per workspace) or the workspace's daily budget is used up: wait `Retry-After` seconds · `502` the model failed, retry later.

**Code:** [`ask.py`](ask.py) (Python, standard library only) and [`ask.mjs`](ask.mjs) (JavaScript `fetch`, Node 18+, including word-by-word streaming through `POST /conversations/{id}/messages`). Call the API from your server, never from a browser page: the key would be visible to every visitor.
