"""Download FinanceBench (open sample): questions, document list, and only the PDFs the questions use.

    uv run python scripts/download_data.py

Free (GitHub). Every PDF is checked against the git blob hash in the upstream repository, so a
truncated or changed file is caught before it silently lowers the scores. Already-downloaded,
valid files are skipped, so the script can be re-run after a network error.

License: CC BY-NC 4.0 (per the Hugging Face card). Kept out of git (see .gitignore).
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = "patronus-ai/financebench"
RAW = f"https://raw.githubusercontent.com/{REPO}/main"
OUT = Path("data/raw/financebench")
META = ["financebench_open_source.jsonl", "financebench_document_information.jsonl"]


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "finrag-data-script"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def git_blob_sha(content: bytes) -> str:
    """The hash GitHub shows for a file: sha1 of 'blob <size>\\0' + content."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def main() -> None:
    (OUT / "pdfs").mkdir(parents=True, exist_ok=True)
    for name in META:
        (OUT / name).write_bytes(fetch(f"{RAW}/data/{name}"))
    questions = [json.loads(line) for line in (OUT / META[0]).read_text(encoding="utf-8").splitlines() if line]
    used = sorted({q["doc_name"] for q in questions})

    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/main?recursive=1"))["tree"]
    blobs = {Path(t["path"]).stem: t for t in tree if t["path"].startswith("pdfs/") and t["path"].endswith(".pdf")}
    missing = [d for d in used if d not in blobs]
    if missing:
        sys.exit(f"Not in the upstream repository: {missing}")

    total = 0
    for i, doc in enumerate(used, 1):
        blob, dest = blobs[doc], OUT / "pdfs" / f"{doc}.pdf"
        if dest.exists() and git_blob_sha(dest.read_bytes()) == blob["sha"]:
            continue
        content = fetch(f"{RAW}/{blob['path']}")
        if git_blob_sha(content) != blob["sha"]:
            sys.exit(f"Checksum mismatch for {doc}: download again.")
        dest.write_bytes(content)
        total += len(content)
        print(f"[{i}/{len(used)}] {doc} ({len(content) / 1e6:.1f} MB)")
    print(f"{len(questions)} questions, {len(used)} PDFs ready in {OUT} ({total / 1e6:.0f} MB downloaded now)")


if __name__ == "__main__":
    main()
