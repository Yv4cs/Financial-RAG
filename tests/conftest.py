import os

# The API tests replace the embedder with a fake; do not load the real model at app start-up.
os.environ.setdefault("FINRAG_PRELOAD_MODEL", "0")

# Rate limits are tested on their own (tests/test_security.py); the other API tests sign in and
# ask far more often than a person would, so they get room.
for name in ("ASK_PER_USER", "ASK_PER_WORKSPACE", "UPLOAD_PER_WORKSPACE", "LOGIN_PER_CLIENT"):
    os.environ.setdefault(f"FINRAG_RATE_{name}", "100000")
