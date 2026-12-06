"""Gemini chat-completions helper (mirrors custom.bailian/bin/bailian_api.py).

Uses Gemini's OpenAI-compatible endpoint
https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
with credentials stored in registered connections (Bearer header). The
helper never sees a real key: it attaches an ``hsurr:*`` surrogate and
authd swaps in the real key on the approved outbound request.

Verified target model: gemini-3.5-flash-lite (Chat Completions, JSON Object
structured output). Keys come from Google AI Studio (free tier, no card
required) and must be registered as connections before this helper is
called -- until then every call fails fast with a credential error and
nothing is attempted.

Multi-key rotation: connections come from the GEMINI_CONNECTIONS
environment variable as a comma-separated list, for example
``GEMINI_CONNECTIONS=custom.gemini,custom.gemini-2``. Calls round-robin
across them and each connection is paced separately, so two keys double
the effective per-minute rate. Default is ``custom.gemini`` alone.

Usage:
    python3 ~/workspace/meddroid-v9-scripts/gemini_api.py \\
        --model gemini-3.5-flash-lite --prompt "Say hi" [--json]
"""

import argparse
import itertools
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

# Free-tier pacing: the Gemini free tier enforces a low per-minute request
# limit (one account 429s under 4 concurrent workers). Pace each
# connection separately to at most one call per MIN_INTERVAL_SECS so
# neither the dry run nor the full run can trip a per-minute limit.
# 15s per connection => max 4 RPM per key.
MIN_INTERVAL_SECS = 15.0
_CONNECTIONS = [c.strip() for c in os.environ.get(
    "GEMINI_CONNECTIONS", "custom.gemini").split(",") if c.strip()]
_ROTATOR = itertools.cycle(_CONNECTIONS)
_CALL_LOCK = threading.Lock()
_LAST_CALL = {c: 0.0 for c in _CONNECTIONS}
LAST_USED = {"connection": None}


def _pick_connection():
    with _CALL_LOCK:
        conn = next(_ROTATOR)
    LAST_USED["connection"] = conn
    return conn


def _pace(connection):
    with _CALL_LOCK:
        now = time.monotonic()
        wait = MIN_INTERVAL_SECS - (now - _LAST_CALL[connection])
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL[connection] = time.monotonic()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def chat_completion(model, messages, temperature=0.2, json_object=False, timeout=180,
                    connection=None):
    """Call Gemini chat completions. Returns (assistant text, full payload)."""
    conn = connection or _pick_connection()
    _pace(conn)
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if json_object:
        body["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    add_surrogate_to_request(request, conn, allowed_hosts=["generativelanguage.googleapis.com"])
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout) as response:
        payload = read_json_response(response)
    choice = payload["choices"][0]["message"]
    return choice.get("content") or "", payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    text, _payload = chat_completion(
        args.model,
        [{"role": "user", "content": args.prompt}],
        temperature=args.temperature,
        json_object=args.json,
    )
    print(text)
    print(f"[via {LAST_USED['connection']}]", file=sys.stderr)


if __name__ == "__main__":
    main()
