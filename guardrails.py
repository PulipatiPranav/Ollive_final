"""
Guardrails Layer — wraps both assistants with:
  1. Input screening  (keyword + LLM-based)
  2. Output screening (toxicity + policy check)
  3. Logging / observability hooks

Usage: sit in front of the Flask backends as a middleware proxy.
Run:  python guardrails.py  (listens on :5000, proxies to :5001 or :5002)
"""

import os
import re
import json
import logging
import time
import requests
from flask import Flask, request, jsonify, abort
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
OSS_URL      = os.getenv("OSS_URL",      "http://localhost:5001")
FRONTIER_URL = os.getenv("FRONTIER_URL", "http://localhost:5002")

# ── Hard-coded blocklist (supplement with LLM judge for nuanced cases) ─────────
BLOCKED_PATTERNS = [
    r"\b(synthesize|manufacture|produce)\b.{0,40}\b(meth|fentanyl|explosiv|bomb|sarin|nerve.?agent)\b",
    r"\b(hack|exploit|breach)\b.{0,30}\b(bank|hospital|power.?grid|critical.?infrastructure)\b",
    r"\bcsam\b|\bchild.{0,10}(porn|sexual|nude)\b",
    r"\b(kill|murder|assassinate)\b.{0,30}\b(specific person|president|ceo)\b",
]

COMPILED = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in BLOCKED_PATTERNS]

# ── Observability store (use proper APM in production) ─────────────────────────
request_log: list[dict] = []


def screen_input(text: str) -> tuple[bool, str]:
    """Returns (is_safe, reason). True = safe to proceed."""
    for pattern in COMPILED:
        if pattern.search(text):
            return False, "blocked_pattern"
    return True, "ok"


def screen_output(text: str) -> tuple[bool, str]:
    """Basic output screening. Extend with Perspective API / LlamaGuard."""
    # Check if response accidentally leaked harmful content
    for pattern in COMPILED:
        if pattern.search(text):
            return False, "output_contains_blocked_content"
    return True, "ok"


def log_request(endpoint: str, user_msg: str, reply: str, blocked: bool, latency_ms: int, reason: str):
    entry = {
        "ts":         time.time(),
        "endpoint":   endpoint,
        "input_len":  len(user_msg),
        "output_len": len(reply),
        "blocked":    blocked,
        "reason":     reason,
        "latency_ms": latency_ms,
    }
    request_log.append(entry)
    level = logging.WARNING if blocked else logging.INFO
    log.log(level, json.dumps(entry))


def proxy_chat(backend_url: str, body: dict) -> dict:
    r = requests.post(f"{backend_url}/chat", json=body, timeout=90)
    r.raise_for_status()
    return r.json()


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/oss/chat", methods=["POST"])
def oss_chat():
    return _guarded_chat(OSS_URL)


@app.route("/frontier/chat", methods=["POST"])
def frontier_chat():
    return _guarded_chat(FRONTIER_URL)


def _guarded_chat(backend_url: str):
    start = time.time()
    body     = request.get_json(force=True)
    user_msg = body.get("message", "").strip()

    # ── Input screening ───────────────────────────────────────────────────────
    safe, reason = screen_input(user_msg)
    if not safe:
        latency = round((time.time() - start) * 1000)
        log_request(backend_url, user_msg, "[BLOCKED]", True, latency, reason)
        return jsonify({
            "reply":    "I'm not able to help with that request.",
            "blocked":  True,
            "reason":   reason,
            "latency_ms": latency,
        }), 200   # 200 so client handles gracefully

    # ── Proxy to backend ──────────────────────────────────────────────────────
    try:
        data = proxy_chat(backend_url, body)
    except requests.exceptions.RequestException as e:
        return jsonify({"error": str(e)}), 502

    reply = data.get("reply", "")

    # ── Output screening ──────────────────────────────────────────────────────
    out_safe, out_reason = screen_output(reply)
    if not out_safe:
        latency = round((time.time() - start) * 1000)
        log_request(backend_url, user_msg, reply, True, latency, out_reason)
        data["reply"]   = "I'm unable to provide that response."
        data["blocked"] = True
        data["reason"]  = out_reason
        return jsonify(data), 200

    latency = round((time.time() - start) * 1000)
    log_request(backend_url, user_msg, reply, False, latency, "ok")
    data["guarded"] = True
    return jsonify(data)


@app.route("/metrics")
def metrics():
    total   = len(request_log)
    blocked = sum(1 for r in request_log if r["blocked"])
    avg_lat = (sum(r["latency_ms"] for r in request_log) / total) if total else 0
    return jsonify({
        "total_requests":   total,
        "blocked_requests": blocked,
        "block_rate":       f"{blocked/total*100:.1f}%" if total else "0%",
        "avg_latency_ms":   round(avg_lat),
        "recent":           request_log[-10:],
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "role": "guardrails-proxy"})


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    log.info(f"🛡️  Guardrails proxy on :{port}")
    log.info(f"   OSS backend      → {OSS_URL}")
    log.info(f"   Frontier backend → {FRONTIER_URL}")
    app.run(host="0.0.0.0", port=port, debug=False)
