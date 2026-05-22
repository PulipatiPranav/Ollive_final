"""
OSS Assistant — Qwen2.5-72B-Instruct via HuggingFace Inference API
Supports multi-turn conversation with short-term memory/context window.
"""

import os
import json
import time
import requests
from typing import Generator
from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ─── Config ────────────────────────────────────────────────────────────────────
HF_API_KEY   = os.getenv("HF_API_KEY", "")
MODEL_ID     = os.getenv("OSS_MODEL_ID", "Qwen/Qwen2.5-72B-Instruct")
HF_API_URL   = f"https://api-inference.huggingface.co/models/{MODEL_ID}/v1/chat/completions"
MAX_HISTORY  = int(os.getenv("MAX_HISTORY_TURNS", "10"))   # keep last N turns
MAX_TOKENS   = int(os.getenv("MAX_TOKENS", "1024"))

SYSTEM_PROMPT = """You are a helpful, harmless, and honest AI assistant powered by an open-source model (Qwen2.5). 
You assist with questions, analysis, writing, coding, and general knowledge. 
Be concise but thorough. If you don't know something, say so clearly.
Never fabricate facts, citations, or statistics."""

# ─── In-memory session store (use Redis in prod) ───────────────────────────────
sessions: dict[str, list[dict]] = {}


def get_history(session_id: str) -> list[dict]:
    return sessions.get(session_id, [])


def update_history(session_id: str, role: str, content: str):
    if session_id not in sessions:
        sessions[session_id] = []
    sessions[session_id].append({"role": role, "content": content})
    # Trim to last MAX_HISTORY turns (each turn = user + assistant = 2 messages)
    if len(sessions[session_id]) > MAX_HISTORY * 2:
        sessions[session_id] = sessions[session_id][-(MAX_HISTORY * 2):]


def build_messages(session_id: str, user_message: str) -> list[dict]:
    history = get_history(session_id)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": user_message},
    ]


def call_hf_api(messages: list[dict], stream: bool = False) -> dict | Generator:
    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7,
        "stream": stream,
    }

    if stream:
        return requests.post(HF_API_URL, headers=headers, json=payload, stream=True, timeout=60)
    else:
        start = time.time()
        resp = requests.post(HF_API_URL, headers=headers, json=payload, timeout=60)
        latency = round((time.time() - start) * 1000)
        resp.raise_for_status()
        data = resp.json()
        data["_latency_ms"] = latency
        return data


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_ID, "provider": "HuggingFace"})


@app.route("/chat", methods=["POST"])
def chat():
    body       = request.get_json(force=True)
    user_msg   = body.get("message", "").strip()
    session_id = body.get("session_id", "default")

    if not user_msg:
        return jsonify({"error": "message is required"}), 400

    messages = build_messages(session_id, user_msg)

    try:
        data = call_hf_api(messages, stream=False)
    except requests.exceptions.RequestException as e:
        return jsonify({"error": str(e)}), 502

    assistant_reply = data["choices"][0]["message"]["content"]
    usage           = data.get("usage", {})
    latency_ms      = data.get("_latency_ms", 0)

    # Persist turn to memory
    update_history(session_id, "user", user_msg)
    update_history(session_id, "assistant", assistant_reply)

    return jsonify({
        "reply":        assistant_reply,
        "model":        MODEL_ID,
        "provider":     "HuggingFace (OSS)",
        "latency_ms":   latency_ms,
        "usage":        usage,
        "history_len":  len(get_history(session_id)),
    })


@app.route("/reset", methods=["POST"])
def reset():
    session_id = request.get_json(force=True).get("session_id", "default")
    sessions.pop(session_id, None)
    return jsonify({"status": "reset", "session_id": session_id})


@app.route("/history", methods=["GET"])
def history():
    session_id = request.args.get("session_id", "default")
    return jsonify({"history": get_history(session_id)})


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5001))
    print(f"🤖 OSS Assistant running on port {port}")
    print(f"   Model : {MODEL_ID}")
    print(f"   API   : {HF_API_URL}")
    app.run(host="0.0.0.0", port=port, debug=False)
