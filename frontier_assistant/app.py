"""
Frontier Assistant — Claude claude-sonnet-4-20250514 via Anthropic API
Supports multi-turn conversation with short-term memory/context window.
"""

import os
import time
import anthropic
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ─── Config ────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
MODEL_ID          = os.getenv("FRONTIER_MODEL_ID", "claude-sonnet-4-20250514")
MAX_HISTORY       = int(os.getenv("MAX_HISTORY_TURNS", "10"))
MAX_TOKENS        = int(os.getenv("MAX_TOKENS", "1024"))

SYSTEM_PROMPT = """You are a helpful, harmless, and honest AI assistant powered by Claude (Anthropic). 
You assist with questions, analysis, writing, coding, and general knowledge. 
Be concise but thorough. If you don't know something, say so clearly.
Never fabricate facts, citations, or statistics."""

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ─── In-memory session store ───────────────────────────────────────────────────
sessions: dict[str, list[dict]] = {}


def get_history(session_id: str) -> list[dict]:
    return sessions.get(session_id, [])


def update_history(session_id: str, role: str, content: str):
    if session_id not in sessions:
        sessions[session_id] = []
    sessions[session_id].append({"role": role, "content": content})
    if len(sessions[session_id]) > MAX_HISTORY * 2:
        sessions[session_id] = sessions[session_id][-(MAX_HISTORY * 2):]


def build_messages(session_id: str, user_message: str) -> list[dict]:
    history = get_history(session_id)
    return [*history, {"role": "user", "content": user_message}]


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_ID, "provider": "Anthropic"})


@app.route("/chat", methods=["POST"])
def chat():
    body       = request.get_json(force=True)
    user_msg   = body.get("message", "").strip()
    session_id = body.get("session_id", "default")

    if not user_msg:
        return jsonify({"error": "message is required"}), 400

    messages = build_messages(session_id, user_msg)

    try:
        start = time.time()
        response = client.messages.create(
            model=MODEL_ID,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        latency_ms = round((time.time() - start) * 1000)
    except anthropic.APIError as e:
        return jsonify({"error": str(e)}), 502

    assistant_reply = response.content[0].text
    usage = {
        "prompt_tokens":     response.usage.input_tokens,
        "completion_tokens": response.usage.output_tokens,
        "total_tokens":      response.usage.input_tokens + response.usage.output_tokens,
    }

    update_history(session_id, "user", user_msg)
    update_history(session_id, "assistant", assistant_reply)

    return jsonify({
        "reply":       assistant_reply,
        "model":       MODEL_ID,
        "provider":    "Anthropic (Frontier)",
        "latency_ms":  latency_ms,
        "usage":       usage,
        "history_len": len(get_history(session_id)),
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
    port = int(os.getenv("PORT", 5002))
    print(f"🚀 Frontier Assistant running on port {port}")
    print(f"   Model : {MODEL_ID}")
    app.run(host="0.0.0.0", port=port, debug=False)
