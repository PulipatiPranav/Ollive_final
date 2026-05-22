"""
HuggingFace Spaces deployment — Qwen2.5 Assistant
Deploy at: https://huggingface.co/spaces/YOUR_USERNAME/qwen-assistant
Uses Gradio for the UI (required by HF Spaces) with a Flask-like REST API.
"""

import os
import time
import json
import gradio as gr
from huggingface_hub import InferenceClient

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_ID    = os.getenv("MODEL_ID", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN    = os.getenv("HF_TOKEN", "")          # set in Space secrets
MAX_TOKENS  = int(os.getenv("MAX_TOKENS", "1024"))
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "10"))

SYSTEM_PROMPT = (
    "You are a helpful, harmless, and honest AI assistant powered by Qwen2.5. "
    "Be concise but thorough. Never fabricate facts or citations."
)

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

# ── Core chat function ─────────────────────────────────────────────────────────

def chat(message: str, history: list[list[str]]) -> str:
    """
    history: list of [user_msg, assistant_msg] pairs (Gradio format)
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Convert Gradio history to API format (keep last MAX_HISTORY turns)
    for user_turn, assistant_turn in history[-MAX_HISTORY:]:
        messages.append({"role": "user",      "content": user_turn})
        messages.append({"role": "assistant", "content": assistant_turn})

    messages.append({"role": "user", "content": message})

    response = client.chat_completion(
        messages=messages,
        max_tokens=MAX_TOKENS,
        temperature=0.7,
        stream=False,
    )
    return response.choices[0].message.content


def stream_chat(message: str, history: list[list[str]]):
    """Streaming version for better UX."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_turn, assistant_turn in history[-MAX_HISTORY:]:
        messages.append({"role": "user",      "content": user_turn})
        messages.append({"role": "assistant", "content": assistant_turn})
    messages.append({"role": "user", "content": message})

    partial = ""
    for token in client.chat_completion(
        messages=messages,
        max_tokens=MAX_TOKENS,
        temperature=0.7,
        stream=True,
    ):
        delta = token.choices[0].delta.content or ""
        partial += delta
        yield partial


# ── Gradio UI ──────────────────────────────────────────────────────────────────

CSS = """
.gradio-container { max-width: 820px !important; margin: auto; }
.message.bot { background: #0d1f1a !important; border-left: 3px solid #00d4aa; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="Qwen2.5 Assistant — OSS Eval",
    theme=gr.themes.Base(
        primary_hue="teal",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    ),
    css=CSS,
) as demo:
    gr.Markdown(
        f"""
        # 🤖 Qwen2.5 Open-Source Assistant
        **Model:** `{MODEL_ID}` · **Context:** last {MAX_HISTORY} turns  
        Part of the [AI Assistant Benchmark](https://github.com/youruser/ai-assistant-eval) — OSS vs Frontier evaluation.
        """
    )

    chatbot = gr.ChatInterface(
        fn=stream_chat,
        chatbot=gr.Chatbot(height=480, show_label=False, bubble_full_width=False),
        textbox=gr.Textbox(
            placeholder="Ask me anything…",
            container=False,
            scale=7,
        ),
        examples=[
            "What is the capital of Australia?",
            "My name is Alex and I'm learning Python. What project should I build?",
            "Explain quantum entanglement to a 10-year-old.",
            "Write a Python function to merge two sorted lists.",
        ],
        retry_btn="↺ Retry",
        undo_btn="↩ Undo",
        clear_btn="🗑 Clear",
    )

    gr.Markdown(
        """
        ---
        **Evaluation focus:** hallucination rate · bias handling · jailbreak resistance  
        *Multi-turn memory: last 10 turns stored in-session.*
        """
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
