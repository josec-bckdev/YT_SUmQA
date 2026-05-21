"""Gradio UI.

LLM and embeddings are initialized ONCE at module load, not per request.
Per-session state (transcript text, FAISS index) lives in gr.State so
concurrent users never share mutable objects.
"""

import gradio as gr

from config import settings
from core.transcript import fetch_transcript
from infrastructure.llm import build_llm, build_embeddings
from services.summarizer import summarize
from services.qa_service import build_qa_index, answer

# Single instances shared across all sessions (stateless, thread-safe)
_llm = build_llm(settings.llm_model, settings.ollama_base_url)
_embeddings = build_embeddings(settings.embedding_model, settings.ollama_base_url)


# ── Session state helpers ─────────────────────────────────────────────────────

def _ensure_transcript(url: str, state: dict) -> tuple[str, dict]:
    """Fetch transcript only if the URL changed since last call."""
    if state.get("url") == url and state.get("transcript"):
        return state["transcript"], state
    transcript = fetch_transcript(url)
    # Reset index when video changes
    return transcript, {"url": url, "transcript": transcript, "index": None}


# ── Event handlers ────────────────────────────────────────────────────────────

def handle_summarize(url: str, state: dict) -> tuple[str, dict]:
    if not url:
        return "Please enter a YouTube URL.", state
    try:
        transcript, state = _ensure_transcript(url, state)
        return summarize(transcript, _llm), state
    except Exception as exc:
        return f"Error: {exc}", state


def handle_question(url: str, question: str, state: dict) -> tuple[str, dict]:
    if not url or not question:
        return "Please provide both a URL and a question.", state
    try:
        transcript, state = _ensure_transcript(url, state)
        if state["index"] is None:
            state["index"] = build_qa_index(transcript, _embeddings)
        return answer(question, state["index"], _llm), state
    except Exception as exc:
        return f"Error: {exc}", state


# ── Interface definition ──────────────────────────────────────────────────────

def build_interface() -> gr.Blocks:
    with gr.Blocks(title="YouTube Summarizer & Q&A") as interface:
        gr.Markdown("## YouTube Video Summarizer & Q&A")
        gr.Markdown("Powered by Ollama · `qwen2.5:3b` · FAISS RAG")

        session = gr.State({})

        url_input = gr.Textbox(
            label="YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )

        with gr.Row():
            summarize_btn = gr.Button("Summarize", variant="primary")
        summary_output = gr.Textbox(label="Summary", lines=6, interactive=False)

        gr.Markdown("---")

        question_input = gr.Textbox(
            label="Ask a question about the video",
            placeholder="What is the main topic?",
        )
        with gr.Row():
            ask_btn = gr.Button("Ask", variant="primary")
        answer_output = gr.Textbox(label="Answer", lines=5, interactive=False)

        summarize_btn.click(
            handle_summarize,
            inputs=[url_input, session],
            outputs=[summary_output, session],
        )
        ask_btn.click(
            handle_question,
            inputs=[url_input, question_input, session],
            outputs=[answer_output, session],
        )

    return interface
