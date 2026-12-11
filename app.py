"""Gradio interface. All application logic is in rag.py."""

import os

import gradio as gr

from rag import answer_question, format_answer, get_store, load_env

load_env()

# In Colab, the API key is read from Secrets.
try:
    from google.colab import userdata  # type: ignore

    os.environ.setdefault("GROQ_API_KEY", userdata.get("GROQ_API_KEY"))
except Exception:
    pass  # Not running in Colab, or the key is not configured.

STORE = get_store()

EXAMPLES = [
    "When are the lectures?",
    "When is the certificate issued?",
    "Who are the instructors?",
    "How do I cook koshari?",
]


def chat(message, history):
    result = answer_question(message, history, store=STORE)
    return format_answer(result)


demo = gr.ChatInterface(
    fn=chat,
    chatbot=gr.Chatbot(height=460, label="Conversation"),
    textbox=gr.Textbox(placeholder="Ask about the academy...", container=False),
    title="Academy File Assistant (RAG)",
    description="Answers only from files in the data.md/ folder and shows sources. "
                "If information is missing, it refuses instead of guessing.",
    examples=EXAMPLES,
)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
