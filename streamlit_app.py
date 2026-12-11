"""The same logic with a Streamlit interface for Streamlit Community Cloud.

Run locally with: streamlit run streamlit_app.py
"""

import os

import streamlit as st

import build_db
from rag import DB_DIR, answer_question, format_answer, get_store, load_env

load_env()

# On Streamlit Cloud, add the API key to Secrets.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

@st.cache_resource(show_spinner="Building the vector index (first run only)...")
def store():
    if not os.path.isdir(DB_DIR):
        build_db.main()
    return get_store()


st.set_page_config(page_title="Academy File Assistant", page_icon="📚")
store()
st.title("Academy File Assistant (RAG)")
st.caption("Answers only from the files, shows sources, and refuses when information is missing.")

if "history" not in st.session_state:
    st.session_state.history = []

for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Ask a question...")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    result = answer_question(question, st.session_state.history, store=store())
    text = format_answer(result)
    st.session_state.history += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": text},
    ]
    with st.chat_message("assistant"):
        st.markdown(text)
