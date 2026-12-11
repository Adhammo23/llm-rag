"""Core RAG logic, separate from the user interface.

Both app.py (Gradio) and streamlit_app.py (Streamlit) call these functions,
so the same logic works with either interface without duplication.
"""

import os
import re
from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

DB_DIR = "chroma_db"                 # Vector database directory
COLLECTION_NAME = "academy_docs"     # Chroma collection name
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TOP_K = 5            # Number of chunks retrieved per question
MIN_SCORE = 0.18     # Minimum relevance score; lower scores use the fallback
REFUSAL_MARK = "NO_ANSWER"   # Marker requested when the retrieved context has no answer

REFUSAL_TEXT = "This information is not in the provided files, so I will not guess."

SYSTEM_PROMPT = """You answer visitor questions using only the project owner's files.

Rules:
1. Answer only from the provided chunks. Do not use general knowledge.
2. Add the source chunk number after each fact, using this format: [1].
3. If the chunks do not contain the answer, output {refusal} only.
4. Use the conversation history to understand follow-up questions.
5. Answer briefly in the same language as the user.
6. Keep the answer clear and concise."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history"),
    ("human", "Retrieved chunks:\n{context}\n\nQuestion: {question}"),
])


@dataclass
class Answer:
    """Structured answer returned to the interface."""
    text: str
    sources: list[str] = field(default_factory=list)   # Source filenames used
    mode: str = "rag"                                  # rag / refusal / fallback
    chunks: list[dict] = field(default_factory=list)   # Retrieved chunks and relevance scores
    model: str = ""


# ---------- Keys and settings ----------

def load_env(path=".env"):
    """Load a .env file when present so keys are not written in code."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _api_key(name):
    key = os.getenv(name)
    if not key:
        raise RuntimeError(
            f"Missing {name}. Set it as an environment variable or in Secrets."
        )
    return key


# ---------- Embeddings ----------

class MultilingualEmbeddings(Embeddings):
    """A local multilingual ONNX embedding model that needs no API key.

    Chroma's default model is English-only, so use this model for multilingual data.md.
    The first run downloads about 120 MB and caches it.
    """

    def __init__(self, model_name=EMBEDDING_MODEL):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts):
        return [v.tolist() for v in self._model.embed(list(texts))]

    def embed_query(self, text):
        return [v.tolist() for v in self._model.query_embed([text])][0]


def get_embeddings():
    return MultilingualEmbeddings()


def get_store(embeddings=None):
    """Open the Chroma database created by build_db.py."""
    if not os.path.isdir(DB_DIR):
        raise RuntimeError(
            "Database not found. Run build_db.py first to build it from data.md/."
        )
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_DIR,
        embedding_function=embeddings or get_embeddings(),
    )


# ---------- Models ----------

def get_llm():
    """Create the primary Groq model."""
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        api_key=_api_key("GROQ_API_KEY"),
    )


def get_fallback_llm():
    """Create the fallback model: Gemini when configured, otherwise a smaller Groq model."""
    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            temperature=0,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b"),
        temperature=0,
        api_key=_api_key("GROQ_API_KEY"),
    )


# ---------- Retrieval ----------

def _text(content):
    """Message content can be plain text or a list of parts (as in Gradio 6)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content)


def build_search_query(question, history):
    """Add the previous user question to give follow-ups useful search terms.

    For example, search "What about installments?" with the previous question.
    """
    previous = [_text(m["content"]) for m in history if m.get("role") == "user"]
    if not previous:
        return question
    # Short questions are treated as follow-ups, independent of language.
    if len(question.split()) <= 5:
        return previous[-1] + " " + question
    return question


def retrieve(query, store, k=TOP_K, min_score=MIN_SCORE):
    """Return chunks above the relevance threshold with their scores."""
    pairs = store.similarity_search_with_relevance_scores(query, k=k)
    return [(doc, float(score)) for doc, score in pairs if score >= min_score]


def to_lc_history(history):
    """Convert interface history to LangChain messages."""
    messages = []
    for m in history:
        if m.get("role") == "user":
            messages.append(HumanMessage(content=_text(m["content"])))
        elif m.get("role") == "assistant":
            messages.append(AIMessage(content=_text(m["content"])))
    return messages


def _citations(text):
    return [int(n) for n in re.findall(r"\[(\d+)\]", text)]


# ---------- Answer generation ----------

def answer_question(question, history=None, store=None, llm=None, fallback_llm=None):
    """Return an Answer with text, sources, and a response mode.

    Modes:
      rag      -> answer grounded in chunks with sources
      refusal  -> chunks were retrieved but do not contain the answer
      fallback -> no relevant chunk was found, so the fallback model responds
    """
    history = history or []
    store = store or get_store()

    # 1) Retrieve relevant chunks
    hits = retrieve(build_search_query(question, history), store)

    # 2) No relevant chunks: use the fallback model
    if not hits:
        llm_fb = fallback_llm or get_fallback_llm()
        reply = llm_fb.invoke(
            [HumanMessage(content=f"Answer briefly in the user's language: {question}")]
        )
        return Answer(text=reply.content, sources=[], mode="fallback",
                      chunks=[], model=getattr(llm_fb, "model_name", type(llm_fb).__name__))

    # 3) Number the chunks and send them to the model
    context = "\n\n".join(
        f"[{i}] ({doc.metadata.get('source', 'file')})\n{doc.page_content}"
        for i, (doc, _) in enumerate(hits, start=1)
    )
    chunks = [
        {"n": i, "source": doc.metadata.get("source", "file"),
         "score": round(score, 2), "preview": doc.page_content[:180].replace("\n", " ")}
        for i, (doc, score) in enumerate(hits, start=1)
    ]

    messages = PROMPT.format_messages(
        refusal=REFUSAL_MARK,
        history=to_lc_history(history),
        context=context,
        question=question,
    )

    # 4) Try the primary model; use the fallback if it fails
    used_fallback = False
    try:
        reply = (llm or get_llm()).invoke(messages)
    except Exception:
        used_fallback = True
        reply = (fallback_llm or get_fallback_llm()).invoke(messages)

    text = reply.content.strip()
    model = getattr(reply, "response_metadata", {}).get("model_name") or "groq"

    # 5) Refuse when retrieved chunks do not contain the answer
    if REFUSAL_MARK in text:
        return Answer(text=REFUSAL_TEXT, sources=[], mode="refusal",
                      chunks=chunks, model=model)

    # 6) Keep only sources cited by the model
    cited = [n for n in _citations(text) if 1 <= n <= len(hits)]
    if cited:
        sources = []
        for n in dict.fromkeys(cited):
            name = hits[n - 1][0].metadata.get("source", "file")
            if name not in sources:
                sources.append(name)
    else:
        sources = list(dict.fromkeys(d.metadata.get("source", "file") for d, _ in hits))

    return Answer(text=text, sources=sources,
                  mode="fallback" if used_fallback else "rag",
                  chunks=chunks, model=model)


def format_answer(result):
    """Format the answer, sources, and any fallback or refusal notice."""
    lines = []
    if result.mode == "fallback":
        lines.append("⚠️ No relevant chunk was found in the files. "
                     "This response came from the fallback model, not your files:")
        lines.append(result.text)
    elif result.mode == "refusal":
        lines.append("❓ " + result.text)
        lines.append("(The retrieved chunks do not contain the answer, so no information was invented.)")
    else:
        lines.append(result.text)

    if result.sources:
        cited = " · ".join(f"`{s}`" for s in result.sources)
        lines.append(f"📎 Sources: {cited}")
    return "\n\n".join(lines)
