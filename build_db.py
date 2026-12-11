"""Build a Chroma vector database from files in the data.md/ directory.

Run it once before starting the app and whenever files change.
"""

import glob
import os
import re
import shutil

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import COLLECTION_NAME, DB_DIR, get_embeddings

DATA_DIR = "data"
MAX_SECTION = 1200     # Longer sections are split further
MIN_SECTION = 40       # Shorter sections, such as headings alone, are skipped


def load_files():
    """Load all .md and .txt files from data.md/."""
    files = {}
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.*"), recursive=True)):
        if path.lower().endswith((".md", ".txt")):
            with open(path, encoding="utf-8") as f:
                files[os.path.basename(path)] = f.read()
    return files


def split_sections(text, source):
    """Split the file at each ## heading so every chunk covers one idea.

    Heading-based splitting is more precise than splitting by character count.
    """
    chunks = []
    for part in re.split(r"\n(?=## )", text):
        part = part.strip()
        if len(part) < MIN_SECTION:
            continue
        pieces = [part]
        if len(part) > MAX_SECTION:
            splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
            pieces = splitter.split_text(part)
        for piece in pieces:
            chunks.append(Document(page_content=piece, metadata={"source": source}))
    return chunks


def main():
    files = load_files()
    if not files:
        raise SystemExit(f"No files found in {DATA_DIR}/. Add your files first.")

    chunks = []
    for source, text in files.items():
        chunks.extend(split_sections(text, source))

    # Remove the old database to prevent duplicate records
    if os.path.isdir(DB_DIR):
        shutil.rmtree(DB_DIR)

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=DB_DIR,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )

    print(f"Done: {len(files)} files -> {len(chunks)} chunks -> {DB_DIR}/")


if __name__ == "__main__":
    main()
