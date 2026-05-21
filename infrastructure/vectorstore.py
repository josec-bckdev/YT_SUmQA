"""FAISS vector store adapter.

Wraps FAISS operations behind a thin interface so the service layer
never imports FAISS directly.
"""

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings


def build_index(chunks: list[str], embeddings: Embeddings) -> FAISS:
    """Embed chunks and build an in-memory FAISS index."""
    return FAISS.from_texts(chunks, embeddings)


def retrieve(index: FAISS, query: str, k: int = 5) -> list[str]:
    """Return the k most relevant chunks for a query."""
    docs = index.similarity_search(query, k=k)
    return [doc.page_content for doc in docs]
