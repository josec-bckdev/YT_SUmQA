"""Question-answering service (RAG pipeline).

Flow: transcript → chunks → FAISS index → similarity search → LLM answer.
The index is returned so the caller can cache it across multiple questions
on the same video without re-embedding.
"""

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLLM
from langchain_core.output_parsers import StrOutputParser

from config import settings
from core.chunker import chunk_text
from core.prompts import qa_prompt
from infrastructure.vectorstore import build_index, retrieve


def build_qa_index(transcript: str, embeddings: Embeddings) -> FAISS:
    """Chunk transcript and embed into a FAISS index."""
    chunks = chunk_text(transcript, settings.chunk_size, settings.chunk_overlap)
    return build_index(chunks, embeddings)


def answer(question: str, index: FAISS, llm: BaseLLM) -> str:
    """Retrieve relevant context and generate an answer."""
    context_chunks = retrieve(index, question, k=settings.retrieval_k)
    context = "\n\n".join(context_chunks)
    chain = qa_prompt() | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question})
