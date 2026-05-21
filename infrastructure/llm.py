"""Factory functions for Ollama LLM and embeddings.

Service code depends on LangChain's abstract types (BaseLLM, Embeddings),
not on the concrete Ollama classes defined here. Swapping providers means
changing only this file.
"""

from langchain_ollama import OllamaLLM, OllamaEmbeddings


def build_llm(model: str, base_url: str) -> OllamaLLM:
    return OllamaLLM(model=model, base_url=base_url)


def build_embeddings(model: str, base_url: str) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=model, base_url=base_url)
