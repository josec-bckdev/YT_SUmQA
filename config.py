import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    # Ollama connection
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "qwen2.5:3b")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    )

    # Text chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # RAG retrieval
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "5"))

    # Gradio server
    gradio_host: str = field(
        default_factory=lambda: os.getenv("GRADIO_HOST", "0.0.0.0")
    )
    gradio_port: int = int(os.getenv("GRADIO_PORT", "7860"))


settings = Settings()
