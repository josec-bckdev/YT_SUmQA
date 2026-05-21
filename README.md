# YouTube Video Summarizer & Q&A

A local-first RAG application that summarizes YouTube videos and answers questions about their content using a locally hosted LLM via Ollama.

---

## System Architecture

```mermaid
graph TD
    subgraph UI["UI Layer — ui/app.py"]
        G[Gradio Interface]
    end

    subgraph SVC["Service Layer"]
        SUM[Summarizer\nservices/summarizer.py]
        QA[QA Service\nservices/qa_service.py]
    end

    subgraph CORE["Core Layer — pure logic"]
        TR[Transcript\ncore/transcript.py]
        CH[Chunker\ncore/chunker.py]
        PR[Prompts\ncore/prompts.py]
    end

    subgraph INFRA["Infrastructure Layer — external adapters"]
        LLM[LLM + Embeddings\ninfrastructure/llm.py]
        VS[Vector Store\ninfrastructure/vectorstore.py]
    end

    subgraph EXT["External Systems"]
        OL[(Ollama\nqwen2.5:3b)]
        EM[(Ollama\nnomic-embed-text)]
        YT[(YouTube\nTranscript API)]
        FA[(FAISS\nIn-Memory Index)]
    end

    G --> SUM
    G --> QA
    SUM --> TR
    SUM --> PR
    SUM --> LLM
    QA --> TR
    QA --> CH
    QA --> PR
    QA --> LLM
    QA --> VS
    LLM --> OL
    LLM --> EM
    VS --> FA
    TR --> YT
```

**Dependency rule:** imports only flow downward. `ui` → `services` → `core` + `infrastructure`. No layer imports from a layer above it.

---

## Project Structure

```
YT_SumQA/
├── core/
│   ├── transcript.py       # YouTube transcript fetching and formatting
│   ├── chunker.py          # Text splitting for RAG ingestion
│   └── prompts.py          # Model-agnostic prompt templates
├── infrastructure/
│   ├── llm.py              # Ollama LLM and embeddings factory
│   └── vectorstore.py      # FAISS index adapter
├── services/
│   ├── summarizer.py       # Summarization orchestration (LCEL chain)
│   └── qa_service.py       # RAG Q&A orchestration
├── ui/
│   └── app.py              # Gradio interface and session state management
├── config.py               # Settings loaded from environment variables
├── main.py                 # Entry point
└── requirements.txt
```

---

## Libraries & Tools Used

| Library | Version | What this project uses from it |
|---|---|---|
| **gradio** | ≥4.0 | `gr.Blocks` — component-based UI layout; `gr.Textbox`, `gr.Button` — input/output widgets; `gr.State` — per-session mutable state (replaces global variables) |
| **youtube-transcript-api** | ≥0.6.3 | `YouTubeTranscriptApi` — fetches available transcripts for a video; `list()` to enumerate transcripts by language and type (manual vs auto-generated) |
| **langchain-core** | ≥0.3 | `PromptTemplate` — parameterized prompt construction; `BaseLLM`, `Embeddings` — abstract base types for Dependency Inversion; `StrOutputParser` — extracts string from LLM output; LCEL pipe operator (`\|`) for chain composition |
| **langchain-text-splitters** | ≥0.3 | `RecursiveCharacterTextSplitter` — splits text on natural boundaries (paragraph → sentence → word) to produce semantically coherent chunks |
| **langchain-ollama** | ≥0.2 | `OllamaLLM` — text-completion LLM backed by a local Ollama server; `OllamaEmbeddings` — generates vector embeddings via Ollama |
| **langchain-community** | ≥0.3 | `FAISS` (vectorstores) — wraps the `faiss-cpu` library with LangChain's retriever interface |
| **faiss-cpu** | ≥1.8 | Core approximate nearest-neighbour index for similarity search over embedded transcript chunks |

---

## Prerequisites

### 1. Ollama running locally

```bash
# Install from https://ollama.com, then:
ollama pull qwen2.5:3b        # LLM for summarization and Q&A
ollama pull nomic-embed-text  # Embedding model for RAG
```

### 2. Python environment

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the App

```bash
python main.py
```

Open `http://localhost:7860` in your browser.

---

## Configuration

All settings can be overridden with environment variables — no code changes needed:

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_MODEL` | `qwen2.5:3b` | Model for summarization and Q&A |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Model for generating embeddings |
| `CHUNK_SIZE` | `500` | Characters per transcript chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `RETRIEVAL_K` | `5` | Number of chunks retrieved per question |
| `GRADIO_PORT` | `7860` | Gradio server port |

Example — swap to a larger model without touching any code:

```bash
LLM_MODEL=qwen2.5:7b python main.py
```

---

## Design Decisions

**Why LCEL instead of `LLMChain`?**
`LLMChain` is deprecated in LangChain 0.3+. The pipe-operator chains (`prompt | llm | parser`) are more readable and composable — each stage is explicit.

**Why `gr.State` instead of global variables?**
Globals are shared across all concurrent Gradio sessions and are not thread-safe. `gr.State` scopes mutable data (transcript text, FAISS index) to a single browser session.

**Why are LLM and embeddings initialized once at startup?**
They are stateless after construction. Re-creating them per request wastes connection setup time and object allocation with no benefit.

**Why model-agnostic prompts?**
The original code contained Llama-3 special tokens (`<|begin_of_text|>` etc.) hardcoded into templates. These break with any other model. Ollama applies each model's native chat template internally — prompts should be clean text.
