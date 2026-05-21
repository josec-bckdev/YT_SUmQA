"""Prompt templates for summarization and Q&A.

Templates are deliberately model-agnostic: no Llama/Qwen special tokens.
Ollama handles chat-template formatting internally per model.
"""

from langchain_core.prompts import PromptTemplate

_SUMMARY_TEMPLATE = """\
You are an AI assistant that summarizes YouTube video transcripts.

Summarize the transcript below in a single concise paragraph.
Focus on the main ideas. Ignore timestamps.

Transcript:
{transcript}

Summary:"""

_QA_TEMPLATE = """\
You are an expert assistant answering questions about a YouTube video.
Use only the context below. Be precise and concise. Avoid repetition.

Context from video:
{context}

Question: {question}

Answer:"""


def summary_prompt() -> PromptTemplate:
    return PromptTemplate(input_variables=["transcript"], template=_SUMMARY_TEMPLATE)


def qa_prompt() -> PromptTemplate:
    return PromptTemplate(input_variables=["context", "question"], template=_QA_TEMPLATE)
