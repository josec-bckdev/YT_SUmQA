"""Summarization service.

Composes transcript + prompt + LLM using LangChain Expression Language (LCEL).
The pipe operator (|) replaces the deprecated LLMChain for cleaner composability.
"""

from langchain_core.language_models import BaseLLM
from langchain_core.output_parsers import StrOutputParser

from core.prompts import summary_prompt


def summarize(transcript: str, llm: BaseLLM) -> str:
    chain = summary_prompt() | llm | StrOutputParser()
    return chain.invoke({"transcript": transcript})
