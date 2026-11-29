"""LLM prompting strategies and inference backends (Groq API & Ollama)."""

from .clients import classify_with_groq, classify_with_ollama
from .prompts import PromptStrategy, build_spam_prompt

__all__ = [
    "PromptStrategy",
    "build_spam_prompt",
    "classify_with_groq",
    "classify_with_ollama",
]
