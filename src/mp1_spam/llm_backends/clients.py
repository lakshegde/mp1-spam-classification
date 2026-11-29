"""Groq API and local Ollama server clients for SMS spam classification."""

import os

import httpx

from .prompts import PromptStrategy, build_spam_prompt


def classify_with_groq(
    message: str,
    model: str = "llama-3.1-8b-instant",
    strategy: PromptStrategy = "zero_shot",
) -> str:
    """Classify an SMS message using the Groq API (requires GROQ_API_KEY)."""
    if not os.environ.get("GROQ_API_KEY"):
        return "Error: GROQ_API_KEY environment variable is not set."
    from groq import Groq

    prompt = build_spam_prompt(message, strategy=strategy)
    client = Groq()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=256,
    )
    return resp.choices[0].message.content or ""


def classify_with_ollama(
    message: str,
    model: str = "gemma3:4b",
    strategy: PromptStrategy = "zero_shot",
    base_url: str = "http://localhost:11434",
) -> str:
    """Classify an SMS message using a local Ollama server."""
    prompt = build_spam_prompt(message, strategy=strategy)
    try:
        resp = httpx.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=60.0,
        )
        resp.raise_for_status()
        return str(resp.json().get("response", ""))
    except httpx.HTTPError as exc:
        return f"Error contacting Ollama at {base_url}: {exc}"
