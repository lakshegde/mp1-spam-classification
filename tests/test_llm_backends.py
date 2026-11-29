"""Unit tests for LLM prompting strategies and backend error handling."""

from mp1_spam.llm_backends import build_spam_prompt, classify_with_groq


def test_prompt_strategies_include_message() -> None:
    msg = "Claim your free reward now!"
    for strategy in ("zero_shot", "few_shot", "chain_of_thought"):
        prompt = build_spam_prompt(msg, strategy=strategy)  # type: ignore[arg-type]
        assert msg in prompt


def test_classify_with_groq_without_key_returns_clear_message(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    out = classify_with_groq("hello", model="llama-3.1-8b-instant")
    assert "GROQ_API_KEY" in out
