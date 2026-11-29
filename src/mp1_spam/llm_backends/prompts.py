"""Prompting strategies for LLM-based SMS spam classification."""

from typing import Literal

PromptStrategy = Literal["zero_shot", "few_shot", "chain_of_thought"]


def build_spam_prompt(message: str, strategy: PromptStrategy = "zero_shot") -> str:
    """Build a classification prompt for the given strategy."""
    if strategy == "zero_shot":
        return (
            "Classify the following SMS message as either 'Spam' or 'Ham' (legitimate). "
            "Respond with the label and a brief one-sentence reason.\n\n"
            f"SMS: {message}"
        )
    if strategy == "few_shot":
        return (
            "Classify SMS messages as Spam or Ham.\n\n"
            "Examples:\n"
            "- SMS: 'WINNER!! Claim your free £1000 prize now! Call 09061701461.' -> Spam\n"
            "- SMS: 'Hey, are we still meeting for lunch at 1pm?' -> Ham\n"
            "- SMS: 'URGENT! Your mobile number has won a cash reward. Reply YES.' -> Spam\n\n"
            f"Now classify:\nSMS: {message}\nLabel:"
        )
    if strategy == "chain_of_thought":
        return (
            "Analyze the following SMS message step by step for spam indicators "
            "(urgency, unsolicited prizes, suspicious links/numbers, financial lures). "
            "Then conclude with 'Final Label: Spam' or 'Final Label: Ham'.\n\n"
            f"SMS: {message}"
        )
    raise ValueError(f"Unsupported prompt strategy: {strategy}")
