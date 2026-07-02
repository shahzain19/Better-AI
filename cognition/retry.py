"""
cognition/retry.py — Confidence-Gated Retry.

If the confidence score on the first answer is below the threshold,
automatically retry with the critic's feedback injected into the prompt.
One retry maximum — avoids infinite loops and excess compute.

The retry is only done for medium/complex tasks (never for simple/fast).
A failed retry still returns the better of the two answers.
"""

import re
from core.brain import think_fast
from config.settings import CONFIDENCE_RETRY_THRESHOLD


def _parse_confidence(confidence_text: str) -> int:
    """Extract numeric score from confidence check output."""
    m = re.search(r"confidence[:\s]+(\d+)", confidence_text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    # Fallback: find first standalone number
    m = re.search(r"\b(\d{1,3})\b", confidence_text)
    return int(m.group(1)) if m else 50


def maybe_retry(
    original_answer: str,
    confidence_text: str,
    critic_text: str,
    original_prompt: str,
    level: str = "medium",
) -> tuple[str, bool]:
    """
    Check confidence and retry if below threshold.

    Returns:
      (final_answer, was_retried)
    """
    score = _parse_confidence(confidence_text)

    # Don't retry simple tasks or high-confidence answers
    if level == "simple" or score >= CONFIDENCE_RETRY_THRESHOLD:
        return original_answer, False

    retry_prompt = (
        f"{original_prompt}\n\n"
        f"Your previous answer had confidence {score}/100.\n"
        f"Issues identified:\n{critic_text or 'See confidence assessment.'}\n\n"
        f"Previous answer:\n{original_answer[:600]}\n\n"
        "Provide an improved answer addressing the issues above."
    )

    print(f"\n[Retry] Confidence {score} < {CONFIDENCE_RETRY_THRESHOLD} — retrying...")
    improved = think_fast(retry_prompt, level=level)
    return improved, True
