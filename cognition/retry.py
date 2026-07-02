"""
cognition/retry.py — Confidence-Gated Retry.

Upgraded: retry prompt now targets the specific weak dimension
(factual / complete / clear) identified by the structured confidence
check, rather than dumping everything into "please improve this."

One retry maximum. Simple/fast tasks never retry.
"""

import re
from core.brain import think_fast
from config.settings import CONFIDENCE_RETRY_THRESHOLD


def _parse_confidence(confidence_text: str) -> int:
    """Extract the aggregate confidence score."""
    m = re.search(r"confidence[:\s]+(\d+)", confidence_text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d{1,3})\b", confidence_text)
    return int(m.group(1)) if m else 50


def _parse_weakest_axis(confidence_text: str) -> str:
    """Find the lowest-scoring axis to target in the retry prompt."""
    axes = {}
    for axis in ("factual", "complete", "clear"):
        m = re.search(rf"{axis}[:\s]+(\d+)", confidence_text, re.IGNORECASE)
        if m:
            axes[axis] = int(m.group(1))
    if not axes:
        return ""
    weakest = min(axes, key=axes.get)
    score = axes[weakest]
    return f"The weakest dimension is '{weakest}' (scored {score}/100). Focus your improvement there."


def maybe_retry(
    original_answer: str,
    confidence_text: str,
    critic_text: str,
    original_prompt: str,
    level: str = "medium",
) -> tuple[str, bool]:
    """
    Check confidence and retry if below threshold.
    Returns (final_answer, was_retried).
    """
    score = _parse_confidence(confidence_text)

    if level == "simple" or score >= CONFIDENCE_RETRY_THRESHOLD:
        return original_answer, False

    axis_hint = _parse_weakest_axis(confidence_text)
    issues = ""
    if critic_text and "[ISSUE]" in critic_text:
        # Extract just the [ISSUE] lines
        issues = "\n".join(
            line for line in critic_text.splitlines() if "[ISSUE]" in line
        )

    retry_prompt = (
        f"{original_prompt}\n\n"
        f"Your previous answer scored {score}/100 confidence.\n"
        f"{axis_hint}\n"
        f"{'Specific issues found:' + chr(10) + issues if issues else ''}\n\n"
        f"Previous answer:\n{original_answer[:500]}\n\n"
        "Rewrite the answer fixing only the identified issues. "
        "Keep everything that was correct."
    )

    print(f"\n[Retry] Confidence {score} < {CONFIDENCE_RETRY_THRESHOLD} "
          f"({axis_hint.split('.')[0] if axis_hint else 'retrying'})...")
    improved = think_fast(retry_prompt, level=level)
    return improved, True
