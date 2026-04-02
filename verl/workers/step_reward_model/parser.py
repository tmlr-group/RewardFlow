"""Three-tier regex cascade score extractor for StepRewardModelWorker.

Decisions implemented:
    D-17: Tier-1 — exact Prometheus delimiter [RESULT]\\s*([1-5])
    D-18: Tier-2 — integer 1-5 at end of string ([1-5])\\s*$
    D-19: Tier-3 — last bare integer 1-5 anywhere in text \\b([1-5])\\b
    D-20: Fallback 3.0 (midpoint/neutral) — never 0, never NaN
    D-21: Warning emitted when batch parse-failure rate >= 50 %
"""

import logging
import re
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compiled regex patterns (module-level for performance)
# ---------------------------------------------------------------------------

# Tier-1: Prometheus-style delimiter
_TIER1 = re.compile(r'\[RESULT\]\s*([1-5])')

# Tier-2: Integer 1-5 at the very end of generated text (optional trailing whitespace)
_TIER2 = re.compile(r'([1-5])\s*$')

# Tier-3: Any bare integer 1-5 — take the last match (final verdict)
_TIER3 = re.compile(r'\b([1-5])\b')

# Fallback score when no pattern matches (D-20)
_FALLBACK: float = 3.0


def parse_score(text: str) -> float:
    """Extract a 1-5 score from model-generated text using a three-tier cascade.

    Args:
        text: Raw generated text from the step reward model.

    Returns:
        Float score in range [1.0, 5.0], or 3.0 (neutral) on fallback.
    """
    # Tier-1: [RESULT] X
    m = _TIER1.search(text)
    if m:
        return float(m.group(1))

    # Tier-2: X at end of string
    m = _TIER2.search(text)
    if m:
        return float(m.group(1))

    # Tier-3: last bare integer 1-5 anywhere
    matches = _TIER3.findall(text)
    if matches:
        return float(matches[-1])

    return _FALLBACK


def parse_scores_batch(
    texts: List[str],
    logger: Optional[logging.Logger] = None,  # noqa: F811
) -> Tuple[List[float], float]:
    """Parse a batch of model outputs, warning when fallback rate is high.

    Args:
        texts: List of raw generated strings from the step reward model.
        logger: Optional logger. If None, uses the module-level logger.

    Returns:
        Tuple of (scores, failure_rate) where scores is a list of float scores
        one per input text, and failure_rate is the fraction of inputs that
        fell back to the midpoint score (0.0 to 1.0).
    """
    _log = logger or globals()["logger"]
    scores: List[float] = []
    num_fallbacks = 0

    for text in texts:
        score = parse_score(text)
        scores.append(score)
        # Track fallback: a score of 3.0 from a text that doesn't contain any
        # 1-5 digit in valid positions counts as a fallback.
        # We re-check by verifying all three tiers fail.
        if _TIER1.search(text) is None and _TIER2.search(text) is None and not _TIER3.findall(text):
            num_fallbacks += 1

    if texts:
        fallback_rate = num_fallbacks / len(texts)
        if fallback_rate >= 0.5:
            _log.warning(
                "High parse fallback rate in batch: %.0f%% of %d inputs "
                "failed all three regex tiers and fell back to %.1f. "
                "Check the prompt template or model output format.",
                fallback_rate * 100,
                len(texts),
                _FALLBACK,
            )
    else:
        fallback_rate = 0.0

    return scores, fallback_rate
