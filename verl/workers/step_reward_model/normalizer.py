"""EMA z-score normalizer with hard clip for StepRewardModelWorker.

Decisions implemented:
    D-22: EMA z-score normalization followed by hard clip to ±3σ
    D-23: EMA state (mean, var) persists across successive calls; initialized
          to mean=3.0, var=1.0 (center of 1-5 scale, unit variance)
    D-24: EMA decay constant alpha=0.1 (configurable via step_rm.ema_alpha)
    D-26: torch.isfinite() assertion before normalization — non-finite inputs
          raise AssertionError (stops the run, not a warning)
"""

from typing import List

import torch


class EMANormalizer:
    """Exponential moving average z-score normalizer with ±3σ clipping.

    State (mean and variance) persists across successive calls within a training
    run.  Initialize once per worker, call normalize() on every batch.

    Args:
        alpha: EMA decay constant for mean and variance updates (D-24).
        init_mean: Initial running mean.  Defaults to 3.0 (midpoint of 1-5 scale).
        init_var: Initial running variance.  Defaults to 1.0.
        eps: Small constant for variance floor to avoid division by zero.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        init_mean: float = 3.0,
        init_var: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        self.alpha = alpha
        self.mean = init_mean
        self.var = init_var
        self.eps = eps

    def normalize(self, scores: List[float]) -> List[float]:
        """Normalize a batch of raw RM scores.

        Steps:
        1. Assert all inputs are finite (D-26).
        2. Compute batch statistics.
        3. EMA-update running mean and variance.
        4. Z-score using running stats + eps floor.
        5. Hard-clip to ±3.

        Args:
            scores: Raw float scores from the step reward model parser.

        Returns:
            List of normalized, clipped floats (same length as scores).

        Raises:
            AssertionError: If any score is NaN or infinite.
        """
        if not scores:
            return []

        t = torch.tensor(scores, dtype=torch.float32)

        # D-26: Abort on non-finite inputs — silent NaN propagation is worse
        assert torch.isfinite(t).all(), f"Non-finite raw scores: {scores}"

        # Batch statistics
        batch_mean = t.mean().item()
        batch_var = t.var(unbiased=False).item() if len(scores) > 1 else 0.0

        # EMA update (D-23)
        self.mean = (1 - self.alpha) * self.mean + self.alpha * batch_mean
        self.var = (1 - self.alpha) * self.var + self.alpha * batch_var

        # Z-score with variance floor
        std = max(self.var, self.eps) ** 0.5
        z = (t - self.mean) / std

        # Hard clip ±3σ (D-22)
        clipped = z.clamp(-3.0, 3.0)

        return clipped.tolist()
