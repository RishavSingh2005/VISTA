"""Statistical helper functions (Wilson confidence intervals and McNemar paired test)."""

from __future__ import annotations

import math

from scipy.stats import binomtest


def wilson_confidence_interval(
    successes: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval for a binomial proportion.

    Returns (0.0, 0.0) when total == 0.
    """
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    ) / denom
    return (round(max(0.0, center - half_width), 4), round(min(1.0, center + half_width), 4))


def mcnemar_exact_p(discordant_a_only: int, discordant_b_only: int) -> float | None:
    """Compute two-sided exact McNemar p-value for paired binary outcomes.

    Returns None when there are zero discordant pairs.
    """
    n_disc = discordant_a_only + discordant_b_only
    if n_disc <= 0:
        return None
    result = binomtest(discordant_a_only, n=n_disc, p=0.5, alternative="two-sided")
    return round(float(result.pvalue), 6)
