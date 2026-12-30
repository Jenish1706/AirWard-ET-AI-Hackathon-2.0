"""Split-conformal calibration of the forecast bands."""

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    scores = np.sort(np.asarray(scores, dtype=float))
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        raise ValueError("No finite calibration scores.")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return float(scores[-1])
    return float(scores[rank - 1])
