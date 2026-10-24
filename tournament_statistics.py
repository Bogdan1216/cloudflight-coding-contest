"""Shared statistics for recorded tournament outcomes."""

import math


def wilson_interval(wins, games):
    """Nominal 95% binomial interval; paired-seed bootstrap is reported separately."""
    if games <= 0 or not 0 <= wins <= games:
        raise ValueError("Wilson interval requires 0 <= wins <= games and games > 0")
    z = 1.96
    rate = wins / games
    denominator = 1 + z * z / games
    center = (rate + z * z / (2 * games)) / denominator
    half_width = (
        z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / denominator
    )
    return [center - half_width, center + half_width]
