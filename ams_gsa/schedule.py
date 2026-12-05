"""Allocate fixed-beta stages by environment transitions."""

from fractions import Fraction
from itertools import accumulate

from .attention import HeightGeoPriorGen


DEFAULT_STAGE_FRACTIONS = (0.6, 0.2, 0.2)


def stage_budgets(total_steps, num_envs, fractions=DEFAULT_STAGE_FRACTIONS):
    """Return vector-step counts per stage. Use fractions=(1,) for a fixed prior.

    Change beta after collecting and updating on the last rollout in a
    stage. Shorten that rollout if it would cross the stage boundary.
    """
    if num_envs < 1 or total_steps < num_envs or total_steps % num_envs:
        raise ValueError("The training budget must be a positive multiple of the environment count")
    fractions = tuple(Fraction(str(fraction)) for fraction in fractions)
    if len(fractions) not in (1, len(HeightGeoPriorGen.HH_BETA_RANGES)):
        raise ValueError("Use one fixed stage or the three AMS-GSA modulation stages")
    if min(fractions) <= 0 or sum(fractions) != 1:
        raise ValueError("Stage fractions must be positive and sum to one")

    vector_steps = total_steps // num_envs
    boundaries = [0, *(int(vector_steps * end) for end in accumulate(fractions))]
    budgets = tuple(end - start for start, end in zip(boundaries, boundaries[1:]))
    if min(budgets) == 0:
        raise ValueError("The training budget is too small to give every stage a vector step")
    return budgets
