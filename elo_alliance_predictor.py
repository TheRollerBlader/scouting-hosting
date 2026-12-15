"""Pure-Python FRC alliance strength, Elo rating update, and win-probability math.

Provides database-free statistical computation for FRC match outcome prediction
and team Elo tracking across qualification and playoff schedules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, Sequence, Tuple


@dataclass(frozen=True, slots=True)
class AlliancePrediction:
    """Predicted alliance score totals and logistic win probabilities."""

    red_expected_score: float
    blue_expected_score: float
    red_win_probability: float
    blue_win_probability: float
    score_margin_std: float


def compute_alliance_win_probability(
    red_expected_score: float,
    blue_expected_score: float,
    score_margin_std: float = 18.0,
) -> Tuple[float, float]:
    """Computes logistic win probabilities from expected alliance point totals."""
    if score_margin_std <= 0.0 or not math.isfinite(score_margin_std):
        raise ValueError("score_margin_std must be positive and finite")
    if not (math.isfinite(red_expected_score) and math.isfinite(blue_expected_score)):
        raise ValueError("Expected scores must be finite")

    # Standard logistic scale calibrated to FRC score margin dispersion
    z = (red_expected_score - blue_expected_score) / (score_margin_std * 0.55)
    z_clamped = max(-30.0, min(30.0, z))
    red_prob = 1.0 / (1.0 + math.exp(-z_clamped))
    return round(red_prob, 4), round(1.0 - red_prob, 4)


def predict_alliance_matchup(
    red_teams: Sequence[str],
    blue_teams: Sequence[str],
    team_avg_points: Dict[str, float],
    default_team_points: float = 15.0,
    score_margin_std: float = 18.0,
) -> AlliancePrediction:
    """Projects expected alliance scores and win probability from per-robot expected contributions."""
    if not red_teams or not blue_teams:
        raise ValueError("Both red_teams and blue_teams must be non-empty")

    red_score = sum(team_avg_points.get(str(t).strip(), default_team_points) for t in red_teams)
    blue_score = sum(team_avg_points.get(str(t).strip(), default_team_points) for t in blue_teams)
    red_prob, blue_prob = compute_alliance_win_probability(
        red_score,
        blue_score,
        score_margin_std=score_margin_std,
    )

    return AlliancePrediction(
        red_expected_score=round(red_score, 2),
        blue_expected_score=round(blue_score, 2),
        red_win_probability=red_prob,
        blue_win_probability=blue_prob,
        score_margin_std=score_margin_std,
    )


def update_alliance_elo_ratings(
    ratings: Dict[str, float],
    red_teams: Iterable[str],
    blue_teams: Iterable[str],
    red_score: float,
    blue_score: float,
    *,
    k_factor: float = 24.0,
    initial_rating: float = 1500.0,
) -> Dict[str, float]:
    """Updates per-team Elo ratings after an observed FRC match result."""
    if k_factor <= 0.0:
        raise ValueError("k_factor must be positive")

    red_list = [str(t).strip() for t in red_teams]
    blue_list = [str(t).strip() for t in blue_teams]
    if not red_list or not blue_list:
        raise ValueError("Alliances must contain at least one team")

    updated = dict(ratings)
    for team in red_list + blue_list:
        updated.setdefault(team, initial_rating)

    red_mean = sum(updated[t] for t in red_list) / len(red_list)
    blue_mean = sum(updated[t] for t in blue_list) / len(blue_list)
    expected_red = 1.0 / (1.0 + 10.0 ** ((blue_mean - red_mean) / 400.0))

    if red_score > blue_score:
        actual_red = 1.0
    elif red_score < blue_score:
        actual_red = 0.0
    else:
        actual_red = 0.5

    margin = abs(red_score - blue_score)
    margin_multiplier = math.log1p(margin / 15.0) if margin > 0 else 1.0
    delta = k_factor * max(1.0, margin_multiplier) * (actual_red - expected_red)

    for t in red_list:
        updated[t] = round(updated[t] + delta, 2)
    for t in blue_list:
        updated[t] = round(updated[t] - delta, 2)

    return updated
