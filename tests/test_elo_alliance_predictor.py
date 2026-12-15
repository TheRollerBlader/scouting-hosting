"""Unit tests for pure-Python FRC alliance matchup prediction and Elo rating updates."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from elo_alliance_predictor import (
    compute_alliance_win_probability,
    predict_alliance_matchup,
    update_alliance_elo_ratings,
)


def test_predict_alliance_matchup_and_win_probabilities() -> None:
    avg_points = {"5411": 34.0, "3355": 28.0, "4364": 22.0, "148": 40.0, "118": 38.0}
    pred = predict_alliance_matchup(
        red_teams=["148", "118", "9999"],
        blue_teams=["5411", "3355", "4364"],
        team_avg_points=avg_points,
        default_team_points=12.0,
    )
    assert pred.red_expected_score == 90.0
    assert pred.blue_expected_score == 84.0
    assert pred.red_win_probability > 0.5
    assert pred.red_win_probability + pred.blue_win_probability == pytest.approx(1.0, abs=1e-4)


def test_elo_rating_updates_conservation_and_upset_gain() -> None:
    ratings = {"5411": 1500.0, "148": 1650.0, "118": 1650.0, "3355": 1500.0}
    after_upset = update_alliance_elo_ratings(
        ratings,
        red_teams=["5411", "3355"],
        blue_teams=["148", "118"],
        red_score=115,
        blue_score=85,
    )
    assert after_upset["5411"] > 1500.0
    assert after_upset["148"] < 1650.0
    assert sum(after_upset.values()) == pytest.approx(sum(ratings.values()), abs=0.05)

    p_red, p_blue = compute_alliance_win_probability(100.0, 100.0)
    assert p_red == 0.5 and p_blue == 0.5
