"""Boundary condition and mathematical conservation tests for FRC Elo predictor."""

import math
import pytest

from elo_alliance_predictor import (
    compute_alliance_win_probability,
    predict_alliance_matchup,
    update_alliance_elo_ratings,
)


def test_win_probability_symmetry_clamping_and_validation() -> None:
    red_even, blue_even = compute_alliance_win_probability(85.0, 85.0)
    assert red_even == 0.5
    assert blue_even == 0.5

    red_blowout, blue_blowout = compute_alliance_win_probability(500.0, 0.0, score_margin_std=5.0)
    assert 0.999 <= red_blowout <= 1.0
    assert red_blowout + blue_blowout == pytest.approx(1.0, abs=1e-4)

    with pytest.raises(ValueError, match="score_margin_std"):
        compute_alliance_win_probability(50.0, 40.0, score_margin_std=0.0)

    with pytest.raises(ValueError, match="finite"):
        compute_alliance_win_probability(math.nan, 40.0)


def test_elo_updates_conserve_total_rating_and_handle_ties() -> None:
    initial = {"254": 1700.0, "1678": 1650.0, "5411": 1520.0}
    updated = update_alliance_elo_ratings(
        initial,
        red_teams=["254", "1678", "5411"],
        blue_teams=["118", "148", "9999"],
        red_score=110.0,
        blue_score=110.0,
        k_factor=24.0,
        initial_rating=1500.0,
    )
    # Total Elo across all 6 teams is conserved (3 * 1500 added for unseen blue teams)
    total_before = sum(initial.values()) + 3 * 1500.0
    total_after = sum(updated.values())
    assert total_after == pytest.approx(total_before, abs=0.05)

    # Stronger red alliance tying weaker blue alliance loses rating points
    assert updated["254"] < initial["254"]
    assert updated["118"] > 1500.0


def test_matchup_and_elo_reject_empty_alliances_and_invalid_k_factor() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        predict_alliance_matchup([], ["118"], {"118": 20.0})

    with pytest.raises(ValueError, match="k_factor"):
        update_alliance_elo_ratings({}, ["5411"], ["118"], 80.0, 60.0, k_factor=0.0)

    with pytest.raises(ValueError, match="at least one team"):
        update_alliance_elo_ratings({}, [], ["118"], 80.0, 60.0)
