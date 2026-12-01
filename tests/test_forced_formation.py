"""Tests for opening-gameweek `forced_formation` constraints in FPLSolver,
Free Hit optimization, and api_server.ForcedFormation validation.

Runnable directly (``python tests/test_forced_formation.py``) or under pytest.
"""

import os
import sys

import pandas as pd
import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api_server import ForcedFormation  # noqa: E402
from fpl.free_hit import calculate_free_hit_benefits_for_horizon  # noqa: E402
from fpl.solver import FPLSolver  # noqa: E402

HORIZON = 3
START_GW = 13

GKS = [101, 102]
DEFS = [103, 104, 105, 106, 107]
MIDS = [108, 109, 110, 111, 112]
FWDS = [113, 114, 115]
SQUAD = GKS + DEFS + MIDS + FWDS

POSITIONS = (
    {p: "GK" for p in GKS}
    | {p: "DEF" for p in DEFS}
    | {p: "MID" for p in MIDS}
    | {p: "FWD" for p in FWDS}
)


def _predictions_favoring_352():
    """MIDs score highest (7.0), FWDs next (6.0), DEFs lowest (3.0) in every GW.
    So unconstrained the solver always picks 3-5-2 in every gameweek."""
    rows = []
    for gw in range(START_GW, START_GW + HORIZON):
        for p in SQUAD:
            pos = POSITIONS[p]
            pts = {"GK": 4.0, "DEF": 3.0, "MID": 7.0, "FWD": 6.0}[pos]
            rows.append({"element": p, "event": gw, "predicted_points": pts})
    return pd.DataFrame(rows)


def _solver(forced_formation=None, predictions_df=None):
    preds = predictions_df if predictions_df is not None else _predictions_favoring_352()
    solver = FPLSolver(
        planning_horizon=HORIZON,
        budget=1000,
        start_gw=START_GW,
        forced_formation=forced_formation,
        no_transfer_gws=[START_GW, START_GW + 1, START_GW + 2],
    )
    solver.load_predictions(preds)
    solver.players = pd.DataFrame(
        {
            "element": SQUAD,
            "name": [f"Player_{p}" for p in SQUAD],
            "position": [POSITIONS[p] for p in SQUAD],
            "value": [50] * len(SQUAD),
            "team": [(i % 10) + 1 for i in range(len(SQUAD))],
        }
    )
    solver.set_initial_squad(list(SQUAD), available_transfers=1)
    solver.build_model()
    return solver


def _formation_counts(solution, gw):
    t = gw - START_GW + 1
    lineup = solution["lineups"][t]["starters"]
    counts = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for p in lineup:
        counts[POSITIONS[p]] += 1
    return counts


def test_default_unconstrained_is_352():
    solver = _solver(forced_formation=None)
    assert solver.solve()
    sol = solver.extract_solution()
    for gw in range(START_GW, START_GW + HORIZON):
        c = _formation_counts(sol, gw)
        assert (c["DEF"], c["MID"], c["FWD"]) == (3, 5, 2)


def test_full_formation_forced_only_in_coming_gw():
    solver = _solver(forced_formation={"DEF": 4, "MID": 4, "FWD": 2})
    assert solver.solve()
    sol = solver.extract_solution()
    c_gw1 = _formation_counts(sol, START_GW)
    assert (c_gw1["DEF"], c_gw1["MID"], c_gw1["FWD"]) == (4, 4, 2)
    # Subsequent GWs stay unconstrained (return to natural 3-5-2)
    for gw in (START_GW + 1, START_GW + 2):
        c = _formation_counts(sol, gw)
        assert (c["DEF"], c["MID"], c["FWD"]) == (3, 5, 2)


def test_partial_formation_defenders_only_lets_solver_pick_mid_fwd():
    # MIDs=7 > FWDs=6, so with DEF=4 forced, solver should pick 4-5-1 (5 MID, 1 FWD) in GW1
    # and return to natural 3-5-2 in GW2+
    solver = _solver(forced_formation={"DEF": 4})
    assert solver.solve()
    sol = solver.extract_solution()
    c_gw1 = _formation_counts(sol, START_GW)
    assert (c_gw1["DEF"], c_gw1["MID"], c_gw1["FWD"]) == (4, 5, 1)
    c_gw2 = _formation_counts(sol, START_GW + 1)
    assert (c_gw2["DEF"], c_gw2["MID"], c_gw2["FWD"]) == (3, 5, 2)


def test_partial_formation_forwards_only():
    # With FWD=3 forced and MIDs > DEFs, solver should pick 3-4-3 in GW1 and 3-5-2 in GW2
    solver = _solver(forced_formation={"FWD": 3})
    assert solver.solve()
    sol = solver.extract_solution()
    c_gw1 = _formation_counts(sol, START_GW)
    assert (c_gw1["DEF"], c_gw1["MID"], c_gw1["FWD"]) == (3, 4, 3)
    c_gw2 = _formation_counts(sol, START_GW + 1)
    assert (c_gw2["DEF"], c_gw2["MID"], c_gw2["FWD"]) == (3, 5, 2)


def test_free_hit_honors_forced_formation_in_start_gw_only():
    preds = _predictions_favoring_352()
    preds["name"] = preds["element"].map(lambda p: f"Player_{p}")
    preds["position"] = preds["element"].map(POSITIONS)
    preds["player_team_id"] = preds["element"].map(lambda p: (SQUAD.index(p) % 10) + 1)
    gw_data = pd.DataFrame({"element": SQUAD, "value": [50] * len(SQUAD)})

    fh = calculate_free_hit_benefits_for_horizon(
        start_gw=START_GW,
        planning_horizon=2,
        budget=1000,
        predictions_df=preds,
        gw_data_df=gw_data,
        watchlist_players=list(SQUAD),
        forced_formation={"DEF": 5},
    )
    gw1_counts = {"DEF": 0, "MID": 0, "FWD": 0}
    for p in fh[START_GW]["lineup"]:
        if POSITIONS[p] in gw1_counts:
            gw1_counts[POSITIONS[p]] += 1
    assert gw1_counts == {"DEF": 5, "MID": 4, "FWD": 1}

    gw2_counts = {"DEF": 0, "MID": 0, "FWD": 0}
    for p in fh[START_GW + 1]["lineup"]:
        if POSITIONS[p] in gw2_counts:
            gw2_counts[POSITIONS[p]] += 1
    assert gw2_counts == {"DEF": 3, "MID": 5, "FWD": 2}


def test_forced_formation_pydantic_validation():
    assert ForcedFormation(defenders=4).to_position_dict() == {"DEF": 4}
    assert ForcedFormation(defenders=3, midfielders=5, forwards=2).to_position_dict() == {
        "DEF": 3, "MID": 5, "FWD": 2
    }
    assert ForcedFormation(defenders=4, forwards=2).to_position_dict() == {"DEF": 4, "FWD": 2}
    assert ForcedFormation().to_position_dict() is None

    # Invalid totals or out-of-range implied positions
    for bad in [
        {"defenders": 4, "midfielders": 4, "forwards": 3},  # sums to 11
        {"defenders": 5, "midfielders": 5},                 # implies 0 FWD
        {"defenders": 3, "forwards": 1},                    # implies 6 MID
        {"defenders": 2},                                   # below min 3
        {"forwards": 4},                                    # above max 3
    ]:
        with pytest.raises(ValidationError):
            ForcedFormation(**bad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
