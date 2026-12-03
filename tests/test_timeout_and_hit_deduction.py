"""Tests for rejecting time-limited solves and deducting hit points per GW.

Run directly:
    python tests/test_timeout_and_hit_deduction.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pulp

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api_server import _format_solution  # noqa: E402
from fpl.scenario_runner import _solve_scenario  # noqa: E402


def _make_fake_solver(starters_xp: list[tuple[int, float]], gw: int = 14) -> tuple:
    rows = [{"element": pid, "event": gw, "predicted_points": xp} for pid, xp in starters_xp]
    preds = pd.DataFrame(rows)
    solver = SimpleNamespace(predictions=preds, T=1)
    bootstrap = {
        "elements": [
            {
                "id": pid,
                "first_name": f"P{pid}",
                "second_name": "Test",
                "web_name": f"P{pid}",
                "element_type": 3,
                "now_cost": 60,
                "team": 1,
            }
            for pid, _ in starters_xp
        ],
        "teams": [{"id": 1, "name": "Test FC", "short_name": "TST"}],
    }
    return solver, bootstrap


def test_format_solution_deducts_paid_transfer_hits_from_gw_expected_points() -> None:
    starters_xp = [(i, 5.0) for i in range(1, 12)]  # 11 * 5.0 = 55.0 + 5.0 captain = 60.0 gross
    solver, bootstrap = _make_fake_solver(starters_xp, gw=14)
    starter_ids = [pid for pid, _ in starters_xp]

    for paid, expected_net in [(0, 60.0), (1, 56.0), (3, 48.0)]:
        solution = {
            "lineups": {1: {"starters": starter_ids, "bench": []}},
            "captains": {1: 1},
            "vice_captains": {1: 2},
            "chips": {1: []},
            "bank": {1: 10},
            "transfers": {
                1: {
                    "in": [],
                    "out": [],
                    "available_transfers": 1,
                    "paid_transfers": paid,
                }
            },
        }
        formatted = _format_solution(
            solution=solution,
            solver=solver,
            players=pd.DataFrame(),
            start_gw=14,
            total_points=60.0 - 100.0 * paid,
            scenario_name="No chips",
            fh_benefits={},
            bootstrap=bootstrap,
        )
        gw14 = formatted["gameweeks"][0]
        assert gw14["paid_transfers"] == paid
        assert gw14["expected_points"] == expected_net, (
            f"paid={paid}: expected net {expected_net}, got {gw14['expected_points']}"
        )
        assert formatted["objective"] == expected_net, (
            f"paid={paid}: objective {formatted['objective']} should match net gw total {expected_net}"
        )


def test_solve_scenario_rejects_time_limited_incumbent_without_cbc_fallback() -> None:
    class FakeTimeLimitedSolver:
        solver_name = "HIGHS"
        proven_optimal = False
        prob = SimpleNamespace(status=pulp.LpStatusOptimal)
        solve_calls = 0

        def build_model(self) -> None:
            pass

        def solve(self, time_limit=None, mip_gap=None) -> bool:
            self.solve_calls += 1
            return True  # PuLP returns True on time-limited incumbent, with proven_optimal=False

        def extract_solution(self) -> dict:
            raise AssertionError("extract_solution must not be called on a time-limited draft")

    fake = FakeTimeLimitedSolver()
    scenario = {"name": "No chips"}
    ctx = {"time_limit": 90, "mip_gap": 0.01}

    with patch("fpl.scenario_runner.build_solver", return_value=fake):
        res = _solve_scenario(scenario, ctx)

    assert res["status"] == "time_limited", f"expected time_limited, got {res}"
    assert fake.solve_calls == 1, f"expected 1 solve call (no CBC fallback), got {fake.solve_calls}"


def test_solve_scenario_no_solution_timeout_returns_time_limited_without_cbc() -> None:
    class FakeNoIncumbentSolver:
        solver_name = "HIGHS"
        proven_optimal = False
        prob = SimpleNamespace(status=pulp.LpStatusNotSolved)
        solve_calls = 0

        def build_model(self) -> None:
            pass

        def solve(self, time_limit=None, mip_gap=None) -> bool:
            self.solve_calls += 1
            return False

    fake = FakeNoIncumbentSolver()
    with patch("fpl.scenario_runner.build_solver", return_value=fake):
        res = _solve_scenario({"name": "No chips"}, {"time_limit": 90, "mip_gap": 0.01})

    assert res["status"] == "time_limited", f"expected time_limited, got {res}"
    assert fake.solve_calls == 1, "must not retry with CBC"


def test_solve_scenario_infeasible_stays_infeasible() -> None:
    class FakeInfeasibleSolver:
        solver_name = "HIGHS"
        proven_optimal = False
        prob = SimpleNamespace(status=pulp.LpStatusInfeasible)

        def build_model(self) -> None:
            pass

        def solve(self, time_limit=None, mip_gap=None) -> bool:
            return False

    with patch("fpl.scenario_runner.build_solver", return_value=FakeInfeasibleSolver()):
        res = _solve_scenario({"name": "No chips"}, {"time_limit": 90, "mip_gap": 0.01})

    assert res["status"] == "infeasible", f"expected infeasible, got {res}"


def test_solve_scenario_accepts_proven_optimal() -> None:
    class FakeOptimalSolver:
        solver_name = "HIGHS"
        proven_optimal = True
        start_gw = 14
        expected_points = {(1, 14): 6.5}
        prob = SimpleNamespace(status=pulp.LpStatusOptimal)

        def build_model(self) -> None:
            pass

        def solve(self, time_limit=None, mip_gap=None) -> bool:
            return True

        def extract_solution(self) -> dict:
            return {
                "objective_value": 580.0,
                "lineups": {1: {"starters": [1], "bench": []}},
                "transfers": {1: {"paid_transfers": 0}},
            }

    with patch("fpl.scenario_runner.build_solver", return_value=FakeOptimalSolver()):
        res = _solve_scenario({"name": "No chips"}, {"time_limit": 90, "mip_gap": 0.01})

    assert res["status"] == "solved"
    assert res["proven_optimal"] is True
    assert res["base_points"] == 580.0


if __name__ == "__main__":
    test_format_solution_deducts_paid_transfer_hits_from_gw_expected_points()
    test_solve_scenario_rejects_time_limited_incumbent_without_cbc_fallback()
    test_solve_scenario_no_solution_timeout_returns_time_limited_without_cbc()
    test_solve_scenario_infeasible_stays_infeasible()
    test_solve_scenario_accepts_proven_optimal()
    print("ALL TESTS PASSED")
