"""
Free Hit module: chip scenario generation and Free Hit squad calculator.

Merges chip scenario generation (FH, BB, TC) with the Free Hit squad MILP optimizer.
All data passed as parameters; no hardcoded file paths.
"""

import concurrent.futures
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pulp

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Part 1: Chip Scenario Generation
# -----------------------------------------------------------------------------

CHIP_WINDOWS = {"first_half": (1, 19), "second_half": (20, 38)}


def _half_season_chip_options(
    used_first_half: int,
    used_second_half: int,
    first_half_gws: List[int],
    second_half_gws: List[int],
) -> List[int]:
    """
    Build the list of candidate GWs for a chip that follows the 1-per-half rule.

    Returns:
        List of GWs where the chip can be used (empty if fully exhausted).
    """
    options: List[int] = []
    if used_first_half < 1:
        options.extend(first_half_gws)
    if used_second_half < 1:
        options.extend(second_half_gws)
    return options


def generate_chip_scenarios(
    start_gw: int,
    planning_horizon: int,
    free_hits_used_first_half: int = 0,
    free_hits_used_second_half: int = 0,
    bench_boost_used_first_half: int = 0,
    bench_boost_used_second_half: int = 0,
    triple_captain_used_first_half: int = 0,
    triple_captain_used_second_half: int = 0,
    force_free_hit_gw: Optional[int] = None,
    force_bench_boost_gw: Optional[int] = None,
    force_triple_captain_gw: Optional[int] = None,
    force_wildcard_gw: Optional[int] = None,
    no_free_hit_gws: Optional[List[int]] = None,
    no_bench_boost_gws: Optional[List[int]] = None,
    no_triple_captain_gws: Optional[List[int]] = None,
) -> List[Dict]:
    """
    Generate all valid chip combinations (FH x BB x TC), respecting the
    1-per-half-season rule for every chip type and the 1-chip-per-GW conflict.

    When a force_*_gw is set, that chip is pinned to the given GW and no other
    options are enumerated for it — dramatically reducing the scenario count.

    Args:
        start_gw: First GW of the planning horizon.
        planning_horizon: Number of GWs to plan.
        *_first_half / *_second_half: How many of each chip have been used in
            GW 1-19 and GW 20-38 respectively (0 or 1).
        force_free_hit_gw: Pin Free Hit to this GW (None = enumerate all options).
        force_bench_boost_gw: Pin Bench Boost to this GW (None = enumerate).
        force_triple_captain_gw: Pin Triple Captain to this GW (None = enumerate).
        force_wildcard_gw: Pin Wildcard to this GW (None = let solver decide).
        no_free_hit_gws: GWs where Free Hit must NOT be played.
        no_bench_boost_gws: GWs where Bench Boost must NOT be played.
        no_triple_captain_gws: GWs where Triple Captain must NOT be played.

    Returns:
        List of scenario dicts with: name, free_hit_gws, bench_boost_gw,
        triple_captain_gw, force_wildcard_gw.  -1 means "chip not used this scenario".
    """
    all_gws = list(range(start_gw, start_gw + planning_horizon))
    first_half_gws = [
        gw for gw in all_gws
        if CHIP_WINDOWS["first_half"][0] <= gw <= CHIP_WINDOWS["first_half"][1]
    ]
    second_half_gws = [
        gw for gw in all_gws
        if CHIP_WINDOWS["second_half"][0] <= gw <= CHIP_WINDOWS["second_half"][1]
    ]

    # --- FH scenarios (evaluated independently per half-season) ---
    remaining_fh_first = max(0, 1 - free_hits_used_first_half)
    remaining_fh_second = max(0, 1 - free_hits_used_second_half)
    blocked_fh = set(no_free_hit_gws or [])
    fh_first_gws = [gw for gw in first_half_gws if gw not in blocked_fh]
    fh_second_gws = [gw for gw in second_half_gws if gw not in blocked_fh]

    if force_free_hit_gw is not None and force_free_hit_gw in first_half_gws:
        fh_first_opts: List[List[int]] = [[force_free_hit_gw]]
    elif remaining_fh_first > 0 and fh_first_gws:
        must_use_first = CHIP_WINDOWS["first_half"][1] in first_half_gws and len(fh_first_gws) >= 2
        fh_first_opts = ([] if must_use_first else [[]]) + [[gw] for gw in fh_first_gws]
    else:
        fh_first_opts = [[]]

    if force_free_hit_gw is not None and force_free_hit_gw in second_half_gws:
        fh_second_opts: List[List[int]] = [[force_free_hit_gw]]
    elif remaining_fh_second > 0 and fh_second_gws:
        must_use_second = CHIP_WINDOWS["second_half"][1] in second_half_gws and len(fh_second_gws) >= 2
        fh_second_opts = ([] if must_use_second else [[]]) + [[gw] for gw in fh_second_gws]
    else:
        fh_second_opts = [[]]

    fh_scenarios: List[Dict] = []
    for opt1 in fh_first_opts:
        for opt2 in fh_second_opts:
            gws = opt1 + opt2
            name = " + ".join(f"FH GW{gw}" for gw in gws) if gws else "No Free Hit"
            fh_scenarios.append({"name": name, "free_hit_gws": gws})

    # --- BB options ---
    blocked_bb = set(no_bench_boost_gws or [])
    if force_bench_boost_gw is not None:
        bb_options: List[int] = [force_bench_boost_gw]
        logger.debug("Bench Boost forced on GW %d — skipping BB enumeration", force_bench_boost_gw)
    else:
        bb_options = [-1]
        bb_options.extend(
            gw for gw in _half_season_chip_options(
                bench_boost_used_first_half, bench_boost_used_second_half,
                first_half_gws, second_half_gws,
            )
            if gw not in blocked_bb
        )

    # --- TC options ---
    blocked_tc = set(no_triple_captain_gws or [])
    if force_triple_captain_gw is not None:
        tc_options: List[int] = [force_triple_captain_gw]
        logger.debug("Triple Captain forced on GW %d — skipping TC enumeration", force_triple_captain_gw)
    else:
        tc_options = [-1]
        tc_options.extend(
            gw for gw in _half_season_chip_options(
                triple_captain_used_first_half, triple_captain_used_second_half,
                first_half_gws, second_half_gws,
            )
            if gw not in blocked_tc
        )

    # --- Cartesian product with 1-chip-per-GW conflict filter ---
    scenarios: List[Dict] = []
    for fh in fh_scenarios:
        fh_gws_set = set(fh["free_hit_gws"])
        for bb_gw in bb_options:
            for tc_gw in tc_options:
                if bb_gw != -1 and bb_gw in fh_gws_set:
                    continue
                if tc_gw != -1 and tc_gw in fh_gws_set:
                    continue
                if bb_gw != -1 and tc_gw != -1 and bb_gw == tc_gw:
                    continue

                parts = []
                if fh["free_hit_gws"]:
                    parts.append(" + ".join(f"FH GW{gw}" for gw in fh["free_hit_gws"]))
                if bb_gw != -1:
                    parts.append(f"BB GW{bb_gw}")
                if tc_gw != -1:
                    parts.append(f"TC GW{tc_gw}")
                name = " | ".join(parts) if parts else "No chips"

                scenarios.append({
                    "name": name,
                    "free_hit_gws": list(fh["free_hit_gws"]),
                    "bench_boost_gw": bb_gw,
                    "triple_captain_gw": tc_gw,
                    "force_wildcard_gw": force_wildcard_gw,
                })

    logger.info(
        "Generated %d chip scenarios for GW %d-%d",
        len(scenarios), start_gw, start_gw + planning_horizon - 1,
    )
    return scenarios


def triple_captain_candidate_gws(
    start_gw: int,
    planning_horizon: int,
    used_first_half: int = 0,
    used_second_half: int = 0,
    blocked_gws: Optional[List[int]] = None,
) -> List[int]:
    """GWs where Triple Captain could still legally be placed, respecting the 1-per-half rule."""
    all_gws = list(range(start_gw, start_gw + planning_horizon))
    first_half_gws = [
        gw for gw in all_gws
        if CHIP_WINDOWS["first_half"][0] <= gw <= CHIP_WINDOWS["first_half"][1]
    ]
    second_half_gws = [
        gw for gw in all_gws
        if CHIP_WINDOWS["second_half"][0] <= gw <= CHIP_WINDOWS["second_half"][1]
    ]
    blocked = set(blocked_gws or [])
    return [
        gw for gw in _half_season_chip_options(used_first_half, used_second_half, first_half_gws, second_half_gws)
        if gw not in blocked
    ]


def bench_boost_candidate_gws(
    start_gw: int,
    planning_horizon: int,
    used_first_half: int = 0,
    used_second_half: int = 0,
    blocked_gws: Optional[List[int]] = None,
) -> List[int]:
    """GWs where Bench Boost could still legally be placed, respecting the 1-per-half rule."""
    all_gws = list(range(start_gw, start_gw + planning_horizon))
    first_half_gws = [
        gw for gw in all_gws
        if CHIP_WINDOWS["first_half"][0] <= gw <= CHIP_WINDOWS["first_half"][1]
    ]
    second_half_gws = [
        gw for gw in all_gws
        if CHIP_WINDOWS["second_half"][0] <= gw <= CHIP_WINDOWS["second_half"][1]
    ]
    blocked = set(blocked_gws or [])
    return [
        gw for gw in _half_season_chip_options(used_first_half, used_second_half, first_half_gws, second_half_gws)
        if gw not in blocked
    ]


def find_best_triple_captain_gw(
    captains_by_t: Dict[int, int],
    expected_points: Dict[Tuple[int, int], float],
    wildcard_gws: List[int],
    start_gw: int,
    horizon: int,
    free_hit_gws: List[int],
    bench_boost_gw: int,
    candidate_gws: List[int],
    sub_probability: float,
) -> Tuple[Optional[int], float]:
    """
    Heuristically score the best legal Triple Captain GW for an already-solved
    FH x BB plan, without re-solving.

    Triple Captain's only effect on the objective (see solver.py's
    create_objective) is an extra `lineup_weight * E_pt[captain]` bonus on one
    GW. The multiplier is uniform across players, so TC never changes who gets
    captained — it just picks which GW to apply the bonus to. That means the
    best legal GW for a given plan is simply its own highest-scoring legal
    captain GW; no re-solve is needed to find it.

    `candidate_gws` should already reflect per-half TC availability (0/1/2
    used) via triple_captain_candidate_gws(). FH/BB/wildcard GWs are excluded
    here since the solver enforces at most one chip per GW.

    Returns:
        (best_gw, bonus) — best_gw is None if no legal GW remains.
    """
    lineup_weight = 1.0 - sub_probability
    excluded = set(free_hit_gws) | {bench_boost_gw} | set(wildcard_gws)
    best_gw: Optional[int] = None
    best_bonus = 0.0
    for gw in candidate_gws:
        if gw in excluded:
            continue
        t = gw - start_gw + 1
        if not (1 <= t <= horizon):
            continue
        captain = captains_by_t.get(t)
        if captain is None:
            continue
        bonus = lineup_weight * expected_points.get((captain, gw), 0.0)
        if bonus > best_bonus:
            best_gw, best_bonus = gw, bonus
    return best_gw, best_bonus


def find_best_bench_boost_gw(
    lineups_by_t: Dict[int, Dict[str, List[int]]],
    expected_points: Dict[Tuple[int, int], float],
    wildcard_gws: List[int],
    start_gw: int,
    horizon: int,
    free_hit_gws: List[int],
    triple_captain_gw: int,
    candidate_gws: List[int],
    sub_probability: float,
) -> Tuple[Optional[int], float]:
    """
    Heuristically score the best legal Bench Boost GW for an already-solved
    FH-only plan, without re-solving.

    Unlike Triple Captain, this is NOT exact. In solver.py's create_objective,
    a Bench Boost GW raises every squad member from their usual weight
    (lineup_weight for starters, bench_weight for the bench) up to full 1.0x —
    i.e. it changes the objective's valuation of the squad the model already
    picked, rather than adding a fixed bonus on top of an unaffected plan. A
    solve that knew BB was coming could legitimately pick a different bench
    (or different transfers) to exploit that GW harder. This function scores
    what the *already-chosen* lineup would gain — a real approximation of the
    true jointly-optimal choice, not a shortcut to it. Cheap enough to screen
    every FH scenario with; the top candidates get a full MILP re-solve
    afterwards specifically to catch cases where this estimate misleads.

    `candidate_gws` should already reflect per-half BB availability (0/1/2
    used) via bench_boost_candidate_gws(). FH/TC/wildcard GWs are excluded
    here since the solver enforces at most one chip per GW.

    Returns:
        (best_gw, bonus) — best_gw is None if no legal GW remains.
    """
    lineup_complement = sub_probability
    bench_weight = (11.0 * sub_probability) / 4.0
    bench_complement = 1.0 - bench_weight
    excluded = set(free_hit_gws) | {triple_captain_gw} | set(wildcard_gws)
    best_gw: Optional[int] = None
    best_bonus = 0.0
    for gw in candidate_gws:
        if gw in excluded:
            continue
        t = gw - start_gw + 1
        if not (1 <= t <= horizon):
            continue
        lineup = lineups_by_t.get(t)
        if not lineup:
            continue
        bonus = sum(
            lineup_complement * expected_points.get((p, gw), 0.0)
            for p in lineup.get("starters", [])
        )
        bonus += sum(
            bench_complement * expected_points.get((p, gw), 0.0)
            for p in lineup.get("bench", [])
        )
        if bonus > best_bonus:
            best_gw, best_bonus = gw, bonus
    return best_gw, best_bonus


# -----------------------------------------------------------------------------
# Part 2: Free Hit Squad Calculator
# -----------------------------------------------------------------------------

SQUAD_COMPOSITION = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
LINEUP_CONSTRAINTS = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
TOTAL_SQUAD_SIZE = 15
TOTAL_LINEUP_SIZE = 11
MAX_PLAYERS_PER_CLUB = 3


def calculate_optimal_free_hit_squad(
    gw: int,
    budget: float,
    predictions_df: pd.DataFrame,
    gw_data_df: pd.DataFrame,
    watchlist_players: List[int],
    forced_lineup_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_bench_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_squad_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_captain_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_vice_captain_players: Optional[List[Tuple[int, List[int]]]] = None,
    points_multiplier_override: Optional[List[Tuple[int, float]]] = None,
    non_playing_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_formation: Optional[Dict[str, int]] = None,
) -> Dict:
    """
    Calculate optimal Free Hit squad for a gameweek.

    Accepts predictions_df and gw_data_df as parameters (no file reads).
    predictions_df: event, element, name, position, player_team_id, predicted_points.
    gw_data_df: element, value (prices; latest value per element used).

    Returns:
        Dict with: status, squad, lineup, captain, total_points, squad_cost,
        unused_budget, squad_details.
    """
    logger.debug("Calculating optimal Free Hit squad for GW %d", gw)

    # Filter predictions for target GW and watchlist
    gw_predictions = predictions_df[
        (predictions_df["event"] == gw)
        & (predictions_df["element"].isin(watchlist_players))
    ].copy()

    if len(gw_predictions) == 0:
        logger.warning("No predictions found for GW %d in watchlist", gw)
        return {
            "status": "Infeasible",
            "squad": [],
            "lineup": [],
            "captain": None,
            "total_points": 0,
            "squad_cost": 0,
            "unused_budget": budget,
            "squad_details": {},
        }

    # Get latest value per element from gw_data_df
    gw_prices_df = gw_data_df[["element", "value"]].drop_duplicates(
        subset=["element"], keep="last"
    )

    # Merge predictions with prices and aggregate by element
    gw_data = gw_predictions.merge(gw_prices_df, on="element", how="left")
    gw_data = gw_data.groupby("element").agg(
        {
            "name": "first",
            "position": "first",
            "player_team_id": "first",
            "value": "first",
            "predicted_points": "sum",
        }
    ).reset_index()

    logger.debug("Found %d unique players with predictions for GW %d", len(gw_data), gw)

    # Apply points_multiplier_override
    if points_multiplier_override:
        for player_id, multiplier in points_multiplier_override:
            mask = gw_data["element"] == player_id
            if mask.any():
                gw_data.loc[mask, "predicted_points"] *= multiplier

    # Apply non_playing_players override (set to 0)
    if non_playing_players:
        for player_id, gw_list in non_playing_players:
            if gw in gw_list:
                mask = gw_data["element"] == player_id
                if mask.any():
                    gw_data.loc[mask, "predicted_points"] = 0

    # Forced lineup players for this GW
    forced_players: List[int] = []
    if forced_lineup_players:
        for player_id, gw_list in forced_lineup_players:
            if gw in gw_list and player_id in watchlist_players:
                forced_players.append(player_id)

    forced_bench_for_gw: List[int] = []
    if forced_bench_players:
        for player_id, gw_list in forced_bench_players:
            if gw in gw_list and player_id in watchlist_players and player_id not in forced_players:
                forced_bench_for_gw.append(player_id)

    forced_squad_for_gw: List[int] = []
    if forced_squad_players:
        for player_id, gw_list in forced_squad_players:
            if gw in gw_list and player_id in watchlist_players:
                forced_squad_for_gw.append(player_id)

    forced_captain_for_gw: Optional[int] = None
    if forced_captain_players:
        for player_id, gw_list in forced_captain_players:
            if gw in gw_list and player_id in watchlist_players:
                forced_captain_for_gw = player_id
                break

    forced_vice_captain_for_gw: Optional[int] = None
    if forced_vice_captain_players:
        for player_id, gw_list in forced_vice_captain_players:
            if (
                gw in gw_list
                and player_id in watchlist_players
                and player_id != forced_captain_for_gw
            ):
                forced_vice_captain_for_gw = player_id
                break

    solution = _solve_free_hit_milp(
        gw_data,
        budget,
        forced_players,
        gw,
        forced_bench_players=forced_bench_for_gw,
        forced_squad_players=forced_squad_for_gw,
        forced_captain=forced_captain_for_gw,
        forced_vice_captain=forced_vice_captain_for_gw,
        forced_formation=forced_formation,
    )

    if solution["status"] == "Optimal":
        logger.debug(
            "Optimal Free Hit squad found: %.1f points", solution["total_points"]
        )
    else:
        logger.warning("Free Hit optimization failed: %s", solution["status"])

    return solution


FH_BENCH_GK_WEIGHT = 0.05
FH_BENCH_TOP2_OUTFIELD_WEIGHT = 0.10
FH_BENCH_TOP_OUTFIELD_COUNT = 2


def _solve_free_hit_milp(
    gw_data: pd.DataFrame,
    budget: float,
    forced_players: List[int],
    gw: int,
    forced_bench_players: Optional[List[int]] = None,
    forced_squad_players: Optional[List[int]] = None,
    forced_captain: Optional[int] = None,
    forced_vice_captain: Optional[int] = None,
    forced_formation: Optional[Dict[str, int]] = None,
    bench_gk_weight: float = FH_BENCH_GK_WEIGHT,
    bench_top2_outfield_weight: float = FH_BENCH_TOP2_OUTFIELD_WEIGHT,
) -> Dict:
    """Solve the Free Hit MILP: maximize lineup + captain + weighted bench cover."""
    players = gw_data["element"].tolist()
    positions = gw_data.set_index("element")["position"].to_dict()
    costs = gw_data.set_index("element")["value"].to_dict()
    points = gw_data.set_index("element")["predicted_points"].to_dict()
    teams = gw_data.set_index("element")["player_team_id"].to_dict()
    names = gw_data.set_index("element")["name"].to_dict()

    gk_players = [p for p in players if positions[p] == "GK"]
    outfield_players = [p for p in players if positions[p] != "GK"]

    prob = pulp.LpProblem("FreeHit_Squad_Optimization", pulp.LpMaximize)

    x = pulp.LpVariable.dicts("squad", players, cat="Binary")
    y = pulp.LpVariable.dicts("lineup", players, cat="Binary")
    c = pulp.LpVariable.dicts("captain", players, cat="Binary")
    b_top = (
        pulp.LpVariable.dicts("fh_top_bench", outfield_players, cat="Binary")
        if bench_top2_outfield_weight > 0
        else {}
    )

    # Objective: lineup points + captain bonus + bench cover weights
    # (bench GK at 5%, top 2 outfield subs at 10% each; 3rd outfield sub at 0%).
    obj_terms = [points[p] * y[p] + points[p] * c[p] for p in players]
    if bench_gk_weight > 0:
        obj_terms.extend(
            bench_gk_weight * points[p] * (x[p] - y[p]) for p in gk_players
        )
    if bench_top2_outfield_weight > 0:
        obj_terms.extend(
            bench_top2_outfield_weight * points[p] * b_top[p]
            for p in outfield_players
        )
    prob += pulp.lpSum(obj_terms)

    # Squad size and composition
    prob += pulp.lpSum([x[p] for p in players]) == TOTAL_SQUAD_SIZE
    for pos, count in SQUAD_COMPOSITION.items():
        pos_players = [p for p in players if positions[p] == pos]
        prob += pulp.lpSum([x[p] for p in pos_players]) == count

    # Budget
    prob += pulp.lpSum([costs[p] * x[p] for p in players]) <= budget

    # Club limit
    unique_teams = set(teams.values())
    for team in unique_teams:
        team_players = [p for p in players if teams[p] == team]
        if team_players:
            prob += pulp.lpSum([x[p] for p in team_players]) <= MAX_PLAYERS_PER_CLUB

    # Lineup size and formation
    prob += pulp.lpSum([y[p] for p in players]) == TOTAL_LINEUP_SIZE
    for pos, (min_count, max_count) in LINEUP_CONSTRAINTS.items():
        pos_players = [p for p in players if positions[p] == pos]
        if forced_formation and pos in forced_formation and forced_formation[pos] is not None:
            prob += pulp.lpSum([y[p] for p in pos_players]) == int(forced_formation[pos])
        else:
            prob += pulp.lpSum([y[p] for p in pos_players]) >= min_count
            prob += pulp.lpSum([y[p] for p in pos_players]) <= max_count

    # Lineup subset of squad
    for p in players:
        prob += y[p] <= x[p]

    # Exactly one captain, captain in lineup
    prob += pulp.lpSum([c[p] for p in players]) == 1
    for p in players:
        prob += c[p] <= y[p]

    # Top-2 outfield bench subs (only bench outfielders can be counted)
    if bench_top2_outfield_weight > 0:
        for p in outfield_players:
            prob += b_top[p] <= x[p] - y[p]
        prob += pulp.lpSum([b_top[p] for p in outfield_players]) <= FH_BENCH_TOP_OUTFIELD_COUNT

    # Forced lineup
    for p in forced_players:
        if p in players:
            prob += y[p] == 1

    # Forced captain (must start and wear the armband)
    if forced_captain is not None and forced_captain in players:
        prob += y[forced_captain] == 1
        prob += c[forced_captain] == 1

    # Forced vice-captain (must start, not captain)
    if (
        forced_vice_captain is not None
        and forced_vice_captain in players
        and forced_vice_captain != forced_captain
    ):
        prob += y[forced_vice_captain] == 1
        prob += c[forced_vice_captain] == 0

    # Forced bench (in 15-man squad, not in starting XI)
    starter_forced = set(forced_players)
    if forced_captain is not None:
        starter_forced.add(forced_captain)
    if forced_vice_captain is not None:
        starter_forced.add(forced_vice_captain)
    for p in (forced_bench_players or []):
        if p in players and p not in starter_forced:
            prob += x[p] == 1
            prob += y[p] == 0

    # Forced squad (in 15-man squad; solver picks starter vs bench)
    for p in (forced_squad_players or []):
        if p in players:
            prob += x[p] == 1

    try:
        from fpl.highs_fast import solve_pulp_milp_highs

        solve_pulp_milp_highs(prob, threads=1)
    except ImportError:
        prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if prob.status == pulp.LpStatusOptimal:
        squad = [p for p in players if x[p].varValue > 0.5]
        lineup = [p for p in players if y[p].varValue > 0.5]
        captain = next(p for p in players if c[p].varValue > 0.5)
        if (
            forced_vice_captain is not None
            and forced_vice_captain in lineup
            and forced_vice_captain != captain
        ):
            vice_captain = forced_vice_captain
        else:
            other_starters = [p for p in lineup if p != captain]
            vice_captain = (
                max(other_starters, key=lambda p: points.get(p, 0.0))
                if other_starters
                else None
            )
        # Keep reported total_points as pure starting XI + captain expected points
        # so Free Hit bench weights never inflate FH vs non-FH scenario comparisons.
        total_points = float(sum(points[p] for p in lineup) + points[captain])
        squad_cost = sum(costs[p] for p in squad)

        squad_details: Dict[str, List[Dict]] = {}
        for pos in ["GK", "DEF", "MID", "FWD"]:
            pos_players = [p for p in squad if positions[p] == pos]
            squad_details[pos] = [
                {
                    "element": p,
                    "name": names.get(p, f"Player_{p}"),
                    "cost": costs[p],
                    "points": points.get(p, 0),
                    "is_starter": p in lineup,
                    "is_captain": p == captain,
                    "is_vice_captain": p == vice_captain,
                }
                for p in pos_players
            ]

        return {
            "status": "Optimal",
            "squad": squad,
            "lineup": lineup,
            "captain": captain,
            "vice_captain": vice_captain,
            "total_points": total_points,
            "squad_cost": squad_cost,
            "unused_budget": budget - squad_cost,
            "squad_details": squad_details,
        }
    else:
        return {
            "status": str(pulp.LpStatus[prob.status]),
            "squad": [],
            "lineup": [],
            "captain": None,
            "total_points": 0,
            "squad_cost": 0,
            "unused_budget": budget,
            "squad_details": {},
        }


def calculate_free_hit_benefits_for_horizon(
    start_gw: int,
    planning_horizon: int,
    budget: float,
    predictions_df: pd.DataFrame,
    gw_data_df: pd.DataFrame,
    watchlist_players: List[int],
    forced_lineup_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_bench_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_squad_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_captain_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_vice_captain_players: Optional[List[Tuple[int, List[int]]]] = None,
    points_multiplier_override: Optional[List[Tuple[int, float]]] = None,
    non_playing_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_formation: Optional[Dict[str, int]] = None,
    blocked_gws: Optional[List[int]] = None,
) -> Dict[int, Dict]:
    """
    Pre-calculate Free Hit benefits for all unblocked GWs in the planning horizon.

    Returns:
        Dict mapping gameweek -> FH result dict.
    """
    logger.debug(
        "Pre-calculating Free Hit benefits for GW %d-%d",
        start_gw,
        start_gw + planning_horizon - 1,
    )

    blocked = set(blocked_gws or [])
    fh_benefits: Dict[int, Dict] = {}

    def _solve_gw(gw: int) -> Tuple[int, Dict]:
        try:
            fh_result = calculate_optimal_free_hit_squad(
                gw=gw,
                budget=budget,
                predictions_df=predictions_df,
                gw_data_df=gw_data_df,
                watchlist_players=watchlist_players,
                forced_lineup_players=forced_lineup_players,
                forced_bench_players=forced_bench_players,
                forced_squad_players=forced_squad_players,
                forced_captain_players=forced_captain_players,
                forced_vice_captain_players=forced_vice_captain_players,
                points_multiplier_override=points_multiplier_override,
                non_playing_players=non_playing_players,
                forced_formation=forced_formation if gw == start_gw else None,
            )
            if fh_result["total_points"] > 0:
                logger.debug(
                    "  GW %d: %.1f points (%.1fM squad)",
                    gw,
                    fh_result["total_points"],
                    fh_result["squad_cost"] / 10,
                )
            else:
                logger.warning("  GW %d: Failed to calculate Free Hit benefit", gw)
            return gw, fh_result
        except Exception as e:
            logger.exception("Error calculating Free Hit for GW %d: %s", gw, e)
            return gw, {
                "status": "Error",
                "squad": [],
                "lineup": [],
                "captain": None,
                "total_points": 0,
                "squad_cost": 0,
                "unused_budget": budget,
                "squad_details": {},
            }

    gws = [start_gw + i for i in range(planning_horizon) if (start_gw + i) not in blocked]
    if len(gws) <= 1:
        for gw in gws:
            _, res = _solve_gw(gw)
            fh_benefits[gw] = res
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(gws))) as pool:
            for gw, res in pool.map(_solve_gw, gws):
                fh_benefits[gw] = res

    logger.debug("Pre-calculated Free Hit benefits for %d gameweeks", len(fh_benefits))
    return fh_benefits
