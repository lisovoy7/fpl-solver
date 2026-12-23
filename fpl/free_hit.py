"""
Free Hit module: chip scenario generation and Free Hit squad calculator.

Merges chip scenario generation (FH, BB, TC) with the Free Hit squad MILP optimizer.
All data passed as parameters; no hardcoded file paths.
"""

import concurrent.futures
import logging
from typing import Any, Dict, List, Optional, Tuple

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
POSITION_BY_ELEMENT_TYPE = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
FH_FODDER_PENALTY = 0.5


def build_free_hit_bench_fodder_df(
    bootstrap: Optional[Dict],
    excluded_players: Optional[List[int]] = None,
    max_per_position: int = 12,
) -> pd.DataFrame:
    """
    Build a small fallback DataFrame of the cheapest available bench-fodder players
    per position (at most one per club per position) from `bootstrap`.

    Used only when the regular-starter candidate pool (`watchlist_players`) cannot
    form a feasible 15-man Free Hit squad (e.g. the user locked 11 expensive starters
    whose remaining budget only fits minimum-price £3.8m–£4.2m bench fodder).
    """
    cols = ["element", "name", "position", "player_team_id", "value", "predicted_points"]
    if not bootstrap:
        return pd.DataFrame(columns=cols)

    excluded = {int(p) for p in (excluded_players or [])}
    by_pos: Dict[str, List[Dict]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}

    for e in bootstrap.get("elements", []):
        if "id" not in e:
            continue
        pid = int(e["id"])
        if pid in excluded:
            continue
        if e.get("status") != "a":
            continue
        pos = POSITION_BY_ELEMENT_TYPE.get(e.get("element_type"))
        team = e.get("team")
        cost = e.get("now_cost")
        if pos is None or team is None or cost is None:
            continue
        name = f"{e.get('first_name', '')} {e.get('second_name', '')}".strip() or e.get("web_name", f"Player_{pid}")
        by_pos[pos].append(
            {
                "element": pid,
                "name": name,
                "position": pos,
                "player_team_id": int(team),
                "value": float(cost),
                "predicted_points": 0.0,
            }
        )

    rows: List[Dict] = []
    for pos in ["GK", "DEF", "MID", "FWD"]:
        seen_teams = set()
        for row in sorted(by_pos[pos], key=lambda r: (r["value"], r["element"])):
            if row["player_team_id"] in seen_teams:
                continue
            seen_teams.add(row["player_team_id"])
            rows.append(row)
            if len(seen_teams) >= max_per_position:
                break

    return pd.DataFrame(rows, columns=cols)


def needs_main_pool_bench_fodder(
    start_gw: int,
    planning_horizon: int,
    budget: float,
    watchlist_players: List[int],
    bootstrap: Optional[Dict],
    current_squad: Optional[List[int]] = None,
    selling_discounts: Optional[Dict[int, float]] = None,
    bank: Optional[float] = None,
    forced_lineup_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_bench_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_squad_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_captain_players: Optional[List[Tuple[int, List[int]]]] = None,
    forced_vice_captain_players: Optional[List[Tuple[int, List[int]]]] = None,
    force_free_hit_gw: Optional[int] = None,
) -> bool:
    """
    Check whether any non-Free-Hit gameweek in the horizon has forced picks whose
    minimum 15-man squad cost using only `watchlist_players` exceeds `budget`
    (or cannot fill 2 GK, 5 DEF, 5 MID, 3 FWD within 3 per club).

    Returns False whenever there are no forced picks or when regular starters in
    `watchlist_players` can already form a legal 15-man squad around the forced picks
    within `budget`.
    """
    if not bootstrap or not isinstance(bootstrap, dict):
        return False

    forced_by_gw: Dict[int, set] = {}
    for entries in (
        forced_lineup_players,
        forced_bench_players,
        forced_squad_players,
        forced_captain_players,
        forced_vice_captain_players,
    ):
        for pid, gws in (entries or []):
            for gw in (gws or []):
                if start_gw <= gw < start_gw + planning_horizon and gw != force_free_hit_gw:
                    forced_by_gw.setdefault(int(gw), set()).add(int(pid))

    if not forced_by_gw:
        return False

    owned_set = {int(p) for p in (current_squad or [])}
    discounts = selling_discounts or {}
    meta: Dict[int, Tuple[str, int, float]] = {}
    for el in bootstrap.get("elements", []):
        pid = el.get("id")
        pos = POSITION_BY_ELEMENT_TYPE.get(el.get("element_type"))
        team = el.get("team")
        cost = el.get("now_cost")
        if pid is None or pos is None or team is None or cost is None:
            continue
        pid_int = int(pid)
        eff_cost = (
            max(0.0, float(cost) - float(discounts.get(pid_int, 0.0)))
            if pid_int in owned_set
            else float(cost)
        )
        meta[pid_int] = (pos, int(team), eff_cost)

    watchlist_set = {int(p) for p in watchlist_players if int(p) in meta}
    effective_budget = (
        float(bank) + sum(meta[p][2] for p in owned_set if p in meta)
        if bank is not None and owned_set
        else float(budget)
    )

    for _gw, forced_set in sorted(forced_by_gw.items()):
        if not forced_set or len(forced_set) > TOTAL_SQUAD_SIZE:
            continue
        if any(pid not in meta for pid in forced_set):
            continue

        pos_counts = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
        club_counts: Dict[int, int] = {}
        forced_cost = 0.0
        invalid_shape = False
        for pid in forced_set:
            pos, team, eff_cost = meta[pid]
            pos_counts[pos] += 1
            club_counts[team] = club_counts.get(team, 0) + 1
            forced_cost += eff_cost
            if pos_counts[pos] > SQUAD_COMPOSITION[pos] or club_counts[team] > MAX_PLAYERS_PER_CLUB:
                invalid_shape = True
                break
        if invalid_shape:
            continue

        filler_cost = 0.0
        for pos in ("GK", "DEF", "MID", "FWD"):
            needed = SQUAD_COMPOSITION[pos] - pos_counts[pos]
            if needed <= 0:
                continue
            candidates = sorted(
                (
                    (meta[pid][2], meta[pid][1], pid)
                    for pid in watchlist_set
                    if pid not in forced_set and meta[pid][0] == pos
                ),
                key=lambda item: (item[0], item[2]),
            )
            picked = 0
            for cost_val, team_id, _pid in candidates:
                if picked >= needed:
                    break
                if club_counts.get(team_id, 0) >= MAX_PLAYERS_PER_CLUB:
                    continue
                filler_cost += cost_val
                club_counts[team_id] = club_counts.get(team_id, 0) + 1
                picked += 1
            if picked < needed:
                return True

        if forced_cost + filler_cost > effective_budget + 1e-6:
            return True

    return False


def _supplement_missing_players(
    gw_data: pd.DataFrame,
    target_ids: List[int],
    predictions_df: pd.DataFrame,
    gw_data_df: pd.DataFrame,
    gw_prices_df: pd.DataFrame,
    bench_fodder_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Ensure every player in `target_ids` who has metadata in `predictions_df`,
    `gw_data_df`, or `bench_fodder_df` is present in `gw_data` (with 0.0 points
    when absent from target-GW predictions, e.g. 0-minute or blank-GW players).
    """
    present = set(gw_data["element"].tolist()) if not gw_data.empty else set()
    missing = [int(pid) for pid in dict.fromkeys(target_ids) if int(pid) not in present]
    if not missing:
        return gw_data

    price_map = dict(zip(gw_prices_df["element"], gw_prices_df["value"]))
    meta_by_id: Dict[int, Dict] = {}

    if bench_fodder_df is not None and not bench_fodder_df.empty:
        for _, r in bench_fodder_df[bench_fodder_df["element"].isin(missing)].iterrows():
            pid = int(r["element"])
            meta_by_id[pid] = {
                "element": pid,
                "name": r["name"],
                "position": r["position"],
                "player_team_id": r["player_team_id"],
                "value": price_map.get(pid, r["value"]),
                "predicted_points": 0.0,
            }

    still_missing = [pid for pid in missing if pid not in meta_by_id]
    if still_missing and not predictions_df.empty:
        sub = predictions_df[predictions_df["element"].isin(still_missing)].drop_duplicates(
            subset=["element"], keep="last"
        )
        for _, r in sub.iterrows():
            pid = int(r["element"])
            val = price_map.get(pid)
            if val is not None and pd.notna(val):
                meta_by_id[pid] = {
                    "element": pid,
                    "name": r.get("name", f"Player_{pid}"),
                    "position": r.get("position"),
                    "player_team_id": r.get("player_team_id"),
                    "value": val,
                    "predicted_points": 0.0,
                }

    still_missing = [pid for pid in missing if pid not in meta_by_id]
    team_col = (
        "player_team_id"
        if "player_team_id" in gw_data_df.columns
        else ("team" if "team" in gw_data_df.columns else None)
    )
    if still_missing and "position" in gw_data_df.columns and team_col is not None:
        sub = gw_data_df[gw_data_df["element"].isin(still_missing)].drop_duplicates(
            subset=["element"], keep="last"
        )
        for _, r in sub.iterrows():
            pid = int(r["element"])
            val = price_map.get(pid, r.get("value"))
            if val is not None and pd.notna(val) and pd.notna(r.get("position")) and pd.notna(r.get(team_col)):
                meta_by_id[pid] = {
                    "element": pid,
                    "name": r.get("name", f"Player_{pid}"),
                    "position": r["position"],
                    "player_team_id": r[team_col],
                    "value": val,
                    "predicted_points": 0.0,
                }

    if not meta_by_id:
        return gw_data

    extra_df = pd.DataFrame([meta_by_id[pid] for pid in missing if pid in meta_by_id])
    return pd.concat([gw_data, extra_df], ignore_index=True)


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
    bench_fodder_df: Optional[pd.DataFrame] = None,
    selling_discounts: Optional[Dict[int, float]] = None,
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

    # Forced players for this GW — never filter by watchlist_players here, so a
    # forced player missing from the pool makes the solve honestly Infeasible
    # instead of being silently dropped.
    forced_players: List[int] = []
    if forced_lineup_players:
        for player_id, gw_list in forced_lineup_players:
            if gw in gw_list:
                forced_players.append(player_id)

    forced_bench_for_gw: List[int] = []
    if forced_bench_players:
        for player_id, gw_list in forced_bench_players:
            if gw in gw_list and player_id not in forced_players:
                forced_bench_for_gw.append(player_id)

    forced_squad_for_gw: List[int] = []
    if forced_squad_players:
        for player_id, gw_list in forced_squad_players:
            if gw in gw_list:
                forced_squad_for_gw.append(player_id)

    forced_captain_for_gw: Optional[int] = None
    if forced_captain_players:
        for player_id, gw_list in forced_captain_players:
            if gw in gw_list:
                forced_captain_for_gw = player_id
                break

    forced_vice_captain_for_gw: Optional[int] = None
    if forced_vice_captain_players:
        for player_id, gw_list in forced_vice_captain_players:
            if gw in gw_list and player_id != forced_captain_for_gw:
                forced_vice_captain_for_gw = player_id
                break

    all_forced_for_gw = list(
        dict.fromkeys(
            forced_players
            + forced_bench_for_gw
            + forced_squad_for_gw
            + ([forced_captain_for_gw] if forced_captain_for_gw is not None else [])
            + ([forced_vice_captain_for_gw] if forced_vice_captain_for_gw is not None else [])
        )
    )
    pass1_pool = set(watchlist_players) | set(all_forced_for_gw)

    # Filter predictions for target GW and watchlist/forced pool
    gw_predictions = predictions_df[
        (predictions_df["event"] == gw)
        & (predictions_df["element"].isin(pass1_pool))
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
    gw_data = gw_predictions.drop(columns=["value"], errors="ignore").merge(
        gw_prices_df, on="element", how="left"
    )
    gw_data = gw_data.groupby("element").agg(
        {
            "name": "first",
            "position": "first",
            "player_team_id": "first",
            "value": "first",
            "predicted_points": "sum",
        }
    ).reset_index()

    # Ensure any forced player (e.g. 0-minute bench keeper or blank-GW player)
    # is present in gw_data with 0.0 points if he has no prediction row for this GW.
    if all_forced_for_gw:
        gw_data = _supplement_missing_players(
            gw_data,
            all_forced_for_gw,
            predictions_df,
            gw_data_df,
            gw_prices_df,
            bench_fodder_df=bench_fodder_df,
        )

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
        selling_discounts=selling_discounts,
    )

    # Fallback: when the regular-starter pool cannot form a feasible 15-man squad
    # (e.g. 11 forced starters leave too little budget for 4 regular-starter bench
    # players), supplement the pool with cheap available bench fodder (forced to
    # the bench at 0 points, with a small penalty so the solver uses as few fodder
    # slots as possible and keeps real regular starters in the remaining bench slots).
    if solution["status"] != "Optimal" and bench_fodder_df is not None and not bench_fodder_df.empty:
        present_ids = set(gw_data["element"].tolist())
        extra_fodder_ids = [
            int(pid)
            for pid in bench_fodder_df["element"].tolist()
            if int(pid) not in present_ids
        ]
        if extra_fodder_ids:
            expanded_gw_data = _supplement_missing_players(
                gw_data,
                extra_fodder_ids,
                predictions_df,
                gw_data_df,
                gw_prices_df,
                bench_fodder_df=bench_fodder_df,
            )
            starter_forced_ids = set(forced_players)
            if forced_captain_for_gw is not None:
                starter_forced_ids.add(forced_captain_for_gw)
            if forced_vice_captain_for_gw is not None:
                starter_forced_ids.add(forced_vice_captain_for_gw)
            fodder_only = set(extra_fodder_ids) - starter_forced_ids
            fallback_solution = _solve_free_hit_milp(
                expanded_gw_data,
                budget,
                forced_players,
                gw,
                forced_bench_players=forced_bench_for_gw,
                forced_squad_players=forced_squad_for_gw,
                forced_captain=forced_captain_for_gw,
                forced_vice_captain=forced_vice_captain_for_gw,
                forced_formation=forced_formation,
                fodder_only_players=fodder_only,
                selling_discounts=selling_discounts,
            )
            if fallback_solution["status"] == "Optimal":
                logger.info(
                    "Free Hit GW %d solved via cheap bench-fodder fallback (%.1f points, %.1fM squad)",
                    gw,
                    fallback_solution["total_points"],
                    fallback_solution["squad_cost"] / 10,
                )
                solution = fallback_solution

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
    fodder_only_players: Optional[set] = None,
    selling_discounts: Optional[Dict[int, float]] = None,
) -> Dict:
    """Solve the Free Hit MILP: maximize lineup + captain + weighted bench cover."""
    players = gw_data["element"].tolist()
    player_set = set(players)

    required_forced = (
        list(forced_players or [])
        + list(forced_bench_players or [])
        + list(forced_squad_players or [])
        + ([forced_captain] if forced_captain is not None else [])
        + ([forced_vice_captain] if forced_vice_captain is not None else [])
    )
    if any(p not in player_set for p in required_forced):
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
    if fodder_only_players:
        obj_terms.extend(
            -(FH_FODDER_PENALTY + 0.001 * costs[p]) * x[p]
            for p in players
            if p in fodder_only_players
        )
    prob += pulp.lpSum(obj_terms)

    # Squad size and composition
    prob += pulp.lpSum([x[p] for p in players]) == TOTAL_SQUAD_SIZE
    for pos, count in SQUAD_COMPOSITION.items():
        pos_players = [p for p in players if positions[p] == pos]
        prob += pulp.lpSum([x[p] for p in pos_players]) == count

    # Budget
    # Budget includes the sale proceeds of all 15. Keeping one for the
    # Free Hit forgoes only those proceeds, not his full purchase price.
    discounts = selling_discounts or {}
    net_cost = {p: costs[p] - discounts.get(p, 0) for p in players}
    prob += pulp.lpSum(net_cost[p] * x[p] for p in players) <= budget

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

    # Fallback bench fodder may only occupy bench slots, never the starting XI
    if fodder_only_players:
        for p in fodder_only_players:
            if p in player_set and p not in starter_forced:
                prob += y[p] == 0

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
        squad_cost = sum(net_cost[p] for p in squad)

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
    bench_fodder_df: Optional[pd.DataFrame] = None,
    selling_discounts: Optional[Dict[int, float]] = None,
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
                bench_fodder_df=bench_fodder_df,
                selling_discounts=selling_discounts,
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


class FreeHitPlans:
    """Per-request Free Hit squads, repriced against each permanent plan."""

    def __init__(
        self, start_gw: int, planning_horizon: int, selling_discounts: Dict[int, float],
        blocked_gws: Optional[List[int]] = None,
        no_buy_players: Optional[List[int]] = None,
        **inputs: Any,
    ) -> None:
        self.start_gw = start_gw
        self.discounts = selling_discounts
        self.no_buy_set = {int(p) for p in (no_buy_players or [])}
        self.inputs = inputs
        self.initial = calculate_free_hit_benefits_for_horizon(
            start_gw, planning_horizon, blocked_gws=blocked_gws,
            selling_discounts=selling_discounts, **inputs,
        )
        # A recalculation is always in a later week, so the opening formation
        # pin no longer applies. `inputs` is local to this request.
        self.inputs.pop("forced_formation", None)
        self.cache: Dict[Tuple[int, frozenset[int], frozenset[int]], Dict] = {}

    def for_solution(self, solution: dict, gws: List[int]) -> Optional[Dict[int, Dict]]:
        """Only re-solve when lost discounts or sold no-buy players invalidate the precomputed FH squad.

        Losing a discount can only shrink the feasible set. If the original
        winner still fits and respects no-buy rules it remains optimal, even when
        its spare cash changes.
        """
        result = {}
        for gw in gws:
            plan = self.initial.get(gw)
            if not plan or plan["status"] != "Optimal":
                return None
            retained = set(self.discounts)
            for t in range(1, gw - self.start_gw + 1):
                retained.intersection_update(solution["squads"][t])
            sold_no_buy: set[int] = set()
            if self.no_buy_set and gw > self.start_gw:
                entering_squad = set(solution["squads"][gw - self.start_gw])
                sold_no_buy = self.no_buy_set - entering_squad
            needs_no_buy_resolve = bool(sold_no_buy and any(p in sold_no_buy for p in plan["squad"]))
            lost = sum(self.discounts.get(p, 0) for p in plan["squad"] if p not in retained)
            if needs_no_buy_resolve or lost > plan["unused_budget"]:
                key = (gw, frozenset(retained), frozenset(sold_no_buy))
                if key not in self.cache:
                    fh_inputs = dict(self.inputs)
                    if sold_no_buy:
                        fh_inputs["watchlist_players"] = [
                            p for p in fh_inputs["watchlist_players"] if p not in sold_no_buy
                        ]
                        fodder = fh_inputs.get("bench_fodder_df")
                        if fodder is not None and not fodder.empty:
                            fh_inputs["bench_fodder_df"] = fodder[~fodder["element"].isin(sold_no_buy)]
                    self.cache[key] = calculate_optimal_free_hit_squad(
                        gw=gw, selling_discounts={p: self.discounts[p] for p in retained},
                        **fh_inputs,
                    )
                plan = self.cache[key]
                if plan["status"] != "Optimal":
                    return None
            elif lost:
                plan = {**plan, "squad_cost": plan["squad_cost"] + lost,
                        "unused_budget": plan["unused_budget"] - lost}
            result[gw] = plan
        return result
