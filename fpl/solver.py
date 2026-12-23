"""
MILP holistic solver for FPL season optimization.

This module solves the complete FPL problem including:
- Squad management and transfers over the planning horizon
- Lineup selection (11 starters, 4 bench - no ordering)
- Captain selection with bonus points
- Chip usage optimization (Wildcard, Bench Boost, Triple Captain)
- Budget and squad composition constraints

The solver maximizes total expected points over the planning horizon while
respecting all FPL rules and constraints.

Predictions and player data are passed as DataFrames - no hardcoded file paths.
"""

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pulp

logger = logging.getLogger(__name__)


# Solvers return integer variables to within a tolerance, not exactly. CBC happens to
# round them to 0/1 before PuLP sees them; HiGHS hands back 0.9999999, which an
# `== 1` test reads as "not in the squad" and an int() truncates to one transfer too
# few. Every read of an integer variable goes through these two.
def _on(var) -> bool:
    return var.varValue is not None and var.varValue > 0.5


def _count(var) -> int:
    return int(round(var.varValue or 0))

# FPL Rules Constants
SQUAD_COMPOSITION = {'GK': 2, 'DEF': 5, 'MID': 5, 'FWD': 3}
LINEUP_CONSTRAINTS = {'GK': (1, 1), 'DEF': (3, 5), 'MID': (2, 5), 'FWD': (1, 3)}
TOTAL_SQUAD_SIZE = 15
TOTAL_LINEUP_SIZE = 11
MAX_PLAYERS_PER_CLUB = 3
MAX_FREE_TRANSFERS = 5
# What FPL actually bills for a transfer beyond the free ones. Reporting only -
# every points total that reaches a user is charged at this, never at the planning
# figure below.
FPL_TRANSFER_COST = -4.0
# What the *model* is charged when it decides to make one. Far above the real -4 on
# purpose: at the true price the optimizer buys tiny predicted edges with hits, and
# those edges are inside the noise of a per-appearance prediction. -6 was the first
# step (league 237688: the gameweek's hits fell from -44 to -16 across the five teams
# that took any, costing 0.3-1.6 points each over 16 gameweeks); -100 is the product
# decision that followed - a hit is never worth taking, so no plan ever proposes one.
# Note this only ever applied to *paid* transfers. A free transfer still costs the
# model nothing after the first gameweek, so the one-move-a-week churn is untouched
# by this number and needs its own fix. Override for experiments.
TRANSFER_PENALTY_POINTS = float(os.environ.get("FPL_TRANSFER_PENALTY", -100))
FREE_HIT_TRANSFER_PENALTY = -1000
# Artificial objective penalty per starter whose predicted points in that gameweek are
# at or below `hit_xp_threshold` (default 2.0). At 1.5x TRANSFER_PENALTY_POINTS (-150
# vs -100), fielding a non-playing / <=2.0 xP starter is worse than taking 1 hit (-100)
# to replace him, but better than taking 2 hits (-200) for a single missing starter,
# while benching him costs 0. Stripped from `objective_value` in extract_solution().
LOW_XP_STARTER_PENALTY = float(os.environ.get("FPL_LOW_XP_STARTER_PENALTY", -150))
DEFAULT_HIT_XP_THRESHOLD = float(os.environ.get("FPL_HIT_XP_THRESHOLD", 2.0))
DEFAULT_ROUND_TRIP_PENALTY = float(os.environ.get("FPL_ROUND_TRIP_PENALTY", -2.5))
DEFAULT_WASTED_5FT_PENALTY = float(os.environ.get("FPL_WASTED_5FT_PENALTY", -3.0))
FREE_TRANSFER_BANKING_TIEBREAKER = 0.001
# When user-forced starters leave too little budget for 4 regular-starter bench slots,
# cheap 0-minute bench fodder is injected as `fodder_only_players`. Each fodder slot is
# penalised by `MAIN_FODDER_PENALTY` per GW (stripped from reported points in
# `extract_solution`), and regular bench players receive a tiny `+0.01 * xP` tiebreaker
# so the solver uses the minimum number of fodder slots needed and fills all remaining
# bench slots with real playing starters.
MAIN_FODDER_PENALTY = 1.5
MAIN_BENCH_XP_TIEBREAKER = 0.01
CHIP_WINDOWS = {'first_half': (1, 19), 'second_half': (20, 38)}


class FPLSolver:
    """
    FPL optimization solver using Mixed Integer Linear Programming.

    Solves the complete FPL problem including transfers, lineups, captaincy,
    and chip usage over a specified planning horizon. All data is passed
    as DataFrames - no file paths or season strings.
    """

    def __init__(
        self,
        planning_horizon: int,
        budget: float,
        start_gw: int,
        solver_name: str = 'CBC',
        points_multiplier_override: Optional[List[tuple]] = None,
        forced_lineup_players: Optional[List[tuple]] = None,
        forced_bench_players: Optional[List[tuple]] = None,
        forced_squad_players: Optional[List[tuple]] = None,
        forced_captain_players: Optional[List[tuple]] = None,
        forced_vice_captain_players: Optional[List[tuple]] = None,
        non_playing_players: Optional[List[tuple]] = None,
        banned_players: Optional[List[int]] = None,
        banned_squad_players: Optional[List[tuple]] = None,
        no_buy_players: Optional[List[int]] = None,
        free_hit_gws: Optional[List[int]] = None,
        first_gw_transfer_penalty: Optional[float] = None,
        future_gw_transfer_penalty: Optional[float] = None,
        round_trip_penalty: Optional[float] = None,
        wasted_5ft_penalty: Optional[float] = None,
        hit_xp_threshold: Optional[float] = None,
        sub_probability: float = 0.0,
        bench_boost_gw: int = -1,
        triple_captain_gw: int = -1,
        force_wildcard_gw: Optional[int] = None,
        bank: Optional[float] = None,
        selling_discounts: Optional[Dict[int, int]] = None,
        player_clubs: Optional[Dict[int, int]] = None,
        club_gameweeks: Optional[Dict[int, set]] = None,
        no_transfer_gws: Optional[List[int]] = None,
        rolled_transfers: Optional[List[tuple]] = None,
        wildcard_rate: float = 0.0,
        forced_formation: Optional[Dict[str, int]] = None,
        no_wildcard_gws: Optional[List[int]] = None,
        no_bench_boost_gws: Optional[List[int]] = None,
        solver_threads: Optional[int] = None,
        fodder_only_players: Optional[List[int]] = None,
        min_transfers_gw1: int = 0,
    ):
        """
        Initialize the FPL solver.

        Args:
            planning_horizon: Number of gameweeks to optimize.
            budget: Total budget in units (100 = 10.0M).
            start_gw: Starting gameweek for optimization.
            solver_name: MILP solver to use ('CBC', 'HIGHS', 'GUROBI').
            points_multiplier_override: List of (player_id, multiplier) tuples.
            forced_lineup_players: List of (player_id, [gw_list]) for forced starters.
            forced_bench_players: List of (player_id, [gw_list]) for players forced onto the bench (in 15-man squad, not in starting XI).
            forced_squad_players: List of (player_id, [gw_list]) for players forced into the 15-man squad (solver decides start vs bench).
            forced_captain_players: List of (player_id, [gw_list]) for forced captains (must start and wear the armband).
            forced_vice_captain_players: List of (player_id, [gw_list]) for forced vice-captains (must start and not be captain).
            non_playing_players: List of (player_id, [gw_list]) for 0-point overrides.
            banned_players: Player IDs the plan must not own. A banned player the
                manager already holds is sold at the first gameweek transfers are
                possible, rather than being dropped from the model — removing an
                owned player from the pool leaves the squad-size constraint stuck
                at 14 of 15 and the whole model infeasible, which is exactly the
                failure this parameter exists to avoid.
            free_hit_gws: Gameweeks where Free Hit is used.
            first_gw_transfer_penalty: Penalty for transfers in first GW.
            sub_probability: Probability lineup players won't play (bench valuation).
            bench_boost_gw: Gameweek for Bench Boost chip (-1 = disabled).
            triple_captain_gw: Gameweek for Triple Captain chip (-1 = disabled).
            force_wildcard_gw: Force wildcard on this GW (None = let solver decide).
            bank: Cash in hand in units (5 = 0.5M). None = derive it from `budget` minus
                what the initial squad is worth at its own sale prices.
            selling_discounts: {player_id: units} the manager loses by selling a player
                they already own, i.e. market price minus FPL selling price. Only players
                in the initial squad can have one; everyone else sells for what they cost.
            player_clubs: {player_id: club_id} for every player in the game.
            club_gameweeks: {club_id: set of gameweeks that club has a fixture in}.
                Together these two are how a blank gameweek is detected — see
                _add_bgw_constraints. Omit both and it falls back to the old test.
            no_transfer_gws: Actual gameweeks in which the plan makes no regular
                transfer, so the free transfer rolls over — "roll in GW7 and GW9".
                A wildcard played in such a gameweek is still allowed (its moves
                are not transfers in the FPL sense), and a Free Hit week is already
                frozen. See _add_no_transfer_constraints.
            no_wildcard_gws: Actual gameweeks in which Wildcard must NOT be played,
                while still allowing it in other gameweeks of the horizon.
            no_bench_boost_gws: Actual gameweeks in which Bench Boost must NOT be
                played, while still allowing it in other gameweeks of the horizon.
        """
        self.T = planning_horizon
        self.budget = budget
        self.start_gw = start_gw
        self.solver_name = solver_name
        self.points_multiplier_override = points_multiplier_override or []
        self.forced_lineup_players = forced_lineup_players or []
        self.forced_bench_players = forced_bench_players or []
        self.forced_squad_players = forced_squad_players or []
        self.forced_captain_players = forced_captain_players or []
        self.forced_vice_captain_players = forced_vice_captain_players or []
        self.non_playing_players = non_playing_players or []
        self.banned_players = banned_players or []
        self.banned_squad_players = banned_squad_players or []
        self.no_buy_players = no_buy_players or []
        self.free_hit_gws = free_hit_gws or []
        self.first_gw_transfer_penalty = first_gw_transfer_penalty if first_gw_transfer_penalty is not None else -1
        self.future_gw_transfer_penalty = (
            float(future_gw_transfer_penalty)
            if future_gw_transfer_penalty is not None
            else 0.0
        )
        self.round_trip_penalty = (
            float(round_trip_penalty)
            if round_trip_penalty is not None
            else DEFAULT_ROUND_TRIP_PENALTY
        )
        self.wasted_5ft_penalty = (
            float(wasted_5ft_penalty)
            if wasted_5ft_penalty is not None
            else DEFAULT_WASTED_5FT_PENALTY
        )
        self.hit_xp_threshold = (
            float(hit_xp_threshold)
            if hit_xp_threshold is not None
            else DEFAULT_HIT_XP_THRESHOLD
        )
        self.sub_probability = sub_probability
        self.bench_boost_gw = bench_boost_gw
        self.triple_captain_gw = triple_captain_gw
        self.force_wildcard_gw = force_wildcard_gw
        self.bank = bank
        self.selling_discounts = selling_discounts or {}
        self.player_clubs = player_clubs or {}
        self.club_gameweeks = club_gameweeks
        self.no_transfer_gws = list(no_transfer_gws or [])
        self.no_wildcard_gws = list(no_wildcard_gws or [])
        self.no_bench_boost_gws = list(no_bench_boost_gws or [])
        if isinstance(rolled_transfers, dict):
            self.rolled_transfers = {int(gw): int(c) for gw, c in rolled_transfers.items()}
        else:
            self.rolled_transfers = {}
            for gw, c in (rolled_transfers or []):
                self.rolled_transfers[int(gw)] = max(self.rolled_transfers.get(int(gw), 0), int(c))
        self.wildcard_rate = wildcard_rate
        self.solver_threads = solver_threads
        self.fodder_only_players = {int(p) for p in (fodder_only_players or [])}
        self.min_transfers_gw1 = int(min_transfers_gw1 or 0)
        # Exact starter count(s) for the opening gameweek (t == 1) only, keyed by
        # position ("DEF" / "MID" / "FWD"). Unspecified positions keep standard FPL limits.
        self.forced_formation: Dict[str, int] = {
            pos: int(cnt)
            for pos, cnt in (forced_formation or {}).items()
            if pos in ("DEF", "MID", "FWD") and cnt is not None
        }
        self._club_cache = None
        self._low_xp_starter_pairs = []
        self._wc_hit_offsets = {}
        self._fodder_penalty_terms = []
        self._fodder_bench_tiebreaker_terms = []

        self.players = None
        self.predictions = None
        self.initial_squad = None
        self.initial_transfers = 1
        self.prob = None
        self.variables = {}
        self.proven_optimal = False

        logger.debug("Initialized FPL solver with %d GW horizon", planning_horizon)

    def load_predictions(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load player predictions for the planning horizon.

        Args:
            predictions_df: DataFrame with columns element, event, predicted_points,
                and optionally name, position. Multiple rows per (element, event)
                are summed.

        Returns:
            DataFrame with aggregated predictions.
        """
        logger.debug("Loading predictions from DataFrame")

        predictions = predictions_df.copy()
        end_gw = self.start_gw + self.T - 1
        predictions = predictions[
            (predictions['event'] >= self.start_gw) & (predictions['event'] <= end_gw)
        ].copy()

        agg_dict = {'predicted_points': 'sum'}
        if 'name' in predictions.columns:
            agg_dict['name'] = 'first'
        if 'position' in predictions.columns:
            agg_dict['position'] = 'first'

        self.predictions = predictions.groupby(['element', 'event']).agg(agg_dict).reset_index()

        self._apply_points_multiplier_override()
        self._apply_non_playing_points_override()
        self._apply_free_hit_points_override()

        logger.debug("Loaded predictions for %d players", self.predictions['element'].nunique())
        logger.debug("Gameweeks: %s", sorted(self.predictions['event'].unique()))

        return self.predictions

    def _apply_points_multiplier_override(self) -> None:
        """Apply points multiplier overrides to predicted points."""
        if not self.points_multiplier_override:
            return

        logger.debug("Applying points multiplier overrides")

        for player_id, multiplier in self.points_multiplier_override:
            player_mask = self.predictions['element'] == player_id
            affected_rows = self.predictions[player_mask]

            if len(affected_rows) > 0:
                original_total = self.predictions.loc[player_mask, 'predicted_points'].sum()
                self.predictions.loc[player_mask, 'predicted_points'] *= multiplier
                new_total = self.predictions.loc[player_mask, 'predicted_points'].sum()
                player_name = affected_rows.iloc[0].get('name', player_id)
                logger.debug(
                    "  Player %d (%s): %.1fx multiplier applied, total %.1f -> %.1f",
                    player_id, player_name, multiplier, original_total, new_total,
                )
            else:
                logger.warning("  Player %d: No predictions found", player_id)

    def _apply_non_playing_points_override(self) -> None:
        """Override predicted points to 0 for non-playing players in their listed GWs.

        Applied to `self.predictions` (and again to `self.expected_points` in
        `create_objective`) rather than only inside the MILP objective loop, because
        downstream consumers read both: `_squad_points` feeds `self.expected_points`
        into the post-hoc Bench Boost / Triple Captain placement (`find_best_bench_boost_gw`,
        `find_best_triple_captain_gw`), and `_format_solution` reads `self.predictions`
        on a rebuilt solver that never calls `create_objective`. Zeroing only the MILP
        variable weight left injured bench players with their healthy projections in
        `squad_points`, causing post-hoc Bench Boost to pick the exact gameweek two
        starters were benched for injury (prod job f11b2d81, GW11).
        """
        if not self.non_playing_players:
            return

        logger.debug("Applying non-playing points override (set to 0)")

        for player_id, gw_list in self.non_playing_players:
            if not gw_list:
                continue
            mask = (
                (self.predictions['element'] == player_id)
                & (self.predictions['event'].isin(gw_list))
            )
            if mask.any():
                self.predictions.loc[mask, 'predicted_points'] = 0.0

    def _apply_free_hit_points_override(self) -> None:
        """Override all player points to 0 for Free Hit gameweeks."""
        if not self.free_hit_gws:
            return

        logger.debug("Applying Free Hit points override (set to 0) for GWs: %s", self.free_hit_gws)

        for fh_gw in self.free_hit_gws:
            gw_mask = self.predictions['event'] == fh_gw
            affected_rows = self.predictions[gw_mask]

            if len(affected_rows) > 0:
                original_total = self.predictions.loc[gw_mask, 'predicted_points'].sum()
                self.predictions.loc[gw_mask, 'predicted_points'] = 0
                logger.debug("  GW %d: %d players set to 0 points (was %.1f total)", fh_gw, len(affected_rows), original_total)
            else:
                logger.warning("  GW %d: No predictions found for Free Hit override", fh_gw)

    def load_player_data(
        self,
        gw_data: pd.DataFrame,
        normalized_data: pd.DataFrame,
        player_subset: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        """
        Build player metadata from gw_data and normalized_data.

        Args:
            gw_data: DataFrame with element, GW, name, position, value.
            normalized_data: DataFrame with element, GW, player_team_id.
            player_subset: Optional list of player IDs to include.

        Returns:
            DataFrame with element, name, position, value, team.
        """
        logger.debug("Loading player metadata from DataFrames")

        gw_col = next((c for c in ['GW', 'event', 'round'] if c in gw_data.columns), None)
        if gw_col is None:
            raise ValueError("gw_data must have 'GW', 'event', or 'round' column for ordering")
        latest_values = gw_data.sort_values(['element', gw_col]).groupby('element').last().reset_index()

        norm_gw_col = next((c for c in ['GW', 'event', 'round'] if c in normalized_data.columns), None)
        if norm_gw_col is None:
            raise ValueError("normalized_data must have 'GW', 'event', or 'round' column for ordering")
        latest_teams = (
            normalized_data.sort_values(['element', norm_gw_col])
            .groupby('element')
            .last()
            .reset_index()
        )

        required_cols = ['element', 'position', 'value']
        name_col = 'name' if 'name' in latest_values.columns else None
        if name_col is None and 'first_name' in latest_values.columns and 'second_name' in latest_values.columns:
            latest_values = latest_values.copy()
            latest_values['name'] = latest_values['first_name'] + ' ' + latest_values['second_name']
            name_col = 'name'
        elif name_col is None:
            latest_values = latest_values.copy()
            latest_values['name'] = latest_values['element'].astype(str)
            name_col = 'name'

        player_data = latest_values[['element', name_col, 'position', 'value']].merge(
            latest_teams[['element', 'player_team_id']],
            on='element',
            how='left',
        )
        if name_col != 'name':
            player_data = player_data.rename(columns={name_col: 'name'})

        # A player can be in gw_data and absent from predictions — a squad member with
        # no history, synthesized by proxy_predict.ensure_players_present. The left
        # merge above leaves his club NaN, and self.players['team'] IS the club map
        # behind the max-3-per-club constraint, so he would quietly escape it. gw_data
        # carries the club for exactly these rows; prefer it over nothing.
        if 'team' in latest_values.columns:
            fallback_clubs = dict(zip(latest_values['element'], latest_values['team']))
            player_data['player_team_id'] = player_data['player_team_id'].fillna(
                player_data['element'].map(fallback_clubs)
            )
        if self.player_clubs:
            player_data['player_team_id'] = player_data['player_team_id'].fillna(
                player_data['element'].map(self.player_clubs)
            )

        self.players = player_data.rename(columns={'player_team_id': 'team'})

        if player_subset is not None:
            self.players = self.players[self.players['element'].isin(player_subset)].copy()
            logger.debug("Filtered to %d players from subset", len(self.players))

        logger.debug("Loaded data for %d players", len(self.players))
        return self.players

    def set_initial_squad(self, squad_player_ids: List[int], available_transfers: int = 1) -> None:
        """
        Set the initial squad composition.

        Args:
            squad_player_ids: List of 15 player IDs in current squad.
            available_transfers: Number of free transfers available at start.
        """
        if len(squad_player_ids) != TOTAL_SQUAD_SIZE:
            raise ValueError(f"Initial squad must have exactly {TOTAL_SQUAD_SIZE} players")

        self.initial_squad = squad_player_ids
        self.initial_transfers = available_transfers

        # Verify all squad members are in the player pool
        if self.players is not None:
            pool_ids = set(self.players['element'].tolist())
            missing = [p for p in squad_player_ids if p not in pool_ids]
            if missing:
                logger.warning(
                    "%d initial squad players missing from player pool: %s — the "
                    "squad-size constraint cannot be met without them, so every "
                    "scenario will be INFEASIBLE. A missing player has no x "
                    "variable to sell: the model opens on 14 owned players and "
                    "can never reach 15.",
                    len(missing), missing,
                )

        logger.debug("Set initial squad with %d players", len(squad_player_ids))
        logger.debug("Available transfers: %d", available_transfers)

    def set_chip_state(
        self,
        wildcard_first_half: int = 0,
        wildcard_second_half: int = 0,
        bench_boost_first_half: int = 1,
        bench_boost_second_half: int = 1,
    ) -> None:
        """
        Set the current state of chip usage by half-season.

        Args:
            wildcard_first_half: Wildcards used in first half (GW 1-19).
            wildcard_second_half: Wildcards used in second half (GW 20-38).
            bench_boost_first_half: Bench Boosts used in first half (GW 1-19).
                Defaults to 1 (unavailable) for backward compatibility unless
                explicitly enabled by the caller or pinned via `bench_boost_gw`.
            bench_boost_second_half: Bench Boosts used in second half (GW 20-38).
                Defaults to 1 (unavailable) unless explicitly enabled.
        """
        self.chips_used = {
            'wildcard_first_half': wildcard_first_half,
            'wildcard_second_half': wildcard_second_half,
            'bench_boost_first_half': bench_boost_first_half,
            'bench_boost_second_half': bench_boost_second_half,
        }

        logger.debug(
            "Chip state set: first half wildcards %d/1, second half %d/1, "
            "first half BB %d/1, second half BB %d/1",
            wildcard_first_half, wildcard_second_half,
            bench_boost_first_half, bench_boost_second_half,
        )

    def create_decision_variables(self) -> None:
        """Create all MILP decision variables."""
        logger.debug("Creating MILP decision variables")

        players = self.players['element'].tolist()
        gameweeks = list(range(1, self.T + 1))

        variables = {}
        variables['x'] = pulp.LpVariable.dicts(
            "own",
            [(p, t) for p in players for t in gameweeks],
            cat='Binary',
        )
        variables['y'] = pulp.LpVariable.dicts(
            "start",
            [(p, t) for p in players for t in gameweeks],
            cat='Binary',
        )
        variables['c'] = pulp.LpVariable.dicts(
            "captain",
            [(p, t) for p in players for t in gameweeks],
            cat='Binary',
        )
        variables['penalty_transfers'] = pulp.LpVariable.dicts(
            "penalty_transfers",
            gameweeks,
            lowBound=0,
            cat='Integer',
        )
        variables['first_gw_penalty_transfers'] = pulp.LpVariable.dicts(
            "first_gw_penalty_transfers",
            gameweeks,
            lowBound=0,
            cat='Integer',
        )
        variables['s'] = pulp.LpVariable.dicts(
            "transfer_in",
            [(p, t) for p in players for t in gameweeks],
            cat='Binary',
        )
        variables['r'] = pulp.LpVariable.dicts(
            "transfer_out",
            [(p, t) for p in players for t in gameweeks],
            cat='Binary',
        )
        variables['u'] = pulp.LpVariable.dicts(
            "transfers_used",
            gameweeks,
            lowBound=0,
            cat='Integer',
        )
        variables['A'] = pulp.LpVariable.dicts(
            "transfers_available",
            gameweeks,
            lowBound=0,
            upBound=MAX_FREE_TRANSFERS,
            cat='Integer',
        )
        variables['wildcard'] = pulp.LpVariable.dicts("wildcard", gameweeks, cat='Binary')
        variables['bench_boost'] = pulp.LpVariable.dicts("bench_boost", gameweeks, cat='Binary')
        # Upper-bounded at creation so even a partial model that calls create_objective
        # without add_chip_constraints (e.g. unit tests) is never unbounded.
        variables['bench_boost_points'] = pulp.LpVariable.dicts(
            "bench_boost_points",
            gameweeks,
            lowBound=0,
            upBound=200,
            cat='Continuous',
        )
        # Cash in hand at the end of each gameweek. Continuous and floored at zero, which
        # is the whole budget rule: every purchase has to be funded out of the bank plus
        # what that gameweek's sales raised. Continuous rather than integer on purpose —
        # prices are already whole tenths, so the arithmetic lands on integers anyway and
        # declaring them integer would only give CBC more to branch on.
        variables['bank'] = pulp.LpVariable.dicts(
            "bank",
            gameweeks,
            lowBound=0,
            cat='Continuous',
        )
        if self.round_trip_penalty != 0.0:
            variables['round_trip_excess'] = pulp.LpVariable.dicts(
                "round_trip_excess",
                players,
                lowBound=0,
                upBound=self.T,
                cat='Continuous',
            )
        if self.wasted_5ft_penalty != 0.0:
            variables['wasted_5th_ft'] = pulp.LpVariable.dicts(
                "wasted_5th_ft",
                gameweeks,
                lowBound=0,
                upBound=MAX_FREE_TRANSFERS,
                cat='Continuous',
            )

        self.variables = variables
        logger.debug("Created all decision variables")

    def _forced_starter_ids_for_gw(self, actual_gw: int) -> set:
        forced = set()
        for entries in (
            self.forced_lineup_players,
            self.forced_captain_players,
            self.forced_vice_captain_players,
        ):
            for pid, gws in (entries or []):
                if actual_gw in (gws or []):
                    forced.add(pid)
        return forced

    def _forced_bench_ids_for_gw(self, actual_gw: int) -> set:
        forced = set()
        for pid, gws in (self.forced_bench_players or []):
            if actual_gw in (gws or []):
                forced.add(pid)
        return forced

    def _forced_squad_ids_for_gw(self, actual_gw: int) -> set:
        forced = set()
        for pid, gws in (self.forced_squad_players or []):
            if actual_gw in (gws or []):
                forced.add(pid)
        return forced

    def _banned_squad_ids_for_gw(self, actual_gw: int) -> set:
        banned = set()
        for pid, gws in (self.banned_squad_players or []):
            if actual_gw in (gws or []):
                banned.add(pid)
        return banned

    def _effective_xp(self, p: int, actual_gw: int) -> float:
        if any(p == pid and actual_gw in gws for pid, gws in self.non_playing_players):
            return 0.0
        return float((self.expected_points or {}).get((p, actual_gw), 0.0))

    def _gw1_wildcard_offset(self) -> float:
        """
        Artificial penalty offset applied to wildcard[1] so that an emergency hit in
        GW1 (charged TRANSFER_PENALTY_POINTS = -100 in the MILP instead of the real
        FPL_TRANSFER_COST = -4) does not trick the solver into playing an early
        Wildcard just to erase the -96 artificial part of the hit penalty.
        """
        if (
            self.players is None
            or 'position' not in self.players.columns
            or not self.initial_squad
            or len(self.initial_squad) < TOTAL_LINEUP_SIZE
            or self.start_gw in self.free_hit_gws
            or self.force_wildcard_gw == self.start_gw
            or self.hit_xp_threshold is None
        ):
            return 0.0

        actual_gw = self.start_gw
        pos_map = dict(zip(self.players['element'], self.players['position']))
        banned_set = set(self.banned_players or [])
        forced_starters = self._forced_starter_ids_for_gw(actual_gw)
        forced_bench = self._forced_bench_ids_for_gw(actual_gw)

        valid_by_pos = {'GK': 0, 'DEF': 0, 'MID': 0, 'FWD': 0}
        for p in self.initial_squad:
            if p in banned_set or p in forced_bench:
                continue
            pos = pos_map.get(p)
            if pos not in valid_by_pos:
                continue
            if (p, actual_gw) not in (self.expected_points or {}):
                if self.club_gameweeks is None:
                    continue
                club = self._club_of(p)
                if club is not None and actual_gw not in self.club_gameweeks.get(club, set()):
                    continue
            if p in forced_starters or self._effective_xp(p, actual_gw) > self.hit_xp_threshold:
                valid_by_pos[pos] += 1

        gw1_limits = self._gw1_lineup_limits()
        g = min(gw1_limits['GK'][1], valid_by_pos['GK'])
        d = min(gw1_limits['DEF'][1], valid_by_pos['DEF'])
        m = min(gw1_limits['MID'][1], valid_by_pos['MID'])
        f = min(gw1_limits['FWD'][1], valid_by_pos['FWD'])

        pos_shortage = (
            max(0, gw1_limits['GK'][0] - g)
            + max(0, gw1_limits['DEF'][0] - d)
            + max(0, gw1_limits['MID'][0] - m)
            + max(0, gw1_limits['FWD'][0] - f)
        )
        g_after = max(gw1_limits['GK'][0], g)
        d_after = max(gw1_limits['DEF'][0], d)
        m_after = max(gw1_limits['MID'][0], m)
        f_after = max(gw1_limits['FWD'][0], f)
        total_shortage = pos_shortage + max(
            0, TOTAL_LINEUP_SIZE - (g_after + d_after + m_after + f_after)
        )

        banned_owned = sum(1 for p in self.initial_squad if p in banned_set)
        owned_set = set(self.initial_squad)
        forced_all_gw1 = set(forced_starters) | set(forced_bench)
        for pid, gws in (self.forced_squad_players or []):
            if actual_gw in (gws or []):
                forced_all_gw1.add(pid)
        unowned_forced = sum(1 for p in forced_all_gw1 if p not in owned_set)

        min_transfers = max(total_shortage, banned_owned, unowned_forced)

        if actual_gw in self.no_transfer_gws:
            return LOW_XP_STARTER_PENALTY * total_shortage
        if actual_gw in self.rolled_transfers:
            allowed_ft = max(0, self.initial_transfers - self.rolled_transfers[actual_gw])
            unfixable = max(0, total_shortage - allowed_ft)
            return LOW_XP_STARTER_PENALTY * unfixable

        emergency_hits = max(0, min_transfers - self.initial_transfers)
        if emergency_hits <= 0:
            return 0.0
        return (
            (TRANSFER_PENALTY_POINTS - FPL_TRANSFER_COST) * emergency_hits
            + float(self.first_gw_transfer_penalty or 0.0) * min_transfers
        )

    def create_objective(self) -> None:
        """Create the objective function to maximize total expected points."""
        logger.debug("Creating objective function")

        if self.predictions is None:
            raise ValueError("Predictions must be loaded before creating objective")

        self.expected_points = {}
        for _, row in self.predictions.iterrows():
            key = (row['element'], row['event'])
            if key in self.expected_points:
                self.expected_points[key] += row['predicted_points']
            else:
                self.expected_points[key] = row['predicted_points']

        for player_id, gw_list in self.non_playing_players:
            for gw in gw_list:
                if (player_id, gw) in self.expected_points:
                    self.expected_points[(player_id, gw)] = 0.0

        expected_points = self.expected_points
        self._low_xp_starter_pairs = []
        self._wc_hit_offsets = {}
        self._fodder_penalty_terms = []
        self._fodder_bench_tiebreaker_terms = []
        self._round_trip_penalty_active = False
        self._wasted_5ft_penalty_active = False
        objective_terms = []
        players = self.players['element'].tolist()
        gameweeks = list(range(1, self.T + 1))
        value_map = (
            dict(zip(self.players['element'], self.players['value']))
            if self.fodder_only_players
            else {}
        )

        lineup_weight = 1.0 - self.sub_probability
        bench_weight = (11.0 * self.sub_probability) / 4.0
        lineup_complement = self.sub_probability
        bench_complement = 1.0 - bench_weight

        if self.sub_probability > 0:
            logger.debug(
                "Bench valuation enabled: sub_probability=%.2f, lineup weight=%.2f, bench weight=%.2f",
                self.sub_probability, lineup_weight, bench_weight,
            )

        if self.bench_boost_gw > 0:
            logger.debug("Bench Boost forced for GW %d", self.bench_boost_gw)

        if self.triple_captain_gw > 0:
            logger.debug("Triple Captain enabled for GW %d", self.triple_captain_gw)

        for t in gameweeks:
            actual_gw = self.start_gw + t - 1
            is_triple_captain_gw = actual_gw == self.triple_captain_gw
            is_fh_gw = actual_gw in self.free_hit_gws
            forced_starters = self._forced_starter_ids_for_gw(actual_gw)

            for p in players:
                eff_pt = self._effective_xp(p, actual_gw)
                if (
                    not is_fh_gw
                    and self.hit_xp_threshold is not None
                    and eff_pt <= self.hit_xp_threshold
                    and p not in forced_starters
                ):
                    objective_terms.append(LOW_XP_STARTER_PENALTY * self.variables['y'][(p, t)])
                    self._low_xp_starter_pairs.append((p, t))

                if (p, actual_gw) not in expected_points:
                    continue

                E_pt = eff_pt

                objective_terms.append(lineup_weight * E_pt * self.variables['y'][(p, t)])

                if self.sub_probability > 0:
                    objective_terms.append(
                        bench_weight * E_pt * (self.variables['x'][(p, t)] - self.variables['y'][(p, t)])
                    )

                objective_terms.append(lineup_weight * E_pt * self.variables['c'][(p, t)])

                if is_triple_captain_gw:
                    objective_terms.append(lineup_weight * E_pt * self.variables['c'][(p, t)])

            if self.fodder_only_players and not is_fh_gw:
                for p in players:
                    if p in self.fodder_only_players:
                        pen = MAIN_FODDER_PENALTY + 0.001 * float(value_map.get(p, 40.0))
                        objective_terms.append(-pen * self.variables['x'][(p, t)])
                        self._fodder_penalty_terms.append((p, t, pen))
                    elif self.sub_probability == 0 and (p, actual_gw) in expected_points:
                        eff_pt = self._effective_xp(p, actual_gw)
                        if eff_pt > 0:
                            tb = MAIN_BENCH_XP_TIEBREAKER * eff_pt
                            objective_terms.append(
                                tb * (self.variables['x'][(p, t)] - self.variables['y'][(p, t)])
                            )
                            self._fodder_bench_tiebreaker_terms.append((p, t, tb))

            if 'bench_boost_points' in self.variables and t in self.variables['bench_boost_points']:
                objective_terms.append(self.variables['bench_boost_points'][t])

        gw1_wc_offset = self._gw1_wildcard_offset()
        if gw1_wc_offset != 0.0 and 1 in self.variables.get('wildcard', {}):
            objective_terms.append(gw1_wc_offset * self.variables['wildcard'][1])
            self._wc_hit_offsets[1] = gw1_wc_offset

        for t in gameweeks:
            actual_gw = self.start_gw + t - 1
            transfer_penalty = FREE_HIT_TRANSFER_PENALTY if actual_gw in self.free_hit_gws else TRANSFER_PENALTY_POINTS
            objective_terms.append(transfer_penalty * self.variables['penalty_transfers'][t])

            if t == 1:
                objective_terms.append(
                    self.first_gw_transfer_penalty * self.variables['first_gw_penalty_transfers'][t]
                )
            elif self.future_gw_transfer_penalty:
                objective_terms.append(
                    self.future_gw_transfer_penalty * self.variables['first_gw_penalty_transfers'][t]
                )

            wc_early_penalty = self._wildcard_early_penalty(t)
            if wc_early_penalty > 0:
                objective_terms.append(
                    -wc_early_penalty * self.variables['wildcard'][t]
                )

        if self.round_trip_penalty != 0.0 and 'round_trip_excess' in self.variables:
            self._round_trip_penalty_active = True
            for p in players:
                objective_terms.append(
                    self.round_trip_penalty * self.variables['round_trip_excess'][p]
                )

        if self.wasted_5ft_penalty != 0.0 and 'wasted_5th_ft' in self.variables:
            self._wasted_5ft_penalty_active = True
            for t in gameweeks:
                objective_terms.append(
                    self.wasted_5ft_penalty * self.variables['wasted_5th_ft'][t]
                )
                objective_terms.append(
                    FREE_TRANSFER_BANKING_TIEBREAKER * self.variables['A'][t]
                )

        self.prob += pulp.lpSum(objective_terms), "Total_Expected_Points"
        logger.debug("Objective function created")

    def _wildcard_early_penalty(self, t: int) -> float:
        """Early-wildcard option-value penalty for internal gameweek `t` (1-indexed).

        Caps the near-term tapered schedule `(15.0, 9.5, 5.5, 2.5, 1.0)` by how many
        gameweeks remain before THIS half's wildcard expires (`GW19` or `GW38`), so
        late-half wildcards aren't hit with an early-season bar (e.g. -9.5 in GW17 or
        -15.0 in GW18 right before GW19 expiry) while staying identical earlier in the half.
        """
        actual_gw = self.start_gw + t - 1
        if self.wildcard_rate <= 0 or actual_gw == self.force_wildcard_gw:
            return 0.0
        early_from_now = (15.0, 9.5, 5.5, 2.5, 1.0)[t - 1] if t <= 5 else 0.0
        if early_from_now <= 0.0:
            return 0.0
        deadline_gw = (
            CHIP_WINDOWS['first_half'][1]
            if actual_gw <= CHIP_WINDOWS['first_half'][1]
            else CHIP_WINDOWS['second_half'][1]
        )
        gws_before_expiry = max(0, deadline_gw - actual_gw)
        expiry_cap = (
            (0.0, 1.0, 2.5, 5.5, 9.5, 15.0)[gws_before_expiry]
            if gws_before_expiry <= 5
            else 15.0
        )
        return min(early_from_now, expiry_cap)

    def add_squad_flow_constraints(self) -> None:
        """Add constraints for squad ownership flow and transfers."""
        logger.debug("Adding squad flow constraints")

        players = self.players['element'].tolist()
        gameweeks = list(range(1, self.T + 1))

        fh_internal_gws = {
            gw - self.start_gw + 1
            for gw in self.free_hit_gws
            if 1 <= gw - self.start_gw + 1 <= self.T
        }

        for p in players:
            initial_owns = 1 if p in self.initial_squad else 0
            # Flow alone allows buying AND selling the same player, burning
            # appreciation on a Wildcard or faking a required transfer.
            self.variables['s' if initial_owns else 'r'][(p, 1)].upBound = 0
            self.prob += (
                self.variables['x'][(p, 1)] == initial_owns + self.variables['s'][(p, 1)] - self.variables['r'][(p, 1)],
                f"Initial_Squad_{p}",
            )

        for t in range(2, self.T + 1):
            for p in players:
                if t not in fh_internal_gws:
                    self.prob += (
                        self.variables['s'][p, t] + self.variables['r'][p, t] <= 1,
                        f"One_Direction_{p}_{t}",
                    )
                self.prob += (
                    self.variables['x'][(p, t)]
                    == self.variables['x'][(p, t - 1)] + self.variables['s'][(p, t)] - self.variables['r'][(p, t)],
                    f"Squad_Flow_{p}_{t}",
                )

        # Players that may be kept if already owned, or sold, but must NEVER be
        # transferred in (regular transfer or Wildcard) in any gameweek. Used for
        # already-owned players from `excluded_teams` so selling them early cannot
        # be followed by re-buying them later.
        no_buy_set = set(self.no_buy_players or [])
        if no_buy_set:
            for p in players:
                if p in no_buy_set:
                    for t in gameweeks:
                        self.variables['s'][(p, t)].upBound = 0

        # Free Hit GWs: freeze the real squad — no transfers in or out.
        # The FH sub-problem picks an independent optimal squad for that GW.
        if fh_internal_gws:
            logger.debug("Freezing squad flow for Free Hit GWs: %s", sorted(
                self.start_gw + t - 1 for t in fh_internal_gws))
            for t in fh_internal_gws:
                for p in players:
                    self.prob += (self.variables['s'][(p, t)] == 0, f"FH_No_In_{p}_{t}")
                    self.prob += (self.variables['r'][(p, t)] == 0, f"FH_No_Out_{p}_{t}")

        for t in gameweeks:
            self.prob += (
                self.variables['u'][t] == pulp.lpSum([self.variables['s'][(p, t)] for p in players]),
                f"Transfer_Count_In_{t}",
            )
            self.prob += (
                self.variables['u'][t] == pulp.lpSum([self.variables['r'][(p, t)] for p in players]),
                f"Transfer_Count_Out_{t}",
            )

        if (
            self.min_transfers_gw1 > 0
            and 1 not in fh_internal_gws
            and self.start_gw not in (self.no_transfer_gws or [])
        ):
            self.prob += (
                self.variables['u'][1] >= self.min_transfers_gw1,
                "Min_Transfers_GW1",
            )

        if getattr(self, '_round_trip_penalty_active', False) and 'round_trip_excess' in self.variables:
            chips_used = getattr(self, 'chips_used', None) or {}
            wc_allowed = (
                chips_used.get('wildcard_first_half', 1) == 0
                or chips_used.get('wildcard_second_half', 1) == 0
                or self.force_wildcard_gw is not None
            )
            if not wc_allowed:
                active_gws = [t for t in gameweeks if t not in fh_internal_gws]
            elif self.force_wildcard_gw is not None:
                active_gws = [
                    t for t in gameweeks
                    if t not in fh_internal_gws and (self.start_gw + t - 1) != self.force_wildcard_gw
                ]
            else:
                active_gws = [t for t in gameweeks if t >= 2 and t not in fh_internal_gws]

            if active_gws:
                for p in players:
                    if wc_allowed and self.force_wildcard_gw is None:
                        self.prob += (
                            self.variables['round_trip_excess'][p]
                            >= pulp.lpSum(
                                [self.variables['s'][(p, t)] + self.variables['r'][(p, t)] for t in active_gws]
                            )
                            - 1
                            - pulp.lpSum([self.variables['wildcard'][t] for t in active_gws]),
                            f"Round_Trip_Excess_{p}",
                        )
                    else:
                        self.prob += (
                            self.variables['round_trip_excess'][p]
                            >= pulp.lpSum(
                                [self.variables['s'][(p, t)] + self.variables['r'][(p, t)] for t in active_gws]
                            )
                            - 1,
                            f"Round_Trip_Excess_{p}",
                        )

        logger.debug("Squad flow constraints added")

    def add_transfer_banking_constraints(self) -> None:
        """Add constraints for transfer banking and usage."""
        logger.debug("Adding transfer banking constraints")

        gameweeks = list(range(1, self.T + 1))

        self.prob += (self.variables['A'][1] == self.initial_transfers, "Initial_Transfers")

        M = TOTAL_SQUAD_SIZE

        for t in range(1, self.T):
            actual_gw = self.start_gw + t - 1
            free_hit_override = actual_gw in self.free_hit_gws

            if free_hit_override:
                self.prob += (self.variables['A'][t + 1] == self.variables['A'][t], f"FreeHit_Transfer_Preserve_{actual_gw}")
                self.prob += (self.variables['A'][t + 1] <= MAX_FREE_TRANSFERS, f"Transfer_Cap_{t}")
                continue

            free_transfers_used = self.variables['u'][t] - self.variables['penalty_transfers'][t]
            self.prob += (
                self.variables['A'][t + 1]
                <= self.variables['A'][t] - free_transfers_used + 1 + M * self.variables['wildcard'][t],
                f"Transfer_Banking_Normal_{t}",
            )
            self.prob += (
                self.variables['A'][t + 1] <= self.variables['A'][t] + M * (1 - self.variables['wildcard'][t]),
                f"Transfer_Banking_Wildcard_Upper_{t}",
            )
            self.prob += (
                self.variables['A'][t + 1] >= self.variables['A'][t] - M * (1 - self.variables['wildcard'][t]),
                f"Transfer_Banking_Wildcard_Lower_{t}",
            )
            self.prob += (self.variables['A'][t + 1] <= MAX_FREE_TRANSFERS, f"Transfer_Cap_{t}")

        if getattr(self, '_wasted_5ft_penalty_active', False) and 'wasted_5th_ft' in self.variables:
            fh_internal_gws = {
                gw - self.start_gw + 1
                for gw in self.free_hit_gws
                if 1 <= gw - self.start_gw + 1 <= self.T
            }
            user_locked = {
                gw - self.start_gw + 1
                for gw in (set(self.no_transfer_gws or []) | set((self.rolled_transfers or {}).keys()))
            }
            for t in range(1, self.T):
                if t in fh_internal_gws:
                    continue
                self.prob += (
                    self.variables['A'][t + 1]
                    >= self.variables['A'][t]
                    - self.variables['u'][t]
                    + 1
                    - self.variables['wasted_5th_ft'][t]
                    - M * self.variables['wildcard'][t],
                    f"Transfer_Banking_Exact_Lower_{t}",
                )
            for t in gameweeks:
                if t in fh_internal_gws or t in user_locked:
                    continue
                self.prob += (
                    self.variables['wasted_5th_ft'][t]
                    >= self.variables['A'][t]
                    - (MAX_FREE_TRANSFERS - 1)
                    - self.variables['u'][t]
                    - MAX_FREE_TRANSFERS * self.variables['wildcard'][t],
                    f"Wasted_5th_FT_{t}",
                )

        logger.debug("Transfer banking constraints added")

    def add_squad_composition_constraints(self) -> None:
        """Add squad size, positional and per-club constraints.

        Money is handled separately, by add_budget_constraints().
        """
        logger.debug("Adding squad composition constraints")

        players = self.players['element'].tolist()
        gameweeks = list(range(1, self.T + 1))
        player_position = dict(zip(self.players['element'], self.players['position']))
        player_club = dict(zip(self.players['element'], self.players['team']))

        # Computed from the same player_club map the constraints below use, so the two
        # can never disagree about which club a player belongs to.
        club_excess = self._grandfathered_club_excess(player_club)

        for t in gameweeks:
            self.prob += (
                pulp.lpSum([self.variables['x'][(p, t)] for p in players]) == TOTAL_SQUAD_SIZE,
                f"Squad_Size_{t}",
            )
            for position, required_count in SQUAD_COMPOSITION.items():
                position_players = [p for p in players if player_position[p] == position]
                self.prob += (
                    pulp.lpSum([self.variables['x'][(p, t)] for p in position_players]) == required_count,
                    f"Squad_{position}_{t}",
                )
            clubs = set(player_club.values())
            for club in clubs:
                club_players = [p for p in players if player_club[p] == club]
                if not club_players:
                    continue

                held = pulp.lpSum([self.variables['x'][(p, t)] for p in club_players])
                extra = club_excess.get(club, 0)

                if not extra:
                    self.prob += (held <= MAX_PLAYERS_PER_CLUB, f"Club_{club}_{t}")
                    continue

                # A grandfathered over-limit club (see _grandfathered_club_excess): the
                # squad may carry the excess for as long as it is left alone, but any
                # transfer in this GW has to land on a fully compliant squad.
                #
                # One row per player, rather than one aggregate row, is what keeps this
                # exact without a new binary. `s[p, t]` is already binary, so each row
                # independently says "if this transfer happens, the club is capped at
                # MAX_PLAYERS_PER_CLUB". Writing it once against u[t] instead would
                # over-restrict: `held + extra * u[t] <= 3 + extra` forces the club down
                # to two players on a double transfer. And introducing a per-GW "did I
                # transfer" binary is what broke prod in a1879db — the extra integers
                # push CBC past its feasibility-pump cliff at horizon 19 and scenarios
                # come back INFEASIBLE.
                #
                # No monotonicity chain is needed to stop the excess reappearing later:
                # climbing back to 4 requires a transfer in, and that transfer's own row
                # caps the club at 3.
                for p in players:
                    self.prob += (
                        held + extra * self.variables['s'][(p, t)]
                        <= MAX_PLAYERS_PER_CLUB + extra,
                        f"Club_{club}_{t}_Grandfathered_{p}",
                    )

        logger.debug("Squad composition constraints added")

    def _grandfathered_club_excess(self, player_club: Dict[int, int]) -> Dict[int, int]:
        """
        Clubs the initial squad already breaches the per-club limit for, and by how much.

        FPL applies the three-per-club limit at transfer time, not continuously: when a
        player you own moves to a club you already hold three of, you keep all four. So a
        squad handed to us can be legitimately over the limit, and rejecting it is wrong
        — a real dev job (76711f57, team 124578, four Arsenal players) died with
        `No feasible solution found` for exactly this reason. Letting the excess survive
        a transfer would be equally wrong, which is what the caller enforces.

        Returns {club: excess} for over-limit clubs only, so a legal squad leaves the
        model byte-identical to its long-tested shape.
        """
        if not self.initial_squad:
            return {}

        # `team` arrives as float64 (the join that builds it admits missing values), so
        # a club can be NaN as well as absent. The caller skips a NaN club anyway — it
        # matches no player, since NaN != NaN — but counting one here would invent an
        # excess for a club that does not exist.
        counts: Dict[int, int] = {}
        for p in self.initial_squad:
            club = player_club.get(p)
            if club is not None and not pd.isna(club):
                counts[club] = counts.get(club, 0) + 1

        excess = {
            club: count - MAX_PLAYERS_PER_CLUB
            for club, count in counts.items()
            if count > MAX_PLAYERS_PER_CLUB
        }

        if excess:
            logger.info(
                "Initial squad holds more than %d players from club(s) %s — "
                "grandfathering it; any transfer must restore compliance",
                MAX_PLAYERS_PER_CLUB,
                {club: MAX_PLAYERS_PER_CLUB + e for club, e in excess.items()},
            )

        return excess

    def sale_prices(self) -> Dict[int, float]:
        """
        What each player raises when sold, in units.

        Everyone sells for their market price except the players the manager already
        owns, who sell for the FPL selling price — purchase price plus half of any rise.
        `selling_discounts` carries that shortfall per player.

        These are opening sale prices. Once sold and bought back, the player
        sells at market, since the plan assumes no future price changes.
        """
        prices = dict(zip(self.players['element'], self.players['value']))
        return {
            p: max(0.0, float(price) - float(self.selling_discounts.get(p, 0)))
            for p, price in prices.items()
        }

    def opening_bank(self) -> float:
        """
        Cash in hand before the first gameweek of the plan, in units.

        Supplied by the caller when known. Otherwise derived from `budget`, which is
        "what the squad would raise if sold, plus the bank" — so subtracting the sale
        value of the opening squad leaves the bank.
        """
        if self.bank is not None:
            return max(0.0, float(self.bank))

        sale = self.sale_prices()
        held = sum(sale.get(p, 0.0) for p in (self.initial_squad or []))
        derived = float(self.budget) - held
        if derived < 0:
            # Only reachable when the caller gave a budget that can't fund its own squad
            # at the model's prices — a squad/budget pair from different points in time,
            # or price data that has moved since. Clamping keeps the plan solvable and
            # simply means no spare cash rather than negative cash.
            logger.warning(
                "Derived opening bank was negative (%.1f); clamping to 0", derived / 10
            )
            return 0.0
        return derived

    def add_budget_constraints(self) -> None:
        """
        Track cash gameweek by gameweek and never let it go below zero.

        This replaces the old "squad market value <= budget" check, which measured the
        wrong thing: the budget it compared against was the squad's *selling* value plus
        the bank, so a squad that had risen in price read as unaffordable to keep, and the
        model was pushed into selling players purely to balance an arithmetic error.

        Cash flow is what FPL actually enforces — a purchase has to be funded, holding a
        player costs nothing however much he has appreciated — and it needs no Free Hit
        exception: FH gameweeks force every transfer variable to zero, so the balance just
        carries across untouched.
        """
        logger.debug("Adding budget (cash flow) constraints")

        buy_price = dict(zip(self.players['element'], self.players['value']))
        sell_price = self.sale_prices()
        opening = self.opening_bank()
        # With frozen prices, cash + squad liquidation value is invariant.
        # Only continuously held originals can be worth less than market.
        # The three bounds pin this AND exactly for integer ownership, without
        # adding a single binary to the branch-and-bound search.
        owned = set(self.initial_squad or [])
        funds = opening + sum(sell_price[p] for p in owned if p in sell_price)
        discounts = {p: buy_price[p] - sell_price[p] for p in owned
                     if p in sell_price and buy_price[p] > sell_price[p]}
        x = self.variables['x']
        held = self.variables['original_holding'] = {}
        for t in range(1, self.T + 1):
            for p in discounts:
                if t == 1:
                    held[p, t] = x[p, t]
                    continue
                prev = held[p, t - 1]
                if self.start_gw + t - 1 in self.free_hit_gws:
                    held[p, t] = prev
                    continue
                keep = held[p, t] = pulp.LpVariable(f"original_{p}_{t}", 0, 1)
                self.prob += keep <= prev
                self.prob += keep <= x[p, t]
                self.prob += keep >= prev - self.variables['r'][p, t]
            market = pulp.LpAffineExpression((x[p, t], float(cost)) for p, cost in buy_price.items())
            retained = pulp.lpSum(float(d) * held[p, t] for p, d in discounts.items())
            self.prob += (
                self.variables['bank'][t] == funds - market + retained,
                f"Bank_Balance_{t}",
            )
            # Locking a future FH squad can require keeping appreciated players
            # until then. Don't sell away a necessary discount in an earlier GW.
            # Exact for 15 locks; a necessary lower bound for partial locks.
            gw = self.start_gw + t - 1
            if t > 1 and gw in self.free_hit_gws:
                locked = (self._forced_starter_ids_for_gw(gw)
                          | self._forced_squad_ids_for_gw(gw)
                          | self._forced_bench_ids_for_gw(gw))
                needed = sum(buy_price.get(p, 0) for p in locked) - funds
                if needed > 0:
                    self.prob += (
                        pulp.lpSum(discounts[p] * held[p, t] for p in locked & discounts.keys()) >= needed,
                        f"Free_Hit_Retained_Value_{t}",
                    )

        logger.debug(
            "Budget constraints added (opening bank %.1fM, %d discounted players)",
            opening / 10, len(self.selling_discounts),
        )

    def _gw1_lineup_limits(self) -> Dict[str, tuple]:
        """Effective (min, max) starter limits for GW1 (`t == 1`), honouring any forced_formation."""
        if not self.forced_formation:
            return LINEUP_CONSTRAINTS
        return {
            pos: (
                (self.forced_formation[pos], self.forced_formation[pos])
                if pos in self.forced_formation
                else bounds
            )
            for pos, bounds in LINEUP_CONSTRAINTS.items()
        }

    def add_lineup_constraints(self) -> None:
        """Add lineup selection constraints.

        Free Hit GWs are skipped: the main solver ignores lineup/captain
        selection because the FH sub-problem handles it independently.
        All y/c variables are implicitly 0 on FH GWs (no points to gain).
        """
        logger.debug("Adding lineup constraints")

        players = self.players['element'].tolist()
        gameweeks = list(range(1, self.T + 1))
        player_position = dict(zip(self.players['element'], self.players['position']))

        fh_internal_gws = {
            gw - self.start_gw + 1
            for gw in self.free_hit_gws
            if 1 <= gw - self.start_gw + 1 <= self.T
        }

        for t in gameweeks:
            for p in players:
                self.prob += (
                    self.variables['y'][(p, t)] <= self.variables['x'][(p, t)],
                    f"Start_Owned_{p}_{t}",
                )

            if t in fh_internal_gws:
                continue

            self.prob += (
                pulp.lpSum([self.variables['y'][(p, t)] for p in players]) == TOTAL_LINEUP_SIZE,
                f"Lineup_Size_{t}",
            )
            for position, (min_count, max_count) in LINEUP_CONSTRAINTS.items():
                position_players = [p for p in players if player_position[p] == position]
                if t == 1 and position in self.forced_formation:
                    exact_count = self.forced_formation[position]
                    self.prob += (
                        pulp.lpSum([self.variables['y'][(p, t)] for p in position_players]) == exact_count,
                        f"Forced_Formation_{position}_{t}",
                    )
                else:
                    self.prob += (
                        pulp.lpSum([self.variables['y'][(p, t)] for p in position_players]) >= min_count,
                        f"Min_{position}_{t}",
                    )
                    self.prob += (
                        pulp.lpSum([self.variables['y'][(p, t)] for p in position_players]) <= max_count,
                        f"Max_{position}_{t}",
                    )
            self.prob += (
                pulp.lpSum([self.variables['c'][(p, t)] for p in players]) == 1,
                f"One_Captain_{t}",
            )
            for p in players:
                self.prob += (
                    self.variables['c'][(p, t)] <= self.variables['y'][(p, t)],
                    f"Captain_Starter_{p}_{t}",
                )

            if self.fodder_only_players:
                forced_starters = self._forced_starter_ids_for_gw(self.start_gw + t - 1)
                for p in self.fodder_only_players:
                    if (p, t) in self.variables['y'] and p not in forced_starters:
                        self.prob += (
                            self.variables['y'][(p, t)] == 0,
                            f"Fodder_Bench_Only_{p}_{t}",
                        )

        logger.debug("Lineup constraints added")

    def add_advanced_constraints(self) -> None:
        """Add advanced constraints (forced lineup/bench/squad/captain/vice-captain, non-playing, BGW)."""
        logger.debug("Adding advanced constraints")
        self._add_banned_player_constraints()
        self._add_forced_lineup_constraints()
        self._add_forced_captain_constraints()
        self._add_forced_vice_captain_constraints()
        self._add_forced_bench_constraints()
        self._add_forced_squad_constraints()
        self._add_non_playing_player_constraints()
        self._add_bgw_constraints()
        logger.debug("Advanced constraints added")

    def _add_banned_player_constraints(self) -> None:
        """Forbid owning banned players, selling an already-owned one first.

        x == 0 in every gameweek, EXCEPT gameweeks frozen by a Free Hit: the FH
        weeks pin every transfer variable to zero, so the squad carries across
        them unchanged and demanding x == 0 there would make any scenario whose
        Free Hit lands before the sale infeasible. Skipping the frozen weeks
        keeps every scenario solvable: with FH in the opening gameweek the sale
        simply happens the week after.

        For a player the manager owns, the squad-flow constraint then forces a
        sale (r == 1) at the first non-frozen gameweek, crediting his selling
        price — which is the whole point: "never own him" for an owned player
        means "sell him", not "pretend he does not exist". A banned player
        who is not owned simply can never be bought (x == 0 caps s at 0).
        """
        if not self.banned_players and not self.banned_squad_players:
            return

        logger.debug("Adding banned player constraints")

        fh_internal_gws = {
            gw - self.start_gw + 1
            for gw in self.free_hit_gws
            if 1 <= gw - self.start_gw + 1 <= self.T
        }

        for player_id in self.banned_players:
            if (player_id, 1) not in self.variables['x']:
                # Not in the candidate pool at all — nothing to forbid.
                continue
            for t in range(1, self.T + 1):
                if t in fh_internal_gws:
                    continue
                self.prob += (
                    self.variables['x'][(player_id, t)] == 0,
                    f"Banned_Player_{player_id}_GW{t}",
                )
            if player_id in (self.initial_squad or []):
                logger.info(
                    "Banned player %d is in the initial squad — the plan will sell "
                    "him at the first gameweek transfers are possible",
                    player_id,
                )

        for player_id, banned_gws in (self.banned_squad_players or []):
            if (player_id, 1) not in self.variables['x']:
                continue
            for gw in (banned_gws or []):
                t = gw - self.start_gw + 1
                if not (1 <= t <= self.T) or t in fh_internal_gws:
                    continue
                self.prob += (
                    self.variables['x'][(player_id, t)] == 0,
                    f"Banned_Squad_{player_id}_GW{gw}",
                )

    def _add_forced_lineup_constraints(self) -> None:
        """Add constraints to force specific players to start.

        Free Hit GWs are skipped because lineup selection is handled
        by the FH sub-problem independently.
        """
        if not self.forced_lineup_players:
            return

        logger.debug("Adding forced lineup constraints")

        fh_gw_set = set(self.free_hit_gws)
        banned = set(self.banned_players)

        for player_id, forced_gws in self.forced_lineup_players:
            # Exclusion wins over a forced start — the pair is contradictory, and
            # honouring both (y == 1 needs x == 1, the ban needs x == 0) would make
            # every scenario infeasible. The watchlist used to arbitrate this by
            # dropping excluded players from the pool, which silently skipped the
            # forced start here; banned players stay in the pool now, so the same
            # rule has to be stated explicitly.
            if player_id in banned:
                logger.warning(
                    "Player %d is both banned and forced to start — exclusion wins, "
                    "dropping the forced start",
                    player_id,
                )
                continue
            player_name = "Unknown"
            if self.players is not None:
                player_data = self.players[self.players['element'] == player_id]
                if len(player_data) > 0:
                    player_name = player_data.iloc[0]['name']
                else:
                    logger.warning("Player %d not found in watchlist - skipping forced lineup", player_id)
                    continue

            out_of_range_gws = []
            for gw in forced_gws:
                if gw in fh_gw_set:
                    logger.debug("  Player %d (%s) forced lineup skipped for FH GW %d", player_id, player_name, gw)
                    continue
                internal_gw = gw - self.start_gw + 1
                if 1 <= internal_gw <= self.T:
                    if (player_id, internal_gw) not in self.variables['y']:
                        logger.warning("Player %d not in optimization model - cannot force lineup for GW %d", player_id, gw)
                        continue
                    # A club with no fixture that week can't field anyone, so pinning a
                    # start here would contradict the blank-gameweek rule and make the
                    # whole scenario infeasible. Skip it loudly instead: one impossible
                    # instruction should cost the caller that instruction, not the plan.
                    # Callers that can report back should refuse before it gets this far.
                    if self.club_gameweeks is not None:
                        club = self._club_of(player_id)
                        if club is not None and gw not in self.club_gameweeks.get(club, set()):
                            logger.warning(
                                "Player %d (%s) forced to start in GW %d but his club has no "
                                "fixture then - ignoring that gameweek",
                                player_id, player_name, gw,
                            )
                            continue
                    self.prob += (
                        self.variables['y'][(player_id, internal_gw)] == 1,
                        f"Forced_Lineup_{player_id}_GW{gw}",
                    )
                    logger.debug("  Player %d (%s) forced to start in GW %d", player_id, player_name, gw)
                else:
                    out_of_range_gws.append(gw)

            if out_of_range_gws:
                # One line per player, not per GW — see the matching comment in
                # _add_non_playing_player_constraints for why that matters here.
                logger.debug(
                    "  Player %d (%s) forced lineup outside planning horizon for GWs %s",
                    player_id, player_name, out_of_range_gws,
                )

    def _add_forced_captain_constraints(self) -> None:
        """Add constraints to force specific players to be captain (and start).

        Free Hit GWs are skipped because captain selection is handled
        by the FH sub-problem independently.
        """
        if not self.forced_captain_players:
            return

        logger.debug("Adding forced captain constraints")

        fh_gw_set = set(self.free_hit_gws)
        banned = set(self.banned_players)
        captain_assigned_gw = set()

        for player_id, forced_gws in self.forced_captain_players:
            if player_id in banned:
                logger.warning(
                    "Player %d is both banned and forced to be captain — exclusion wins, "
                    "dropping the forced captain",
                    player_id,
                )
                continue
            player_name = "Unknown"
            if self.players is not None:
                player_data = self.players[self.players['element'] == player_id]
                if len(player_data) > 0:
                    player_name = player_data.iloc[0]['name']
                else:
                    logger.warning("Player %d not found in watchlist - skipping forced captain", player_id)
                    continue

            out_of_range_gws = []
            for gw in forced_gws:
                if gw in fh_gw_set:
                    logger.debug("  Player %d (%s) forced captain skipped for FH GW %d", player_id, player_name, gw)
                    continue
                internal_gw = gw - self.start_gw + 1
                if 1 <= internal_gw <= self.T:
                    if (player_id, internal_gw) not in self.variables['c']:
                        logger.warning("Player %d not in optimization model - cannot force captain for GW %d", player_id, gw)
                        continue
                    if gw in captain_assigned_gw:
                        logger.warning(
                            "GW %d already has a forced captain — ignoring second forced captain %d (%s)",
                            gw, player_id, player_name,
                        )
                        continue
                    if self.club_gameweeks is not None:
                        club = self._club_of(player_id)
                        if club is not None and gw not in self.club_gameweeks.get(club, set()):
                            logger.warning(
                                "Player %d (%s) forced as captain in GW %d but his club has no "
                                "fixture then - ignoring that gameweek",
                                player_id, player_name, gw,
                            )
                            continue
                    # c == 1 also forces y == 1 via Captain_Starter_{p}_{t} (c <= y).
                    self.prob += (
                        self.variables['c'][(player_id, internal_gw)] == 1,
                        f"Forced_Captain_{player_id}_GW{gw}",
                    )
                    captain_assigned_gw.add(gw)
                    logger.debug("  Player %d (%s) forced as captain in GW %d", player_id, player_name, gw)
                else:
                    out_of_range_gws.append(gw)

            if out_of_range_gws:
                logger.debug(
                    "  Player %d (%s) forced captain outside planning horizon for GWs %s",
                    player_id, player_name, out_of_range_gws,
                )

    def _add_forced_vice_captain_constraints(self) -> None:
        """Add constraints to force specific players to be vice-captain (must start, not captain).

        Vice-captain has no direct points multiplier in the MILP objective, so pinning
        a vice-captain requires the player to start (`y == 1`) and not be captain (`c == 0`),
        and records the choice so `extract_solution` and `_format_solution` mark them.
        Free Hit GWs are skipped because the FH sub-problem handles them independently.
        """
        if not self.forced_vice_captain_players:
            return

        logger.debug("Adding forced vice-captain constraints")

        fh_gw_set = set(self.free_hit_gws)
        banned = set(self.banned_players)
        forced_captain_pairs = {
            (pid, gw)
            for pid, gws in self.forced_captain_players
            for gw in gws
        }

        for player_id, forced_gws in self.forced_vice_captain_players:
            if player_id in banned:
                logger.warning(
                    "Player %d is both banned and forced to be vice-captain — exclusion wins, "
                    "dropping the forced vice-captain",
                    player_id,
                )
                continue
            player_name = "Unknown"
            if self.players is not None:
                player_data = self.players[self.players['element'] == player_id]
                if len(player_data) > 0:
                    player_name = player_data.iloc[0]['name']
                else:
                    logger.warning("Player %d not found in watchlist - skipping forced vice-captain", player_id)
                    continue

            out_of_range_gws = []
            for gw in forced_gws:
                if gw in fh_gw_set:
                    logger.debug("  Player %d (%s) forced vice-captain skipped for FH GW %d", player_id, player_name, gw)
                    continue
                if (player_id, gw) in forced_captain_pairs:
                    logger.warning(
                        "Player %d (%s) is forced as both captain and vice-captain in GW %d "
                        "— forced captain wins, ignoring forced vice-captain",
                        player_id, player_name, gw,
                    )
                    continue
                internal_gw = gw - self.start_gw + 1
                if 1 <= internal_gw <= self.T:
                    if (
                        (player_id, internal_gw) not in self.variables['y']
                        or (player_id, internal_gw) not in self.variables['c']
                    ):
                        logger.warning("Player %d not in optimization model - cannot force vice-captain for GW %d", player_id, gw)
                        continue
                    if self.club_gameweeks is not None:
                        club = self._club_of(player_id)
                        if club is not None and gw not in self.club_gameweeks.get(club, set()):
                            logger.warning(
                                "Player %d (%s) forced as vice-captain in GW %d but his club has no "
                                "fixture then - ignoring that gameweek",
                                player_id, player_name, gw,
                            )
                            continue
                    self.prob += (
                        self.variables['y'][(player_id, internal_gw)] == 1,
                        f"Forced_ViceCaptain_Start_{player_id}_GW{gw}",
                    )
                    self.prob += (
                        self.variables['c'][(player_id, internal_gw)] == 0,
                        f"Forced_ViceCaptain_NotCaptain_{player_id}_GW{gw}",
                    )
                    logger.debug("  Player %d (%s) forced as vice-captain in GW %d", player_id, player_name, gw)
                else:
                    out_of_range_gws.append(gw)

            if out_of_range_gws:
                logger.debug(
                    "  Player %d (%s) forced vice-captain outside planning horizon for GWs %s",
                    player_id, player_name, out_of_range_gws,
                )

    def _add_forced_bench_constraints(self) -> None:
        """Add constraints to force specific players onto the bench (in squad, not starting).

        Free Hit GWs are skipped because squad/lineup selection is handled
        by the FH sub-problem independently.
        """
        if not self.forced_bench_players:
            return

        logger.debug("Adding forced bench constraints")

        fh_gw_set = set(self.free_hit_gws)
        banned = set(self.banned_players)
        forced_lineup_pairs = {
            (pid, gw)
            for pid, gws in (
                list(self.forced_lineup_players)
                + list(self.forced_captain_players)
                + list(self.forced_vice_captain_players)
            )
            for gw in gws
        }

        for player_id, forced_gws in self.forced_bench_players:
            if player_id in banned:
                logger.warning(
                    "Player %d is both banned and forced onto the bench — exclusion wins, "
                    "dropping the forced bench",
                    player_id,
                )
                continue
            player_name = "Unknown"
            if self.players is not None:
                player_data = self.players[self.players['element'] == player_id]
                if len(player_data) > 0:
                    player_name = player_data.iloc[0]['name']
                else:
                    logger.warning("Player %d not found in watchlist - skipping forced bench", player_id)
                    continue

            out_of_range_gws = []
            for gw in forced_gws:
                if gw in fh_gw_set:
                    logger.debug("  Player %d (%s) forced bench skipped for FH GW %d", player_id, player_name, gw)
                    continue
                internal_gw = gw - self.start_gw + 1
                if 1 <= internal_gw <= self.T:
                    if (
                        (player_id, internal_gw) not in self.variables['x']
                        or (player_id, internal_gw) not in self.variables['y']
                    ):
                        logger.warning("Player %d not in optimization model - cannot force bench for GW %d", player_id, gw)
                        continue
                    if (player_id, gw) in forced_lineup_pairs:
                        # If the player's club actually has a fixture in `gw`, forced_lineup
                        # already pinned y == 1, so also pinning y == 0 would make the model
                        # infeasible. Let forced_lineup win with a warning.
                        is_bgw = False
                        if self.club_gameweeks is not None:
                            club = self._club_of(player_id)
                            if club is not None and gw not in self.club_gameweeks.get(club, set()):
                                is_bgw = True
                        if not is_bgw:
                            logger.warning(
                                "Player %d (%s) is forced to both start and sit on the bench in GW %d "
                                "— forced lineup wins, ignoring forced bench",
                                player_id, player_name, gw,
                            )
                            continue
                    self.prob += (
                        self.variables['x'][(player_id, internal_gw)] == 1,
                        f"Forced_Bench_Squad_{player_id}_GW{gw}",
                    )
                    self.prob += (
                        self.variables['y'][(player_id, internal_gw)] == 0,
                        f"Forced_Bench_Lineup_{player_id}_GW{gw}",
                    )
                    logger.debug("  Player %d (%s) forced onto bench in GW %d", player_id, player_name, gw)
                else:
                    out_of_range_gws.append(gw)

            if out_of_range_gws:
                logger.debug(
                    "  Player %d (%s) forced bench outside planning horizon for GWs %s",
                    player_id, player_name, out_of_range_gws,
                )

    def _add_forced_squad_constraints(self) -> None:
        """Add constraints to force specific players into the 15-man squad (solver picks start vs bench).

        Free Hit GWs are skipped because squad selection is handled
        by the FH sub-problem independently.
        """
        if not self.forced_squad_players:
            return

        logger.debug("Adding forced squad constraints")

        fh_gw_set = set(self.free_hit_gws)
        banned = set(self.banned_players)
        forced_bench_pairs = {
            (pid, gw)
            for pid, gws in self.forced_bench_players
            for gw in gws
        }

        for player_id, forced_gws in self.forced_squad_players:
            if player_id in banned:
                logger.warning(
                    "Player %d is both banned and forced into the squad — exclusion wins, "
                    "dropping the forced squad",
                    player_id,
                )
                continue
            player_name = "Unknown"
            if self.players is not None:
                player_data = self.players[self.players['element'] == player_id]
                if len(player_data) > 0:
                    player_name = player_data.iloc[0]['name']
                else:
                    logger.warning("Player %d not found in watchlist - skipping forced squad", player_id)
                    continue

            out_of_range_gws = []
            for gw in forced_gws:
                if gw in fh_gw_set:
                    logger.debug("  Player %d (%s) forced squad skipped for FH GW %d", player_id, player_name, gw)
                    continue
                if (player_id, gw) in forced_bench_pairs:
                    # _add_forced_bench_constraints (or forced_lineup if both were passed)
                    # already enforces x == 1 for this player and GW.
                    continue
                internal_gw = gw - self.start_gw + 1
                if 1 <= internal_gw <= self.T:
                    if (player_id, internal_gw) not in self.variables['x']:
                        logger.warning("Player %d not in optimization model - cannot force squad for GW %d", player_id, gw)
                        continue
                    self.prob += (
                        self.variables['x'][(player_id, internal_gw)] == 1,
                        f"Forced_Squad_{player_id}_GW{gw}",
                    )
                    logger.debug("  Player %d (%s) forced into squad in GW %d", player_id, player_name, gw)
                else:
                    out_of_range_gws.append(gw)

            if out_of_range_gws:
                logger.debug(
                    "  Player %d (%s) forced squad outside planning horizon for GWs %s",
                    player_id, player_name, out_of_range_gws,
                )

    def _add_non_playing_player_constraints(self) -> None:
        """Log non-playing overrides (handled in objective)."""
        if not self.non_playing_players:
            return

        logger.debug("Adding non-playing player constraints (0 points override)")

        for player_id, non_playing_gws in self.non_playing_players:
            player_name = "Unknown"
            if self.players is not None:
                player_data = self.players[self.players['element'] == player_id]
                if len(player_data) > 0:
                    player_name = player_data.iloc[0]['name']

            in_range = [gw for gw in non_playing_gws if 1 <= gw - self.start_gw + 1 <= self.T]
            out_of_range_count = len(non_playing_gws) - len(in_range)

            if in_range:
                logger.debug("  Player %d (%s) will get 0 points in GWs %s", player_id, player_name, in_range)
            if out_of_range_count:
                # Routine, not actionable — an "unknown return date" absence commonly spans
                # the rest of the season while the horizon only covers a few GWs. One line
                # per player, not per GW: this loop runs once per (player, gw) in
                # non_playing_players, which for a long absence and a short horizon can mean
                # dozens of out-of-range GWs per player — logging each at WARNING is enough
                # log volume, under Cloud Run's request-scoped CPU throttling, to stretch an
                # otherwise sub-second call into minutes.
                logger.debug(
                    "  Player %d (%s): %d non-playing GWs outside planning horizon",
                    player_id, player_name, out_of_range_count,
                )

    def _club_of(self, player_id: int):
        """The club a player belongs to, or None if we genuinely don't know.

        Prefers the caller-supplied map (built from the FPL bootstrap, so it covers
        every player in the game) and falls back to the team column on the player
        frame, which is only populated for players who appear in the predictions.

        Built once and cached: the blank-gameweek rule asks this for every player in
        every gameweek, and scanning the frame each time would be thousands of lookups.
        """
        if self._club_cache is None:
            cache = {}
            if self.players is not None and 'team' in self.players.columns:
                for element, club in zip(self.players['element'], self.players['team']):
                    if club is not None and not pd.isna(club):
                        cache[int(element)] = int(club)
            # The bootstrap map wins — it is complete, where the frame's column is only
            # filled in for players who made it into the predictions.
            for element, club in self.player_clubs.items():
                cache[int(element)] = int(club)
            self._club_cache = cache
        return self._club_cache.get(player_id)

    def _add_bgw_constraints(self) -> None:
        """Prevent starting/captaining players whose club has no fixture (BGW).

        The test is the CLUB's fixture list, not whether this particular player has a
        points forecast. Those are different questions and conflating them was a real
        bug: forecasts are only built for players with a 60+ minute appearance this
        season, so two gameweeks in, roughly two thirds of the game has none. Every one
        of those players was being read as "his club isn't playing" and banned from every
        lineup — which quietly benched squad members who were perfectly fit, and turned
        any `forced_lineup` naming one of them into a flat contradiction ("must start" and
        "cannot start") that failed the entire solve. A player we can't forecast is worth
        0 points, which the objective already handles; he is not unavailable.

        Free Hit GWs are skipped because lineup selection is handled by the
        FH sub-problem; the main solver's y/c variables are unconstrained
        (and have 0 expected points) on those GWs.
        """
        if not hasattr(self, 'expected_points') or self.expected_points is None:
            logger.warning("Expected points not available - skipping BGW constraints")
            return

        players = self.players['element'].tolist()
        gameweeks = list(range(1, self.T + 1))

        fh_internal_gws = {
            gw - self.start_gw + 1
            for gw in self.free_hit_gws
            if 1 <= gw - self.start_gw + 1 <= self.T
        }

        if self.club_gameweeks is None:
            logger.warning(
                "No club fixture map supplied - falling back to forecast presence for BGW "
                "detection, which mis-reads an unforecast player as having no fixture"
            )

        bgw_combinations = []
        bgw_by_gw = {}
        unknown_clubs = set()

        for t in gameweeks:
            if t in fh_internal_gws:
                continue
            actual_gw = self.start_gw + t - 1
            bgw_by_gw[actual_gw] = []
            for p in players:
                if (p, actual_gw) in self.expected_points:
                    continue
                if self.club_gameweeks is not None:
                    club = self._club_of(p)
                    if club is None:
                        # No club, so no way to tell a blank from a missing forecast.
                        # He is worth 0 either way, so leave him startable rather than
                        # risk banning a player the caller may have forced in.
                        unknown_clubs.add(p)
                        continue
                    if actual_gw in self.club_gameweeks.get(club, set()):
                        # His club plays. He simply has no forecast — 0 points, but
                        # available.
                        continue
                bgw_combinations.append((p, t, actual_gw))
                bgw_by_gw[actual_gw].append(p)

        if unknown_clubs:
            logger.warning(
                "No club known for %d players - left startable: %s",
                len(unknown_clubs), sorted(unknown_clubs)[:20],
            )

        if not bgw_combinations:
            logger.debug("No Blank Game Weeks detected")
            return

        logger.debug("Detected %d BGW player-GW combinations", len(bgw_combinations))
        constraints_added = 0
        for p, t, actual_gw in bgw_combinations:
            if (p, t) in self.variables['y']:
                self.prob += (self.variables['y'][(p, t)] == 0, f"BGW_No_Start_{p}_GW{actual_gw}")
                constraints_added += 1
            if (p, t) in self.variables['c']:
                self.prob += (self.variables['c'][(p, t)] == 0, f"BGW_No_Captain_{p}_GW{actual_gw}")
                constraints_added += 1

        logger.debug("Added %d BGW constraints", constraints_added)

    def add_chip_constraints(self) -> None:
        """Add chip usage constraints."""
        logger.debug("Adding chip constraints")

        gameweeks = list(range(1, self.T + 1))
        chips_used = getattr(self, 'chips_used', {})

        first_half_gws = [
            t for t in gameweeks
            if CHIP_WINDOWS['first_half'][0] <= (self.start_gw + t - 1) <= CHIP_WINDOWS['first_half'][1]
        ]
        second_half_gws = [
            t for t in gameweeks
            if CHIP_WINDOWS['second_half'][0] <= (self.start_gw + t - 1) <= CHIP_WINDOWS['second_half'][1]
        ]

        wc_used_first = chips_used.get('wildcard_first_half', 0)
        wc_used_second = chips_used.get('wildcard_second_half', 0)
        if self.force_wildcard_gw is not None:
            if self.force_wildcard_gw <= CHIP_WINDOWS['first_half'][1]:
                wc_used_first = 0
            else:
                wc_used_second = 0
        bb_used_first = chips_used.get('bench_boost_first_half', 1)
        bb_used_second = chips_used.get('bench_boost_second_half', 1)
        # Pinned bench_boost_gw overrides half availability for that half
        if self.bench_boost_gw > 0:
            if self.bench_boost_gw <= CHIP_WINDOWS['first_half'][1]:
                bb_used_first = 0
            else:
                bb_used_second = 0

        wc_blocked_user_internal = {
            gw - self.start_gw + 1
            for gw in self.no_wildcard_gws
            if 1 <= gw - self.start_gw + 1 <= self.T
        }

        blocked_internal = {
            gw - self.start_gw + 1
            for gw in ([self.bench_boost_gw, self.triple_captain_gw] + list(self.free_hit_gws))
            if gw and gw > 0
        } | wc_blocked_user_internal

        if first_half_gws:
            remaining_wc_first = max(0, 1 - wc_used_first)
            unblocked_first = [t for t in first_half_gws if t not in blocked_internal]
            if (
                CHIP_WINDOWS['first_half'][1] in [self.start_gw + t - 1 for t in first_half_gws]
                and len(unblocked_first) >= remaining_wc_first
            ):
                self.prob += (
                    pulp.lpSum([self.variables['wildcard'][t] for t in first_half_gws]) == remaining_wc_first,
                    "Max_Wildcard_First_Half",
                )
            else:
                self.prob += (
                    pulp.lpSum([self.variables['wildcard'][t] for t in first_half_gws]) <= remaining_wc_first,
                    "Max_Wildcard_First_Half",
                )

        if second_half_gws:
            remaining_wc_second = max(0, 1 - wc_used_second)
            unblocked_second = [t for t in second_half_gws if t not in blocked_internal]
            if (
                CHIP_WINDOWS['second_half'][1] in [self.start_gw + t - 1 for t in second_half_gws]
                and len(unblocked_second) >= remaining_wc_second
            ):
                self.prob += (
                    pulp.lpSum([self.variables['wildcard'][t] for t in second_half_gws]) == remaining_wc_second,
                    "Max_Wildcard_Second_Half",
                )
            else:
                self.prob += (
                    pulp.lpSum([self.variables['wildcard'][t] for t in second_half_gws]) <= remaining_wc_second,
                    "Max_Wildcard_Second_Half",
                )

        # Force wildcard on a specific GW if requested (scoped to that GW's half-season
        # so forcing a 2nd-half wildcard does not block an unspent 1st-half wildcard).
        if self.force_wildcard_gw is not None:
            wc_internal = self.force_wildcard_gw - self.start_gw + 1
            if 1 <= wc_internal <= self.T:
                self.prob += (
                    self.variables['wildcard'][wc_internal] == 1,
                    f"Force_Wildcard_GW{self.force_wildcard_gw}",
                )
                same_half_gws = (
                    first_half_gws
                    if self.force_wildcard_gw <= CHIP_WINDOWS['first_half'][1]
                    else second_half_gws
                )
                for t in same_half_gws:
                    if t != wc_internal:
                        self.prob += (
                            self.variables['wildcard'][t] == 0,
                            f"No_Wildcard_Other_GW{self.start_gw + t - 1}",
                        )
                logger.debug("  Wildcard forced on GW %d", self.force_wildcard_gw)

        for t in sorted(wc_blocked_user_internal):
            actual_gw = self.start_gw + t - 1
            self.prob += (
                self.variables['wildcard'][t] == 0,
                f"No_Wildcard_Blocked_GW{actual_gw}",
            )
            logger.debug("  Wildcard blocked in GW %d (user constraint)", actual_gw)

        # Bench Boost decision variables and half-season / single-chip-per-GW constraints
        players = self.players['element'].tolist()
        expected_points = getattr(self, 'expected_points', {})
        lineup_weight = 1.0 - self.sub_probability
        bench_weight = (11.0 * self.sub_probability) / 4.0
        lineup_complement = self.sub_probability
        bench_complement = 1.0 - bench_weight

        bb_blocked_internal = {
            gw - self.start_gw + 1
            for gw in ([self.triple_captain_gw] + list(self.free_hit_gws) + list(self.no_bench_boost_gws))
            if gw and gw > 0
        }

        if first_half_gws:
            remaining_bb_first = max(0, 1 - bb_used_first)
            self.prob += (
                pulp.lpSum([self.variables['bench_boost'][t] for t in first_half_gws]) <= remaining_bb_first,
                "Max_BenchBoost_First_Half",
            )

        if second_half_gws:
            remaining_bb_second = max(0, 1 - bb_used_second)
            self.prob += (
                pulp.lpSum([self.variables['bench_boost'][t] for t in second_half_gws]) <= remaining_bb_second,
                "Max_BenchBoost_Second_Half",
            )

        if self.bench_boost_gw > 0:
            bb_internal = self.bench_boost_gw - self.start_gw + 1
            if 1 <= bb_internal <= self.T:
                self.prob += (
                    self.variables['bench_boost'][bb_internal] == 1,
                    f"Force_BenchBoost_GW{self.bench_boost_gw}",
                )
                same_half_bb = (
                    first_half_gws
                    if self.bench_boost_gw <= CHIP_WINDOWS['first_half'][1]
                    else second_half_gws
                )
                for t in same_half_bb:
                    if t != bb_internal:
                        self.prob += (
                            self.variables['bench_boost'][t] == 0,
                            f"No_BenchBoost_Other_GW{self.start_gw + t - 1}",
                        )
                logger.debug("  Bench Boost forced on GW %d", self.bench_boost_gw)

        for t in gameweeks:
            actual_gw = self.start_gw + t - 1
            if t in bb_blocked_internal:
                self.prob += (
                    self.variables['bench_boost'][t] == 0,
                    f"No_BenchBoost_Blocked_GW{actual_gw}",
                )
            self.prob += (
                self.variables['wildcard'][t] + self.variables['bench_boost'][t] <= 1,
                f"AtMost_One_Chip_WC_BB_{t}",
            )

            # Linearise bench_boost_points[t] = bench_boost[t] * extra_points_from_bb(t)
            pts_list = sorted(
                [self._effective_xp(p, actual_gw) for p in players if (p, actual_gw) in expected_points],
                reverse=True,
            )
            top4_sum = sum(pts_list[:4])
            top11_sum = sum(pts_list[:11])
            cap_max = pts_list[0] if pts_list else 0.0
            tc_mult = 2.0 if actual_gw == self.triple_captain_gw else 1.0
            M_bb = max(
                0.0,
                bench_complement * top4_sum + lineup_complement * (top11_sum + tc_mult * cap_max),
            )
            bb_extra_terms = []
            for p in players:
                if (p, actual_gw) not in expected_points:
                    continue
                E_pt = self._effective_xp(p, actual_gw)
                if E_pt <= 0:
                    continue
                bb_extra_terms.append(
                    bench_complement * E_pt * (self.variables['x'][(p, t)] - self.variables['y'][(p, t)])
                )
                if lineup_complement != 0.0:
                    bb_extra_terms.append(lineup_complement * E_pt * self.variables['y'][(p, t)])
                    bb_extra_terms.append(tc_mult * lineup_complement * E_pt * self.variables['c'][(p, t)])

            self.prob += (
                self.variables['bench_boost_points'][t] <= pulp.lpSum(bb_extra_terms),
                f"BenchBoost_Points_Expr_{t}",
            )
            self.prob += (
                self.variables['bench_boost_points'][t] <= M_bb * self.variables['bench_boost'][t],
                f"BenchBoost_Points_Active_{t}",
            )

        if self.triple_captain_gw > 0:
            tc_internal = self.triple_captain_gw - self.start_gw + 1
            if 1 <= tc_internal <= self.T:
                self.prob += (
                    self.variables['wildcard'][tc_internal] == 0,
                    f"No_Wildcard_TripleCaptain_GW{self.triple_captain_gw}",
                )
                logger.debug("  Wildcard blocked in GW %d (Triple Captain)", self.triple_captain_gw)

        for fh_gw in self.free_hit_gws:
            fh_internal = fh_gw - self.start_gw + 1
            if 1 <= fh_internal <= self.T:
                self.prob += (
                    self.variables['wildcard'][fh_internal] == 0,
                    f"No_Wildcard_FreeHit_GW{fh_gw}",
                )
                logger.debug("  Wildcard blocked in GW %d (Free Hit)", fh_gw)

        M_transfers = 15
        for t in gameweeks:
            self.prob += (
                self.variables['penalty_transfers'][t]
                >= self.variables['u'][t] - self.variables['A'][t] - M_transfers * self.variables['wildcard'][t],
                f"Penalty_Lower_Bound_{t}",
            )
            self.prob += (
                self.variables['penalty_transfers'][t] <= self.variables['u'][t],
                f"Penalty_Upper_Bound_{t}",
            )
            self.prob += (
                self.variables['penalty_transfers'][t] <= M_transfers * (1 - self.variables['wildcard'][t]),
                f"Penalty_Wildcard_Zero_{t}",
            )

        for t in gameweeks:
            self.prob += (
                self.variables['first_gw_penalty_transfers'][t] <= self.variables['u'][t],
                f"First_GW_Penalty_Upper_{t}",
            )
            self.prob += (
                self.variables['first_gw_penalty_transfers'][t] <= M_transfers * (1 - self.variables['wildcard'][t]),
                f"First_GW_Penalty_Wildcard_Zero_{t}",
            )
            self.prob += (
                self.variables['first_gw_penalty_transfers'][t] >= self.variables['u'][t] - M_transfers * self.variables['wildcard'][t],
                f"First_GW_Penalty_Lower_{t}",
            )

        logger.debug("Chip constraints added")

    def _add_no_transfer_constraints(self) -> None:
        """Forbid regular transfers in the gameweeks the manager wants to roll.

        One constraint per gameweek, `u[t] <= 15 * wildcard[t]`: with the wildcard
        off, the transfer count is pinned at zero and add_transfer_banking_constraints
        banks the free transfer forward on its own (A[t+1] <= A[t] + 1, capped at
        MAX_FREE_TRANSFERS); with the wildcard on, the bound is slack and the
        rebuild goes ahead — a wildcard's moves are not transfers in the FPL sense,
        and "don't transfer this week" has never meant "don't wildcard this week".
        Free Hit weeks already have s == r == 0 from add_squad_flow_constraints, so
        the bound is redundant there rather than contradictory.

        Adds no variables, deliberately: extra binaries at horizon 19 are what push
        CBC past the feasibility-pump cliff (see extract_solution's ledger note).

        Gameweeks outside the horizon are skipped, same as force_wildcard_gw.
        """
        for actual_gw in sorted(set(self.no_transfer_gws)):
            t = actual_gw - self.start_gw + 1
            if not 1 <= t <= self.T:
                continue
            self.prob += (
                self.variables['u'][t] <= TOTAL_SQUAD_SIZE * self.variables['wildcard'][t],
                f"No_Transfer_GW{actual_gw}",
            )
            logger.debug("  No regular transfers in GW %d (transfer rolls)", actual_gw)

        for actual_gw, count in sorted(self.rolled_transfers.items()):
            t = actual_gw - self.start_gw + 1
            if not 1 <= t <= self.T or count < 0:
                continue
            self.prob += (
                self.variables['u'][t]
                <= self.variables['A'][t] - count + (TOTAL_SQUAD_SIZE + count) * self.variables['wildcard'][t],
                f"Roll_Transfers_GW{actual_gw}",
            )
            # Zero out penalty_transfers across the window that builds A[t] so the MILP
            # cannot pay a phantom -4 hit on a free transfer in an earlier gameweek just
            # to manufacture a fake banked transfer for GW `actual_gw`.
            first_no_hit_t = t if count <= 1 else 1
            for s in range(first_no_hit_t, t + 1):
                self.prob += (
                    self.variables['penalty_transfers'][s] == 0,
                    f"Roll_No_Phantom_Hit_GW{actual_gw}_{s}",
                )
            logger.debug("  Roll at least %d free transfer(s) in GW %d", count, actual_gw)

    def build_model(self) -> None:
        """Build the complete MILP model."""
        logger.debug("Building complete MILP model")

        self.prob = pulp.LpProblem("FPL_Optimization", pulp.LpMaximize)
        self.create_decision_variables()
        self.create_objective()
        self.add_squad_flow_constraints()
        self.add_transfer_banking_constraints()
        self.add_squad_composition_constraints()
        self.add_budget_constraints()
        self.add_lineup_constraints()
        self.add_chip_constraints()
        self.add_advanced_constraints()
        self._add_no_transfer_constraints()

        logger.debug("MILP model built: %d vars, %d constraints",
                     len(self.prob.variables()), len(self.prob.constraints))

    def solve(
        self,
        time_limit: Optional[int] = None,
        threads: Optional[int] = None,
        mip_gap: Optional[float] = None,
    ) -> bool:
        """
        Solve the MILP model.

        Args:
            time_limit: Maximum solving time in seconds.
            threads: CBC worker threads. None leaves CBC's default (1). Only set
                this when scenarios are solved one at a time — when scenarios run
                in parallel processes, threads must stay 1 or the processes
                oversubscribe the CPU and every solve gets slower.
            mip_gap: Relative optimality gap to stop at (e.g. 0.005 = 0.5%).
                None solves to proven optimality or the time limit.

        Returns:
            True if a usable solution was found, False otherwise.

        Note:
            True does not mean "proven optimal". CBC reports LpStatusOptimal both
            for a proven optimum and for a feasible incumbent it was still
            improving when the time limit fired; the two are only distinguishable
            via `prob.sol_status`. `self.proven_optimal` records which one it was.
        """
        logger.debug("Solving MILP with %s", self.solver_name)

        if self.prob is None:
            raise ValueError("Model must be built before solving")

        if self.solver_name.upper() == 'HIGHS':
            from fpl.highs_fast import solve_fpl_highs_exact

            ok = solve_fpl_highs_exact(
                self,
                time_limit=time_limit,
                threads=threads or self.solver_threads,
                mip_gap=mip_gap,
            )
            status = pulp.LpStatus[self.prob.status]
            logger.debug("Solver status: %s (proven optimal: %s)", status, self.proven_optimal)
            if ok and self.prob.status == pulp.LpStatusOptimal:
                if not self.proven_optimal:
                    logger.debug(
                        "Time limit reached — returning best incumbent (%.2f), search was not complete",
                        pulp.value(self.prob.objective),
                    )
                else:
                    logger.debug("Optimal objective value: %.2f", pulp.value(self.prob.objective))
                return True
            logger.warning("No optimal solution found")
            return False

        options = [f"ratio {mip_gap}"] if mip_gap is not None else []
        kwargs = {'msg': 0, 'timeLimit': time_limit}
        if threads is not None:
            kwargs['threads'] = threads

        if self.solver_name.upper() == 'GUROBI':
            solver = pulp.GUROBI_CMD(msg=0, timeLimit=time_limit)
        else:
            solver = pulp.PULP_CBC_CMD(options=options, **kwargs)

        self.prob.solve(solver)
        status = pulp.LpStatus[self.prob.status]
        self.proven_optimal = self.prob.sol_status == pulp.LpSolutionOptimal
        logger.debug("Solver status: %s (proven optimal: %s)", status, self.proven_optimal)

        if self.prob.status == pulp.LpStatusOptimal:
            if not self.proven_optimal:
                logger.debug(
                    "Time limit reached — returning best incumbent (%.2f), search was not complete",
                    pulp.value(self.prob.objective),
                )
            else:
                logger.debug("Optimal objective value: %.2f", pulp.value(self.prob.objective))
            return True
        else:
            logger.warning("No optimal solution found")
            return False

    def extract_solution(self) -> Dict:
        """
        Extract the solution from the solved model.

        Returns:
            Dictionary with objective_value, start_gw, squads, lineups, captains,
            transfers, bank, chips (including 'triple_captain' when applicable).
        """
        if self.prob.status != pulp.LpStatusOptimal:
            raise ValueError("Model must be solved optimally before extracting solution")

        logger.debug("Extracting solution")

        wc_penalty_applied = 0.0
        for t in range(1, self.T + 1):
            if _on(self.variables['wildcard'][t]):
                wc_penalty_applied += self._wildcard_early_penalty(t)

        wc_hit_offset_applied = sum(
            -offset
            for t, offset in getattr(self, '_wc_hit_offsets', {}).items()
            if t in self.variables.get('wildcard', {}) and _on(self.variables['wildcard'][t])
        )
        low_xp_penalty_applied = sum(
            -LOW_XP_STARTER_PENALTY
            for p, t in getattr(self, '_low_xp_starter_pairs', [])
            if (p, t) in self.variables.get('y', {}) and _on(self.variables['y'][(p, t)])
        )
        future_transfer_penalty_applied = (
            sum(
                -self.future_gw_transfer_penalty * _count(self.variables['first_gw_penalty_transfers'][t])
                for t in range(2, self.T + 1)
                if t in self.variables.get('first_gw_penalty_transfers', {})
            )
            if getattr(self, 'future_gw_transfer_penalty', 0)
            else 0.0
        )
        round_trip_penalty_applied = (
            sum(
                -self.round_trip_penalty * float(pulp.value(self.variables['round_trip_excess'][p]) or 0.0)
                for p in self.players['element'].tolist()
                if p in self.variables.get('round_trip_excess', {})
            )
            if getattr(self, '_round_trip_penalty_active', False)
            else 0.0
        )
        wasted_5ft_penalty_applied = (
            sum(
                -self.wasted_5ft_penalty * float(pulp.value(self.variables['wasted_5th_ft'][t]) or 0.0)
                - FREE_TRANSFER_BANKING_TIEBREAKER * float(pulp.value(self.variables['A'][t]) or 0.0)
                for t in range(1, self.T + 1)
                if t in self.variables.get('wasted_5th_ft', {})
            )
            if getattr(self, '_wasted_5ft_penalty_active', False)
            else 0.0
        )
        fodder_penalty_applied = sum(
            pen
            for p, t, pen in getattr(self, '_fodder_penalty_terms', [])
            if (p, t) in self.variables.get('x', {}) and _on(self.variables['x'][(p, t)])
        )
        fodder_bench_tb_applied = sum(
            -tb
            for p, t, tb in getattr(self, '_fodder_bench_tiebreaker_terms', [])
            if (
                (p, t) in self.variables.get('x', {})
                and _on(self.variables['x'][(p, t)])
                and not _on(self.variables['y'][(p, t)])
            )
        )

        solution = {
            'objective_value': (
                float(pulp.value(self.prob.objective))
                + wc_penalty_applied
                + wc_hit_offset_applied
                + low_xp_penalty_applied
                + future_transfer_penalty_applied
                + round_trip_penalty_applied
                + wasted_5ft_penalty_applied
                + fodder_penalty_applied
                + fodder_bench_tb_applied
            ),
            'start_gw': self.start_gw,
            'squads': {},
            'lineups': {},
            'captains': {},
            'vice_captains': {},
            'transfers': {},
            'bank': {},
            'chips': {},
        }

        players = self.players['element'].tolist()
        gameweeks = list(range(1, self.T + 1))

        for t in gameweeks:
            squad = [p for p in players if _on(self.variables['x'][(p, t)])]
            solution['squads'][t] = squad

        for t in gameweeks:
            starters = [p for p in players if _on(self.variables['y'][(p, t)])]
            squad = [p for p in players if _on(self.variables['x'][(p, t)])]
            bench = [p for p in squad if p not in starters]
            solution['lineups'][t] = {'starters': starters, 'bench': bench}

        forced_vc_by_gw = {}
        for pid, gws in self.forced_vice_captain_players:
            for gw in gws:
                if gw not in forced_vc_by_gw:
                    forced_vc_by_gw[gw] = pid

        for t in gameweeks:
            captain = [p for p in players if _on(self.variables['c'][(p, t)])]
            if captain:
                solution['captains'][t] = captain[0]

        # On a Bench Boost gameweek, starters and bench score identically (1.0x), so
        # the MILP is indifferent between starting a 5.0-xP player vs a 4.2-xP backup
        # of the same position. Break that tie canonically so the displayed starting XI
        # always fields the higher-projected players (respecting any forced starts/bench).
        if self.players is not None and 'position' in self.players.columns:
            pos_map_bb = dict(zip(self.players['element'], self.players['position']))
            for t in gameweeks:
                actual_gw = self.start_gw + t - 1
                is_bb_t = (
                    (self.bench_boost_gw > 0 and actual_gw == self.bench_boost_gw)
                    or ('bench_boost' in self.variables and _on(self.variables['bench_boost'][t]))
                )
                if not is_bb_t or actual_gw in self.free_hit_gws:
                    continue
                forced_st = self._forced_starter_ids_for_gw(actual_gw)
                forced_bn = self._forced_bench_ids_for_gw(actual_gw)
                cap_id = solution['captains'].get(t)
                starters = list(solution['lineups'][t]['starters'])
                bench = list(solution['lineups'][t]['bench'])
                changed = True
                while changed:
                    changed = False
                    for p_b in list(bench):
                        if p_b in forced_bn:
                            continue
                        pos = pos_map_bb.get(p_b)
                        xp_b = self._effective_xp(p_b, actual_gw)
                        swappable = [
                            p_s for p_s in starters
                            if pos_map_bb.get(p_s) == pos and p_s not in forced_st and p_s != cap_id
                        ]
                        if not swappable:
                            continue
                        worst_s = min(swappable, key=lambda p_s: self._effective_xp(p_s, actual_gw))
                        if xp_b > self._effective_xp(worst_s, actual_gw) + 1e-6:
                            starters = [p_b if p == worst_s else p for p in starters]
                            bench = [worst_s if p == p_b else p for p in bench]
                            changed = True
                            break
                solution['lineups'][t] = {'starters': [p for p in players if p in set(starters)], 'bench': [p for p in players if p in set(bench)]}

        # Use the constrained balances to check affordability during bench folding.
        # Rounded to the nearest tenth: prices are whole tenths, so anything else is
        # floating-point noise from the LP relaxation.
        for t in gameweeks:
            value = self.variables['bank'][t].varValue
            solution['bank'][t] = round(float(value)) if value is not None else None

        # Fold post-Wildcard transfers of bench-only players back into the Wildcard week.
        # Because bench players contribute 0 points outside Bench Boost and regular free
        # transfers carry 0 cost inside the mip_gap band, the solver can leave an owned or
        # placeholder player on the Wildcard bench and spend free transfers 1-4 weeks later
        # to bring in his real replacement without ever starting him in between.
        absorbed_any = self._absorb_wildcard_bench_transfers(solution)

        forced_vc_by_gw = {}
        for pid, gws in self.forced_vice_captain_players:
            for gw in gws:
                if gw not in forced_vc_by_gw:
                    forced_vc_by_gw[gw] = pid

        for t in gameweeks:
            actual_gw = self.start_gw + t - 1
            forced_vc = forced_vc_by_gw.get(actual_gw)
            starters = solution['lineups'][t]['starters']
            cap_id = solution['captains'].get(t)
            if forced_vc is not None and forced_vc in starters and forced_vc != cap_id:
                solution['vice_captains'][t] = forced_vc
            else:
                other_starters = [p for p in starters if p != cap_id]
                if other_starters and hasattr(self, 'expected_points') and self.expected_points:
                    solution['vice_captains'][t] = max(
                        other_starters,
                        key=lambda p: self.expected_points.get((p, actual_gw), 0.0),
                    )
                elif other_starters:
                    solution['vice_captains'][t] = other_starters[0]

        # Replay the free-transfer ledger from the actual squad transitions, spending
        # free transfers before taking hits. Reading transitions from `solution['squads']`
        # (rather than raw `s`/`r` variables) both reflects any Wildcard bench transfers
        # absorbed above and gives the exact transfers shown to the manager.
        fh_internal_gws = {
            gw - self.start_gw + 1
            for gw in self.free_hit_gws
            if 1 <= gw - self.start_gw + 1 <= self.T
        }
        transfers_in_by_t = {}
        transfers_out_by_t = {}
        for t in gameweeks:
            if t in fh_internal_gws:
                transfers_in_by_t[t] = []
                transfers_out_by_t[t] = []
                continue
            prev_set = set(self.initial_squad or []) if t == 1 else set(solution['squads'][t - 1])
            curr_set = set(solution['squads'][t])
            transfers_in_by_t[t] = [p for p in players if p in curr_set and p not in prev_set]
            transfers_out_by_t[t] = [p for p in players if p in prev_set and p not in curr_set]

        if 'value' in self.players.columns:
            # Independently replay the final transfers, including folded moves.
            # Free Hits have no permanent transfers; their cash is reported separately.
            price = dict(zip(self.players['element'], self.players['value']))
            sale = self.sale_prices()
            cash = self.opening_bank()
            for t in gameweeks:
                for p in transfers_out_by_t[t]:
                    cash += sale[p]
                    sale[p] = price[p]
                cash -= sum(price[p] for p in transfers_in_by_t[t])
                if cash < -1e-6:
                    raise ValueError(f"Unaffordable transfer plan in GW{self.start_gw + t - 1}")
                solution['bank'][t] = round(cash)

        honest_available = {}
        honest_paid = {}
        available = self.initial_transfers
        for t in gameweeks:
            honest_available[t] = available
            raw_u = _count(self.variables['u'][t])
            has_sr = any(_on(self.variables['s'][(p, t)]) or _on(self.variables['r'][(p, t)]) for p in players)
            used = len(transfers_in_by_t[t]) if (has_sr or transfers_in_by_t[t] or transfers_out_by_t[t]) else raw_u
            if _on(self.variables['wildcard'][t]) or t in fh_internal_gws:
                # Both chips make the gameweek's transfers free and leave the balance
                # untouched, matching Transfer_Banking_Wildcard_* / FreeHit_Transfer_Preserve.
                honest_paid[t] = 0
                continue
            honest_paid[t] = max(0, used - available)
            available = min(MAX_FREE_TRANSFERS, available - min(used, available) + 1)

        if absorbed_any:
            milp_paid_total = sum(
                _count(self.variables['penalty_transfers'][t])
                for t in gameweeks
                if (self.start_gw + t - 1) not in self.free_hit_gws
            )
            honest_paid_total = sum(honest_paid.values())
            if honest_paid_total != milp_paid_total:
                solution['objective_value'] += TRANSFER_PENALTY_POINTS * (honest_paid_total - milp_paid_total)

        for t in gameweeks:
            transfers_in = transfers_in_by_t[t]
            transfers_out = transfers_out_by_t[t]
            raw_u = _count(self.variables['u'][t])
            has_sr = any(_on(self.variables['s'][(p, t)]) or _on(self.variables['r'][(p, t)]) for p in players)
            transfers_used = len(transfers_in) if (has_sr or transfers_in or transfers_out) else raw_u
            free_transfers_available = honest_available[t]
            wildcard_active = _on(self.variables['wildcard'][t])
            paid_transfers = honest_paid[t]
            free_transfers = transfers_used - paid_transfers

            solution['transfers'][t] = {
                'in': transfers_in,
                'out': transfers_out,
                'count': transfers_used,
                'free_transfers': free_transfers,
                'paid_transfers': paid_transfers,
                'available_transfers': free_transfers_available,
                'wildcard_active': wildcard_active,
            }

        for t in gameweeks:
            chips_used = []
            if _on(self.variables['wildcard'][t]):
                chips_used.append('wildcard')
            actual_gw = self.start_gw + t - 1
            if actual_gw == self.bench_boost_gw or (
                'bench_boost' in self.variables and _on(self.variables['bench_boost'][t])
            ):
                chips_used.append('bench_boost')
            if actual_gw == self.triple_captain_gw:
                chips_used.append('triple_captain')
            if actual_gw in self.free_hit_gws:
                chips_used.append('free_hit')
            solution['chips'][t] = chips_used

        logger.debug("Solution extracted successfully")
        return solution

    def _absorb_wildcard_bench_transfers(self, solution: Dict) -> bool:
        """
        Fold post-Wildcard transfers of bench-only players back into the Wildcard week.

        If a Wildcard is played in internal gameweek `t_wc` and a player `p_out` sits on
        the bench in every gameweek `t_wc .. t - 1` (never starting and never used on a
        Bench Boost) before being transferred out in gameweek `t` for a same-position
        player `p_in`, replace `p_out` with `p_in` from `t_wc` onward whenever `p_in` is
        affordable and respects the 3-per-club limit across `t_wc .. t - 1`.
        """
        if (
            self.players is None
            or 'position' not in self.players.columns
            or 'value' not in self.players.columns
            or 'wildcard' not in self.variables
        ):
            return False

        gameweeks = list(range(1, self.T + 1))
        wc_gws = [t for t in gameweeks if t in self.variables['wildcard'] and _on(self.variables['wildcard'][t])]
        if not wc_gws:
            return False

        fh_internal_gws = {
            gw - self.start_gw + 1
            for gw in self.free_hit_gws
            if 1 <= gw - self.start_gw + 1 <= self.T
        }
        bb_internal_gws = {
            t
            for t in gameweeks
            if (self.bench_boost_gw > 0 and self.start_gw + t - 1 == self.bench_boost_gw)
            or ('bench_boost' in self.variables and _on(self.variables['bench_boost'][t]))
        }
        pos_map = dict(zip(self.players['element'], self.players['position']))
        buy_price = {int(p): float(v) for p, v in zip(self.players['element'], self.players['value'])}
        sell_price = self.sale_prices()
        banned_set = set(self.banned_players or [])
        no_buy_set = set(self.no_buy_players or [])
        squads = solution['squads']
        lineups = solution['lineups']
        banks = solution['bank']

        absorbed_by_gw: Dict[int, List[int]] = {}

        for t_wc in wc_gws:
            pre_wc_squad = set(self.initial_squad or []) if t_wc == 1 else set(squads[t_wc - 1])
            originals = set(self.initial_squad or [])
            for m in range(1, t_wc):
                originals.intersection_update(squads[m])
            for t in range(t_wc + 1, self.T + 1):
                if t in wc_gws:
                    break
                if t in fh_internal_gws:
                    continue
                if any(m in bb_internal_gws for m in range(t_wc, t)):
                    break

                outs_t = [p for p in squads[t - 1] if p not in squads[t]]
                ins_t = [p for p in squads[t] if p not in squads[t - 1]]
                if not outs_t or not ins_t:
                    continue

                bench_outs = []
                for p_out in outs_t:
                    is_bench_only = True
                    for m in range(t_wc, t):
                        if p_out not in squads[m]:
                            is_bench_only = False
                            break
                        if m in fh_internal_gws:
                            continue
                        actual_gw_m = self.start_gw + m - 1
                        if (
                            p_out in lineups[m]['starters']
                            or p_out in self._forced_bench_ids_for_gw(actual_gw_m)
                            or p_out in self._forced_squad_ids_for_gw(actual_gw_m)
                        ):
                            is_bench_only = False
                            break
                    if is_bench_only:
                        bench_outs.append(p_out)

                if not bench_outs:
                    continue

                # Absorb cash-releasing moves first so the freed bank can fund
                # slight bench upgrades in the same or later gameweeks.
                bench_outs.sort(
                    key=lambda p: sell_price[p] if p in originals else buy_price[p],
                    reverse=True,
                )
                used_ins = set()
                for p_out in bench_outs:
                    pos = pos_map.get(p_out)
                    out_val = sell_price[p_out] if p_out in originals else buy_price[p_out]
                    if out_val < buy_price[p_out] and any(t_wc < m < t for m in fh_internal_gws):
                        # An earlier sale could remove a discount the intervening FH needs.
                        continue
                    candidates = [
                        p_in for p_in in ins_t
                        if p_in not in used_ins
                        and pos_map.get(p_in) == pos
                        and p_in not in banned_set
                        and p_in not in no_buy_set
                        and p_in not in pre_wc_squad
                        and all(p_in not in squads[m] for m in range(t_wc, t))
                        and all(p_in not in self._banned_squad_ids_for_gw(self.start_gw + m - 1) for m in range(t_wc, t))
                    ]
                    candidates.sort(
                        key=lambda p: (
                            buy_price.get(p, 0.0),
                            -sum(self._effective_xp(p, self.start_gw + m - 1) for m in range(t_wc, t)),
                        )
                    )
                    for p_in in candidates:
                        delta_before = out_val - buy_price.get(p_in, 0.0)
                        # From t onward the same players have been sold/bought
                        # and the bank is identical, including for repurchases.
                        if any(
                            banks.get(m) is not None and banks[m] + delta_before < -1e-6
                            for m in range(t_wc, t)
                        ):
                            continue
                        club_in = self._club_of(p_in)
                        if club_in is not None and any(
                            m not in fh_internal_gws
                            and sum(1 for p in squads[m] if p != p_out and self._club_of(p) == club_in) >= MAX_PLAYERS_PER_CLUB
                            for m in range(t_wc, t)
                        ):
                            continue
                        if any(
                            m not in fh_internal_gws
                            and (
                                self._effective_xp(p_in, self.start_gw + m - 1) <= 0.0
                                or (
                                    m > t_wc
                                    and self._effective_xp(p_in, self.start_gw + m - 1)
                                    < self._effective_xp(p_out, self.start_gw + m - 1) - 0.5
                                )
                            )
                            for m in range(t_wc, t)
                        ):
                            continue

                        used_ins.add(p_in)
                        for m in range(t_wc, t):
                            squads[m] = [p_in if p == p_out else p for p in squads[m]]
                            if m not in fh_internal_gws:
                                lineups[m]['bench'] = [p_in if p == p_out else p for p in lineups[m]['bench']]
                                absorbed_by_gw.setdefault(m, []).append(p_in)
                            if banks.get(m) is not None:
                                banks[m] = round(banks[m] + delta_before)
                        break

        # If an absorbed player on the bench in week `m` has higher expected points than
        # a non-forced, non-captain starter of the same position in week `m`, swap them
        # so the lineup never benches a higher-projected player of the same position.
        lineup_weight = 1.0 - self.sub_probability
        bench_weight = (11.0 * self.sub_probability) / 4.0 if self.sub_probability > 0 else 0.0
        net_starter_weight = lineup_weight - bench_weight

        for m, absorbed_pids in sorted(absorbed_by_gw.items()):
            if m in fh_internal_gws or m in bb_internal_gws:
                continue
            actual_gw_m = self.start_gw + m - 1
            forced_starters = self._forced_starter_ids_for_gw(actual_gw_m)
            forced_bench = self._forced_bench_ids_for_gw(actual_gw_m)
            cap_id = solution['captains'].get(m)

            for p_in in absorbed_pids:
                if p_in not in lineups[m]['bench'] or p_in in forced_bench:
                    continue
                if (p_in, actual_gw_m) not in (self.expected_points or {}):
                    if self.club_gameweeks is None:
                        continue
                    club = self._club_of(p_in)
                    if club is not None and actual_gw_m not in self.club_gameweeks.get(club, set()):
                        continue
                xp_in = self._effective_xp(p_in, actual_gw_m)
                if self.hit_xp_threshold is not None and xp_in <= self.hit_xp_threshold:
                    continue
                pos = pos_map.get(p_in)
                swappable_starters = [
                    p_s for p_s in lineups[m]['starters']
                    if pos_map.get(p_s) == pos
                    and p_s not in forced_starters
                    and p_s != cap_id
                ]
                if not swappable_starters:
                    continue
                worst_starter = min(swappable_starters, key=lambda p_s: self._effective_xp(p_s, actual_gw_m))
                xp_worst = self._effective_xp(worst_starter, actual_gw_m)
                if xp_in > xp_worst + 1e-6:
                    lineups[m]['starters'] = [p_in if p == worst_starter else p for p in lineups[m]['starters']]
                    lineups[m]['bench'] = [worst_starter if p == p_in else p for p in lineups[m]['bench']]
                    solution['objective_value'] += net_starter_weight * (xp_in - xp_worst)

        return bool(absorbed_by_gw)
