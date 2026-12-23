"""
FastAPI wrapper for fpl-solver — serves the optimization pipeline as a REST API.

Deployed on GCP Cloud Run. Accepts JSON config payloads, runs the solver
pipeline (data fetch → predictions → MILP optimization), and returns
structured results for the fpl-lad frontend.

Endpoints:
    POST /api/optimize  — run solver with given config
    GET  /api/squad     — fetch and return a user's current squad
    GET  /api/health    — health check
"""

import concurrent.futures
from contextlib import asynccontextmanager
import hmac
import logging
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import pandas as pd
import requests
from fastapi import FastAPI, Header, HTTPException, Query, Response
from starlette.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

try:
    from supabase import create_client as _create_supabase
    _SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
    _SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_KEY", "")
    _supabase = _create_supabase(_SUPABASE_URL, _SUPABASE_KEY) if _SUPABASE_URL and _SUPABASE_KEY else None
except Exception:
    _SUPABASE_URL = ""
    _SUPABASE_KEY = ""
    _supabase = None

_DEFAULT_SUPABASE = _supabase

_CRON_SECRET = os.environ.get("CRON_SECRET", "")

from fpl import api, config as cfg, proxy_predict
from fpl.predict import generate_predictions, generate_team_predictions
from fpl.solver import FPLSolver, FPL_TRANSFER_COST, TRANSFER_PENALTY_POINTS
from fpl.lineup_tiebreaker import (
    DEFAULT_LINEUP_TEMPLATE_BONUS,
    apply_template_tiebreaker_to_free_hit,
    apply_template_tiebreaker_to_solution,
    build_template_bonus_map,
)
from fpl.free_hit import (
    CHIP_WINDOWS,
    generate_chip_scenarios, FreeHitPlans,
    build_free_hit_bench_fodder_df, needs_main_pool_bench_fodder,
    triple_captain_candidate_gws, find_best_triple_captain_gw,
    bench_boost_candidate_gws, find_best_bench_boost_gw,
)
from fpl.watchlist import (
    create_watchlist,
    apply_price_bucket_filter,
    zero_ineligible_squad_predictions,
)
from fpl.scenario_runner import build_solver, solve_scenarios

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# How many top-scored (FH plan, BB GW, TC GW) candidates get re-solved as full
# MILPs during the post-hoc chip placement — see run.py's mirror of this for
# the rationale (find_best_bench_boost_gw / find_best_triple_captain_gw in
# fpl/free_hit.py). Cut from 5 to 3 on 2026-09-05 as part of the solve-time
# work: the re-solve exists to catch BB's bench approximation, and the top-3
# candidates were the only ones ever observed winning.
CHIP_RESELECT_TOP_K = 3

# Players the solver will never recommend buying on its own (e.g. rotation risk
# with a returning starter), while leaving managers who already own them — or
# who explicitly asked for them via extra_players / forced_lineup — completely
# untouched with their normal predictions.
NO_BUY_PLAYERS: set[int] = set()

# Per-player, per-gameweek explicit xP overrides (`{player_id: {gw: xp}}`).
# Replaces only the listed gameweeks for that player; any gameweek not listed
# keeps the player's normal baseline prediction. Overridden players are also
# added to the solver's candidate pool so they are eligible to buy even if they
# have not yet met the recent-starts threshold.
# 6 = William Saliba (Arsenal): 0.5 in GW11, 0.6x of Gabriel (4) in GW12-38 (rotation risk with Konsa).
# 31 = Ezri Konsa (Arsenal): 1.1x of Saliba (6) in GW14-38 (rotation risk with Saliba).
GW_POINT_OVERRIDES: dict[int, dict[int, float]] = {
    6: {
        11: 0.5, 12: 3.1, 13: 3.5, 14: 3.5, 15: 3.4, 16: 3.4,
        17: 3.1, 18: 3.1, 19: 3.6, 20: 3.4, 21: 3.1, 22: 3.4,
        23: 2.9, 24: 3.5, 25: 3.1, 26: 3.6, 27: 3.5, 28: 3.6,
        29: 3.5, 30: 3.6, 31: 3.1, 32: 3.4, 33: 3.5, 34: 3.4,
        35: 3.5, 36: 3.6, 37: 3.5, 38: 3.5,
    },
    31: {
        14: 3.8, 15: 3.8, 16: 3.8,
        17: 3.5, 18: 3.5, 19: 3.9, 20: 3.8, 21: 3.5, 22: 3.8,
        23: 3.2, 24: 3.9, 25: 3.5, 26: 3.9, 27: 3.8, 28: 3.9,
        29: 3.8, 30: 3.9, 31: 3.5, 32: 3.8, 33: 3.8, 34: 3.8,
        35: 3.8, 36: 3.9, 37: 3.8, 38: 3.9,
    },
}

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Pre-warm static caches in a daemon thread on Cloud Run startup so the very
    # first request on a newly-started container overlaps or skips cold data paging.
    if _SUPABASE_URL and _SUPABASE_KEY and _supabase is _DEFAULT_SUPABASE:
        def _bg_warm() -> None:
            try:
                boot = api.fetch_bootstrap_data()
                _warm_data_and_configs_parallel(boot)
            except Exception:
                logger.debug("Background startup cache warm skipped", exc_info=True)

        threading.Thread(target=_bg_warm, name="solver-cache-warm", daemon=True).start()
    yield


app = FastAPI(title="fpl-solver API", version="1.0.0", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory cache for expensive FPL API data
# ---------------------------------------------------------------------------
_gw_data_cache: dict[str, Any] = {"data": None, "fetched_at": 0.0}
_gw_data_lock = threading.Lock()
GW_DATA_MAX_AGE_HOURS = 4
_STATIC_CONFIG_CACHE: dict[str, Any] = {"solver_config": None, "multipliers": None, "team_tiers": None}


def _use_fast_http_supabase() -> bool:
    """True when using the real live Supabase backend (not an injected unit-test stub)."""
    return _supabase is not None and _supabase is _DEFAULT_SUPABASE and bool(_SUPABASE_URL and _SUPABASE_KEY)


def _get_static_solver_config() -> dict:
    if _STATIC_CONFIG_CACHE["solver_config"] is None:
        _STATIC_CONFIG_CACHE["solver_config"] = cfg.load_config()
    return _STATIC_CONFIG_CACHE["solver_config"]


def _get_static_csvs() -> Tuple[pd.DataFrame, pd.DataFrame]:
    if _STATIC_CONFIG_CACHE["multipliers"] is None:
        _STATIC_CONFIG_CACHE["multipliers"] = pd.read_csv(DATA_DIR / "multipliers.csv")
    if _STATIC_CONFIG_CACHE["team_tiers"] is None:
        _STATIC_CONFIG_CACHE["team_tiers"] = pd.read_csv(DATA_DIR / "team_tiers.csv")
    return _STATIC_CONFIG_CACHE["multipliers"], _STATIC_CONFIG_CACHE["team_tiers"]


GW_DATA_STALE_RETRY_SECONDS = 300


def _get_gw_data(bootstrap: dict) -> pd.DataFrame:
    """Return cached gw_data, or Supabase's daily-synced copy (live FPL only when Supabase is unconfigured)."""
    age_hours = (time.time() - _gw_data_cache["fetched_at"]) / 3600
    if _gw_data_cache["data"] is not None and age_hours < GW_DATA_MAX_AGE_HOURS:
        logger.info("Using cached gw_data (%.1f hours old)", age_hours)
        return _gw_data_cache["data"]

    with _gw_data_lock:
        age_hours = (time.time() - _gw_data_cache["fetched_at"]) / 3600
        if _gw_data_cache["data"] is not None and age_hours < GW_DATA_MAX_AGE_HOURS:
            logger.info("Using cached gw_data (%.1f hours old)", age_hours)
            return _gw_data_cache["data"]

        if _supabase is None:
            logger.info("Fetching gameweek data from FPL API (no Supabase configured)...")
            gw_data = api.fetch_gameweek_data(bootstrap)
        else:
            fast_sb = _use_fast_http_supabase()
            try:
                gw_data = api.fetch_gameweek_data_from_supabase(
                    _supabase,
                    bootstrap,
                    supabase_url=_SUPABASE_URL if fast_sb else "",
                    supabase_key=_SUPABASE_KEY if fast_sb else "",
                )
            except Exception:
                if _gw_data_cache["data"] is not None:
                    logger.warning(
                        "Supabase gw_data refresh failed; keeping cached copy (%.1f hours old) and retrying in %ds",
                        age_hours,
                        GW_DATA_STALE_RETRY_SECONDS,
                        exc_info=True,
                    )
                    _gw_data_cache["fetched_at"] = (
                        time.time() - (GW_DATA_MAX_AGE_HOURS * 3600) + GW_DATA_STALE_RETRY_SECONDS
                    )
                    return _gw_data_cache["data"]
                raise
            if gw_data is None:
                raise RuntimeError("Supabase gw_data loader returned None despite active client")
            logger.info("Using gw_data from Supabase: %d rows", len(gw_data))

        _gw_data_cache["data"] = gw_data
        _gw_data_cache["fetched_at"] = time.time()
        logger.info("Cached gw_data: %d rows", len(gw_data))
        return gw_data


# ---------------------------------------------------------------------------
# Candidate-pool eligibility parameters — shared with fpl-lad
# ---------------------------------------------------------------------------

# The values this filter used before it became configurable. Also what fpl-lad's
# player_eligibility view falls back to, so a missing row degrades identically on
# both sides rather than making them disagree.
ELIGIBILITY_DEFAULTS = {
    "min_hist_pct": 0.6,
    "max_hist_window": 6,
    "min_minutes": 55,
    "absent_streak_games": 2,
    "present_streak_games": 2,
    "extra_players": [],
}
_ELIGIBILITY_CACHE: dict[str, Any] = {"value": None, "fetched_at": 0.0}
ELIGIBILITY_MAX_AGE_SECONDS = 300


def _eligibility_config() -> dict:
    """
    create_watchlist's start-filter parameters, read from app_config.player_eligibility.

    They live in Supabase rather than in this file because fpl-lad reads the same row:
    its `player_eligibility` view reproduces this exact filter in SQL so Alfie's
    prediction rankings show the same players the optimizer would consider. Hardcoding
    0.6 in two languages meant a change here silently left Alfie recommending injured
    squad players on the strength of a per-appearance estimate — which is what happened.
    One row, both readers, no drift.

    Falls back to the defaults on anything unexpected: this must never be the reason a
    solve fails. Cached briefly, since it is read once per solve and changes about never.
    """
    age = time.time() - _ELIGIBILITY_CACHE["fetched_at"]
    if _ELIGIBILITY_CACHE["value"] is not None and age < ELIGIBILITY_MAX_AGE_SECONDS:
        return _ELIGIBILITY_CACHE["value"]

    resolved = dict(ELIGIBILITY_DEFAULTS)
    resolved["extra_players"] = list(ELIGIBILITY_DEFAULTS["extra_players"])
    if _supabase is not None:
        try:
            resp = (
                _supabase.table("app_config")
                .select("value")
                .eq("key", "player_eligibility")
                .maybe_single()
                .execute()
            )
            value = (getattr(resp, "data", None) or {}).get("value") or {}
            if isinstance(value, dict):
                for key, default in ELIGIBILITY_DEFAULTS.items():
                    if key not in value or value[key] is None:
                        continue
                    if isinstance(default, list):
                        if isinstance(value[key], list):
                            resolved[key] = [int(x) for x in value[key]]
                    else:
                        resolved[key] = type(default)(value[key])
        except Exception:
            logger.exception("Could not read app_config.player_eligibility — using defaults")
            resolved = dict(ELIGIBILITY_DEFAULTS)
            resolved["extra_players"] = list(ELIGIBILITY_DEFAULTS["extra_players"])

    _ELIGIBILITY_CACHE["value"] = resolved
    _ELIGIBILITY_CACHE["fetched_at"] = time.time()
    logger.info("Eligibility config: %s", resolved)
    return resolved


# ---------------------------------------------------------------------------
# Standing per-player prediction adjustments
# ---------------------------------------------------------------------------

# app_config.points_multiplier holds the league-wide manual corrections — the owner's
# standing view that the model is wrong about specific players:
#
#     {"enabled": true, "players": {"432": 0.9, "388": 1.2}}
#
# Keys are FPL element ids as strings (JSON object keys always are), values the factor.
# It lives in Supabase rather than in config.yaml because config.yaml is baked into the
# container image: changing a number there means a rebuild and a deploy of two services,
# where this is one row per environment, edited in the dashboard, live on the next run.
# `enabled: false` switches the whole list off without losing it.
#
# These are applied wherever predictions are PRODUCED, never where they are read back —
# see _apply_points_multipliers's callers. The nightly cron bakes them into
# player_predictions, so the table, the solver and Alfie's own SQL all quote the same
# adjusted number; re-applying them on the read path would square every one.
_MULTIPLIER_CACHE: dict[str, Any] = {"value": None, "fetched_at": 0.0}
MULTIPLIER_MAX_AGE_SECONDS = 300


def _global_points_multipliers() -> List["PointsMultiplierEntry"]:
    """
    The standing per-player multipliers from app_config.points_multiplier.

    Empty on anything unexpected — a missing row, a malformed one, an unreadable
    Supabase. Same contract as _eligibility_config: this must never be the reason a
    prediction run or a solve fails, and "no adjustments" is the safe direction to fail
    in, since it is what the model itself says.
    """
    age = time.time() - _MULTIPLIER_CACHE["fetched_at"]
    if _MULTIPLIER_CACHE["value"] is not None and age < MULTIPLIER_MAX_AGE_SECONDS:
        return _MULTIPLIER_CACHE["value"]

    resolved: List[PointsMultiplierEntry] = []
    if _supabase is not None:
        try:
            resp = (
                _supabase.table("app_config")
                .select("value")
                .eq("key", "points_multiplier")
                .maybe_single()
                .execute()
            )
            value = (getattr(resp, "data", None) or {}).get("value") or {}
            if isinstance(value, dict) and value.get("enabled", True):
                for pid, mult in (value.get("players") or {}).items():
                    try:
                        resolved.append(
                            PointsMultiplierEntry(player=int(pid), multiplier=float(mult))
                        )
                    except (TypeError, ValueError) as exc:
                        # One bad entry must not take the other eleven with it, and it
                        # must not be silent either — a typo'd id here is a correction
                        # the owner believes is live and isn't.
                        logger.warning(
                            "app_config.points_multiplier: skipping %r -> %r (%s)",
                            pid, mult, exc,
                        )
        except Exception:
            logger.exception("Could not read app_config.points_multiplier — no adjustments applied")
            resolved = []

    _MULTIPLIER_CACHE["value"] = resolved
    _MULTIPLIER_CACHE["fetched_at"] = time.time()
    if resolved:
        logger.info(
            "Standing points multipliers: %s",
            {e.player: e.multiplier for e in resolved},
        )
    return resolved


# ---------------------------------------------------------------------------
# Solver policy — shared with fpl-lad
# ---------------------------------------------------------------------------

# `wildcard_rate` is the points-per-remaining-gameweek a wildcard must be worth
# before a plan is allowed to spend it; `display_gameweeks` is how much of the plan
# fpl-lad shows and is read on that side. Both live in app_config.solver_policy for
# the same reason player_eligibility does: they are product dials the owner changes
# without a deploy, and two copies of a number are two numbers.
SOLVER_POLICY_DEFAULTS = {
    "display_gameweeks": 5,
    "wildcard_rate": 1.5,
    "free_hit_rate": 0.2,
    "future_gw_transfer_penalty": 0.0,
    "round_trip_penalty": -2.5,
    "wasted_5ft_penalty": -3.0,
    "hit_xp_threshold": 2.0,
    "lineup_template_bonus": DEFAULT_LINEUP_TEMPLATE_BONUS,
}
_POLICY_CACHE: dict[str, Any] = {"value": None, "fetched_at": 0.0}
POLICY_MAX_AGE_SECONDS = 300

# Gameweeks left before a wildcard expires at which it is played no matter what it
# scores. A chip that dies unused is worth strictly less than a mediocre one, and at
# the deadline there is no "wait for a better week" left to trade against — so the
# bar stops applying rather than merely reaching zero, which a tied comparison could
# still fail. 1 = only the expiry gameweek itself.
WILDCARD_FORCE_WITHIN_GWS = 1


def wildcard_bar(current_gw: int, wildcard_gw: int, rate: float) -> dict:
    """
    The bar a wildcard played in `wildcard_gw` has to clear, and whether it is exempt.

    The countdown runs to the CHIP's own deadline — GW19 for a first-half wildcard,
    GW38 for a second-half one — never to the end of the planning horizon. Those
    coincide while the horizon is pinned at GW19 and will come apart the moment it
    rolls; scaling the bar off the horizon would then demand a whole season's worth
    of value from a chip with three gameweeks left to earn it.

    `forced` marks the stretch where the bar stops applying altogether. A chip that
    expires unused is worth strictly less than a mediocre one, and at the deadline
    there is no "wait for a better week" left to weigh against — so this is an exemption
    rather than a bar of zero, which a tie could still fail.
    """
    first_half = wildcard_gw <= CHIP_WINDOWS["first_half"][1]
    deadline = CHIP_WINDOWS["first_half" if first_half else "second_half"][1]
    gameweeks_left = max(1, deadline - current_gw + 1)
    return {
        "first_half": first_half,
        "deadline_gw": deadline,
        "gameweeks_left": gameweeks_left,
        "bar": rate * gameweeks_left,
        "forced": gameweeks_left <= WILDCARD_FORCE_WITHIN_GWS,
    }


def _solver_policy() -> dict:
    """
    Product dials from app_config.solver_policy, defaults on anything unexpected.

    Same contract as _eligibility_config: never the reason a solve fails, cached
    briefly because it is read once per solve and changes about never.
    """
    age = time.time() - _POLICY_CACHE["fetched_at"]
    if _POLICY_CACHE["value"] is not None and age < POLICY_MAX_AGE_SECONDS:
        return _POLICY_CACHE["value"]

    resolved = dict(SOLVER_POLICY_DEFAULTS)
    if _supabase is not None:
        try:
            resp = (
                _supabase.table("app_config")
                .select("value")
                .eq("key", "solver_policy")
                .maybe_single()
                .execute()
            )
            value = (getattr(resp, "data", None) or {}).get("value") or {}
            if isinstance(value, dict):
                for key, default in SOLVER_POLICY_DEFAULTS.items():
                    if key in value and value[key] is not None:
                        resolved[key] = type(default)(value[key])
        except Exception:
            logger.exception("Could not read app_config.solver_policy — using defaults")
            resolved = dict(SOLVER_POLICY_DEFAULTS)

    _POLICY_CACHE["value"] = resolved
    _POLICY_CACHE["fetched_at"] = time.time()
    logger.info("Solver policy: %s", resolved)
    return resolved


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class NonPlayingEntry(BaseModel):
    """One player who won't feature in a set of gameweeks. Mirrors the `non_playing`
    shape in config.yaml so the API contract matches the documented YAML."""
    player: int
    gameweeks: list[int] = Field(default_factory=list)


class ForcedLineupEntry(BaseModel):
    """One player who must be in the starting XI for a set of gameweeks. Mirrors the
    `forced_lineup` shape in config.yaml, same as NonPlayingEntry does for non_playing.

    An entry with no gameweeks is dropped rather than treated as "every gameweek" —
    forcing a start across a whole horizon is a constraint nobody asks for by accident,
    so it has to be spelled out gameweek by gameweek."""
    player: int
    gameweeks: list[int] = Field(default_factory=list)


class ForcedBenchEntry(BaseModel):
    """One player who must be on the bench (in the 15-man squad, not in the starting XI)
    for a set of gameweeks."""
    player: int
    gameweeks: list[int] = Field(default_factory=list)


class ForcedSquadEntry(BaseModel):
    """One player who must be in the 15-man squad for a set of gameweeks, while letting
    the solver decide whether to start or bench them."""
    player: int
    gameweeks: list[int] = Field(default_factory=list)


class ForcedCaptainEntry(BaseModel):
    """One player who must be the captain (and in the starting XI) for a set of gameweeks."""
    player: int
    gameweeks: list[int] = Field(default_factory=list)


class ForcedViceCaptainEntry(BaseModel):
    """One player who must be the vice-captain (in the starting XI, not the captain)
    for a set of gameweeks."""
    player: int
    gameweeks: list[int] = Field(default_factory=list)


class PointsMultiplierEntry(BaseModel):
    """Scale one player's predicted points, every gameweek, by a constant.

    The manual override for "the model is wrong about this player" — above 1.0 to boost,
    below to fade. Mirrors the `points_multiplier` shape in config.yaml, which the CLI
    has always read; this is the same knob reachable over HTTP.

    0 is allowed and means "worth nothing", but `non_playing` is the better way to say
    that: it is per-gameweek and it is what the rest of the pipeline reports on.
    """
    player: int
    multiplier: float = Field(ge=0, le=5)


class SellingPriceEntry(BaseModel):
    """What one player the manager already owns would actually raise if sold.

    FPL never publishes this: a player who has risen sells for his purchase price plus
    half the rise, so it depends on what this particular manager paid. The caller
    normally has it already (it is on the squad card the user confirmed), and sending it
    saves re-deriving it from transfer history here."""
    player: int
    selling_value: float = Field(gt=0, le=30)


class RolledTransferEntry(BaseModel):
    """How many free transfers to leave unused and roll over in a specific gameweek."""
    gw: int
    count: int = Field(ge=0, le=5)


class ForcedFormation(BaseModel):
    """Optional starting-XI outfield formation constraint for the opening gameweek only.

    Any subset of positions may be specified (e.g. `defenders=4` alone, or all three
    `defenders=3, midfielders=5, forwards=2`). Unspecified positions keep standard FPL
    lineup bounds and are chosen freely by the optimizer. Subsequent gameweeks (t >= 2)
    are never constrained by this field."""
    defenders: Optional[int] = Field(default=None, ge=3, le=5)
    midfielders: Optional[int] = Field(default=None, ge=2, le=5)
    forwards: Optional[int] = Field(default=None, ge=1, le=3)

    @model_validator(mode="after")
    def _validate_outfield_total(self) -> "ForcedFormation":
        bounds = {"defenders": (3, 5), "midfielders": (2, 5), "forwards": (1, 3)}
        provided = {
            name: val
            for name, val in (
                ("defenders", self.defenders),
                ("midfielders", self.midfielders),
                ("forwards", self.forwards),
            )
            if val is not None
        }
        if len(provided) == 3:
            total = sum(provided.values())
            if total != 10:
                raise ValueError(
                    f"Forced formation outfield counts must sum to 10 (got "
                    f"{self.defenders}-{self.midfielders}-{self.forwards} = {total})"
                )
        elif len(provided) == 2:
            missing_name = next(k for k in bounds if k not in provided)
            implied = 10 - sum(provided.values())
            lo, hi = bounds[missing_name]
            if not (lo <= implied <= hi):
                raise ValueError(
                    f"Forced formation leaves {implied} {missing_name}, outside FPL's "
                    f"legal range ({lo}–{hi})"
                )
        return self

    def to_position_dict(self) -> Optional[Dict[str, int]]:
        out: Dict[str, int] = {}
        if self.defenders is not None:
            out["DEF"] = self.defenders
        if self.midfielders is not None:
            out["MID"] = self.midfielders
        if self.forwards is not None:
            out["FWD"] = self.forwards
        return out or None


class OptimizeRequest(BaseModel):
    """Input payload for the /api/optimize endpoint."""
    team_id: int
    # 0 is legitimate, not a degenerate input: a manager who has already spent this
    # week's transfer is planning from zero, and any transfer the plan makes in the first
    # gameweek should cost 4 points. The MILP already models it — `A` (transfers_available)
    # is declared lowBound=0 in fpl/solver.py — so only this validator was rejecting it.
    free_transfers: int = Field(ge=0, le=5)
    # 19 = the chip half-season boundary (GW1-19 vs GW20-38, see CHIP_WINDOWS in
    # fpl/free_hit.py) — the default and ceiling both reach exactly that far from
    # a GW1 start. horizon = min(planning_horizon, 38 - current_gw + 1) below still
    # clamps to whatever's actually left in the season later on.
    planning_horizon: int = Field(default=19, ge=1, le=19)
    use_chips: bool = True
    # Per-gameweek, matching config.yaml. This was a flat list[int] that got expanded to
    # `range(current_gw, current_gw + horizon)` — i.e. the API could only ever say "start
    # this player in EVERY gameweek of the plan", which at the default horizon of 19 is a
    # near-certain infeasibility and never what "start Palmer in GW27" meant. The solver
    # itself always took (player, [gws]) tuples; only this layer flattened them away.
    forced_lineup: list[ForcedLineupEntry] = Field(default_factory=list)
    forced_bench: list[ForcedBenchEntry] = Field(default_factory=list)
    forced_squad: list[ForcedSquadEntry] = Field(default_factory=list)
    forced_captain: list[ForcedCaptainEntry] = Field(default_factory=list)
    forced_vice_captain: list[ForcedViceCaptainEntry] = Field(default_factory=list)
    # Optional starting-XI formation constraint for the opening gameweek only (t == 1).
    forced_formation: Optional[ForcedFormation] = None
    # "Never own this player." A player NOT in the current squad is dropped from the
    # candidate pool. A player the manager DOES own stays in the pool but is banned
    # inside the model, which forces a sale at the first legal transfer — removing an
    # owned player from the pool instead leaves the squad-size constraint stuck at 14
    # of 15 and every scenario infeasible. Exclusion wins over both `extra_players`
    # (create_watchlist drops must_exclude before it exempts must_include) and a
    # `forced_lineup` entry for the same player (the solver drops the forced start).
    excluded_players: list[int] = Field(default_factory=list)
    # "Never buy a player from these clubs" (FPL team IDs, teams.id). Unowned players
    # from these clubs are excluded from regular transfers, Wildcard, and Free Hit
    # (including bench fodder). Players from these clubs who are ALREADY in the current
    # squad are NOT forced out — they may be kept or sold, and once sold cannot be
    # transferred back in later (regular transfer, Wildcard, or Free Hit).
    excluded_teams: list[int] = Field(default_factory=list)
    # Zero out these players' points for the listed GWs (injury/suspension/rotation).
    non_playing: list[NonPlayingEntry] = Field(default_factory=list)
    # Force into the candidate pool even if they fail the min_hist_pct filter.
    extra_players: list[int] = Field(default_factory=list)
    # Scale specific players' predicted points across every gameweek. Applied BEFORE the
    # candidate pool is built, so a boost can genuinely lift a player through the
    # price-bucket cut — see _apply_points_multipliers for why that ordering is the
    # whole point of the field.
    points_multiplier: list[PointsMultiplierEntry] = Field(default_factory=list)
    # Gameweeks in which the plan makes no regular transfer, so the free transfer rolls
    # over — "roll my transfer in GW7 and GW9". A wildcard in such a gameweek is still
    # allowed (its moves are not transfers), and a Free Hit week is already frozen.
    # Gameweeks outside the solved horizon are ignored; the caller validates them.
    no_transfer_gws: list[int] = Field(default_factory=list)
    # Per-gameweek minimum number of free transfers to leave unused and roll over —
    # e.g. "I have 3 free transfers, roll 2 of them in GW11" -> [{gw: 11, count: 2}].
    rolled_transfers: list[RolledTransferEntry] = Field(default_factory=list)
    time_limit_per_scenario: int = Field(default=10, ge=5, le=90)
    # MILP engine. HiGHS proves a 0.5% gap on this model in ~5-10s where CBC never
    # closes it and always burns the full time limit — see FPLSolver.solve. "cbc" is
    # the rollback switch; a HiGHS scenario that finds nothing retries on CBC anyway.
    solver: Literal["highs", "cbc"] = "highs"
    # Stop each solve once within this relative gap of the best possible plan. 0.01 (1%)
    # cuts the 9-GW tapered-wildcard branch-and-bound tail in half while landing within
    # ~1-2 pts over the horizon. None searches to the time limit.
    mip_gap: Optional[float] = Field(default=0.01, ge=0, le=0.1)
    # Each of the next two removes a whole sequential round of solving, which on Cloud
    # Run is what a run's wall-clock is made of. Defaults keep the original pipeline.
    # How many top (FH, BB, TC) placements get a full BB/TC-aware re-solve. 0 takes the
    # best post-hoc placement as it stands: exact for Triple Captain, approximate for
    # Bench Boost (the bench is the one picked without knowing BB was coming).
    chip_resolve_top_k: int = Field(default=CHIP_RESELECT_TOP_K, ge=0, le=10)
    # Solve every scenario's no-wildcard twin in the first round rather than the
    # winner's twin after everything else. Doubles the first round's solves.
    wildcard_twin_upfront: bool = False
    max_scenarios: int = Field(default=50, ge=1, le=500)
    force_wildcard_gw: Optional[int] = None
    force_free_hit_gw: Optional[int] = None
    force_bench_boost_gw: Optional[int] = None
    force_triple_captain_gw: Optional[int] = None
    # Gameweeks in which a specific chip must NOT be played, while still allowing
    # the optimizer to place that chip in other gameweeks of the horizon.
    # Gameweeks outside the solved horizon are ignored; the caller validates them.
    no_wildcard_gws: list[int] = Field(default_factory=list)
    no_free_hit_gws: list[int] = Field(default_factory=list)
    no_bench_boost_gws: list[int] = Field(default_factory=list)
    no_triple_captain_gws: list[int] = Field(default_factory=list)
    # Chip-usage state. Auto-detected from the FPL API when left as None; set a value
    # to override, e.g. 2 to hide a chip from the solver and save it for later.
    wildcards_used: Optional[int] = Field(default=None, ge=0, le=2)
    free_hits_used: Optional[int] = Field(default=None, ge=0, le=2)
    bench_boost_used: Optional[int] = Field(default=None, ge=0, le=2)
    triple_captain_used: Optional[int] = Field(default=None, ge=0, le=2)
    # ── Squad/budget overrides ────────────────────────────────────────────────
    # FPL's public API only reports a squad as of the last deadline that has passed, so
    # it is stale for anyone who has since made a transfer, and pre-season it reports no
    # squad at all. When the caller has a squad the user has explicitly confirmed, that
    # beats what we can fetch — plan from theirs.
    #
    # `squad` is 15 element IDs. `total_budget` is squad selling value + bank in £m
    # (e.g. 100.0), matching the shape /api/squad returns; internally the pipeline works
    # in tenths, so it's converted on the way in. Send both together: a squad with a
    # budget derived from a different squad is worse than either alone.
    squad: Optional[list[int]] = Field(default=None, min_length=15, max_length=15)
    total_budget: Optional[float] = Field(default=None, gt=0, le=200)
    # Cash in hand in £m, and the per-player sale prices behind `total_budget`. Both are
    # optional and derived from the FPL API when absent, but sending them is what makes
    # the plan's money exact: without the sale prices every owned player is assumed to
    # sell for his market price, which over-states what a risen squad can raise.
    bank: Optional[float] = Field(default=None, ge=0, le=200)
    selling_prices: Optional[list[SellingPriceEntry]] = Field(default=None)
    # ── Experimental: price-bucket watchlist filter (A/B test, not for prod use) ──
    # When set, further restricts create_watchlist's output to the top
    # `bucket_top_n` players per (position, price rounded up to the nearest
    # quarter-million) group, ranked by average predicted points over the next
    # `bucket_horizon` gameweeks. None (default) leaves the pipeline unchanged.
    bucket_top_n: Optional[int] = Field(default=None, ge=1, le=50)
    bucket_horizon: int = Field(default=5, ge=1, le=19)
    # Prune the Free Hit placement scenarios to the top K, ranked by the
    # precomputed per-week FH benefit, before the expensive full solves — the
    # same score-then-reselect treatment BB/TC placements already get. Measured
    # 2026-09-05 across 4 teams: pruning to top-4 costs at most 0.2 points,
    # because the candidate weeks are near-ties. None disables pruning (full
    # enumeration); ignored when a specific FH week is forced.
    fh_top_k: Optional[int] = Field(default=5, ge=1, le=50)

    @model_validator(mode="after")
    def _validate_chip_blocks(self) -> "OptimizeRequest":
        pairs = (
            ("wildcard", self.force_wildcard_gw, self.no_wildcard_gws),
            ("free_hit", self.force_free_hit_gw, self.no_free_hit_gws),
            ("bench_boost", self.force_bench_boost_gw, self.no_bench_boost_gws),
            ("triple_captain", self.force_triple_captain_gw, self.no_triple_captain_gws),
        )
        for chip, forced_gw, blocked_gws in pairs:
            if forced_gw is not None and forced_gw in blocked_gws:
                raise ValueError(
                    f"{chip} cannot be both forced and blocked in GW{forced_gw}"
                )
        return self


class SquadRequest(BaseModel):
    """Query params for the /api/squad endpoint."""
    team_id: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _player_name(players: pd.DataFrame, pid: int) -> str:
    row = players[players["element"] == pid]
    return row["name"].iloc[0] if len(row) else str(pid)


# A table read is trusted only this long past its generated_at before the
# request falls back to regenerating in-process. The nightly cron rewrites the
# table daily, and the fpl-lad freshness alert fires at 26h — so 30h means
# "stale enough that the alert is already ringing", not a second opinion on it.
PREDICTIONS_TABLE_MAX_AGE_HOURS = 30

# In-memory cache for raw player_predictions rows from Supabase. Without this,
# every single optimize request pages ~10,300 rows across 11 sequential HTTP GETs
# (5-20s of pure network wait before solving starts) for a table that only
# changes once a day when the predictions cron runs.
_predictions_cache: dict[str, Any] = {
    "base_df": None,
    "through_gw": None,
    "newest_dt": None,
    "fetched_at": 0.0,
}
_predictions_lock = threading.Lock()
PREDICTIONS_CACHE_MAX_AGE_SECONDS = 1800


def _invalidate_predictions_cache() -> None:
    """Clear the in-memory player_predictions cache (e.g. after cron writes)."""
    _predictions_cache["base_df"] = None
    _predictions_cache["through_gw"] = None
    _predictions_cache["newest_dt"] = None
    _predictions_cache["fetched_at"] = 0.0


def _warm_raw_predictions_cache() -> bool:
    """Ensure `_predictions_cache['base_df']` is populated and fresh; returns True if served from cache."""
    cache_age = time.time() - _predictions_cache["fetched_at"]
    if (
        _predictions_cache["base_df"] is not None
        and _predictions_cache["newest_dt"] is not None
        and cache_age < PREDICTIONS_CACHE_MAX_AGE_SECONDS
    ):
        return True

    with _predictions_lock:
        cache_age = time.time() - _predictions_cache["fetched_at"]
        if (
            _predictions_cache["base_df"] is not None
            and _predictions_cache["newest_dt"] is not None
            and cache_age < PREDICTIONS_CACHE_MAX_AGE_SECONDS
        ):
            return True

        cols = "player_id,event,predicted_points,generated_at,through_gw"
        if _use_fast_http_supabase():
            rows = api.fetch_supabase_rows_parallel(
                _SUPABASE_URL,
                _SUPABASE_KEY,
                "player_predictions",
                cols,
                order="player_id.asc,event.asc",
            )
        else:
            rows = []
            page = 1000
            offset = 0
            while True:
                resp = (
                    _supabase.table("player_predictions")
                    .select(cols)
                    .range(offset, offset + page - 1)
                    .execute()
                )
                batch = resp.data or []
                rows.extend(batch)
                if len(batch) < page:
                    break
                offset += page

        if not rows:
            logger.info("player_predictions table is empty — regenerating in-process")
            return False

        newest = max(r["generated_at"] for r in rows if r.get("generated_at"))
        newest_dt = datetime.fromisoformat(newest.replace("Z", "+00:00"))
        age_hours = (datetime.now(timezone.utc) - newest_dt).total_seconds() / 3600
        if age_hours > PREDICTIONS_TABLE_MAX_AGE_HOURS:
            logger.warning(
                "player_predictions is %.1fh old (max %dh) — regenerating in-process",
                age_hours, PREDICTIONS_TABLE_MAX_AGE_HOURS,
            )
            return False

        df = pd.DataFrame(rows).rename(columns={"player_id": "element"})
        through_gw = None
        newest_rows = [r for r in rows if r.get("generated_at") == newest]
        vintages = {r.get("through_gw") for r in newest_rows} - {None}
        if vintages:
            through_gw = int(min(vintages))

        df = df[["element", "event", "predicted_points"]].copy()
        df["element"] = df["element"].astype(int)
        df["event"] = df["event"].astype(int)

        _predictions_cache["base_df"] = df.copy()
        _predictions_cache["through_gw"] = through_gw
        _predictions_cache["newest_dt"] = newest_dt
        _predictions_cache["fetched_at"] = time.time()
        return False


def _warm_app_configs_batch() -> None:
    """Fetch eligibility, solver_policy, and points_multiplier in a single HTTP/1.1 call when cold."""
    if not _use_fast_http_supabase():
        return
    now = time.time()
    need_elig = _ELIGIBILITY_CACHE["value"] is None or (now - _ELIGIBILITY_CACHE["fetched_at"]) >= ELIGIBILITY_MAX_AGE_SECONDS
    need_pol = _POLICY_CACHE["value"] is None or (now - _POLICY_CACHE["fetched_at"]) >= POLICY_MAX_AGE_SECONDS
    need_mult = _MULTIPLIER_CACHE["value"] is None or (now - _MULTIPLIER_CACHE["fetched_at"]) >= MULTIPLIER_MAX_AGE_SECONDS
    if not (need_elig or need_pol or need_mult):
        return

    try:
        url = f"{_SUPABASE_URL.rstrip('/')}/rest/v1/app_config"
        headers = {"apikey": _SUPABASE_KEY, "Authorization": f"Bearer {_SUPABASE_KEY}"}
        params = {"select": "key,value", "key": "in.(player_eligibility,solver_policy,points_multiplier)"}
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=10)
        except requests.exceptions.SSLError:
            resp = requests.get(url, headers=headers, params=params, verify=False, timeout=10)
        if resp.status_code != 200:
            return
        by_key = {row.get("key"): row.get("value") for row in (resp.json() or []) if isinstance(row, dict)}
        ts = time.time()

        if need_elig:
            resolved_e = dict(ELIGIBILITY_DEFAULTS)
            resolved_e["extra_players"] = list(ELIGIBILITY_DEFAULTS["extra_players"])
            val_e = by_key.get("player_eligibility") or {}
            if isinstance(val_e, dict):
                for k, default in ELIGIBILITY_DEFAULTS.items():
                    if k not in val_e or val_e[k] is None:
                        continue
                    if isinstance(default, list):
                        if isinstance(val_e[k], list):
                            resolved_e[k] = [int(x) for x in val_e[k]]
                    else:
                        resolved_e[k] = type(default)(val_e[k])
            _ELIGIBILITY_CACHE["value"] = resolved_e
            _ELIGIBILITY_CACHE["fetched_at"] = ts

        if need_pol:
            resolved_p = dict(SOLVER_POLICY_DEFAULTS)
            val_p = by_key.get("solver_policy") or {}
            if isinstance(val_p, dict):
                for k, default in SOLVER_POLICY_DEFAULTS.items():
                    if k in val_p and val_p[k] is not None:
                        resolved_p[k] = type(default)(val_p[k])
            _POLICY_CACHE["value"] = resolved_p
            _POLICY_CACHE["fetched_at"] = ts

        if need_mult:
            resolved_m: List[PointsMultiplierEntry] = []
            val_m = by_key.get("points_multiplier") or {}
            if isinstance(val_m, dict) and val_m.get("enabled", True):
                for pid, mult in (val_m.get("players") or {}).items():
                    try:
                        resolved_m.append(PointsMultiplierEntry(player=int(pid), multiplier=float(mult)))
                    except (TypeError, ValueError):
                        pass
            _MULTIPLIER_CACHE["value"] = resolved_m
            _MULTIPLIER_CACHE["fetched_at"] = ts
    except Exception:
        logger.debug("Batch app_config warm failed — individual getters will retry", exc_info=True)


def _warm_data_and_configs_parallel(bootstrap: dict) -> None:
    """Warm gw_data, raw player_predictions, FPL fixtures, and app_config concurrently."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        f_cfg = pool.submit(_warm_app_configs_batch)
        f_fix = pool.submit(api.fetch_current_fixtures, bootstrap)
        f_gw = pool.submit(_get_gw_data, bootstrap)
        f_pred = pool.submit(_warm_raw_predictions_cache) if _supabase is not None else None
        f_cfg.result()
        f_fix.result()
        f_gw.result()
        if f_pred is not None:
            try:
                f_pred.result()
            except Exception:
                logger.debug("Parallel predictions warm failed", exc_info=True)


def _predictions_from_supabase(
    bootstrap: dict, gw_data: pd.DataFrame
) -> tuple[Optional[pd.DataFrame], Optional[int]]:
    """
    Load the nightly cron's predictions from player_predictions instead of
    regenerating them in-process (~25s of pandas per request for numbers that
    only change once a day, and that Alfie is already reading from this table).

    Returns (None, None) whenever the table can't serve the request — missing
    client, empty table, stale rows, or any read error — and the caller falls
    back to generate_predictions(), which is always current. The table stores
    summed points per (player, gameweek); name/position/club come from bootstrap
    and hist_games (appearances of app_config's min_minutes+, which create_watchlist aggregates) is
    recounted from gw_data, so consumers see the same columns either way.

    The second element is the run's `through_gw` — the last gameweek of played
    history these numbers were built from. It exists because this table lags
    gw_data by design: the history sync runs an hour BEFORE predictions
    regenerate, so for that hour the caller would otherwise judge eligibility on
    newer data than it prices with. None when the rows predate the column, which
    reproduces the old behaviour rather than guessing a vintage.
    """
    if _supabase is None:
        return None, None
    try:
        cache_age_before = time.time() - _predictions_cache["fetched_at"]
        was_cached = (
            _predictions_cache["base_df"] is not None
            and _predictions_cache["newest_dt"] is not None
            and cache_age_before < PREDICTIONS_CACHE_MAX_AGE_SECONDS
        )
        if not was_cached:
            _warm_raw_predictions_cache()
        if _predictions_cache["base_df"] is None or _predictions_cache["newest_dt"] is None:
            return None, None

        cache_age = time.time() - _predictions_cache["fetched_at"]
        age_hours = (datetime.now(timezone.utc) - _predictions_cache["newest_dt"]).total_seconds() / 3600
        if age_hours > PREDICTIONS_TABLE_MAX_AGE_HOURS:
            logger.warning(
                "cached player_predictions is %.1fh old (max %dh) — regenerating in-process",
                age_hours, PREDICTIONS_TABLE_MAX_AGE_HOURS,
            )
            return None, None
        df = _predictions_cache["base_df"].copy()
        through_gw = _predictions_cache["through_gw"]
        from_cache = was_cached

        elements = bootstrap.get("elements", [])
        name_map = {int(e["id"]): f"{e.get('first_name', '')} {e.get('second_name', '')}".strip() for e in elements}
        pos_map = {int(e["id"]): POSITION_MAP.get(e.get("element_type", 0), "UNKNOWN") for e in elements}
        club_map = {int(e["id"]): e.get("team") for e in elements}
        df["name"] = df["element"].map(name_map)
        df["position"] = df["element"].map(pos_map)
        df["player_team_id"] = df["element"].map(club_map)

        if "minutes" in gw_data.columns:
            # Read the threshold, never write it here. This was a literal 60 while the
            # same number lived in app_config, watchlist.py and predict.py — four copies
            # of one rule, so lowering it to 45 in config would have moved three of them
            # and left this one quietly counting something else.
            appearance_minutes = _eligibility_config()["min_minutes"]
            counts = (
                gw_data[gw_data["minutes"] >= appearance_minutes]
                .groupby("element")
                .size()
            )
            df["hist_games"] = df["element"].map(counts).fillna(0).astype(int)
        else:
            df["hist_games"] = 0

        if from_cache:
            logger.info(
                "Using cached player_predictions (%.0fs old): %d rows, %d players, %.1fh old, through GW %s",
                cache_age, len(df), df["element"].nunique(), age_hours, through_gw,
            )
        else:
            logger.info(
                "Predictions from Supabase: %d rows, %d players, %.1fh old, through GW %s",
                len(df), df["element"].nunique(), age_hours, through_gw,
            )
        return df, through_gw
    except Exception:
        logger.exception("player_predictions read failed — regenerating in-process")
        return None, None


def _apply_points_multipliers(
    predictions: pd.DataFrame, entries: List[PointsMultiplierEntry]
) -> pd.DataFrame:
    """
    Scale the named players' predicted points, and hand back a new frame.

    Applied to `predictions` BEFORE create_watchlist runs, and that ordering is the
    feature rather than an implementation detail. The CLI has always applied this deep
    inside the solver (FPLSolver._apply_points_multiplier_override), where the candidate
    pool is already fixed — so a boost could only ever re-rank players who had already
    got in. With the price-bucket filter on (bucket_top_n, which fpl-lad always sends) a
    pool slot is exactly what a boosted player is missing: the cut keeps the top 5 per
    position/price bucket by predicted points, so a player one place below the line was
    unreachable no matter how large a multiplier you gave him.

    Applying it here means every points-based decision downstream sees the same numbers:
    the bucket cut, the MILP objective, the chip scoring, and the expected points the
    plan reports back. Which is also the caveat — a boosted plan's projected total is
    boosted too, so it is not comparable with an unboosted one.

    What it deliberately does NOT do is get a player past the *start* filter
    (min_hist_pct). That test counts appearances, not points, so no multiplier can move
    it; someone who is not a regular starter still needs `extra_players`.

    The frame is copied rather than mutated in place. Both sources build a fresh one per
    request today, so this is belt and braces — but a cached predictions frame would
    otherwise accumulate multipliers across requests, and the symptom (one manager's
    manual boost quietly applying to everybody) is about as bad as silent bugs get.
    """
    if not entries:
        return predictions

    out = predictions.copy()
    known = set(out["element"].unique().tolist())
    for entry in entries:
        if entry.player not in known:
            # Not fatal: the caller named a player who has no predictions at all
            # (unknown id, or someone the prediction run skipped). Scaling nothing is
            # the honest outcome, but it must be visible or it looks like the knob
            # is broken.
            logger.warning(
                "points_multiplier: player %d has no predictions — multiplier %.2f ignored",
                entry.player, entry.multiplier,
            )
            continue
        mask = out["element"] == entry.player
        before = float(out.loc[mask, "predicted_points"].sum())
        out.loc[mask, "predicted_points"] *= entry.multiplier
        logger.info(
            "points_multiplier: player %d scaled %.2fx over %d rows, total %.1f -> %.1f",
            entry.player, entry.multiplier, int(mask.sum()),
            before, float(out.loc[mask, "predicted_points"].sum()),
        )
    return out


def _apply_gw_point_overrides(
    predictions: pd.DataFrame,
    bootstrap: dict,
    overrides: Optional[Dict[int, Dict[int, float]]] = None,
) -> pd.DataFrame:
    """
    Override predicted_points for specific (player_id, gw) pairs while keeping
    every other gameweek for that player at its normal baseline prediction.

    Works both for regular starters who already have baseline rows in
    `predictions` and for players with 0 minutes who have no rows yet.
    """
    active = overrides if overrides is not None else GW_POINT_OVERRIDES
    if not active:
        return predictions

    out = predictions.copy()
    elements = {int(e["id"]): e for e in bootstrap.get("elements", [])}
    new_rows: list[dict] = []

    for pid, gw_map in active.items():
        if not gw_map:
            continue
        el = elements.get(int(pid), {})
        name = f"{el.get('first_name', '')} {el.get('second_name', '')}".strip() or str(pid)
        pos = POSITION_MAP.get(el.get("element_type", 0), "UNKNOWN")
        team_id = el.get("team")
        existing_hist = (
            int(out.loc[out["element"] == pid, "hist_games"].max())
            if "hist_games" in out.columns and (out["element"] == pid).any()
            else 0
        )

        override_gws = {int(g) for g in gw_map.keys()}
        out = out[~((out["element"] == int(pid)) & (out["event"].isin(override_gws)))]

        for gw, xp in sorted(gw_map.items()):
            row: dict[str, Any] = {
                "element": int(pid),
                "event": int(gw),
                "predicted_points": float(xp),
                "name": name,
                "position": pos,
                "player_team_id": team_id,
            }
            if "hist_games" in out.columns:
                row["hist_games"] = existing_hist
            if "component_type" in out.columns:
                row["component_type"] = "override"
            new_rows.append(row)

    if new_rows:
        out = pd.concat([out, pd.DataFrame(new_rows)], ignore_index=True)
    return out


_RETURN_DAY_FIRST = re.compile(
    r"(?:expected back|suspended until)\s+(\d{1,2})\s+([a-z]{3,9})", re.IGNORECASE
)
_RETURN_MONTH_FIRST = re.compile(
    r"(?:expected back|suspended until)\s+([a-z]{3,9})\s+(\d{1,2})", re.IGNORECASE
)
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_LAST_GW = 38


def _parse_expected_return(news: Optional[str], now: datetime) -> Optional[datetime]:
    """
    Parse an expected return date out of an FPL `news` string as UTC midnight.

    Matches `web/lib/fpl/availability.ts`: handles both "Suspended until 5 Dec"
    and month-first variants, and picks the earliest candidate year that isn't
    more than 30 days in the past.
    """
    if not news:
        return None
    m_day = _RETURN_DAY_FIRST.search(news)
    if m_day:
        day = int(m_day.group(1))
        month_tok = m_day.group(2)
    else:
        m_mon = _RETURN_MONTH_FIRST.search(news)
        if not m_mon:
            return None
        month_tok = m_mon.group(1)
        day = int(m_mon.group(2))

    prefix = month_tok[:3].lower()
    if prefix not in _MONTHS or day < 1 or day > 31:
        return None
    month = _MONTHS.index(prefix) + 1

    cutoff = now - timedelta(days=30)
    candidates = [now.year - 1, now.year, now.year + 1]
    chosen_year = candidates[-1]
    for yr in candidates:
        try:
            dt = datetime(yr, month, day, tzinfo=timezone.utc)
        except ValueError:
            return None
        if dt >= cutoff:
            chosen_year = yr
            break

    try:
        return datetime(chosen_year, month, day, tzinfo=timezone.utc)
    except ValueError:
        return None


def _suspended_until_gw(
    bootstrap: dict,
    fixtures: Any,
    now: Optional[datetime] = None,
) -> Dict[int, int]:
    """
    Map `{player_id: last_missed_gw}` for suspended players (`status == 's'`).

    Uses the exact same fixture-based return-date rule as fpl-lad's
    `deriveUnavailableUntilGw`, scoped strictly to `status == 's'`:
    - `status == 's'` with a return date in `news` -> GW of the club's first
      fixture kicking off at or after UTC midnight of the return date, minus 1
      (or 38 if after the final fixture of the season).
    - `status == 's'` with no parseable date -> 38.
    """
    now_dt = now or datetime.now(timezone.utc)
    gw_deadlines: Dict[int, str] = {}
    for ev in bootstrap.get("events", []) or []:
        ev_id = ev.get("id")
        dl = ev.get("deadline_time")
        if ev_id is not None and dl:
            gw_deadlines[int(ev_id)] = str(dl)

    if isinstance(fixtures, pd.DataFrame):
        fixture_rows = fixtures.to_dict("records") if not fixtures.empty else []
    elif isinstance(fixtures, list):
        fixture_rows = fixtures
    else:
        fixture_rows = []

    by_team: Dict[int, List[Tuple[int, datetime]]] = {}
    for f in fixture_rows:
        ev_raw = f.get("event")
        if ev_raw is None or pd.isna(ev_raw):
            continue
        ev = int(ev_raw)
        ko_raw = f.get("kickoff_time")
        instant = (
            str(ko_raw)
            if ko_raw is not None and not pd.isna(ko_raw) and str(ko_raw).strip()
            else gw_deadlines.get(ev)
        )
        if not instant:
            continue
        try:
            ko_dt = datetime.fromisoformat(instant.replace("Z", "+00:00"))
            if ko_dt.tzinfo is None:
                ko_dt = ko_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue

        for side in ("team_h", "team_a"):
            t_raw = f.get(side)
            if t_raw is None or pd.isna(t_raw):
                continue
            by_team.setdefault(int(t_raw), []).append((ev, ko_dt))

    for team_list in by_team.values():
        team_list.sort(key=lambda item: item[1])

    suspended: Dict[int, int] = {}
    for el in bootstrap.get("elements", []) or []:
        status = str(el.get("status") or "a").lower()
        if status != "s":
            continue
        pid = int(el["id"])
        team_id = int(el.get("team") or 0)
        return_dt = _parse_expected_return(el.get("news"), now_dt)
        if return_dt is None:
            suspended[pid] = _LAST_GW
            continue

        first_fit_gw: Optional[int] = None
        for ev, ko_dt in by_team.get(team_id, []):
            if ko_dt >= return_dt:
                first_fit_gw = ev
                break

        if first_fit_gw is None:
            suspended[pid] = _LAST_GW
        elif first_fit_gw - 1 >= 1:
            suspended[pid] = first_fit_gw - 1

    return suspended


def _zero_suspended_predictions(
    predictions: pd.DataFrame,
    bootstrap: dict,
    fixtures: Any,
    now: Optional[datetime] = None,
) -> Tuple[pd.DataFrame, Dict[int, int]]:
    """
    Set `predicted_points = 0.0` for suspended players (`status == 's'`) in every
    gameweek up to and including their last suspended gameweek, while keeping
    their rows in the table and preserving their projections from their return
    gameweek onwards.
    """
    if predictions.empty:
        return predictions, {}

    suspended = _suspended_until_gw(bootstrap, fixtures, now=now)
    if not suspended:
        return predictions, {}

    out = predictions.copy()
    applied: Dict[int, int] = {}
    for pid, until_gw in suspended.items():
        mask = (out["element"] == pid) & (out["event"] <= until_gw)
        if mask.any():
            out.loc[mask, "predicted_points"] = 0.0
            applied[pid] = until_gw
            logger.info(
                "suspended_zero_xp: player %d suspended through GW%d — zeroed %d row(s)",
                pid, until_gw, int(mask.sum()),
            )
    return out, applied


def _non_free_hit_squad_gw(last_gw: int, free_hit_gws: List[int], first_gw: int = 1) -> int:
    """
    The gameweek whose picks are the squad the manager actually owns.

    A Free Hit squad exists for exactly one gameweek and then reverts, so picks on a
    Free Hit GW are a one-week loan, not a squad. Step back one gameweek when that is
    what `last_gw` landed on — but never past `first_gw`, the manager's earliest
    gameweek, where there are no picks to read at all. In that corner the Free Hit
    squad is the only thing on record and is returned as-is.
    """
    if last_gw in free_hit_gws and last_gw - 1 >= first_gw:
        return last_gw - 1
    return last_gw


def _chip_halves_from(
    detected_chips: Dict[str, Any], key: str, total_override: Optional[int]
) -> Tuple[int, int]:
    """
    One chip's spent halves as (first_half, second_half), each 0 or 1.

    Two sources, unioned, because neither alone is trustworthy in both directions:

    - Detection knows WHICH half a use belongs to (the history payload carries the
      gameweek — see api.detect_chips_used), and is authoritative about the past.
    - An override is only a total, so it cannot say which half it means. A caller in
      the second half encodes "still available" as 1, not 0, since an unplayed
      first-half chip expires rather than carrying over. Splitting that total as
      min/max is therefore right for the caller's intent and blind to a chip actually
      played after GW20.

    Unioning them means a half detection has *proved* spent can never be talked back
    into being available, while a caller can still say a chip is gone that FPL has not
    recorded yet — the "plan as if my Free Hit were already gone" case. The reverse,
    asking to plan with a chip the record shows was played, is not a use case: it can
    only produce a plan that cannot be executed.

    Worked example, the bug this fixes. Manager let the first-half Bench Boost expire
    and played it in GW22; a solve at GW25 sees a detected total of 1. The old split
    read that as "first half gone, second half free" and the winning plan scheduled a
    second Bench Boost. Now detection reports second_half=1 and no override undoes it.
    """
    detected_first = min(1, detected_chips.get(f"{key}_first_half", 0))
    detected_second = min(1, detected_chips.get(f"{key}_second_half", 0))
    if total_override is None:
        return detected_first, detected_second

    override_first = min(total_override, 1)
    override_second = max(0, total_override - 1)
    return max(override_first, detected_first), max(override_second, detected_second)


def _wildcard_halves(use_chips: bool, halves: Tuple[int, int]) -> Tuple[int, int]:
    """
    Which wildcard halves to treat as already spent, as (first_half, second_half).

    `use_chips: false` means "no chips", and that has to include the wildcard. The other
    three are enumerated into scenarios, so collapsing to the single "No chips" scenario
    rules them out on its own — but the wildcard is a decision *variable* inside the MILP,
    the same in every scenario, so nothing about scenario selection touches it. The only
    thing that takes it off the table is chip state saying both halves are gone, which is
    what this returns.

    Left unsaid, a "no chips" plan would come back playing a wildcard — and looking
    entirely reasonable while doing it, since a wildcard week shows no points hit.

    Wins over an explicit `wildcards_used` for the same reason: `use_chips: false` is the
    broader instruction, and honouring the narrower one would mean silently planning with
    a chip the caller ruled out.
    """
    if not use_chips:
        return 1, 1
    return halves


def _resolve_money(
    req: "OptimizeRequest",
    current_squad: List[int],
    bootstrap: dict,
    squad_gw: int,
) -> Tuple[int, int, Dict[int, int]]:
    """
    Work out the three money inputs the pipeline needs, all in tenths of a million.

    Returns:
        (total_budget, bank, selling_discounts) — the squad's sale value plus cash, the
        cash on its own, and per-player {market price - sale price} for the players the
        manager already owns.

    The caller's own figures win where given: they come from a squad the user confirmed,
    which outranks anything the FPL API reports (it is only ever current as of the last
    deadline, and pre-season it reports nothing). Falling back to the API costs three
    requests, which is why it is skipped whenever the caller has supplied the answer.
    """
    market = {int(e["id"]): int(e.get("now_cost", 0)) for e in bootstrap.get("elements", [])}

    selling: Dict[int, int] = {}
    fetched: Optional[dict] = None
    if req.selling_prices:
        selling = {e.player: int(round(e.selling_value * 10)) for e in req.selling_prices}
    else:
        try:
            _, fetched = api.get_squad_selling_prices(req.team_id, squad_gw)
            selling = dict(fetched["selling_prices"])
        except Exception as exc:
            if req.total_budget is None:
                # Nothing to fall back on — the pipeline cannot price a squad at all.
                raise
            # A confirmed budget is enough to plan with. Every owned player is then
            # assumed to sell for his market price, which is what this did before sale
            # prices existed: no worse, just less precise for a squad that has risen.
            logger.warning(
                "Selling prices unavailable for team %d (%s); assuming market prices",
                req.team_id, exc,
            )

    def sale_price(pid: int) -> int:
        return selling.get(pid, market.get(pid, 0))

    squad_sale_value = sum(sale_price(pid) for pid in current_squad)

    if req.total_budget is not None:
        # Pipeline works in tenths of a million throughout; the API takes £m.
        total_budget = int(round(req.total_budget * 10))
    else:
        total_budget = int(fetched["correct_budget"])

    if req.bank is not None:
        bank = int(round(req.bank * 10))
    elif req.total_budget is None and fetched is not None:
        bank = int(fetched["bank"])
    else:
        # `total_budget` is squad sale value + bank by definition, so this inverts it.
        bank = max(0, total_budget - squad_sale_value)

    discounts = {
        pid: market[pid] - sale_price(pid)
        for pid in current_squad
        if pid in market and market[pid] > sale_price(pid)
    }

    logger.info(
        "Money: budget %.1fM, bank %.1fM, %d players below market (%.1fM total)",
        total_budget / 10, bank / 10, len(discounts), sum(discounts.values()) / 10,
    )
    return total_budget, bank, discounts


def _player_info(bootstrap: dict, pid: int) -> dict:
    """Get player name, position, and price from bootstrap data."""
    for el in bootstrap.get("elements", []):
        if el["id"] == pid:
            pos = POSITION_MAP.get(el.get("element_type", 0), "UNKNOWN")
            return {
                "id": pid,
                "name": f"{el.get('first_name', '')} {el.get('second_name', '')}".strip(),
                "position": pos,
                "price": el.get("now_cost", 0) / 10,
            }
    return {"id": pid, "name": str(pid), "position": "UNKNOWN", "price": 0}


def _format_solution(
    solution: dict,
    solver: FPLSolver,
    players: pd.DataFrame,
    start_gw: int,
    total_points: float,
    scenario_name: str,
    fh_benefits: dict,
    bootstrap: dict,
) -> dict:
    """Convert solver solution into the frontend-friendly JSON format."""
    predictions = solver.predictions
    expected_points: dict[tuple[int, int], float] = {}
    for _, row in predictions.iterrows():
        key = (int(row["element"]), int(row["event"]))
        expected_points[key] = expected_points.get(key, 0) + row["predicted_points"]

    gameweeks_output = []
    for i in range(solver.T):
        t = i + 1
        gw = start_gw + i
        transfers = solution["transfers"][t]
        chips = solution["chips"][t]
        captain_id = solution["captains"].get(t)
        vice_captain_id = (solution.get("vice_captains") or {}).get(t)
        lineup_data = solution["lineups"].get(t, {})
        lineup_ids = lineup_data.get("starters", []) if lineup_data else []
        bench_ids = lineup_data.get("bench", []) if lineup_data else []

        bank_units = solution.get("bank", {}).get(t)

        real_in = [p for p in transfers["in"] if p not in transfers["out"]]
        real_out = [p for p in transfers["out"] if p not in transfers["in"]]

        chip = None
        if "wildcard" in chips:
            chip = "wildcard"
        elif "free_hit" in chips:
            chip = "free_hit"
        elif "bench_boost" in chips:
            chip = "bench_boost"
        elif "triple_captain" in chips:
            chip = "triple_captain"

        gw_pts = 0.0
        for pid in lineup_ids:
            pts = expected_points.get((pid, gw), 0)
            gw_pts += pts
            if pid == captain_id:
                mult = 2 if chip == "triple_captain" else 1
                gw_pts += pts * mult
        if chip == "bench_boost":
            for pid in bench_ids:
                gw_pts += expected_points.get((pid, gw), 0)

        fh_squad = None
        fh_bank = None
        if chip == "free_hit" and fh_benefits and gw in fh_benefits:
            fh = fh_benefits[gw]
            fh_bank = fh.get("unused_budget")
            gw_pts = fh.get("total_points", 0)
            if fh.get("squad_details"):
                fh_squad = fh["squad_details"]

        if chip == "free_hit" and fh_squad is None:
            raise ValueError(
                f"Free Hit squad for GW{gw} failed to produce a valid 15-player squad"
            )

        if fh_squad is not None:
            # The main MILP doesn't model Free Hit weeks: add_lineup_constraints()
            # skips lineup size / captaincy for them and every prediction is zeroed,
            # so solution["lineups"][t] is an empty starting XI, a 15-man bench and
            # no captain. The real FH squad comes from the sub-MILP instead.
            # squad_details is keyed by position, which also gives the bench a
            # stable GK->DEF->MID->FWD order (the sub-solver has no bench ordering).
            fh_players = [
                p
                for pos in ["GK", "DEF", "MID", "FWD"]
                for p in fh_squad.get(pos, [])
            ]
            fh_captain = next(
                (p["element"] for p in fh_players if p.get("is_captain")), None
            )
            fh_vice_captain = next(
                (p["element"] for p in fh_players if p.get("is_vice_captain")), None
            )
            captain_id = fh_captain if fh_captain is not None else captain_id
            vice_captain_id = fh_vice_captain if fh_vice_captain is not None else vice_captain_id
            starters = [
                {
                    **_player_info(bootstrap, p["element"]),
                    "expected_points": round(p.get("points", 0), 1),
                    "is_captain": bool(p.get("is_captain")),
                    "is_vice_captain": bool(p.get("is_vice_captain")),
                }
                for p in fh_players
                if p.get("is_starter")
            ]
            if not starters:
                raise ValueError(
                    f"Free Hit squad for GW{gw} failed to produce a valid starting lineup"
                )
            fh_bench_gk = [
                p for p in fh_squad.get("GK", []) if not p.get("is_starter")
            ]
            fh_bench_outfield = sorted(
                [
                    p
                    for pos in ["DEF", "MID", "FWD"]
                    for p in fh_squad.get(pos, [])
                    if not p.get("is_starter")
                ],
                key=lambda p: p.get("points", 0),
                reverse=True,
            )
            bench = [
                {
                    **_player_info(bootstrap, p["element"]),
                    "expected_points": round(p.get("points", 0), 1),
                    "bench_order": idx + 1,
                }
                for idx, p in enumerate(fh_bench_gk + fh_bench_outfield)
            ]
        else:
            starters = [
                {
                    **_player_info(bootstrap, pid),
                    "expected_points": round(expected_points.get((pid, gw), 0), 1),
                    "is_captain": pid == captain_id,
                    "is_vice_captain": pid == vice_captain_id,
                }
                for pid in lineup_ids
            ]
            bench = [
                {
                    **_player_info(bootstrap, pid),
                    "expected_points": round(expected_points.get((pid, gw), 0), 1),
                    "bench_order": idx + 1,
                }
                for idx, pid in enumerate(bench_ids)
            ]

        paid_transfers = int(transfers.get("paid_transfers", 0))
        # Net expected points for the gameweek: deduct FPL's -4 per paid transfer so
        # per-GW totals match the "-X hit included" UI label and sum cleanly to the
        # net horizon total. (FPL_TRANSFER_COST is negative, -4.0.)
        net_gw_pts = gw_pts + FPL_TRANSFER_COST * paid_transfers

        gw_entry = {
            "gw": gw,
            "transfers_in": [_player_info(bootstrap, pid) for pid in real_in],
            "transfers_out": [_player_info(bootstrap, pid) for pid in real_out],
            "chip": chip,
            "starters": starters,
            "bench": bench,
            "captain": _player_info(bootstrap, captain_id) if captain_id else None,
            "vice_captain": _player_info(bootstrap, vice_captain_id) if vice_captain_id else None,
            "expected_points": round(net_gw_pts, 1),
            "free_transfers_available": int(transfers.get("available_transfers", 0)),
            "paid_transfers": paid_transfers,
            # Cash left after this gameweek's moves, in £m. A planning figure, not a
            # forecast: the pipeline holds prices still for the whole horizon, so this is
            # what the manager would have left if nobody's price moved between now and
            # then. On a Free Hit gameweek no money changes hands, so it carries across
            # from the previous gameweek unchanged.
            "bank": round(bank_units / 10, 1) if bank_units is not None else None,
        }
        if fh_bank is not None:
            gw_entry["free_hit_bank"] = round(fh_bank / 10, 1)
        gameweeks_output.append(gw_entry)

    # The MILP is charged TRANSFER_PENALTY_POINTS a hit, which is deliberately stiffer
    # than the -4 FPL bills (see fpl/solver.py). That is a brake on churn, not a price,
    # so the total reported here is re-charged at the real cost - otherwise every points
    # figure a user sees would be short by the difference on every hit in the plan.
    paid_total = sum(gw["paid_transfers"] for gw in gameweeks_output)
    reported_points = total_points + (FPL_TRANSFER_COST - TRANSFER_PENALTY_POINTS) * paid_total

    return {
        "objective": round(reported_points, 1),
        "scenario": scenario_name,
        "start_gw": start_gw,
        "end_gw": start_gw + solver.T - 1,
        "gameweeks": gameweeks_output,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "fpl-solver"}


_FPL_PROXY_BASE = "https://fantasy.premierleague.com/api/"
_FPL_PROXY_PATH_RE = re.compile(r"^[a-zA-Z0-9/_-]+(?:\?[a-zA-Z0-9_=&%.,+-]*)?$")
_FPL_PROXY_TIMEOUT_SECONDS = 15.0
_FPL_PROXY_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
_FPL_PROXY_SESSION = requests.Session()
_FPL_PROXY_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=64)
_FPL_PROXY_SESSION.mount("https://", _FPL_PROXY_ADAPTER)


def _validate_fpl_proxy_path(raw_path: str) -> str:
    """Validate and normalise a relative path under fantasy.premierleague.com/api/."""
    clean = raw_path.strip().lstrip("/")
    if not clean or ".." in clean or "://" in clean or "\\" in clean or "@" in clean:
        raise HTTPException(status_code=400, detail="Invalid FPL API path")
    if not _FPL_PROXY_PATH_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid FPL API path")
    return clean


def _check_proxy_auth(authorization: Optional[str]) -> None:
    expected = f"Bearer {_CRON_SECRET}" if _CRON_SECRET else ""
    if not expected or not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _fetch_fpl_upstream(clean_path: str) -> Tuple[int, bytes, str]:
    url = f"{_FPL_PROXY_BASE}{clean_path}"
    resp = _FPL_PROXY_SESSION.get(
        url,
        headers=_FPL_PROXY_HEADERS,
        timeout=_FPL_PROXY_TIMEOUT_SECONDS,
    )
    content_type = resp.headers.get("content-type", "application/json")
    media_type = content_type.split(";", 1)[0].strip() or "application/json"
    return resp.status_code, resp.content, media_type


@app.get("/api/fpl-proxy")
async def fpl_proxy(
    path: str = Query(..., description="Relative path under fantasy.premierleague.com/api/"),
    authorization: Optional[str] = Header(default=None),
) -> Response:
    """
    Authenticated pass-through for public FPL API endpoints.

    Vercel's EU AWS egress IPs (fra1/cdg1) are intermittently 403-blocked by FPL's CDN;
    GCP Cloud Run (`fpl-squad` / `fpl-solver`) reaches FPL cleanly and acts as the
    automatic fallback for fpl-lad's server-side FPL fetcher.
    """
    _check_proxy_auth(authorization)
    clean_path = _validate_fpl_proxy_path(path)
    try:
        status_code, body, media_type = await run_in_threadpool(_fetch_fpl_upstream, clean_path)
    except requests.RequestException as exc:
        logger.warning("fpl-proxy upstream error for %s: %s", clean_path, exc)
        raise HTTPException(status_code=502, detail="Upstream FPL request failed") from exc

    return Response(
        content=body,
        status_code=status_code,
        media_type=media_type,
        headers={"X-Fpl-Proxy-Upstream-Status": str(status_code)},
    )


def _last_known_gw(started_event: Optional[int], bootstrap_data: dict) -> Optional[int]:
    """
    Latest GW that's both (a) past its deadline and (b) on or after the team's
    `started_event` — i.e. the most recent GW this team could actually have
    public picks for.

    Handles pre-GW1 (started_event == 1, but GW1's deadline hasn't passed) and
    managers who joined mid-season (started_event == some later GW whose
    deadline hasn't passed yet) the same way: both return None.

    Returns:
        The GW number, or None if this team has no public picks yet.
    """
    now = datetime.now(timezone.utc)
    known: Optional[int] = None
    for event in bootstrap_data.get("events", []):
        eid = int(event.get("id", 0))
        deadline_str = event.get("deadline_time")
        if not deadline_str:
            continue
        try:
            deadline = datetime.fromisoformat(deadline_str.replace("Z", "+00:00"))
        except (ValueError, TypeError):
            continue
        if deadline > now:
            continue
        if started_event is not None and eid < started_event:
            continue
        if known is None or eid > known:
            known = eid
    return known


@app.get("/api/squad")
async def get_squad(team_id: int):
    """Fetch a user's current squad from the FPL API."""
    try:
        bootstrap = api.fetch_bootstrap_data()
        current_gw = api.detect_current_gw(bootstrap)

        entry = api.fetch_entry_summary(team_id)
        if entry is None:
            # FPL's entry endpoint 404s (or is unreachable) — don't mistake a bad
            # team ID for a team whose picks simply aren't public yet.
            raise HTTPException(status_code=404, detail=f"No FPL team found with ID {team_id}")

        last_gw = _last_known_gw(entry.get("started_event"), bootstrap)

        if last_gw is None:
            return {
                "team_id": team_id,
                "squad": None,
                "reason": "picks_not_public_yet",
            }

        chips_used = api.detect_chips_used(team_id)

        # A Free Hit squad exists for exactly one gameweek and then reverts, so the
        # picks on a Free Hit GW are not the squad this manager owns — mirroring the
        # same step-back in _optimize_inner and run.py.
        #
        # Without this, for the whole week between a Free Hit deadline and the next
        # one, /api/squad hands back 15 players the manager will not have. The
        # frontend then asks them to confirm that squad on the verification card, and
        # a confirmed card is sent to the optimizer as the authoritative `squad`
        # override — so the entire plan gets built on the wrong team. Selling prices
        # are wrong too: _build_purchase_prices skips Free Hit week transfers, so
        # those players fall back to season-start prices.
        first_gw = max(1, int(entry.get("started_event") or 1))
        squad_gw = _non_free_hit_squad_gw(
            last_gw, chips_used.get("free_hit_gws", []), first_gw
        )
        if squad_gw == last_gw and last_gw in chips_used.get("free_hit_gws", []):
            logger.warning(
                "Team %d played a Free Hit in GW%d, its earliest gameweek — returning "
                "the Free Hit squad, which will revert",
                team_id, last_gw,
            )

        team_data = api.fetch_team_data(team_id, squad_gw)
        selling_info, selling_summary = api.get_squad_selling_prices(team_id, squad_gw)

        squad_details = []
        for pid in team_data["squad"]:
            info = _player_info(bootstrap, pid)
            sell = next((s for s in selling_info if s["element"] == pid), None)
            info["selling_value"] = sell["selling_value"] / 10 if sell else info["price"]
            squad_details.append(info)

        return {
            "team_id": team_id,
            "current_gw": current_gw,
            # Which gameweek's picks this squad actually came from. Normally the last
            # gameweek with public picks; one earlier when that was a Free Hit.
            "squad_gw": squad_gw,
            "squad": squad_details,
            "bank": selling_summary["bank"] / 10,
            "total_budget": selling_summary["correct_budget"] / 10,
            "chips_used": {
                "wildcards_used": chips_used.get("wildcards_used", 0),
                "free_hits_used": chips_used.get("free_hits_used", 0),
                "bench_boost_used": chips_used.get("bench_boost_used", 0),
                "triple_captain_used": chips_used.get("triple_captain_used", 0),
            },
            # The same four chips, split by the half each use was actually played in.
            # A total cannot answer "has this manager spent the chip for the half being
            # planned?": one use in GW22 is a second-half use, and a consumer deriving
            # the half from the count alone has to assume the first use was GW1-19, so
            # it reads that manager as still holding a Bench Boost. Additive to the
            # totals above rather than replacing them, so existing callers are
            # unaffected.
            "chips_used_by_half": {
                key: {
                    "first_half": min(1, chips_used.get(f"{key}_first_half", 0)),
                    "second_half": min(1, chips_used.get(f"{key}_second_half", 0)),
                }
                for key in (
                    "wildcards_used",
                    "free_hits_used",
                    "bench_boost_used",
                    "triple_captain_used",
                )
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error fetching squad for team %d", team_id)
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/optimize")
async def optimize(req: OptimizeRequest):
    """Run the fpl-solver pipeline and return the optimal strategy."""
    try:
        return await _optimize_inner(req)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Optimization failed for team %d", req.team_id)
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Async endpoint — fires optimization in background, writes result to Supabase
# ---------------------------------------------------------------------------

def _update_job(job_id: str, status: str, result: Any = None, error: str | None = None) -> None:
    if not _supabase:
        logger.warning("Supabase not configured — cannot update job %s", job_id)
        return
    payload: dict[str, Any] = {"status": status, "updated_at": "now()"}
    if result is not None:
        payload["result"] = result
    if error is not None:
        payload["error"] = error
    try:
        _supabase.table("solver_jobs").update(payload).eq("id", job_id).execute()
    except Exception as exc:
        logger.exception("Failed to update solver_jobs for job %s: %s", job_id, exc)


# Floor on the gap between two progress writes. A 25-scenario run finishing in a burst
# would otherwise fire 25 updates in a few seconds, and the frontend polls every 5s —
# so it could not see them anyway. Phase changes ignore this and always write: they are
# rare, and they are the part of the bar that tells the user what is happening.
_PROGRESS_MIN_INTERVAL_S = 2.0


def _patch_solver_job_http1(job_id: str, body: dict[str, Any]) -> None:
    """Patch `solver_jobs` over an independent HTTP/1.1 call (thread-safe, no shared HTTP/2)."""
    if _use_fast_http_supabase():
        url = f"{_SUPABASE_URL.rstrip('/')}/rest/v1/solver_jobs"
        headers = {
            "apikey": _SUPABASE_KEY,
            "Authorization": f"Bearer {_SUPABASE_KEY}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
        }
        params = {"id": f"eq.{job_id}"}
        try:
            resp = requests.patch(url, headers=headers, params=params, json=body, timeout=10)
        except requests.exceptions.SSLError:
            resp = requests.patch(url, headers=headers, params=params, json=body, verify=False, timeout=10)
        resp.raise_for_status()
        return
    if _supabase is not None:
        _supabase.table("solver_jobs").update(body).eq("id", job_id).execute()


def _progress_writer(job_id: str, bg_pool: Optional[concurrent.futures.Executor] = None):
    """
    Build the callback that turns solve progress into a `solver_jobs.progress` row.

    Dispatches updates asynchronously on `bg_pool` (single-worker FIFO) over an
    independent HTTP/1.1 connection so progress reporting takes 0ms on the critical
    solve path and never contends with `_supabase`'s HTTP/2 client.
    """
    state = {"at": 0.0, "phase": ""}

    def _write_progress(payload: dict[str, Any]) -> None:
        try:
            _patch_solver_job_http1(job_id, {"progress": payload, "updated_at": "now()"})
        except Exception:
            logger.debug("Progress write failed for job %s", job_id, exc_info=True)

    def report(phase: str, done: int | None = None, total: int | None = None) -> None:
        if not _supabase:
            return
        now = time.monotonic()
        if phase == state["phase"] and now - state["at"] < _PROGRESS_MIN_INTERVAL_S:
            return
        state["at"] = now
        state["phase"] = phase
        payload: dict[str, Any] = {"phase": phase}
        if done is not None and total is not None:
            payload.update({"done": done, "total": total})
        if bg_pool is not None:
            try:
                bg_pool.submit(_write_progress, payload)
                return
            except RuntimeError:
                pass
        _write_progress(payload)

    return report


def _run_and_store(req: OptimizeRequest, job_id: str) -> None:
    """Background task: run optimize pipeline and persist result to Supabase."""
    _update_job(job_id, "running")
    bg_progress = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        # Reuse the synchronous optimize logic by calling it inline
        import asyncio
        result = asyncio.run(_optimize_inner(req, on_progress=_progress_writer(job_id, bg_progress)))
        bg_progress.shutdown(wait=True)
        _update_job(job_id, "complete", result=result)
        logger.info("Async job %s complete — %.1f pts", job_id, result.get("objective", 0))
    except Exception as exc:
        bg_progress.shutdown(wait=False)
        logger.exception("Async job %s failed", job_id)
        _update_job(job_id, "failed", error=str(exc))


# What a run reports as it goes. Only two of the four can count anything — the others
# are setup and teardown with no natural unit of work — which is why the frontend pairs
# these checkpoints with time-based easing rather than driving the bar from them alone.
ProgressFn = Callable[..., None]


def _noop_progress(phase: str, done: int | None = None, total: int | None = None) -> None:
    """Progress sink for the synchronous endpoint, which has nobody to report to."""


def _players_in_excluded_teams(
    excluded_teams: list[int],
    bootstrap: Optional[dict],
    predictions: pd.DataFrame,
) -> set[int]:
    """Return all FPL element IDs belonging to any club in `excluded_teams`.

    Uses live `bootstrap` club mappings first (authoritative after transfers) and
    falls back to `predictions['player_team_id']` only for elements absent from
    `bootstrap` (e.g. synthetic test frames).
    """
    excluded_team_set = {int(t) for t in (excluded_teams or [])}
    if not excluded_team_set:
        return set()
    bootstrap_clubs = api.player_club_map(bootstrap) if bootstrap else {}
    matched = {pid for pid, cid in bootstrap_clubs.items() if cid in excluded_team_set}
    if predictions is not None and not predictions.empty and "player_team_id" in predictions.columns:
        for pid, cid in zip(predictions["element"], predictions["player_team_id"]):
            ip = int(pid)
            if ip not in bootstrap_clubs and pd.notna(cid) and int(cid) in excluded_team_set:
                matched.add(ip)
    return matched


async def _optimize_inner(req: OptimizeRequest, on_progress: ProgressFn = _noop_progress) -> dict:
    """Pure optimization logic shared by /api/optimize and /api/optimize-async."""
    start_time = time.time()
    on_progress("preparing")

    # Fetch bootstrap and manager chip history concurrently when running against live APIs.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as prep_pool:
        fut_boot = prep_pool.submit(api.fetch_bootstrap_data)
        fut_chips = prep_pool.submit(api.detect_chips_used, req.team_id)
        bootstrap = fut_boot.result()
        detected_chips = fut_chips.result()

    detected_gw = api.detect_current_gw(bootstrap)
    season = api.detect_current_season(bootstrap)

    current_gw = detected_gw
    horizon = min(req.planning_horizon, 38 - current_gw + 1)

    squad_gw = _non_free_hit_squad_gw(current_gw - 1, detected_chips.get("free_hit_gws", []))

    solver_config = _get_static_solver_config()
    points_pred_gw_threshold = cfg.get_solver_params(solver_config).get("points_pred_gw_threshold")
    use_proxy = proxy_predict.should_use_proxy(bootstrap, points_pred_gw_threshold, DATA_DIR)

    # Warm fixtures, gw_data, raw predictions, and app_config in parallel so a cold
    # Cloud Run container pays ~0.7s instead of ~25s of sequential HTTP round-trips.
    if _use_fast_http_supabase() and not use_proxy:
        _warm_data_and_configs_parallel(bootstrap)

    # A caller-supplied squad is one the user has confirmed, so it outranks whatever the
    # FPL API reports — which is only ever as of the last deadline, and is empty
    # pre-season. Skipping the fetches also saves two API round trips.
    if req.squad:
        current_squad = list(req.squad)
        logger.info("Using caller-supplied squad for team %d", req.team_id)
    else:
        team_data = api.fetch_team_data(req.team_id, squad_gw)
        current_squad = team_data["squad"]

    total_budget, bank, selling_discounts = _resolve_money(
        req, current_squad, bootstrap, squad_gw
    )

    fixtures = api.fetch_current_fixtures(bootstrap)

    # The gameweek the predictions were built through, when they came from the table and
    # therefore lag gw_data. None on every path where predictions and gw_data are already
    # the same vintage: proxy predictions synthesize their own gw_data, and the in-process
    # fallback is generated from this very frame.
    predictions_through_gw: Optional[int] = None

    # The standing adjustments apply wherever predictions are PRODUCED, and nowhere else.
    # player_predictions already holds them — the nightly cron bakes them in before it
    # writes — so the table path must not re-apply them or every factor is squared. The
    # two paths that generate numbers on the spot (pre-season proxy, and the in-process
    # fallback when the table is missing or stale) have to, or a solve served from either
    # would quietly ignore corrections the same solve served from the table respects.
    if use_proxy:
        gw_data = proxy_predict.synthesize_gw_data(bootstrap)
        predictions = proxy_predict.load_proxy_predictions(DATA_DIR)
        predictions = _apply_points_multipliers(predictions, _global_points_multipliers())
    else:
        gw_data = _get_gw_data(bootstrap)
        predictions, predictions_through_gw = _predictions_from_supabase(bootstrap, gw_data)
        if predictions is None:
            multipliers, team_tiers = _get_static_csvs()
            current_season_tiers = team_tiers[team_tiers["season"] == season].copy()
            predictions = generate_predictions(gw_data, fixtures, multipliers, current_season_tiers, season)
            predictions_through_gw = None
            predictions = _apply_points_multipliers(predictions, _global_points_multipliers())

    # Then standing per-GW point overrides, this run's own overrides, and zeroed
    # points for suspended players through their suspension return date.
    # Applied before anything reads the numbers — the candidate pool included.
    predictions = _apply_gw_point_overrides(predictions, bootstrap)
    predictions = _apply_points_multipliers(predictions, req.points_multiplier)
    predictions, _ = _zero_suspended_predictions(predictions, bootstrap, fixtures)

    # Parameters from app_config, not from this file — fpl-lad's player_eligibility view
    # reads the same row so Alfie's prediction rankings and this candidate pool always
    # mean the same thing by "worth considering". See _eligibility_config.
    eligibility = _eligibility_config()

    # extra_players bypasses the min_hist_pct filter — new signings, players just
    # back from injury, anyone with too little recent game time to qualify on merit.
    # Standing `eligibility["extra_players"]`, `forced_lineup` and `GW_POINT_OVERRIDES`
    # players are promoted too so they are always eligible to buy in the candidate
    # pool and keep their predictions.
    explicit_include = list(dict.fromkeys(
        list(req.extra_players)
        + list(eligibility.get("extra_players", []))
        + [e.player for e in req.forced_lineup]
        + [e.player for e in req.forced_bench]
        + [e.player for e in req.forced_squad]
        + [e.player for e in req.forced_captain]
        + [e.player for e in req.forced_vice_captain]
        + list(GW_POINT_OVERRIDES.keys())
    ))

    # Every owned player and any explicitly included/forced player must exist in
    # gw_data so the solver has his price and club even if he has 0 minutes played.
    gw_data, unknown_squad_players = proxy_predict.ensure_players_present(
        gw_data,
        list(dict.fromkeys(list(current_squad) + explicit_include)),
        bootstrap,
    )
    # Refresh gw_data["value"] with today's live bootstrap prices so watchlist,
    # Free Hit, and MILP cash-flow constraints all use the exact same live market
    # prices as `_resolve_money` and `_format_solution` (instead of stale last-GW
    # history prices after mid-week price rises/falls).
    gw_data = api.apply_live_prices(gw_data, bootstrap)
    unknown_owned = [p for p in unknown_squad_players if p in set(current_squad)]
    if unknown_owned:
        raise ValueError(
            "FPL has no player data for squad member(s) "
            f"{unknown_owned} — cannot build a plan around them"
        )
    must_include = list(dict.fromkeys(
        list(current_squad)
        + explicit_include
    ))
    # An excluded player the manager already OWNS must stay in the pool: dropping
    # him removes his x variable, the squad-size constraint opens on 14 of 15, and
    # every scenario is INFEASIBLE (observed: dev job f3d1faef, "replace Gabriel
    # with VDV"). He is banned inside the model instead — kept sellable, never
    # ownable past the first legal transfer. Non-owned exclusions keep the old
    # treatment: out of the candidate pool entirely.
    owned_set = set(current_squad)
    banned_owned = [p for p in req.excluded_players if p in owned_set]
    excluded_team_players = _players_in_excluded_teams(req.excluded_teams, bootstrap, predictions)
    excluded_team_unowned = [p for p in sorted(excluded_team_players) if p not in owned_set]
    no_buy_owned = [
        p for p in sorted(excluded_team_players)
        if p in owned_set and p not in set(banned_owned)
    ]
    pool_exclude = list(dict.fromkeys(
        [p for p in req.excluded_players if p not in owned_set]
        + excluded_team_unowned
        + [p for p in NO_BUY_PLAYERS if p not in set(must_include)]
    ))
    # Synthesized gw_data has nobody with real appearances — the filter would
    # exclude everyone, so it's disabled while proxy predictions are in use.
    min_hist_pct = 0.0 if use_proxy else eligibility["min_hist_pct"]
    absent_streak_games = 0 if use_proxy else eligibility["absent_streak_games"]
    present_streak_games = 0 if use_proxy else eligibility["present_streak_games"]
    # max_gw holds the start filter to the same gameweek the points were priced from. The
    # history sync lands an hour before predictions regenerate, so without this every sync
    # opens an hour in which a player can clear the filter on a match his own prediction
    # never saw — and that is exactly the match whose absence inflates him.
    eligible_watchlist = create_watchlist(
        predictions, gw_data,
        min_hist_pct=min_hist_pct,
        max_hist_window=eligibility["max_hist_window"],
        min_minutes=eligibility["min_minutes"],
        absent_streak_games=absent_streak_games,
        present_streak_games=present_streak_games,
        must_include=explicit_include, must_exclude=pool_exclude,
        max_gw=predictions_through_gw,
    )
    watchlist = create_watchlist(
        predictions, gw_data,
        min_hist_pct=min_hist_pct,
        max_hist_window=eligibility["max_hist_window"],
        min_minutes=eligibility["min_minutes"],
        # The proxy path has no real minutes to judge a streak by, same as min_hist_pct.
        absent_streak_games=absent_streak_games,
        present_streak_games=present_streak_games,
        must_include=must_include, must_exclude=pool_exclude,
        max_gw=predictions_through_gw,
    )
    predictions, ineligible_owned = zero_ineligible_squad_predictions(
        predictions, current_squad, eligible_watchlist,
    )

    if req.bucket_top_n:
        watchlist = apply_price_bucket_filter(
            watchlist, predictions, bootstrap,
            current_gw=current_gw, horizon=req.bucket_horizon,
            top_n=req.bucket_top_n, must_include=must_include,
        )

    non_playing_tuples = [(e.player, list(e.gameweeks)) for e in req.non_playing if e.gameweeks] or None

    # Explicit request values win over API detection; None means "use what we detected".
    def _chip_halves(total_override: Optional[int], key: str) -> Tuple[int, int]:
        return _chip_halves_from(detected_chips, key, total_override)

    wildcard_first_half, wildcard_second_half = _wildcard_halves(
        req.use_chips, _chip_halves(req.wildcards_used, "wildcards_used")
    )
    free_hits_used_first_half, free_hits_used_second_half = _chip_halves(
        req.free_hits_used, "free_hits_used"
    )
    bench_boost_used_first_half, bench_boost_used_second_half = _chip_halves(
        req.bench_boost_used, "bench_boost_used"
    )
    triple_captain_used_first_half, triple_captain_used_second_half = _chip_halves(
        req.triple_captain_used, "triple_captain_used"
    )

    # While planning from inside the first half of the season (GW1-19), keep all
    # second-half chips unavailable behind the scenes unless the caller explicitly
    # pinned that chip to a second-half gameweek (GW20+).
    first_half_end = CHIP_WINDOWS["first_half"][1]
    if current_gw <= first_half_end:
        if req.force_wildcard_gw is None or req.force_wildcard_gw <= first_half_end:
            wildcard_second_half = 1
        if req.force_free_hit_gw is None or req.force_free_hit_gw <= first_half_end:
            free_hits_used_second_half = 1
        if req.force_bench_boost_gw is None or req.force_bench_boost_gw <= first_half_end:
            bench_boost_used_second_half = 1
        if req.force_triple_captain_gw is None or req.force_triple_captain_gw <= first_half_end:
            triple_captain_used_second_half = 1

    # Bench Boost is a decision variable inside the MILP (just like Wildcard),
    # so generate_chip_scenarios does not enumerate BB weeks — only forced BB is
    # passed in, and unforced BB availability travels via solver_ctx's
    # bench_boost_first_half / bench_boost_second_half.
    # Triple Captain is still placed post-hoc (exact, since the multiplier is
    # uniform across players and cannot change who is captained).
    defer_bench_boost = False
    if not req.use_chips:
        bench_boost_used_first_half = 1
        bench_boost_used_second_half = 1

    defer_tc_first = (
        req.use_chips
        and triple_captain_used_first_half < 1
        and (req.force_triple_captain_gw is None or req.force_triple_captain_gw > first_half_end)
    )
    defer_tc_second = (
        req.use_chips
        and triple_captain_used_second_half < 1
        and (req.force_triple_captain_gw is None or req.force_triple_captain_gw <= first_half_end)
    )
    defer_triple_captain = defer_tc_first or defer_tc_second

    if not req.use_chips:
        chip_scenarios = [{"name": "No chips", "free_hit_gws": [], "bench_boost_gw": -1, "triple_captain_gw": -1, "force_wildcard_gw": None}]
    else:
        chip_scenarios = generate_chip_scenarios(
            start_gw=current_gw, planning_horizon=horizon,
            free_hits_used_first_half=free_hits_used_first_half,
            free_hits_used_second_half=free_hits_used_second_half,
            bench_boost_used_first_half=1,
            bench_boost_used_second_half=1,
            triple_captain_used_first_half=1 if defer_tc_first else triple_captain_used_first_half,
            triple_captain_used_second_half=1 if defer_tc_second else triple_captain_used_second_half,
            force_free_hit_gw=req.force_free_hit_gw,
            force_bench_boost_gw=req.force_bench_boost_gw,
            force_triple_captain_gw=req.force_triple_captain_gw,
            force_wildcard_gw=req.force_wildcard_gw,
            no_free_hit_gws=req.no_free_hit_gws,
            no_bench_boost_gws=req.no_bench_boost_gws,
            no_triple_captain_gws=req.no_triple_captain_gws,
        )

    if len(chip_scenarios) > req.max_scenarios:
        chip_scenarios = chip_scenarios[:req.max_scenarios]

    forced_lineup_tuples = [(e.player, list(e.gameweeks)) for e in req.forced_lineup if e.gameweeks] or None
    forced_bench_tuples = [(e.player, list(e.gameweeks)) for e in req.forced_bench if e.gameweeks] or None
    forced_squad_tuples = [(e.player, list(e.gameweeks)) for e in req.forced_squad if e.gameweeks] or None
    forced_captain_tuples = [(e.player, list(e.gameweeks)) for e in req.forced_captain if e.gameweeks] or None
    forced_vice_captain_tuples = [(e.player, list(e.gameweeks)) for e in req.forced_vice_captain if e.gameweeks] or None
    forced_formation_dict = req.forced_formation.to_position_dict() if req.forced_formation else None
    fh_watchlist = [p for p in watchlist if p not in set(banned_owned) and p not in set(ineligible_owned)]
    bench_fodder_df = build_free_hit_bench_fodder_df(
        bootstrap,
        excluded_players=list(pool_exclude) + list(banned_owned),
    )
    fh_benefits: dict = {}
    fh_plans = None
    if any(s["free_hit_gws"] for s in chip_scenarios):
        fh_plans = FreeHitPlans(
            start_gw=current_gw, planning_horizon=horizon, budget=total_budget,
            selling_discounts=selling_discounts,
            predictions_df=predictions, gw_data_df=gw_data,
            watchlist_players=fh_watchlist,
            forced_lineup_players=forced_lineup_tuples,
            forced_bench_players=forced_bench_tuples,
            forced_squad_players=forced_squad_tuples,
            forced_captain_players=forced_captain_tuples,
            forced_vice_captain_players=forced_vice_captain_tuples,
            non_playing_players=non_playing_tuples,
            forced_formation=forced_formation_dict,
            blocked_gws=req.no_free_hit_gws,
            bench_fodder_df=bench_fodder_df,
            no_buy_players=no_buy_owned,
        )
        fh_benefits = fh_plans.initial
        # Drop any scenario whose Free Hit sub-problem is infeasible (even after the
        # bench-fodder fallback). The main MILP zeroes Free Hit gameweeks and skips
        # their lineup constraints, so keeping an infeasible FH scenario would let the
        # main MILP return a "solved" plan with 0 points, 0 starters, and all 15 regular
        # squad players dumped on the bench in the Free Hit week.
        def _fh_scenario_feasible(s: dict) -> bool:
            return all(
                fh_benefits.get(g, {}).get("status") == "Optimal"
                and bool(fh_benefits.get(g, {}).get("squad_details"))
                for g in s["free_hit_gws"]
            )

        infeasible_fh_gws = sorted({
            g
            for s in chip_scenarios
            for g in s["free_hit_gws"]
            if fh_benefits.get(g, {}).get("status") != "Optimal"
            or not fh_benefits.get(g, {}).get("squad_details")
        })
        chip_scenarios = [s for s in chip_scenarios if _fh_scenario_feasible(s)]
        if not chip_scenarios:
            gw_list_str = ", ".join(f"GW{g}" for g in infeasible_fh_gws) or "the requested gameweek"
            raise ValueError(
                f"No feasible Free Hit squad found for {gw_list_str} within budget "
                f"£{total_budget / 10:.1f}m and the requested player/club/formation constraints"
            )

    policy = _solver_policy()
    rate = policy["wildcard_rate"]
    fh_rate = policy.get("free_hit_rate", 0.2)

    def _fh_early_penalty(gw: int) -> float:
        deadline = CHIP_WINDOWS["first_half"][1] if gw <= CHIP_WINDOWS["first_half"][1] else CHIP_WINDOWS["second_half"][1]
        return fh_rate * max(0, deadline - gw)

    # Prune FH placements to the top fh_top_k by uplift over the manager's own squad
    # in that week (minus a small early-use penalty). Ranking by raw FH dream-team
    # points picks the exact same two weeks for every manager in the game; ranking by
    # uplift picks the weeks where THIS manager's squad actually has a fixture crunch.
    if req.fh_top_k is not None and fh_benefits:
        fh_scens = [s for s in chip_scenarios if s["free_hit_gws"]]
        if len(fh_scens) > req.fh_top_k:
            squad_df = predictions[predictions["element"].isin(current_squad)]
            own_gw_pts: Dict[int, float] = {}
            for g, grp in squad_df.groupby("event"):
                top11 = sorted(grp["predicted_points"].tolist(), reverse=True)[:11]
                own_gw_pts[int(g)] = sum(top11) + (top11[0] if top11 else 0.0)

            def _fh_score(s: dict) -> float:
                return sum(
                    fh_benefits.get(g, {}).get("total_points", 0.0)
                    - own_gw_pts.get(g, 0.0)
                    - _fh_early_penalty(g)
                    for g in s["free_hit_gws"]
                )
            kept_ids = {id(s) for s in sorted(fh_scens, key=_fh_score, reverse=True)[:req.fh_top_k]}
            dropped = [s["name"] for s in fh_scens if id(s) not in kept_ids]
            chip_scenarios = [
                s for s in chip_scenarios if not s["free_hit_gws"] or id(s) in kept_ids
            ]
            logger.info(
                "FH pruning: kept top %d of %d FH placements by precomputed benefit "
                "(%d scenarios remain); dropped: %s",
                req.fh_top_k, len(fh_scens), len(chip_scenarios), dropped,
            )

    best_result = None
    best_total = -float("inf")
    scenario_results = []

    # Everything a worker process needs to rebuild a solver on its own side.
    solver_ctx = {
        "horizon": horizon,
        "budget": total_budget,
        "start_gw": current_gw,
        # Already baked into `predictions` above by _apply_points_multipliers, which runs
        # early enough to also shape the candidate pool. Letting the solver apply the same
        # list again would square every multiplier.
        "points_multiplier": None,
        "forced_lineup": forced_lineup_tuples,
        "forced_bench": forced_bench_tuples,
        "forced_squad": forced_squad_tuples,
        "forced_captain": forced_captain_tuples,
        "forced_vice_captain": forced_vice_captain_tuples,
        "forced_formation": forced_formation_dict,
        "non_playing": non_playing_tuples,
        "banned_players": banned_owned,
        "no_buy_players": no_buy_owned,
        "no_transfer_gws": list(req.no_transfer_gws),
        "rolled_transfers": [(e.gw, e.count) for e in req.rolled_transfers],
        "no_wildcard_gws": list(req.no_wildcard_gws),
        "no_bench_boost_gws": list(req.no_bench_boost_gws),
        "first_gw_penalty": -1,
        "future_gw_penalty": float(policy.get("future_gw_transfer_penalty", 0.0)),
        "round_trip_penalty": float(policy.get("round_trip_penalty", -2.5)),
        "wasted_5ft_penalty": float(policy.get("wasted_5ft_penalty", -3.0)),
        "hit_xp_threshold": float(policy.get("hit_xp_threshold", 2.0)),
        "sub_probability": 0.0,
        "predictions": predictions,
        "gw_data": gw_data,
        "watchlist": watchlist,
        "current_squad": current_squad,
        "free_transfers": req.free_transfers,
        "wildcard_first_half": wildcard_first_half,
        "wildcard_second_half": wildcard_second_half,
        "bench_boost_first_half": bench_boost_used_first_half,
        "bench_boost_second_half": bench_boost_used_second_half,
        "time_limit": req.time_limit_per_scenario,
        "solver_name": req.solver.upper(),
        "mip_gap": req.mip_gap,
        "bank": bank,
        "selling_discounts": selling_discounts,
        # How the solver tells a real blank gameweek from a player it simply has no
        # forecast for. Without these it falls back to "no forecast means no fixture",
        # which two gameweeks into a season is wrong for most of the game.
        "player_clubs": api.player_club_map(bootstrap),
        "club_gameweeks": api.club_gameweek_map(fixtures),
        "wildcard_rate": rate,
    }

    has_any_forced_picks = any((
        forced_lineup_tuples,
        forced_bench_tuples,
        forced_squad_tuples,
        forced_captain_tuples,
        forced_vice_captain_tuples,
    ))

    def _enable_main_pool_bench_fodder() -> bool:
        if solver_ctx.get("fodder_only_players") or bench_fodder_df is None or bench_fodder_df.empty:
            return False
        current_wl_set = set(solver_ctx["watchlist"])
        fodder_ids = [
            int(pid)
            for pid in bench_fodder_df["element"].tolist()
            if int(pid) not in current_wl_set
        ]
        if not fodder_ids:
            return False
        new_gw_data, _ = proxy_predict.ensure_players_present(
            solver_ctx["gw_data"],
            fodder_ids,
            bootstrap,
        )
        solver_ctx["gw_data"] = new_gw_data
        solver_ctx["watchlist"] = list(dict.fromkeys(list(solver_ctx["watchlist"]) + fodder_ids))
        solver_ctx["fodder_only_players"] = fodder_ids
        logger.info(
            "Enabled main-pool bench-fodder fallback with %d cheap players for team %d",
            len(fodder_ids), req.team_id,
        )
        return True

    if has_any_forced_picks and needs_main_pool_bench_fodder(
        start_gw=current_gw,
        planning_horizon=horizon,
        budget=total_budget,
        watchlist_players=watchlist,
        bootstrap=bootstrap,
        current_squad=current_squad,
        selling_discounts=selling_discounts,
        bank=bank,
        forced_lineup_players=forced_lineup_tuples,
        forced_bench_players=forced_bench_tuples,
        forced_squad_players=forced_squad_tuples,
        forced_captain_players=forced_captain_tuples,
        forced_vice_captain_players=forced_vice_captain_tuples,
        force_free_hit_gw=req.force_free_hit_gw,
    ):
        _enable_main_pool_bench_fodder()

    on_progress("scenarios", 0, len(chip_scenarios))
    raw_results = solve_scenarios(
        chip_scenarios, solver_ctx,
        on_progress=lambda done, total: on_progress("scenarios", done, total),
    )
    if (
        has_any_forced_picks
        and not solver_ctx.get("fodder_only_players")
        and not any(r.get("status") == "solved" for r in raw_results)
        and _enable_main_pool_bench_fodder()
    ):
        logger.warning(
            "All %d scenario(s) infeasible with regular watchlist on forced-pick run; "
            "retrying once with bench-fodder fallback",
            len(chip_scenarios),
        )
        raw_results = solve_scenarios(
            chip_scenarios, solver_ctx,
            on_progress=lambda done, total: on_progress("scenarios", done, total),
        )

    def _as_result(raw: dict) -> Optional[dict]:
        scenario = raw["scenario"]
        plans = fh_plans.for_solution(raw["solution"], scenario["free_hit_gws"]) if fh_plans else {}
        if plans is None:
            return None
        fh_total = sum(plan["total_points"] for plan in plans.values())
        fh_pen = sum(_fh_early_penalty(gw) for gw in scenario["free_hit_gws"])
        paid_total = sum(
            int(tr.get("paid_transfers", 0))
            for tr in (raw["solution"].get("transfers") or {}).values()
        )
        hit_offset = (FPL_TRANSFER_COST - TRANSFER_PENALTY_POINTS) * paid_total
        bb_gws_in_sol = [
            current_gw + t - 1
            for t, c in (raw["solution"].get("chips") or {}).items()
            if "bench_boost" in c
        ]
        bb_gw_chosen = bb_gws_in_sol[0] if bb_gws_in_sol else scenario["bench_boost_gw"]
        scen_name = scenario["name"]
        for g in bb_gws_in_sol:
            tag = f"BB GW{g}"
            if tag not in scen_name:
                scen_name = f"{scen_name} | {tag}"
        return {"scenario_name": scen_name, "free_hit_gws": scenario["free_hit_gws"],
                "bench_boost_gw": bb_gw_chosen, "solution": raw["solution"],
                "squad_points": raw["squad_points"], "scenario": scenario, "fh_plans": plans,
                "total_points": raw["base_points"] + fh_total,
                "selection_points": raw["base_points"] + fh_total + hit_offset - fh_pen}

    best_selection = -float("inf")
    for raw in raw_results:
        if raw["status"] != "solved":
            continue
        result = _as_result(raw)
        if result is None:
            continue
        scenario_results.append(result)

        if result["selection_points"] > best_selection:
            best_selection = result["selection_points"]
            best_total = result["total_points"]
            best_result = result

    # ── EXPERIMENTAL shadow evaluation of Free Hit pruning — logging only. ──
    # Question under test: could the 16 "FH in GW g" scenarios be pruned to a
    # top-K before solving, the way BB/TC placements already are?
    # The precomputed FH points are an upper estimate before permanent sales.
    # Two candidate rankings, logged against the truth the full enumeration just
    # produced: the FH week's own precomputed points ("benefit"), and that minus
    # what the no-chip plan scored the same week ("uplift" — the opportunity cost
    # proxy). If the true winner consistently ranks top-3 in either, pruning to
    # K=6 is safe; if it ever ranks below K, this idea dies here.
    try:
        _fh_rows = [r for r in scenario_results if len(r["free_hit_gws"]) == 1]
        _nochip = next((r for r in scenario_results if not r["free_hit_gws"]), None)
        if len(_fh_rows) >= 4 and _nochip is not None and fh_benefits:
            _nochip_week_pts: Dict[int, float] = {}
            for _t, _lineup in _nochip["solution"]["lineups"].items():
                _gw = current_gw + _t - 1
                _pts = sum(
                    _nochip["squad_points"].get((_p, _gw), 0.0)
                    for _p in _lineup.get("starters", [])
                )
                _cap = _nochip["solution"]["captains"].get(_t)
                if _cap is not None:
                    _pts += _nochip["squad_points"].get((_cap, _gw), 0.0)
                _nochip_week_pts[_gw] = _pts
            _shadow = []
            for _r in _fh_rows:
                _g = _r["free_hit_gws"][0]
                _benefit = fh_benefits.get(_g, {}).get("total_points", 0.0)
                _shadow.append({
                    "gw": _g,
                    "true": round(_r["total_points"], 1),
                    "benefit": round(_benefit, 1),
                    "uplift": round(_benefit - _nochip_week_pts.get(_g, 0.0), 1),
                })
            _winner_gw = max(_shadow, key=lambda x: x["true"])["gw"]
            def _winner_rank(key: str) -> int:
                _order = sorted(_shadow, key=lambda x: -x[key])
                return next(i + 1 for i, x in enumerate(_order) if x["gw"] == _winner_gw)
            logger.info(
                "FH-prune shadow: true winner GW%d ranks %d/%d by benefit-only, "
                "%d/%d by uplift. rows=%s",
                _winner_gw, _winner_rank("benefit"), len(_shadow),
                _winner_rank("uplift"), len(_shadow),
                sorted(_shadow, key=lambda x: -x["true"]),
            )
    except Exception:
        logger.exception("FH-prune shadow evaluation failed (harmless)")

    # Score every solved FH-only plan's best legal Bench Boost GW and/or Triple
    # Captain GW (whichever is deferred — see the comment above defer_bench_boost),
    # then re-solve only the top-scored (FH, BB, TC) combinations as full MILPs.
    # BB is picked first and excluded from TC's candidates, not jointly optimized
    # with it: cheap to score either way, but scoring every (BB gw, TC gw) pair
    # together buys little given both get a full re-solve below anyway.
    bb_gws = bench_boost_candidate_gws(
        start_gw=current_gw, planning_horizon=horizon,
        used_first_half=0 if defer_bb_first else 1,
        used_second_half=0 if defer_bb_second else 1,
        blocked_gws=req.no_bench_boost_gws,
    ) if defer_bench_boost else []
    tc_gws = triple_captain_candidate_gws(
        start_gw=current_gw, planning_horizon=horizon,
        used_first_half=0 if defer_tc_first else 1,
        used_second_half=0 if defer_tc_second else 1,
        blocked_gws=req.no_triple_captain_gws,
    ) if defer_triple_captain else []

    def _place_bb_tc(result: dict) -> Tuple[Optional[int], Optional[int], float]:
        """Best post-hoc (BB gw, TC gw) for an already-solved plan, and what they add."""
        wildcard_gws = [
            current_gw + t - 1
            for t, tr in result["solution"]["transfers"].items()
            if tr.get("wildcard_active")
        ]
        bb_gws_active = [
            current_gw + t - 1
            for t, c in (result["solution"].get("chips") or {}).items()
            if "bench_boost" in c
        ]
        forced_bb = result["scenario"]["bench_boost_gw"]
        forced_tc = result["scenario"]["triple_captain_gw"]

        if defer_bench_boost:
            bb_gw, bb_bonus = find_best_bench_boost_gw(
                lineups_by_t=result["solution"]["lineups"],
                expected_points=result["squad_points"],
                wildcard_gws=wildcard_gws + ([forced_bb] if forced_bb != -1 else []),
                start_gw=current_gw, horizon=horizon,
                free_hit_gws=result["free_hit_gws"],
                triple_captain_gw=forced_tc,
                candidate_gws=bb_gws,
                sub_probability=0.0,
            )
        else:
            # Already baked into this scenario's own full solve (chosen inside
            # the MILP, forced, or not available in the first place) — nothing to add.
            bb_gw = bb_gws_active[0] if bb_gws_active else (forced_bb if forced_bb != -1 else None)
            bb_bonus = 0.0

        if defer_triple_captain:
            tc_gw, tc_bonus = find_best_triple_captain_gw(
                captains_by_t=result["solution"]["captains"],
                expected_points=result["squad_points"],
                wildcard_gws=wildcard_gws + bb_gws_active + ([forced_bb] if forced_bb != -1 else []) + ([forced_tc] if forced_tc != -1 else []),
                start_gw=current_gw, horizon=horizon,
                free_hit_gws=result["free_hit_gws"],
                bench_boost_gw=bb_gw if bb_gw is not None else -1,
                candidate_gws=tc_gws,
                sub_probability=0.0,
            )
        else:
            tc_gw = forced_tc if forced_tc != -1 else None
            tc_bonus = 0.0

        return bb_gw, tc_gw, (bb_bonus or 0.0) + (tc_bonus or 0.0)

    def _with_placed_chips(result: dict, bb_gw: Optional[int], tc_gw: Optional[int], bonus: float) -> dict:
        """
        The plan as solved, with post-hoc BB/TC written onto it instead of re-solved.

        Triple Captain is exact this way (same captain, one more multiple). Bench
        Boost is the approximation the re-solve exists to correct: a BB-aware solve
        might pick a different bench. chip_resolve_top_k=0 trades that for a round.
        """
        chips = {t: list(c) for t, c in result["solution"]["chips"].items()}
        for gw, chip in ((bb_gw, "bench_boost"), (tc_gw, "triple_captain")):
            if gw is not None and gw != result["scenario"].get(f"{chip}_gw"):
                t_chip = gw - current_gw + 1
                if chip not in chips.get(t_chip, []):
                    chips.setdefault(t_chip, []).append(chip)
        parts = [f"BB GW{bb_gw}"] if (bb_gw is not None and f"BB GW{bb_gw}" not in result["scenario_name"]) else []
        parts += [f"TC GW{tc_gw}"] if (tc_gw is not None and f"TC GW{tc_gw}" not in result["scenario_name"]) else []
        name = " | ".join([result["scenario_name"], *parts])
        scenario = {
            **result["scenario"], "name": name,
            "bench_boost_gw": bb_gw if bb_gw is not None else -1,
            "triple_captain_gw": tc_gw if tc_gw is not None else -1,
        }
        return {**result, "scenario_name": name, "scenario": scenario,
                "bench_boost_gw": scenario["bench_boost_gw"],
                "solution": {**result["solution"], "chips": chips},
                "total_points": result["total_points"] + bonus,
                "selection_points": result.get("selection_points", result["total_points"]) + bonus}

    if (defer_bench_boost or defer_triple_captain) and scenario_results:
        ranked = []
        for result in scenario_results:
            bb_gw, tc_gw, bonus = _place_bb_tc(result)
            if bb_gw is None and tc_gw is None:
                continue
            ranked.append((result, bb_gw, tc_gw, bonus))

        # Dedup identical (FH, BB, TC) allocations — different FH-only scenarios
        # can independently land on the same BB/TC placement, and re-solving the
        # same combination twice buys nothing.
        seen = set()
        deduped = []
        for item in ranked:
            result, bb_gw, tc_gw, _ = item
            key = (tuple(result["free_hit_gws"]), bb_gw, tc_gw)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)

        deduped.sort(key=lambda item: item[0].get("selection_points", item[0]["total_points"]) + item[3], reverse=True)

        if req.chip_resolve_top_k == 0 and deduped:
            placed = _with_placed_chips(*deduped[0])
            if placed["selection_points"] > best_selection:
                best_selection = placed["selection_points"]
                best_total = placed["total_points"]
                best_result = placed

        final_scenarios = []
        for result, bb_gw, tc_gw, _ in deduped[:req.chip_resolve_top_k]:
            chip_parts = [f"BB GW{bb_gw}"] if bb_gw is not None else []
            chip_parts += [f"TC GW{tc_gw}"] if tc_gw is not None else []
            name = " | ".join([result["scenario_name"], *chip_parts]) if chip_parts else result["scenario_name"]
            final_scenarios.append({
                "name": name,
                "free_hit_gws": result["free_hit_gws"],
                "bench_boost_gw": bb_gw if bb_gw is not None else -1,
                "triple_captain_gw": tc_gw if tc_gw is not None else -1,
                "force_wildcard_gw": req.force_wildcard_gw,
            })

        if final_scenarios:
            on_progress("chip_resolve", 0, len(final_scenarios))
        for raw in solve_scenarios(
            final_scenarios, solver_ctx,
            on_progress=lambda done, total: on_progress("chip_resolve", done, total),
        ):
            if raw["status"] != "solved":
                continue
            candidate = _as_result(raw)
            if candidate is not None and candidate["selection_points"] > best_selection:
                best_selection = candidate["selection_points"]
                best_total = candidate["total_points"]
                best_result = candidate

    if not best_result:
        if any(r.get("status") == "time_limited" for r in raw_results):
            raise ValueError(
                f"Optimizer timed out after {req.time_limit_per_scenario}s before finding a verified plan"
            )
        raise ValueError("No feasible solution found")

    on_progress("finalising")

    # Workers return plain data, not solver objects; rebuild the winner's solver
    # (~0.2s, no solve) for the fields _format_solution reads.
    best_solver = build_solver(best_result["scenario"], solver_ctx)

    # Apply the invisible bench-vs-lineup template tie-breaker ONLY to the winning
    # plan so transfers, chips, and scenario selection remain 100% pure xP while
    # close starting-XI vs bench calls favour higher-ownership / higher-price players.
    fh_benefits_final = dict(best_result["fh_plans"])
    lineup_template_bonus = float(
        policy.get("lineup_template_bonus", DEFAULT_LINEUP_TEMPLATE_BONUS)
    )
    if lineup_template_bonus > 0.0:
        template_bonus = build_template_bonus_map(
            bootstrap, max_bonus=lineup_template_bonus
        )
        if template_bonus:
            best_total += apply_template_tiebreaker_to_solution(
                best_result["solution"],
                best_solver,
                template_bonus,
                max_bonus=lineup_template_bonus,
            )
            if fh_benefits_final:
                for fh_gw in best_result["free_hit_gws"]:
                    if fh_gw not in fh_benefits_final:
                        continue
                    updated_fh, fh_delta = apply_template_tiebreaker_to_free_hit(
                        fh_benefits_final[fh_gw],
                        gw=fh_gw,
                        start_gw=current_gw,
                        template_bonus=template_bonus,
                        forced_lineup_players=forced_lineup_tuples,
                        forced_bench_players=forced_bench_tuples,
                        forced_captain_players=forced_captain_tuples,
                        forced_vice_captain_players=forced_vice_captain_tuples,
                        non_playing_players=non_playing_tuples,
                        forced_formation=forced_formation_dict,
                        hit_xp_threshold=solver_ctx["hit_xp_threshold"],
                        max_bonus=lineup_template_bonus,
                    )
                    fh_benefits_final[fh_gw] = updated_fh
                    best_total += fh_delta

    result = _format_solution(
        best_result["solution"], best_solver,
        best_solver.players, current_gw, best_total,
        best_result["scenario_name"], fh_benefits_final, bootstrap,
    )

    alternatives: List[dict] = []
    gw0 = (result.get("gameweeks") or [None])[0]
    if horizon > 1 and gw0 and gw0.get("chip") not in ("free_hit", "wildcard"):
        blocked_gws = [current_gw + offset for offset in range(min(3, horizon))]
        blocked_gw_set = set(blocked_gws)
        user_forced_ids: set[int] = set()
        for entries in (
            req.forced_lineup,
            req.forced_bench,
            req.forced_squad,
            req.forced_captain,
            req.forced_vice_captain,
        ):
            for entry in (entries or []):
                if any(int(g) in blocked_gw_set for g in (entry.gameweeks or [])):
                    user_forced_ids.add(int(entry.player))

        def _ordered_eligible_buys(gw_entry: dict, extra_exclude: set[int] = frozenset()) -> List[int]:
            st_xp = {int(s["id"]): float(s.get("expected_points", 0.0)) for s in (gw_entry.get("starters") or [])}
            b_xp = {int(b["id"]): float(b.get("expected_points", 0.0)) for b in (gw_entry.get("bench") or [])}
            cands = [
                p for p in (gw_entry.get("transfers_in") or [])
                if int(p["id"]) not in user_forced_ids and int(p["id"]) not in extra_exclude
            ]
            cands.sort(
                key=lambda p: (
                    1 if int(p["id"]) in st_xp else 0,
                    st_xp.get(int(p["id"]), b_xp.get(int(p["id"]), 0.0)),
                ),
                reverse=True,
            )
            return [int(p["id"]) for p in cands]

        bought_ids = _ordered_eligible_buys(gw0)
        k_subs = len(bought_ids)
        if k_subs >= 1:
            fh_gws_pinned = [int(g["gw"]) for g in result["gameweeks"] if g.get("chip") == "free_hit"]
            bb_gw_pinned = next((int(g["gw"]) for g in result["gameweeks"] if g.get("chip") == "bench_boost"), -1)
            tc_gw_pinned = next((int(g["gw"]) for g in result["gameweeks"] if g.get("chip") == "triple_captain"), -1)
            wc_gws_pinned = [int(g["gw"]) for g in result["gameweeks"] if g.get("chip") == "wildcard"]
            wc_first_pinned = next((g for g in wc_gws_pinned if g <= CHIP_WINDOWS["first_half"][1]), None)
            wc_second_pinned = next((g for g in wc_gws_pinned if g >= CHIP_WINDOWS["second_half"][0]), None)
            wc_halves_pinned = (
                0 if wc_first_pinned is not None else 1,
                0 if wc_second_pinned is not None else 1,
            )
            force_wc_pinned = wc_gws_pinned[0] if wc_gws_pinned else None

            def _make_alt_scenario(label: str, blocked_pids: List[int]) -> dict:
                return {
                    "name": label,
                    "free_hit_gws": list(fh_gws_pinned),
                    "bench_boost_gw": bb_gw_pinned,
                    "triple_captain_gw": tc_gw_pinned,
                    "force_wildcard_gw": force_wc_pinned,
                    "wildcard_halves": wc_halves_pinned,
                    "bench_boost_halves": (1, 1),
                    "banned_squad_players": [(int(pid), list(blocked_gws)) for pid in blocked_pids],
                    "min_transfers_gw1": 1,
                }

            def _format_alt(raw_alt: dict, blocked_pids: List[int]) -> Optional[dict]:
                if raw_alt.get("status") != "solved":
                    return None
                scen = raw_alt["scenario"]
                alt = _as_result(raw_alt)
                if alt is None:
                    return None
                alt_solver = build_solver(scen, solver_ctx)
                if alt_solver is None:
                    return None
                fmt = _format_solution(
                    raw_alt["solution"],
                    alt_solver,
                    alt_solver.players,
                    current_gw,
                    alt["total_points"],
                    result["scenario"],
                    alt["fh_plans"],
                    bootstrap,
                )
                fmt["blocked_players"] = [_player_info(bootstrap, int(pid)) for pid in blocked_pids]
                fmt["blocked_gws"] = list(blocked_gws)
                return fmt

            alt_t0 = time.time()
            if k_subs == 1:
                p1 = bought_ids[0]
                raw_opt2 = solve_scenarios([_make_alt_scenario("Option 2", [p1])], solver_ctx)[0]
                opt2 = _format_alt(raw_opt2, [p1])
                if opt2 is not None:
                    alternatives.append(opt2)
                    opt2_buys = _ordered_eligible_buys(opt2["gameweeks"][0], extra_exclude={p1})
                    if opt2_buys:
                        p2_from_opt2 = opt2_buys[0]
                        raw_opt3 = solve_scenarios(
                            [_make_alt_scenario("Option 3", [p1, p2_from_opt2])],
                            solver_ctx,
                        )[0]
                        opt3 = _format_alt(raw_opt3, [p1, p2_from_opt2])
                        if opt3 is not None:
                            alternatives.append(opt3)
            else:
                if k_subs == 2:
                    blocks_opt2 = [bought_ids[0]]
                    blocks_opt3 = [bought_ids[1]]
                elif k_subs == 3:
                    blocks_opt2 = [bought_ids[0], bought_ids[1]]
                    blocks_opt3 = [bought_ids[1], bought_ids[2]]
                else:
                    blocks_opt2 = bought_ids[:3]
                    blocks_opt3 = bought_ids[3:6] if k_subs >= 6 else bought_ids[-3:]

                raw_pair = solve_scenarios(
                    [
                        _make_alt_scenario("Option 2", blocks_opt2),
                        _make_alt_scenario("Option 3", blocks_opt3),
                    ],
                    solver_ctx,
                )
                opt2 = _format_alt(raw_pair[0], blocks_opt2)
                opt3 = _format_alt(raw_pair[1], blocks_opt3)
                if opt2 is not None:
                    alternatives.append(opt2)
                if opt3 is not None:
                    opt2_in_set = (
                        {int(p["id"]) for p in (opt2["gameweeks"][0].get("transfers_in") or [])}
                        if opt2 is not None
                        else None
                    )
                    opt3_in_set = {int(p["id"]) for p in (opt3["gameweeks"][0].get("transfers_in") or [])}
                    if opt2_in_set is not None and opt3_in_set == opt2_in_set:
                        extra_cands = (
                            _ordered_eligible_buys(opt2["gameweeks"][0], extra_exclude=set(blocks_opt3))
                            if opt2 is not None
                            else []
                        )
                        if extra_cands:
                            blocks_opt3_retry = list(dict.fromkeys(blocks_opt3 + [extra_cands[0]]))
                            raw_opt3_retry = solve_scenarios(
                                [_make_alt_scenario("Option 3", blocks_opt3_retry)],
                                solver_ctx,
                            )[0]
                            opt3_retry = _format_alt(raw_opt3_retry, blocks_opt3_retry)
                            if opt3_retry is not None:
                                opt3_retry_in = {
                                    int(p["id"]) for p in (opt3_retry["gameweeks"][0].get("transfers_in") or [])
                                }
                                if opt3_retry_in != opt2_in_set:
                                    alternatives.append(opt3_retry)
                    else:
                        alternatives.append(opt3)

            logger.info(
                "Solved %d next-GW alternative(s) (k_subs=%d) in %.2fs",
                len(alternatives), k_subs, time.time() - alt_t0,
            )

    result["alternatives"] = alternatives
    result["elapsed_seconds"] = round(time.time() - start_time, 1)
    result["scenarios_evaluated"] = len(chip_scenarios)
    return result


@app.post("/api/optimize-async")
async def optimize_async(
    req: OptimizeRequest,
    job_id: str = Query(..., description="UUID of the solver_jobs row to update"),
):
    """
    Run the optimization inside this request and persist the result to Supabase.

    This used to hand the solve to a BackgroundTask and answer 202 at once. That forced
    the service onto instance-based billing (`cpu-throttling=false`): under Cloud Run's
    default request-based billing the CPU is throttled to nothing the moment the response
    has gone, and a background solve stalls. Instance-based billing charges for the whole
    life of the instance, and Cloud Run keeps one warm ~12-15 minutes after its last work
    — measured on fpl-solver-dev 2026-09-09: 9.7 billable instance-hours for 2.9 hours of
    actual solving. Doing the work inside the request is what lets the service go back to
    request-based billing, where that idle time is free.

    Nobody waits on this response. fpl-lad fires the request and never reads the body —
    progress and the result travel through `solver_jobs` — so the status code is
    informational, and a rejected payload still 422s before any of this runs. The one
    thing the caller must do is keep the request timeout above a long solve (900s).

    Runs in the threadpool, not on the event loop: `_run_and_store` is minutes of
    synchronous CPU work, and a blocked loop would take /api/health down with it.
    """
    await run_in_threadpool(_run_and_store, req, job_id)
    return {"ok": True, "job_id": job_id}


# ---------------------------------------------------------------------------
# Daily predictions job — meant to be hit by GCP Cloud Scheduler, ~1 hour
# after fpl-lad's fpl-sync cron populates player_gw_history for the day.
# Generates the same component-based predictions /api/optimize uses, but
# once for everyone, and writes them to Supabase so both Alfie and the
# solver can read them back instead of recomputing per request.
# ---------------------------------------------------------------------------

def _predictions_sync_enabled(default: bool = True) -> bool:
    """
    Read app_config.predictions_sync_enabled.

    Defaults to enabled when the row is absent or unreadable, so a missing key
    never silently stops predictions from being generated — the flag has to be
    set to false deliberately to take effect.
    """
    try:
        resp = (
            _supabase.table("app_config")
            .select("value")
            .eq("key", "predictions_sync_enabled")
            .maybe_single()
            .execute()
        )
    except Exception:
        logger.exception("Could not read predictions_sync_enabled — assuming %s", default)
        return default

    if not resp or not getattr(resp, "data", None):
        return default

    value = resp.data.get("value")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "off", "no")
    return default


@app.post("/api/cron/generate-predictions")
async def generate_predictions_cron(secret: str = Query(...)):
    if not _CRON_SECRET or secret != _CRON_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if _supabase is None:
        raise HTTPException(status_code=503, detail="Supabase not configured on this service")

    # Kill switch. Early in the season player_predictions is populated by hand
    # with proxy predictions (see fpl-lad's proxy-points-predictions skill) and
    # must stay static — regenerating would overwrite it with the empty result
    # the real pipeline produces before any fixtures have been played. Flip
    # app_config.predictions_sync_enabled back to true to resume normal syncing.
    if not _predictions_sync_enabled():
        logger.info("generate-predictions cron: skipped (predictions_sync_enabled = false)")
        return {"ok": True, "rows_written": 0, "note": "predictions sync disabled via app_config"}

    start_time = time.time()

    bootstrap = api.fetch_bootstrap_data()
    season = api.detect_current_season(bootstrap)

    gw_data = _get_gw_data(bootstrap)
    if gw_data.empty or "minutes" not in gw_data.columns:
        # No fixture has been played yet this season (e.g. pre-season, before GW1's
        # deadline) — generate_predictions() needs real minutes-played history to
        # build player averages from. Nothing to do yet; try again on the next run.
        return {"ok": True, "rows_written": 0, "note": "no gameweek data yet this season"}

    fixtures = api.fetch_current_fixtures(bootstrap)
    multipliers = pd.read_csv(DATA_DIR / "multipliers.csv")
    team_tiers = pd.read_csv(DATA_DIR / "team_tiers.csv")
    current_season_tiers = team_tiers[team_tiers["season"] == season].copy()

    predictions = generate_predictions(gw_data, fixtures, multipliers, current_season_tiers, season)
    if len(predictions) == 0:
        return {"ok": True, "rows_written": 0, "note": "generate_predictions returned no rows"}

    # The standing manual corrections are baked in HERE, before the rows are written, so
    # player_predictions is the single adjusted number everything downstream quotes — the
    # solver, Alfie's SQL, the player_eligibility view. Applying them solver-side instead
    # would have left Alfie answering "Guéhi is predicted 2.5" about a plan built on 3.0.
    # The cost, accepted deliberately: the table no longer holds raw model output, and a
    # change to app_config.points_multiplier only lands on the next run of this cron.
    standing = _global_points_multipliers()
    predictions = _apply_points_multipliers(predictions, standing)

    # Sum the 9 scoring components down to one predicted_points total per
    # player per gameweek — simplest shape for both Alfie's SQL and the solver
    # (which already sums per (element, event) itself when it loads predictions).
    totals = predictions.groupby(["element", "event"], as_index=False)["predicted_points"].sum()
    totals = _apply_gw_point_overrides(totals, bootstrap)
    totals, suspended_zeroed = _zero_suspended_predictions(totals, bootstrap, fixtures)

    generated_at = datetime.now(timezone.utc).isoformat()
    # The last gameweek of real history behind these numbers — the same value
    # generate_predictions() derives internally as `last_played_gw`. Stamped on every row so
    # a consumer can tell what this prediction could and could not have seen, rather than
    # inferring it from `generated_at` and the sync schedule. The solver uses it to hold its
    # eligibility filter to the same vintage; see create_watchlist's `max_gw`.
    gw_col = "GW" if "GW" in gw_data.columns else "round"
    through_gw = int(gw_data[gw_col].max())
    rows = [
        {
            "player_id": int(r.element),
            "event": int(r.event),
            "predicted_points": round(float(r.predicted_points), 1),
            "generated_at": generated_at,
            "through_gw": through_gw,
        }
        for r in totals.itertuples()
    ]

    BATCH_SIZE = 500
    written = 0
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        _supabase.table("player_predictions").upsert(batch, on_conflict="player_id,event").execute()
        written += len(batch)

    # Also compute and store team-level fixture predictions (predicted_goals,
    # predicted_goals_conceded, clean_sheet_prob) for upcoming fixtures.
    team_rows_written = 0
    team_stale_deleted = 0
    try:
        team_preds_df = generate_team_predictions(gw_data, fixtures, last_played_gw=through_gw)
        team_rows = [
            {
                "team_id": int(r.team_id),
                "fixture_id": int(r.fixture_id),
                "event": int(r.event),
                "opponent_team": int(r.opponent_team),
                "is_home": bool(r.is_home),
                "predicted_goals": round(float(r.predicted_goals), 2),
                "predicted_goals_conceded": round(float(r.predicted_goals_conceded), 2),
                "clean_sheet_prob": round(float(r.clean_sheet_prob), 3),
                "through_gw": through_gw,
                "generated_at": generated_at,
            }
            for r in team_preds_df.itertuples()
        ]
        for i in range(0, len(team_rows), BATCH_SIZE):
            batch = team_rows[i : i + BATCH_SIZE]
            _supabase.table("team_predictions").upsert(batch, on_conflict="team_id,fixture_id").execute()
            team_rows_written += len(batch)
        if team_rows_written:
            t_del = (
                _supabase.table("team_predictions")
                .delete()
                .gt("event", through_gw)
                .lt("generated_at", generated_at)
                .execute()
            )
            team_stale_deleted = len(t_del.data or [])
    except Exception:
        logger.exception("generate-predictions cron: team_predictions sync failed (non-fatal)")

    # Drop future-gameweek predictions (`event > through_gw`) this run did not rewrite,
    # while preserving historical/already-started gameweeks (`event <= through_gw`)
    # so past predictions remain intact in the database.
    stale_deleted = 0
    if written:
        _invalidate_predictions_cache()
        try:
            deleted = (
                _supabase.table("player_predictions")
                .delete()
                .gt("event", through_gw)
                .lt("generated_at", generated_at)
                .execute()
            )
            stale_deleted = len(deleted.data or [])
        except Exception:
            logger.exception("generate-predictions cron: stale row purge failed")

    elapsed = round(time.time() - start_time, 1)
    logger.info(
        "generate-predictions cron: wrote %d player rows (purged %d future stale), %d team rows (purged %d future stale), in %.1fs",
        written, stale_deleted, team_rows_written, team_stale_deleted, elapsed,
    )
    return {
        "ok": True,
        "rows_written": written,
        "stale_rows_deleted": stale_deleted,
        "team_rows_written": team_rows_written,
        "team_stale_rows_deleted": team_stale_deleted,
        # Reported, not just logged: these numbers are the owner's manual corrections
        # baked into the table, and "did my multiplier actually land?" has no other
        # answer from outside. A sudden 0 here means app_config was emptied, renamed or
        # unreadable — same class of silent failure as fpl-sync's unavailableFlagged.
        "multipliers_applied": {e.player: e.multiplier for e in standing},
        "suspended_zeroed": suspended_zeroed,
        "elapsed_seconds": elapsed,
    }
