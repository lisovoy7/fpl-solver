"""
Single FPL API client for the fpl-solver project.

All Fantasy Premier League API interactions are consolidated here. This module
provides HTTP requests with retry logic, SSL fallback, bootstrap caching, and
all data-fetching functions needed for the solver.
"""

import concurrent.futures
import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)

_BOOTSTRAP_CACHE: Optional[Dict] = None
_BOOTSTRAP_FETCHED_AT: float = 0.0
_BOOTSTRAP_LOCK = threading.Lock()
BOOTSTRAP_CACHE_TTL_SECONDS = 900

_FIXTURES_CACHE: Optional[pd.DataFrame] = None
_FIXTURES_FETCHED_AT: float = 0.0
_FIXTURES_LOCK = threading.Lock()
FIXTURES_CACHE_TTL_SECONDS = 900

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
ELEMENT_SUMMARY_URL = "https://fantasy.premierleague.com/api/element-summary/{id}/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
ENTRY_URL = "https://fantasy.premierleague.com/api/entry/{team_id}/"
ENTRY_PICKS_URL = "https://fantasy.premierleague.com/api/entry/{team_id}/event/{gw}/picks/"
ENTRY_TRANSFERS_URL = "https://fantasy.premierleague.com/api/entry/{team_id}/transfers/"
ENTRY_HISTORY_URL = "https://fantasy.premierleague.com/api/entry/{team_id}/history/"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"

POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def make_api_request(url: str, max_retries: int = 3) -> Optional[Dict]:
    """
    HTTP GET with retry logic. Try with SSL first, fall back to verify=False.

    Args:
        url: The API endpoint URL.
        max_retries: Maximum number of retry attempts.

    Returns:
        Parsed JSON dict or None if all attempts fail.
    """
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(max_retries):
        try:
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 200:
                return json.loads(response.text)
        except requests.exceptions.SSLError:
            try:
                response = requests.get(url, headers=headers, verify=False, timeout=30)
                if response.status_code == 200:
                    return json.loads(response.text)
            except requests.exceptions.RequestException as e:
                logger.warning("Attempt %d failed for %s: %s", attempt + 1, url, e)
        except requests.exceptions.RequestException as e:
            logger.warning("Attempt %d failed for %s: %s", attempt + 1, url, e)

        if attempt < max_retries - 1:
            time.sleep(2)

    logger.error("Failed to fetch %s after %d attempts", url, max_retries)
    return None


_ORIG_MAKE_API_REQUEST = make_api_request


def fetch_bootstrap_data() -> Dict:
    """
    Fetch bootstrap-static data with a 15-minute in-memory TTL cache.

    Serves a stale cached copy if a refresh transiently fails, and respects direct
    `_BOOTSTRAP_CACHE` assignment in offline unit tests (`_BOOTSTRAP_FETCHED_AT == 0.0`).

    Returns:
        Bootstrap data dict with elements, teams, events, etc.
    """
    global _BOOTSTRAP_CACHE, _BOOTSTRAP_FETCHED_AT
    now = time.time()
    if _BOOTSTRAP_CACHE is not None and (
        _BOOTSTRAP_FETCHED_AT == 0.0 or (now - _BOOTSTRAP_FETCHED_AT) < BOOTSTRAP_CACHE_TTL_SECONDS
    ):
        return _BOOTSTRAP_CACHE

    with _BOOTSTRAP_LOCK:
        now = time.time()
        if _BOOTSTRAP_CACHE is not None and (
            _BOOTSTRAP_FETCHED_AT == 0.0 or (now - _BOOTSTRAP_FETCHED_AT) < BOOTSTRAP_CACHE_TTL_SECONDS
        ):
            return _BOOTSTRAP_CACHE
        data = make_api_request(BOOTSTRAP_URL)
        if data is None:
            if _BOOTSTRAP_CACHE is not None:
                logger.warning("Bootstrap refresh failed — serving cached bootstrap")
                _BOOTSTRAP_FETCHED_AT = now
                return _BOOTSTRAP_CACHE
            raise RuntimeError("Failed to fetch bootstrap data")
        _BOOTSTRAP_CACHE = data
        _BOOTSTRAP_FETCHED_AT = time.time()
        logger.info("Fetched bootstrap data with %d players", len(data.get("elements", [])))
        return _BOOTSTRAP_CACHE


def detect_current_gw(bootstrap_data: Optional[Dict] = None) -> int:
    """
    Find the first event where deadline_time > now (the upcoming GW the user is planning for).

    Returns:
        The next gameweek number. If all deadlines have passed, returns last GW + 1 (end of season).
    """
    data = bootstrap_data or fetch_bootstrap_data()
    events = data.get("events", [])
    now = datetime.now(timezone.utc)
    for event in sorted(events, key=lambda e: e.get("id", 0)):
        deadline_str = event.get("deadline_time")
        if not deadline_str:
            continue
        try:
            deadline = datetime.fromisoformat(deadline_str.replace("Z", "+00:00"))
            if deadline > now:
                return int(event["id"])
        except (ValueError, TypeError):
            continue
    if events:
        last_id = max(int(e.get("id", 0)) for e in events)
        return last_id + 1
    return 1


def detect_current_season(bootstrap_data: Optional[Dict] = None) -> str:
    """
    Extract season from bootstrap data. Parses year from first event's kickoff_time.
    If first event is in Aug-Dec of year Y, season is "Y-(Y+1)". Format: "2025-26".

    Returns:
        Season string in format "YYYY-YY".
    """
    data = bootstrap_data or fetch_bootstrap_data()
    events = data.get("events", [])
    if not events:
        return "2024-25"
    first_event = min(events, key=lambda e: e.get("id", 999))
    kickoff_str = first_event.get("kickoff_time") or first_event.get("deadline_time")
    if not kickoff_str:
        return "2024-25"
    try:
        dt = datetime.fromisoformat(kickoff_str.replace("Z", "+00:00"))
        year = dt.year
        month = dt.month
        if month >= 8:
            return f"{year}-{str(year + 1)[-2:]}"
        return f"{year - 1}-{str(year)[-2:]}"
    except (ValueError, TypeError):
        return "2024-25"


def fetch_gameweek_data(bootstrap_data: Optional[Dict] = None) -> pd.DataFrame:
    """
    Fetch per-player per-GW data for ALL players in the current season.

    For each player in bootstrap elements, calls element-summary and extracts history.
    Builds a DataFrame with columns: name, position, element, assists, bonus, bps,
    clean_sheets, creativity, defensive_contribution, expected_assists,
    expected_goal_involvements, expected_goals, expected_goals_conceded, fixture,
    goals_conceded, goals_scored, ict_index, influence, kickoff_time, minutes,
    opponent_team, own_goals, penalties_missed, penalties_saved, red_cards, round,
    saves, selected, starts, team_a_score, team_h_score, threat, total_points,
    transfers_balance, transfers_in, transfers_out, value, was_home, yellow_cards, GW.

    Returns:
        DataFrame with one row per player per gameweek.
    """
    data = bootstrap_data or fetch_bootstrap_data()
    elements = data.get("elements", [])
    element_types = {str(e["id"]): int(e.get("element_type", 1)) for e in elements}
    total = len(elements)
    all_rows: List[Dict[str, Any]] = []

    for i, player in enumerate(elements, 1):
        if i % 50 == 0:
            logger.info("Processed %d/%d players", i, total)

        pid = player["id"]
        name = f"{player.get('first_name', '')} {player.get('second_name', '')}".strip()
        pos = POSITION_MAP.get(element_types.get(str(pid), 1), "UNKNOWN")

        url = ELEMENT_SUMMARY_URL.format(id=pid)
        resp = make_api_request(url)
        if resp is None:
            time.sleep(0.1)
            continue

        history = resp.get("history", [])
        for h in history:
            row = {
                "name": name,
                "position": pos,
                "element": int(pid),
                "assists": h.get("assists", 0),
                "bonus": h.get("bonus", 0),
                "bps": h.get("bps", 0),
                "clean_sheets": h.get("clean_sheets", 0),
                "creativity": h.get("creativity", 0),
                "defensive_contribution": h.get("defensive_contribution", 0),
                "expected_assists": h.get("expected_assists", 0),
                "expected_goal_involvements": h.get("expected_goal_involvements", 0),
                "expected_goals": h.get("expected_goals", 0),
                "expected_goals_conceded": h.get("expected_goals_conceded", 0),
                "fixture": h.get("fixture", 0),
                "goals_conceded": h.get("goals_conceded", 0),
                "goals_scored": h.get("goals_scored", 0),
                "ict_index": h.get("ict_index", 0),
                "influence": h.get("influence", 0),
                "kickoff_time": h.get("kickoff_time", ""),
                "minutes": h.get("minutes", 0),
                "opponent_team": h.get("opponent_team", 0),
                "own_goals": h.get("own_goals", 0),
                "penalties_missed": h.get("penalties_missed", 0),
                "penalties_saved": h.get("penalties_saved", 0),
                "red_cards": h.get("red_cards", 0),
                "round": h.get("round", 0),
                "saves": h.get("saves", 0),
                "selected": h.get("selected", 0),
                "starts": h.get("starts", 0),
                "team_a_score": h.get("team_a_score", 0),
                "team_h_score": h.get("team_h_score", 0),
                "threat": h.get("threat", 0),
                "total_points": h.get("total_points", 0),
                "transfers_balance": h.get("transfers_balance", 0),
                "transfers_in": h.get("transfers_in", 0),
                "transfers_out": h.get("transfers_out", 0),
                "value": h.get("value", 0),
                "was_home": h.get("was_home", False),
                "yellow_cards": h.get("yellow_cards", 0),
                "GW": h.get("round", 0),
            }
            all_rows.append(row)

        time.sleep(0.1)

    return pd.DataFrame(all_rows)


def _supabase_get_page_http1(
    base_url: str,
    api_key: str,
    table: str,
    columns: str,
    start: int,
    end: int,
    want_count: bool = False,
) -> Tuple[List[Dict], Optional[int]]:
    """Fetch one PostgREST page over an independent HTTP/1.1 connection."""
    url = f"{base_url.rstrip('/')}/rest/v1/{table}"
    headers = {
        "apikey": api_key,
        "Authorization": f"Bearer {api_key}",
        "Range-Unit": "items",
        "Range": f"{start}-{end}",
        "Accept-Encoding": "gzip",
    }
    if want_count:
        headers["Prefer"] = "count=exact"
    params = {"select": columns}

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
    except requests.exceptions.SSLError:
        resp = requests.get(url, headers=headers, params=params, verify=False, timeout=15)
    resp.raise_for_status()

    total: Optional[int] = None
    content_range = resp.headers.get("Content-Range", "")
    if "/" in content_range:
        tail = content_range.split("/", 1)[1].strip()
        if tail.isdigit():
            total = int(tail)
    data = resp.json()
    return (data if isinstance(data, list) else []), total


def fetch_supabase_rows_parallel(
    supabase_url: str,
    supabase_key: str,
    table: str,
    columns: str = "*",
    page_size: int = 1000,
    max_workers: int = 8,
) -> List[Dict]:
    """Fetch all rows from a Supabase table using parallel HTTP/1.1 range requests.

    Avoids sharing `supabase-py`'s single multiplexed HTTP/2 connection across
    threads (which causes `ConnectionTerminated` under parallel load) while
    collapsing 10+ sequential 1,000-row pages from ~18s down to ~0.4s.
    """
    batch0, total = _supabase_get_page_http1(
        supabase_url, supabase_key, table, columns, 0, page_size - 1, want_count=True
    )
    if len(batch0) < page_size:
        return batch0

    if total is not None and total > page_size:
        offsets = list(range(page_size, total, page_size))

        def _fetch_offset(off: int) -> Tuple[int, List[Dict]]:
            chunk, _ = _supabase_get_page_http1(
                supabase_url, supabase_key, table, columns, off, off + page_size - 1
            )
            return off, chunk

        rows = list(batch0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(offsets))) as pool:
            pages = sorted(pool.map(_fetch_offset, offsets), key=lambda item: item[0])
        for _, chunk in pages:
            rows.extend(chunk)
        return rows

    # Fallback if PostgREST did not report a total count
    rows = list(batch0)
    start = page_size
    while True:
        chunk, _ = _supabase_get_page_http1(
            supabase_url, supabase_key, table, columns, start, start + page_size - 1
        )
        rows.extend(chunk)
        if len(chunk) < page_size:
            break
        start += page_size
    return rows


def _fetch_all_rows(supabase_client: Any, table: str, columns: str = "*", page_size: int = 1000) -> List[Dict]:
    """Paginate through a Supabase table — PostgREST caps a single response at ~1000 rows."""
    rows: List[Dict] = []
    start = 0
    while True:
        resp = supabase_client.table(table).select(columns).range(start, start + page_size - 1).execute()
        batch = resp.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size
    return rows


def fetch_gameweek_data_from_supabase(
    supabase_client: Any,
    bootstrap_data: Optional[Dict] = None,
    supabase_url: str = "",
    supabase_key: str = "",
) -> Optional[pd.DataFrame]:
    """
    Read the same per-player-per-fixture history that fetch_gameweek_data()
    fetches (~700-800 element-summary API calls), from Supabase instead —
    fpl-lad's daily cron already syncs player_gw_history there.

    Supabase is the source of truth for this data. There is deliberately NO
    freshness check: an age cutoff used to send a whole request down the 15-minute
    element-summary path on the strength of one timestamp, which is both the slow
    path this function exists to avoid and a silent switch between two data
    sources mid-season. If the sync is behind, the fix belongs in the sync — a
    solve should not quietly re-fetch the league one player at a time.

    Returns None (caller falls back to fetch_gameweek_data()) only when there is
    genuinely nothing to read: no Supabase client, an empty table, or a failed
    read.

    Nothing about fpl-solver's CLI behaviour depends on this — run.py does not
    call it.
    """
    if supabase_client is None:
        return None

    try:
        if supabase_url and supabase_key:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_hist = pool.submit(fetch_supabase_rows_parallel, supabase_url, supabase_key, "player_gw_history", "*")
                fut_fix = pool.submit(
                    fetch_supabase_rows_parallel,
                    supabase_url,
                    supabase_key,
                    "fixtures",
                    "id,team_h,team_a,kickoff_time",
                )
                gw_history = fut_hist.result()
                fixtures = fut_fix.result()
        else:
            gw_history = _fetch_all_rows(supabase_client, "player_gw_history")
            if not gw_history:
                return None
            fixtures = _fetch_all_rows(supabase_client, "fixtures", columns="id,team_h,team_a,kickoff_time")

        if not gw_history:
            return None

        fixtures_by_id = {f["id"]: f for f in fixtures}

        data = bootstrap_data or fetch_bootstrap_data()
        elements = {e["id"]: e for e in data.get("elements", [])}

        rows: List[Dict[str, Any]] = []
        for h in gw_history:
            pid = h["player_id"]
            player = elements.get(pid)
            fixture = fixtures_by_id.get(h["fixture"])
            if player is None or fixture is None:
                continue

            player_team = player.get("team")
            was_home = fixture["team_h"] == player_team
            opponent_team = fixture["team_a"] if was_home else fixture["team_h"]
            name = f"{player.get('first_name', '')} {player.get('second_name', '')}".strip()
            pos = POSITION_MAP.get(int(player.get("element_type", 1)), "UNKNOWN")

            rows.append({
                "name": name,
                "position": pos,
                "element": int(pid),
                "assists": h.get("assists", 0),
                "bonus": h.get("bonus", 0),
                "clean_sheets": h.get("clean_sheets", 0),
                "defensive_contribution": h.get("defensive_contribution", 0),
                "expected_assists": h.get("expected_assists", 0),
                "expected_goals": h.get("expected_goals", 0),
                "expected_goals_conceded": h.get("expected_goals_conceded", 0),
                "fixture": h.get("fixture", 0),
                "goals_conceded": h.get("goals_conceded", 0),
                "goals_scored": h.get("goals_scored", 0),
                "kickoff_time": fixture.get("kickoff_time", ""),
                "minutes": h.get("minutes", 0),
                "opponent_team": opponent_team,
                "own_goals": h.get("own_goals", 0),
                "penalties_missed": h.get("penalties_missed", 0),
                "penalties_saved": h.get("penalties_saved", 0),
                "red_cards": h.get("red_cards", 0),
                "round": h.get("round", 0),
                "GW": h.get("round", 0),
                "saves": h.get("saves", 0),
                "starts": h.get("starts", 0),
                "total_points": h.get("total_points", 0),
                "transfers_in": h.get("transfers_in", 0),
                "transfers_out": h.get("transfers_out", 0),
                "value": h.get("value", 0),
                "was_home": was_home,
                "was_unavailable": bool(h.get("was_unavailable", False)),
                "yellow_cards": h.get("yellow_cards", 0),
            })

        df = pd.DataFrame(rows)
        if not df.empty and "kickoff_time" in df.columns:
            df["_kickoff_ts"] = pd.to_datetime(df["kickoff_time"], errors="coerce", utc=True)
        logger.info("Loaded gw_data from Supabase: %d rows", len(df))
        return df
    except Exception:
        logger.exception("Supabase gw_data read-through failed — falling back to live fetch")
        return None


def player_club_map(bootstrap_data: Dict) -> Dict[int, int]:
    """{player_id: club_id} for every player in the game, from the bootstrap.

    Deliberately built from the bootstrap rather than from the predictions: the whole
    point is to cover the players predictions DON'T, i.e. anyone yet to play 60 minutes
    this season.
    """
    return {
        int(e["id"]): int(e["team"])
        for e in bootstrap_data.get("elements", [])
        if e.get("team") is not None
    }


def apply_live_prices(gw_data: pd.DataFrame, bootstrap_data: Dict) -> pd.DataFrame:
    """Overlay today's live FPL market prices (`now_cost`) onto `gw_data["value"]`.

    `player_gw_history.value` holds what a player cost during the last completed
    gameweek, which goes stale as soon as FPL runs a mid-week price rise or fall
    before the next deadline. Meanwhile `_resolve_money` computes selling discounts
    against today's `bootstrap.elements[].now_cost` and `_format_solution` displays
    today's `now_cost`. Returning a copy with live prices keeps watchlist, Free Hit,
    and MILP cash-flow math aligned to today's prices without mutating the cached
    `gw_data` DataFrame across overnight price changes.
    """
    if gw_data is None or gw_data.empty or "element" not in gw_data.columns:
        return gw_data

    live_prices: Dict[int, int] = {}
    for e in bootstrap_data.get("elements", []):
        pid = e.get("id")
        cost = e.get("now_cost")
        if pid is not None and cost is not None:
            cost_int = int(cost)
            if cost_int > 0:
                live_prices[int(pid)] = cost_int

    if not live_prices:
        return gw_data

    updated = gw_data.copy()
    mapped = updated["element"].map(live_prices)
    if "value" in updated.columns:
        merged = mapped.fillna(updated["value"])
    else:
        merged = mapped
    if merged.notna().all():
        merged = merged.round().astype(int)
    updated["value"] = merged
    return updated


def club_gameweek_map(fixtures: pd.DataFrame) -> Dict[int, set]:
    """{club_id: set of gameweeks that club has a fixture in}.

    This is what makes a blank gameweek detectable on its own terms, instead of being
    inferred from a player having no points forecast — see FPLSolver._add_bgw_constraints.
    Fixtures with no gameweek assigned yet (postponements awaiting a new date) are
    skipped: an unscheduled fixture is not a fixture the solver can plan a lineup for.
    """
    clubs: Dict[int, set] = {}
    if fixtures is None or len(fixtures) == 0:
        return clubs

    gw_col = "event" if "event" in fixtures.columns else "GW"
    for _, row in fixtures.iterrows():
        gw = row.get(gw_col)
        if gw is None or pd.isna(gw):
            continue
        for side in ("team_h", "team_a"):
            club = row.get(side)
            if club is None or pd.isna(club):
                continue
            clubs.setdefault(int(club), set()).add(int(gw))
    return clubs


def fetch_current_fixtures(bootstrap_data: Optional[Dict] = None) -> pd.DataFrame:
    """
    Fetch fixtures from the FPL API with a 15-minute TTL cache.

    Returns:
        DataFrame with columns: id, event, kickoff_time, team_h, team_h_score,
        team_a, team_a_score, finished.
    """
    global _FIXTURES_CACHE, _FIXTURES_FETCHED_AT
    _ = bootstrap_data or fetch_bootstrap_data()
    use_cache = make_api_request is _ORIG_MAKE_API_REQUEST
    now = time.time()
    if use_cache and _FIXTURES_CACHE is not None and (now - _FIXTURES_FETCHED_AT) < FIXTURES_CACHE_TTL_SECONDS:
        return _FIXTURES_CACHE.copy()

    with _FIXTURES_LOCK:
        now = time.time()
        if use_cache and _FIXTURES_CACHE is not None and (now - _FIXTURES_FETCHED_AT) < FIXTURES_CACHE_TTL_SECONDS:
            return _FIXTURES_CACHE.copy()
        data = make_api_request(FIXTURES_URL)
        if data is None:
            if use_cache and _FIXTURES_CACHE is not None:
                logger.warning("Fixtures refresh failed — serving cached fixtures")
                _FIXTURES_FETCHED_AT = now
                return _FIXTURES_CACHE.copy()
            return pd.DataFrame()

        cols = ["id", "event", "kickoff_time", "team_h", "team_h_score", "team_a", "team_a_score", "finished"]
        rows = []
        for f in data:
            rows.append({
                "id": f.get("id"),
                "event": f.get("event"),
                "kickoff_time": f.get("kickoff_time"),
                "team_h": f.get("team_h"),
                "team_h_score": f.get("team_h_score"),
                "team_a": f.get("team_a"),
                "team_a_score": f.get("team_a_score"),
                "finished": f.get("finished"),
            })
        df_out = pd.DataFrame(rows, columns=cols)
        if use_cache:
            _FIXTURES_CACHE = df_out
            _FIXTURES_FETCHED_AT = time.time()
            return _FIXTURES_CACHE.copy()
        return df_out


def fetch_entry_summary(team_id: int) -> Optional[Dict]:
    """
    Fetch a manager's entry summary — name, region, started_event, current_event, etc.

    `started_event` is the GW the manager's team was created for (set as soon as
    they pick a squad, even before that GW's deadline passes) — used to tell
    whether a team's picks are old enough to be public yet, including for
    managers who joined mid-season rather than at GW1.

    Returns:
        Entry summary dict, or None if the request fails.
    """
    return make_api_request(ENTRY_URL.format(team_id=team_id))


def fetch_team_data(team_id: int, gw: int) -> Dict:
    """
    Fetch team picks for a specific gameweek.

    Args:
        team_id: FPL team ID.
        gw: Gameweek number.

    Returns:
        Dict with keys: squad (list of 15 player IDs), bank (int, tenths), value (int, tenths).
    """
    url = ENTRY_PICKS_URL.format(team_id=team_id, gw=gw)
    data = make_api_request(url)
    if data is None:
        raise RuntimeError(f"Failed to fetch team data for team {team_id} GW {gw}")

    picks = data.get("picks", [])
    squad = [int(p["element"]) for p in picks]
    entry_history = data.get("entry_history", {})
    bank = int(entry_history.get("bank", 0))
    value = int(entry_history.get("value", 0))

    return {"squad": squad, "bank": bank, "value": value}


def calculate_selling_value(market_price: int, purchase_price: int) -> int:
    """
    Calculate FPL selling value using the official formula.

    If price rose: purchase_price + floor(rise / 2).
    If price fell: market_price.

    Args:
        market_price: Current market price in tenths.
        purchase_price: Original purchase price in tenths.

    Returns:
        Selling value in tenths.
    """
    if market_price >= purchase_price:
        rise = market_price - purchase_price
        return purchase_price + int(math.floor(rise / 2))
    return market_price


def _fetch_transfers_data(team_id: int) -> List[Dict]:
    """Fetch transfer history from /api/entry/{team_id}/transfers/."""
    url = ENTRY_TRANSFERS_URL.format(team_id=team_id)
    data = make_api_request(url)
    if data is None:
        return []
    return data if isinstance(data, list) else []


def _fetch_history_data(team_id: int) -> Dict:
    """Fetch history from /api/entry/{team_id}/history/."""
    url = ENTRY_HISTORY_URL.format(team_id=team_id)
    data = make_api_request(url)
    if data is None:
        return {}
    return data


def _build_purchase_prices(
    transfers: List[Dict],
    freehit_gws: List[int],
) -> Dict[int, Tuple[int, str]]:
    """
    Build player_id -> (purchase_price, source) from transfers, skipping Free Hit GWs.

    Returns:
        Dict mapping player_id to (purchase_price, source).
    """
    purchase_prices: Dict[int, Tuple[int, str]] = {}
    for t in sorted(transfers, key=lambda x: x.get("time", "")):
        gw = t.get("event")
        if gw in freehit_gws:
            continue
        player_in = t.get("element_in")
        cost_in = t.get("element_in_cost")
        if player_in is not None and cost_in is not None:
            purchase_prices[int(player_in)] = (int(cost_in), "transfer")
    return purchase_prices


def get_squad_selling_prices(
    team_id: int,
    gw: Optional[int] = None,
) -> Tuple[List[Dict], Dict]:
    """
    Full selling price calculation for a squad.

    Args:
        team_id: FPL team ID.
        gw: Gameweek (None = current).

    Returns:
        Tuple of:
        - List of dicts with element, name, market_price, selling_value.
        - Summary dict with bank, correct_budget, selling_prices (player_id -> selling_value).
    """
    bootstrap = fetch_bootstrap_data()
    player_names = {p["id"]: f"{p.get('first_name', '')} {p.get('second_name', '')}".strip() for p in bootstrap["elements"]}
    player_costs = {str(p["id"]): int(p.get("now_cost", 0)) for p in bootstrap["elements"]}
    # Price at the start of the season, for squad members who were never transferred in.
    # `cost_change_start` is the movement since then, so subtracting it inverts it exactly.
    player_start_costs = {
        str(p["id"]): int(p.get("now_cost", 0)) - int(p.get("cost_change_start", 0))
        for p in bootstrap["elements"]
    }

    if gw is None:
        gw = detect_current_gw(bootstrap)

    picks_data = make_api_request(ENTRY_PICKS_URL.format(team_id=team_id, gw=gw))
    if picks_data is None:
        raise RuntimeError(f"Failed to fetch picks for team {team_id} GW {gw}")

    transfers = _fetch_transfers_data(team_id)
    history = _fetch_history_data(team_id)
    freehit_gws = [c["event"] for c in history.get("chips", []) if c.get("name") == "freehit"]
    purchase_prices = _build_purchase_prices(transfers, freehit_gws)

    bank = int(picks_data.get("entry_history", {}).get("bank", 0))
    result_list: List[Dict] = []
    total_selling = 0

    for pick in picks_data.get("picks", []):
        pid = int(pick["element"])
        name = player_names.get(str(pid), "Unknown")
        market_price = player_costs.get(str(pid), 0)
        # A squad member absent from the transfer feed was in the manager's opening squad,
        # so they were bought at the season-start price. Assuming today's price instead
        # (what this did before) wipes out their whole rise and over-states the selling
        # value by half of it — the single biggest error in this calculation once prices
        # start moving.
        #
        # Managers who joined after GW1 bought their opening squad at that later
        # gameweek's prices, so this over-states their rises. Not corrected on purpose:
        # it needs a per-player price history lookup (15 extra API calls per solve) for a
        # small minority of managers, and it is no worse than the old behaviour.
        purchase_price, _ = purchase_prices.get(
            pid, (player_start_costs.get(str(pid), market_price), "season_start")
        )
        selling_value = calculate_selling_value(market_price, purchase_price)
        total_selling += selling_value
        result_list.append({
            "element": pid,
            "name": name,
            "market_price": market_price,
            "selling_value": selling_value,
        })

    selling_prices = {r["element"]: r["selling_value"] for r in result_list}
    correct_budget = bank + total_selling

    summary = {
        "bank": bank,
        "correct_budget": correct_budget,
        "selling_prices": selling_prices,
    }
    return result_list, summary


# First GW of the second chip half-season. Mirrors CHIP_WINDOWS in fpl/free_hit.py.
CHIP_SECOND_HALF_START = 20

# FPL's chip names, mapped to the count keys the solver and the HTTP API use.
_CHIP_COUNT_KEYS = {
    "wildcard": "wildcards_used",
    "freehit": "free_hits_used",
    "bboost": "bench_boost_used",
    "3xc": "triple_captain_used",
}


def detect_chips_used(team_id: int) -> Dict:
    """
    Fetch history data and parse chips array.

    All four chip types follow the same rule: one allowed per half-season
    (GW 1-19 and GW 20-38), so each can be used 0, 1, or 2 times total.

    A total count alone cannot answer "does this manager still have a wildcard?",
    which is the only question the solver actually asks. One use means one half is
    gone, and WHICH half is decided by the gameweek it was played in — so a single
    Bench Boost played in GW22 is a second-half use, and reading it as the first
    half hands back a chip that has already been spent. Callers used to derive the
    split as `min(used, 1) / max(0, used - 1)`, i.e. "the first use always happened
    in GW1-19", which is wrong for every manager who skipped a first-half chip.

    The gameweek is right there in the history payload, so it is kept.

    Returns:
        Dict with total counts for each chip type (int, 0-2), the same counts split
        per half as `<chip>_used_first_half` / `<chip>_used_second_half`, and
        `free_hit_gws` (list of GWs where Free Hit was used).
    """
    history = _fetch_history_data(team_id)
    chips = history.get("chips", [])
    result: Dict[str, Any] = {
        "wildcards_used": 0,
        "free_hits_used": 0,
        "bench_boost_used": 0,
        "triple_captain_used": 0,
        "free_hit_gws": [],
    }
    for count_key in _CHIP_COUNT_KEYS.values():
        result[f"{count_key}_first_half"] = 0
        result[f"{count_key}_second_half"] = 0

    for c in chips:
        count_key = _CHIP_COUNT_KEYS.get(c.get("name", ""))
        if count_key is None:
            continue
        event = c.get("event")
        result[count_key] += 1
        if count_key == "free_hits_used" and event is not None:
            result["free_hit_gws"].append(int(event))

        # An entry with no gameweek cannot be attributed, so it falls to the first
        # half — the assumption the old count-only split made everywhere, now the
        # exception rather than the rule.
        if event is not None and int(event) >= CHIP_SECOND_HALF_START:
            result[f"{count_key}_second_half"] += 1
        else:
            if event is None:
                logger.warning(
                    "Chip %r for team %d has no gameweek; attributing it to the first half",
                    c.get("name"), team_id,
                )
            result[f"{count_key}_first_half"] += 1

    return result
