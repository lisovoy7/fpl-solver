"""
Tests for reliable Supabase gw_data loading and protection against live-FPL cache poisoning.

Standalone:
    .venv/bin/python tests/test_supabase_gw_data_reliability.py
"""

from __future__ import annotations

import http.client
import os
import ssl
import sys
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SUPABASE_URL", "")
os.environ.setdefault("SUPABASE_SERVICE_KEY", "")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import requests  # noqa: E402

import api_server as A  # noqa: E402
from fpl import api  # noqa: E402


BOOTSTRAP = {
    "elements": [
        {
            "id": 165,
            "first_name": "João",
            "second_name": "Pedro",
            "element_type": 4,
            "team": 4,
        },
        {
            "id": 351,
            "first_name": "Erling",
            "second_name": "Haaland",
            "element_type": 4,
            "team": 13,
        },
    ]
}


class _FakeHttpResp:
    def __init__(self, status_code: int, body: Any, headers: Dict[str, str] | None = None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.exceptions.HTTPError(f"HTTP {self.status_code}")
            err.response = self  # type: ignore[assignment]
            raise err

    def json(self) -> Any:
        return self._body


class _FakeSupabaseQuery:
    def __init__(self, client: "_FakeSupabaseClient", table: str):
        self._client = client
        self._table = table
        self._orders: List[tuple[str, bool]] = []
        self._range = (0, 999)

    def select(self, _cols: str) -> "_FakeSupabaseQuery":
        return self

    def order(self, column: str, *, desc: bool = False) -> "_FakeSupabaseQuery":
        self._orders.append((column, desc))
        return self

    def range(self, start: int, end: int) -> "_FakeSupabaseQuery":
        self._range = (start, end)
        return self

    def execute(self) -> Any:
        return self._client._execute(self._table, self._orders, self._range)


class _FakeSupabaseClient:
    def __init__(
        self,
        tables: Dict[str, List[Dict[str, Any]]],
        transient_failures_before_ok: int = 0,
        always_fail: Exception | None = None,
    ):
        self.tables = tables
        self.transient_failures_remaining = transient_failures_before_ok
        self.always_fail = always_fail
        self.calls: List[tuple[str, List[tuple[str, bool]], tuple[int, int]]] = []

    def table(self, name: str) -> _FakeSupabaseQuery:
        return _FakeSupabaseQuery(self, name)

    def _execute(
        self,
        table: str,
        orders: List[tuple[str, bool]],
        rng: tuple[int, int],
    ) -> Any:
        self.calls.append((table, list(orders), rng))
        if self.always_fail is not None:
            raise self.always_fail
        if self.transient_failures_remaining > 0:
            self.transient_failures_remaining -= 1
            raise ConnectionError("Remote end closed connection without response")
        rows = list(self.tables.get(table, []))
        for col, desc in reversed(orders):
            rows.sort(key=lambda r: r.get(col, 0), reverse=desc)
        start, end = rng
        resp = MagicMock()
        resp.data = rows[start : end + 1]
        return resp


def test_parallel_http1_retries_remote_disconnect_and_sorts_pages() -> None:
    total_rows = 12
    all_rows = [{"id": i + 1, "val": f"r{i + 1}"} for i in range(total_rows)]
    calls_by_range: Dict[str, int] = {}
    observed_orders: List[str] = []
    observed_verifies: List[bool] = []

    def fake_get(
        self_session: Any,
        url: str,
        headers: Dict[str, str],
        params: Dict[str, str],
        verify: bool = True,
        timeout: int = 15,
    ) -> _FakeHttpResp:
        rng = headers["Range"]
        calls_by_range[rng] = calls_by_range.get(rng, 0) + 1
        observed_orders.append(params.get("order", ""))
        observed_verifies.append(verify)

        # Simulate the exact Cloud Run failures on two separate pages:
        # 1) RemoteDisconnected on page [4-7] first try
        # 2) SSLEOFError (not a cert error!) on page [8-11] first try
        if rng == "4-7" and calls_by_range[rng] == 1:
            raise requests.exceptions.ConnectionError(
                http.client.RemoteDisconnected("Remote end closed connection without response")
            )
        if rng == "8-11" and calls_by_range[rng] == 1:
            raise requests.exceptions.SSLError(
                ssl.SSLEOFError(8, "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol")
            )

        start_s, end_s = rng.split("-")
        start, end = int(start_s), int(end_s)
        hdrs = {"Content-Range": f"{start}-{min(end, total_rows - 1)}/{total_rows}"} if headers.get("Prefer") else {}
        return _FakeHttpResp(200, all_rows[start : end + 1], headers=hdrs)

    with (
        patch.object(requests.Session, "get", new=fake_get),
        patch.object(api.time, "sleep", lambda _s: None),
    ):
        result = api.fetch_supabase_rows_parallel(
            "https://example.supabase.co",
            "test-key",
            "player_gw_history",
            "*",
            page_size=4,
            max_workers=4,
            order="id.asc",
        )

    assert [r["id"] for r in result] == list(range(1, total_rows + 1))
    assert calls_by_range["4-7"] == 2
    assert calls_by_range["8-11"] == 2
    assert all(o == "id.asc" for o in observed_orders)
    # SSLEOFError must NOT silently disable TLS verification
    assert all(v is True for v in observed_verifies)


def test_parallel_failure_falls_back_to_sequential_supabase_not_live_fpl() -> None:
    tables = {
        "player_gw_history": [
            {
                "id": 1,
                "player_id": 165,
                "round": 15,
                "fixture": 150,
                "minutes": 0,
                "total_points": 0,
                "was_unavailable": True,
            },
            {
                "id": 2,
                "player_id": 165,
                "round": 16,
                "fixture": 160,
                "minutes": 28,
                "total_points": 1,
                "was_unavailable": True,
            },
        ],
        "fixtures": [
            {"id": 150, "team_h": 4, "team_a": 13, "kickoff_time": "2026-12-06T15:00:00Z"},
            {"id": 160, "team_h": 13, "team_a": 4, "kickoff_time": "2026-12-13T15:00:00Z"},
        ],
    }
    stub = _FakeSupabaseClient(tables, transient_failures_before_ok=1)

    with (
        patch.object(
            api,
            "fetch_supabase_rows_parallel",
            side_effect=requests.exceptions.ConnectionError("parallel pool reset"),
        ) as mock_parallel,
        patch.object(api, "fetch_gameweek_data", side_effect=AssertionError("must NEVER call live FPL")),
        patch.object(api.time, "sleep", lambda _s: None),
        patch.object(A, "_supabase", stub),
        patch.object(A, "_DEFAULT_SUPABASE", stub),
        patch.object(A, "_SUPABASE_URL", "https://example.supabase.co"),
        patch.object(A, "_SUPABASE_KEY", "service-key"),
    ):
        A._gw_data_cache["data"] = None
        A._gw_data_cache["fetched_at"] = 0.0
        df = A._get_gw_data(BOOTSTRAP)

    assert mock_parallel.call_count >= 1
    assert len(stub.calls) >= 2
    assert len(df) == 2
    assert list(df["was_unavailable"]) == [True, True]
    assert A._gw_data_cache["data"] is df


def test_refresh_failure_keeps_cached_supabase_copy() -> None:
    good_cached = pd.DataFrame(
        [{"element": 165, "GW": 16, "minutes": 28, "was_unavailable": True}]
    )
    stub = _FakeSupabaseClient({}, always_fail=ConnectionError("Supabase maintenance"))

    with (
        patch.object(
            api,
            "fetch_supabase_rows_parallel",
            side_effect=requests.exceptions.ConnectionError("Supabase maintenance"),
        ),
        patch.object(api, "fetch_gameweek_data", side_effect=AssertionError("must NEVER call live FPL")),
        patch.object(api.time, "sleep", lambda _s: None),
        patch.object(A, "_supabase", stub),
        patch.object(A, "_SUPABASE_URL", "https://example.supabase.co"),
        patch.object(A, "_SUPABASE_KEY", "service-key"),
    ):
        A._gw_data_cache["data"] = good_cached
        A._gw_data_cache["fetched_at"] = time.time() - (A.GW_DATA_MAX_AGE_HOURS + 1) * 3600

        returned = A._get_gw_data(BOOTSTRAP)

    assert returned is good_cached
    assert bool(returned.iloc[0]["was_unavailable"]) is True
    # Bumped so the next request within 5 minutes serves the good cache immediately
    remaining_ttl = (A.GW_DATA_MAX_AGE_HOURS * 3600) - (time.time() - A._gw_data_cache["fetched_at"])
    assert 200 <= remaining_ttl <= A.GW_DATA_STALE_RETRY_SECONDS + 5


def test_cold_total_supabase_outage_raises_instead_of_caching_live_fpl() -> None:
    stub = _FakeSupabaseClient({}, always_fail=ConnectionError("total Supabase outage"))

    with (
        patch.object(
            api,
            "fetch_supabase_rows_parallel",
            side_effect=requests.exceptions.ConnectionError("total Supabase outage"),
        ),
        patch.object(api, "fetch_gameweek_data", side_effect=AssertionError("must NEVER call live FPL")),
        patch.object(api.time, "sleep", lambda _s: None),
        patch.object(A, "_supabase", stub),
        patch.object(A, "_SUPABASE_URL", "https://example.supabase.co"),
        patch.object(A, "_SUPABASE_KEY", "service-key"),
    ):
        A._gw_data_cache["data"] = None
        A._gw_data_cache["fetched_at"] = 0.0

        with pytest.raises(ConnectionError):
            A._get_gw_data(BOOTSTRAP)

    assert A._gw_data_cache["data"] is None


def test_preseason_empty_table_returns_empty_dataframe_without_live_fpl() -> None:
    stub = _FakeSupabaseClient({"player_gw_history": [], "fixtures": []})

    with (
        patch.object(api, "fetch_supabase_rows_parallel", return_value=[]) as mock_parallel,
        patch.object(api, "fetch_gameweek_data", side_effect=AssertionError("must NEVER call live FPL")),
        patch.object(A, "_supabase", stub),
        patch.object(A, "_DEFAULT_SUPABASE", stub),
        patch.object(A, "_SUPABASE_URL", "https://example.supabase.co"),
        patch.object(A, "_SUPABASE_KEY", "service-key"),
    ):
        A._gw_data_cache["data"] = None
        A._gw_data_cache["fetched_at"] = 0.0

        df = A._get_gw_data(BOOTSTRAP)

    assert mock_parallel.call_count == 2
    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_local_mode_without_supabase_still_uses_live_fpl() -> None:
    live_df = pd.DataFrame([{"element": 351, "GW": 1, "minutes": 90}])

    with (
        patch.object(api, "fetch_gameweek_data", return_value=live_df) as mock_live,
        patch.object(A, "_supabase", None),
        patch.object(A, "_SUPABASE_URL", ""),
        patch.object(A, "_SUPABASE_KEY", ""),
    ):
        A._gw_data_cache["data"] = None
        A._gw_data_cache["fetched_at"] = 0.0

        df = A._get_gw_data(BOOTSTRAP)

    assert mock_live.call_count == 1
    assert df is live_df


def test_non_retryable_4xx_fails_immediately_without_sleeping() -> None:
    calls = 0
    sleeps = 0

    def fake_get(*_args: Any, **_kwargs: Any) -> _FakeHttpResp:
        nonlocal calls
        calls += 1
        return _FakeHttpResp(401, {"message": "Invalid API key"})

    def fake_sleep(_s: float) -> None:
        nonlocal sleeps
        sleeps += 1

    with (
        patch.object(requests, "get", new=fake_get),
        patch.object(api.time, "sleep", new=fake_sleep),
    ):
        with pytest.raises(requests.exceptions.HTTPError):
            api._supabase_get_page_http1(
                "https://example.supabase.co",
                "bad-key",
                "player_gw_history",
                "*",
                0,
                999,
            )

    assert calls == 1
    assert sleeps == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
