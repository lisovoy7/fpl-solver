"""Tests for the authenticated /api/fpl-proxy endpoint."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import api_server


client = TestClient(api_server.app)


def test_fpl_proxy_requires_valid_bearer_token() -> None:
    with patch.object(api_server, "_CRON_SECRET", "top-secret"):
        assert client.get("/api/fpl-proxy?path=bootstrap-static/").status_code == 401
        assert (
            client.get(
                "/api/fpl-proxy?path=bootstrap-static/",
                headers={"Authorization": "Bearer wrong"},
            ).status_code
            == 401
        )


def test_fpl_proxy_rejects_when_secret_unset() -> None:
    with patch.object(api_server, "_CRON_SECRET", ""):
        res = client.get(
            "/api/fpl-proxy?path=bootstrap-static/",
            headers={"Authorization": "Bearer anything"},
        )
        assert res.status_code == 401


def test_fpl_proxy_rejects_unsafe_paths() -> None:
    headers = {"Authorization": "Bearer top-secret"}
    bad_paths = [
        "../secret",
        "https://evil.example/foo",
        "bootstrap-static/@evil",
        "foo\\bar",
        "foo bar",
        "",
    ]
    with patch.object(api_server, "_CRON_SECRET", "top-secret"):
        for bad in bad_paths:
            res = client.get("/api/fpl-proxy", params={"path": bad}, headers=headers)
            assert res.status_code == 400, f"Expected 400 for {bad!r}, got {res.status_code}"


def test_fpl_proxy_forwards_valid_path_and_query() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b'{"ok":true}'
    mock_resp.headers = {"content-type": "application/json; charset=utf-8"}

    with (
        patch.object(api_server, "_CRON_SECRET", "top-secret"),
        patch.object(api_server._FPL_PROXY_SESSION, "get", return_value=mock_resp) as mock_get,
    ):
        res = client.get(
            "/api/fpl-proxy",
            params={"path": "/fixtures/?event=17&team=1"},
            headers={"Authorization": "Bearer top-secret"},
        )
        assert res.status_code == 200
        assert res.json() == {"ok": True}
        assert res.headers["x-fpl-proxy-upstream-status"] == "200"
        called_url = mock_get.call_args.args[0]
        assert called_url == "https://fantasy.premierleague.com/api/fixtures/?event=17&team=1"


def test_fpl_proxy_preserves_upstream_404() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.content = b'{"detail":"Not found."}'
    mock_resp.headers = {"content-type": "application/json"}

    with (
        patch.object(api_server, "_CRON_SECRET", "top-secret"),
        patch.object(api_server._FPL_PROXY_SESSION, "get", return_value=mock_resp),
    ):
        res = client.get(
            "/api/fpl-proxy",
            params={"path": "entry/999999999/"},
            headers={"Authorization": "Bearer top-secret"},
        )
        assert res.status_code == 404
        assert res.headers["x-fpl-proxy-upstream-status"] == "404"
