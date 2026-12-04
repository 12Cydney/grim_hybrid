"""
Stage 1 safety fixes - transport, reply identity, bind address and EA order path.

Server side is tested over a real loopback TCP socket. The EA (MQL5) cannot be
compiled or run here, so its fixes are covered by static source checks only;
runtime behaviour must be verified manually in MetaTrader (see the report).
No model is trained and no pack is loaded: the orchestrator has no models.
"""

from __future__ import annotations

import copy
import json
import re
import socket
import sys
import threading
from pathlib import Path

import pytest

from .test_stage1_fail_closed import make_orch

ROOT = Path(__file__).resolve().parents[1]
EA_SRC = ROOT / "mt5" / "GrimHybridEA_ZMQ.mq5"


# ---------------------------------------------------------------- live loopback server
@pytest.fixture
def live_server(config, tmp_path, monkeypatch):
    import server.silver_bullet_server as srv
    monkeypatch.setattr(srv, "CFG", copy.deepcopy(config))
    monkeypatch.setattr(srv, "ORCH", make_orch(config, tmp_path))
    s = srv.ThreadedTCPServer(("127.0.0.1", 0), srv.EAHandler)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield s.server_address
    s.shutdown()
    s.server_close()


def roundtrip(addr, payload: bytes) -> dict:
    with socket.create_connection(addr, timeout=30) as c:
        c.sendall(payload)
        buf = bytearray()
        while b"\n" not in buf:
            chunk = c.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
    assert buf.endswith(b"\n"), "reply must be newline-terminated"
    return json.loads(buf.split(b"\n", 1)[0])


def send(addr, msg: dict) -> dict:
    return roundtrip(addr, (json.dumps(msg) + "\n").encode())


@pytest.mark.parametrize("msg", [
    {"type": "PING"},
    {"type": "POSITION_STATE", "symbol": "XAUUSD"},
    {"type": "NOT_A_TYPE"},
])
def test_request_id_is_echoed(live_server, msg):
    r = send(live_server, {**msg, "request_id": 4242})
    assert r["request_id"] == 4242


def test_price_data_echoes_id_and_symbol_and_holds(live_server):
    # No bars at all -> must HOLD; the reply still carries id, symbol and status.
    r = send(live_server, {"type": "PRICE_DATA_MTF", "symbol": "XAUUSD", "request_id": 77})
    assert r["request_id"] == 77
    assert r["symbol"] == "XAUUSD"
    assert r["status"] == "success"
    assert r["action"] == "HOLD" and r["hold_reason"]


def test_reply_is_compact_json(live_server):
    raw = None
    with socket.create_connection(live_server, timeout=30) as c:
        c.sendall(b'{"type":"PING","request_id":5}\n')
        raw = c.recv(65536)
    # The EA's substring parser looks for "key": with no space after the colon.
    assert b'"request_id":5' in raw


def test_missing_request_id_is_null(live_server):
    r = send(live_server, {"type": "PING"})
    assert "request_id" in r and r["request_id"] is None


def test_bad_json_gets_null_id_and_no_action(live_server):
    r = roundtrip(live_server, b'{"type":"PRICE_DATA_MTF", broken\n')
    assert r["status"] == "error"
    assert r["request_id"] is None
    assert "action" not in r


# ---------------------------------------------------------------- bind address
def test_config_binds_loopback(config):
    from server.silver_bullet_server import is_loopback_host
    assert is_loopback_host(config["server"]["host"])


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost", "LOCALHOST", "127.0.0.2"])
def test_loopback_hosts_accepted(host):
    from server.silver_bullet_server import check_bind_host
    assert check_bind_host(host, False) is None


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "example.com", ""])
def test_non_loopback_refused_without_flag(host):
    from server.silver_bullet_server import check_bind_host
    err = check_bind_host(host, False)
    assert err and "Refusing" in err
    assert check_bind_host(host, True) is None


def test_main_exits_on_non_loopback_host(config, monkeypatch, capsys):
    import server.silver_bullet_server as srv
    bad = copy.deepcopy(config)
    bad["server"]["host"] = "0.0.0.0"
    monkeypatch.setattr(srv, "load_config", lambda *a, **k: bad)
    monkeypatch.setattr(srv, "CFG", srv.CFG)       # restore the global after main() sets it
    monkeypatch.setattr(srv, "ORCH", srv.ORCH)
    monkeypatch.setattr(sys, "argv", ["silver_bullet_server.py"])

    class NoBind:
        def __init__(self, *a, **k):
            raise AssertionError("server must not bind")
    monkeypatch.setattr(srv, "ThreadedTCPServer", NoBind)
    with pytest.raises(SystemExit) as e:
        srv.main()
    assert e.value.code == 2
    assert "Refusing to bind" in capsys.readouterr().out


# ---------------------------------------------------------------- EA source (static only)
@pytest.fixture(scope="module")
def ea():
    return EA_SRC.read_text(encoding="utf-8", errors="replace")


def mql_function(src: str, name: str) -> str:
    """Body of an MQL5 function by brace matching (comments/strings are not special-cased)."""
    m = re.search(rf"^\w[\w\s]*\b{name}\s*\([^)]*\)\s*\{{", src, re.M)
    assert m, f"{name} not found"
    i, depth = m.end() - 1, 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[i:j + 1]
    raise AssertionError(f"unbalanced braces in {name}")


def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return re.sub(r"//[^\n]*", "", code)


def test_ea_has_socket_timeouts_and_size_cap(ea):
    assert "SO_RCVTIMEO" in ea and "SO_SNDTIMEO" in ea
    assert "MAX_RESPONSE_BYTES" in ea


def test_ea_checks_reply_identity_and_status(ea):
    body = strip_comments(mql_function(ea, "ProcessSignal"))
    assert "g_lastSentRequestId" in body
    assert "g_symbol" in body
    assert '"success"' in body
    assert "RESPONSE REJECTED" in body


def test_ea_execute_trade_has_no_fallback_sl_tp(ea):
    body = strip_comments(mql_function(ea, "ExecuteTrade"))
    assert "CalculateSLDistance" not in body
    assert "InpRiskRewardRatio" not in body
    assert "TRADE BLOCKED" in body
    assert "InpUseServerSLTP" in body
    assert "SYMBOL_TRADE_STOPS_LEVEL" in body
    assert "MathIsValidNumber" in body


def test_ea_lot_size_fails_closed(ea):
    body = strip_comments(mql_function(ea, "CalculateLotSize"))
    assert "MathMax(minLot" not in body.replace(" ", "")
    assert "InpRiskPercent" not in body
    assert "InpUseServerRisk" in body


# ---------------------------------------------------------------- tools/mock_ea_server.py
def _mock():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import mock_ea_server
    finally:
        sys.path.pop(0)
    return mock_ea_server


def test_mock_server_scenarios_build_the_intended_replies():
    m = _mock()
    req = {"type": "PRICE_DATA_MTF", "symbol": "XAUUSD", "request_id": 9,
           "data_1m": [{"close": 2000.0}]}
    p = m.last_close(req)
    assert p == 2000.0
    ok = m.scenario_reply("valid_buy", req, p, 5.0)
    assert ok["sl_price"] < p < ok["tp_price"] and ok["request_id"] == 9 and ok["risk_pct"] > 0
    assert m.scenario_reply("wrong_id", req, p, 5.0)["request_id"] != 9
    assert m.scenario_reply("wrong_symbol", req, p, 5.0)["symbol"] != "XAUUSD"
    assert "request_id" not in m.scenario_reply("missing_id", req, p, 5.0)
    assert m.scenario_reply("status_error", req, p, 5.0)["status"] == "error"
    assert "status" not in m.scenario_reply("status_missing", req, p, 5.0)
    assert m.scenario_reply("buy_sl_above_ask", req, p, 5.0)["sl_price"] > p
    assert m.scenario_reply("buy_tp_below_ask", req, p, 5.0)["tp_price"] < p
    s = m.scenario_reply("sell_swapped", req, p, 5.0)
    assert s["action"] == "SELL" and s["sl_price"] < p < s["tp_price"]
    assert "sl_price" not in m.scenario_reply("no_sltp", req, p, 5.0)
    assert m.scenario_reply("sl_zero", req, p, 5.0)["sl_price"] == 0
    assert "risk_pct" not in m.scenario_reply("no_risk_pct", req, p, 5.0)
    assert m.encode(ok).endswith(b"\n") and b'"request_id":9' in m.encode(ok)


def test_mock_server_binds_loopback_only():
    src = (ROOT / "tools" / "mock_ea_server.py").read_text(encoding="utf-8")
    assert re.findall(r'Server\(\("([^"]+)"', src) == ["127.0.0.1"]
