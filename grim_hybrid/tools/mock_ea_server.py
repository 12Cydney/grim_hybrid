"""
Mock Grim server for manual EA transport / order-safety tests (Stage 1 safety).

Stands in for server/silver_bullet_server.py on 127.0.0.1 and answers the EA's
PRICE_DATA_MTF requests with one scripted, deliberately broken (or valid)
reply. It never trades, never loads models and never touches training data.

Usage (from grim_hybrid/):
    python tools/mock_ea_server.py --scenario never_reply
    python tools/mock_ea_server.py --scenario buy_sl_above_ask --price 2650.00
    python tools/mock_ea_server.py --list

Prices: SL/TP are built around the last M1 close the EA sends in data_1m
(the EA sends closed bars only, so this is close to - not equal to - the live
Ask/Bid). Override with --price. --offset sets the SL/TP distance in price
units (default 5.0, sensible for XAUUSD).

PING and POSITION_STATE always get a normal, valid reply so the EA stays
"connected"; only PRICE_DATA_MTF gets the scenario.
"""

from __future__ import annotations

import argparse
import json
import socket
import socketserver
import sys
import time

SCENARIOS = {
    # --- transport (item 2): EA must log a timeout/incomplete reply and HOLD
    "never_reply":        "accept the request, send nothing, keep the socket open (60 s)",
    "trickle_no_newline": "send 1 byte per second, never a newline (60 s)",
    "no_newline_close":   "send a full JSON object without the trailing newline, then close",
    "half_json":          "send half a JSON object, then close",
    "oversized":          "send > 64 KiB with no newline",
    # --- reply identity (item 3): EA must log 'RESPONSE REJECTED: id/symbol mismatch'
    "wrong_id":           "valid BUY, but request_id = sent id + 1000",
    "wrong_symbol":       "valid BUY, but symbol = 'EURUSD' (or 'XAUUSD' if the EA is on EURUSD)",
    "missing_id":         "valid BUY with no request_id key",
    # --- status (item 4): EA must log 'RESPONSE REJECTED: status=...'
    "status_error":       "status 'error' with action BUY and valid-looking SL/TP",
    "status_missing":     "no status key, action BUY",
    # --- SL/TP sanity (item 4): EA must log 'TRADE BLOCKED: invalid SL/TP'
    "buy_sl_above_ask":   "BUY with sl above the price",
    "buy_tp_below_ask":   "BUY with tp below the price",
    "sell_swapped":       "SELL with sl and tp swapped (sl below, tp above)",
    "nan_sl":             "BUY with sl_price = NaN",
    "sl_inside_stops":    "BUY with sl 1 point below the price (inside any broker stops level)",
    # --- fail closed (item 5): EA must log 'TRADE BLOCKED' and send no order
    "no_sltp":            "BUY with no sl_price / tp_price keys",
    "sl_zero":            "BUY with sl_price = 0",
    "no_risk_pct":        "valid BUY without risk_pct",
    # --- control: the only scenario that reaches OrderSend
    "valid_buy":          "valid BUY (use with Algo Trading OFF -> expect error 10027, no trade)",
}


def last_close(req: dict) -> float | None:
    bars = req.get("data_1m") or []
    try:
        return float(bars[-1]["close"])
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def base_reply(req: dict, action: str, sl: float | None, tp: float | None,
               risk_pct: float | None = 0.5) -> dict:
    r = {
        "status": "success",
        "symbol": req.get("symbol", ""),
        "request_id": req.get("request_id"),
        "signal": 1 if action == "BUY" else -1,
        "action": action,
        "confidence": 0.9,
        "tp_probability": 0.9,
        "sl_probability": 0.1,
        "session": "MOCK",
        "liquidity_type": "MOCK",
        "method": "MOCK",
        "model_type": "MOCK",
        "hold_reason": "",
        "sl_distance": 0.0,
        "direction": 1 if action == "BUY" else -1,
        "htf_bias": 0,
        "model_version": "mock",
        "setup_score": 0.0,
        "setup_grade": "MOCK",
        "setup_description": "mock_ea_server",
        "sl_kind": "MOCK",
        "tp_kind": "MOCK",
        "rr_planned": 2.0,
        "volatility_regime": "MOCK",
    }
    if sl is not None:
        r["sl_price"] = sl
    if tp is not None:
        r["tp_price"] = tp
    if risk_pct is not None:
        r["risk_pct"] = risk_pct
    return r


def scenario_reply(name: str, req: dict, price: float, off: float) -> dict:
    buy_sl, buy_tp = round(price - off, 2), round(price + 2 * off, 2)
    if name == "wrong_id":
        r = base_reply(req, "BUY", buy_sl, buy_tp)
        r["request_id"] = (req.get("request_id") or 0) + 1000
    elif name == "wrong_symbol":
        r = base_reply(req, "BUY", buy_sl, buy_tp)
        r["symbol"] = "EURUSD" if req.get("symbol") != "EURUSD" else "XAUUSD"
    elif name == "missing_id":
        r = base_reply(req, "BUY", buy_sl, buy_tp)
        del r["request_id"]
    elif name == "status_error":
        r = base_reply(req, "BUY", buy_sl, buy_tp)
        r["status"] = "error"
    elif name == "status_missing":
        r = base_reply(req, "BUY", buy_sl, buy_tp)
        del r["status"]
    elif name == "buy_sl_above_ask":
        r = base_reply(req, "BUY", round(price + off, 2), round(price + 2 * off, 2))
    elif name == "buy_tp_below_ask":
        r = base_reply(req, "BUY", buy_sl, round(price - 2 * off, 2))
    elif name == "sell_swapped":
        r = base_reply(req, "SELL", round(price - off, 2), round(price + 2 * off, 2))
    elif name == "nan_sl":
        r = base_reply(req, "BUY", float("nan"), buy_tp)
    elif name == "sl_inside_stops":
        r = base_reply(req, "BUY", round(price - 0.01, 2), buy_tp)
    elif name == "no_sltp":
        r = base_reply(req, "BUY", None, None)
    elif name == "sl_zero":
        r = base_reply(req, "BUY", 0.0, buy_tp)
    elif name == "no_risk_pct":
        r = base_reply(req, "BUY", buy_sl, buy_tp, risk_pct=None)
    elif name == "valid_buy":
        r = base_reply(req, "BUY", buy_sl, buy_tp)
    else:
        raise ValueError(f"not a reply scenario: {name}")
    return r


def encode(resp: dict) -> bytes:
    # Same framing as the real server: compact separators, one '\n'.
    # allow_nan=True keeps NaN as the bare token the real json module would emit.
    return (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")


class MockHandler(socketserver.BaseRequestHandler):
    scenario = "valid_buy"
    price: float | None = None
    offset = 5.0
    hold_seconds = 60.0

    def _read_request(self) -> dict | None:
        buf = bytearray()
        self.request.settimeout(10.0)
        while b"\n" not in buf:
            chunk = self.request.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
        line = bytes(buf).split(b"\n", 1)[0].strip()
        if not line:
            return None
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return None

    def handle(self):
        try:
            req = self._read_request()
        except socket.timeout:
            return
        if not isinstance(req, dict):
            return
        t = req.get("type")
        if t == "PING":
            self.request.sendall(encode({"status": "ok", "server": "mock_ea_server",
                                         "request_id": req.get("request_id")}))
            return
        if t == "POSITION_STATE":
            self.request.sendall(encode({"status": "ok", "request_id": req.get("request_id")}))
            return
        if t != "PRICE_DATA_MTF":
            self.request.sendall(encode({"status": "error", "message": f"Unknown type: {t}",
                                         "request_id": req.get("request_id")}))
            return

        name = self.scenario
        print(f"[mock] PRICE_DATA_MTF id={req.get('request_id')} symbol={req.get('symbol')} "
              f"-> scenario {name}", flush=True)

        if name == "never_reply":
            time.sleep(self.hold_seconds)
            return
        if name == "trickle_no_newline":
            end = time.time() + self.hold_seconds
            try:
                while time.time() < end:
                    self.request.sendall(b"{")
                    time.sleep(1.0)
            except OSError:
                pass   # EA gave up and closed - expected
            return
        if name == "oversized":
            try:
                self.request.sendall(b'{"pad":"' + b"x" * (70 * 1024))
                time.sleep(5.0)
            except OSError:
                pass
            return

        price = self.price if self.price is not None else last_close(req)
        if price is None:
            print("[mock] no data_1m close in request and no --price; sending nothing", flush=True)
            return
        if name == "no_newline_close":
            self.request.sendall(encode(scenario_reply("valid_buy", req, price, self.offset))[:-1])
            return
        if name == "half_json":
            full = encode(scenario_reply("valid_buy", req, price, self.offset))
            self.request.sendall(full[: len(full) // 2])
            return
        self.request.sendall(encode(scenario_reply(name, req, price, self.offset)))


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS))
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--price", type=float, default=None, help="reference price (default: last data_1m close)")
    ap.add_argument("--offset", type=float, default=5.0, help="SL distance in price units (default 5.0)")
    ap.add_argument("--hold-seconds", type=float, default=60.0, help="how long hang/trickle scenarios last")
    ap.add_argument("--list", action="store_true", help="list scenarios and exit")
    a = ap.parse_args(argv)
    if a.list or not a.scenario:
        for k in sorted(SCENARIOS):
            print(f"{k:20s} {SCENARIOS[k]}")
        return 0 if a.list else 2
    MockHandler.scenario, MockHandler.price = a.scenario, a.price
    MockHandler.offset, MockHandler.hold_seconds = a.offset, a.hold_seconds
    with Server(("127.0.0.1", a.port), MockHandler) as srv:   # loopback only, by design
        print(f"[mock] listening on 127.0.0.1:{a.port} scenario={a.scenario}: {SCENARIOS[a.scenario]}",
              flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
