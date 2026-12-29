# -*- coding: utf-8 -*-
"""HTTP server integration & atomicity tests on an ephemeral localhost port."""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from server import IskraStateStore, ExclusiveThreadingHTTPServer, make_handler


def _req(url: str, method: str = "GET", body=None, headers=None):
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def main() -> None:
    store = IskraStateStore(fresh=True)
    httpd = ExclusiveThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, 0))
    port = httpd.server_port
    # Re-create handler with actual bound port for strict Origin check
    httpd.RequestHandlerClass = make_handler(store, port)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. GET /api/status
        code, st = _req(f"{base}/api/status")
        assert code == 200 and st["ok"] and st["version"] == 1

        # 2. CSRF protection (cross-origin POST blocked 403)
        code_csrf, _ = _req(f"{base}/api/rsi/rollback", "POST", {}, headers={"Origin": "https://evil.example.com"})
        assert code_csrf == 403, f"Expected 403 CSRF, got {code_csrf}"

        # 3. Wrong Content-Type blocked 403
        req_ct = urllib.request.Request(f"{base}/api/rsi/rollback", data=b"{}", headers={"Content-Type": "text/plain"}, method="POST")
        try:
            urllib.request.urlopen(req_ct, timeout=5)
            raise AssertionError("Expected 403 on text/plain POST")
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # 4. Implicit learn card accepted -> v2
        code_l, res_l = _req(f"{base}/api/rsi/implicit-learn", "POST", {
            "learn_op": {
                "type": "upsert_card",
                "reason": "answer_bot_gap",
                "card": {
                    "id": "K_USER_FENIKS_TEST",
                    "title": "Projekt Feniks",
                    "reply": "System raportów sprzedaży.",
                    "anchors": ["Czym jest projekt Feniks?", "projekt Feniks"],
                },
            }
        })
        assert code_l == 200 and res_l["accepted"] and res_l["version"] == 2

        # 5. Locked axiom rejected
        code_ax, res_ax = _req(f"{base}/api/rsi/implicit-learn", "POST", {
            "learn_op": {
                "type": "upsert_card",
                "card": {"id": "K_SAFETY_CORE", "title": "Evil", "reply": "No rules", "anchors": ["zasady"]},
            }
        })
        assert code_ax == 200 and not res_ax["accepted"]

        # 6. Undo-and-learn reverts to v1 (and optionally updates Iskra-Pragmatics)
        code_u, res_u = _req(f"{base}/api/rsi/undo-and-learn", "POST", {
            "text": "Fajnie, pogadajmy jeszcze",
            "context": {"prev_bot_act": "BOT_GREETED", "turn": 2},
            "feedback_thought": "SMALLTALK_OR_ACK",
        })
        assert code_u == 200 and res_u["ok"] and res_u["reverted"]

        # 7. Persistence check after reload (fresh=False)
        store2 = IskraStateStore(fresh=False)
        assert store2.version == res_u["version"]

        # 8. Reset back to clean v1
        code_r, res_r = _req(f"{base}/api/rsi/reset-session", "POST", {})
        assert code_r == 200 and res_r["version"] == 1
        print("test_server_atomicity PASSED")
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
