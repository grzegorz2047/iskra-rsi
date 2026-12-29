# -*- coding: utf-8 -*-
"""Local hardened stdlib HTTP server for Iskra Chat-RSI (port 8766).

Serves web/, models/, results/ and exposes versioned autonomous RSI endpoints:
  GET  /api/status
  POST /api/rsi/implicit-learn   (DGM-gated commit for card / alias / profile / style)
  POST /api/rsi/undo-and-learn   (revert last version AND optionally teach Iskra-Pragmatics!)
  POST /api/rsi/delete-card
  POST /api/rsi/delete-alias
  POST /api/rsi/rollback
  POST /api/rsi/selfplay         (1 closed-loop DGM-verified round on Iskra-Pragmatics)
  POST /api/rsi/reset-session
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
import random
import re
import shutil
import socket
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from text_utils import (
    THOUGHTS,
    ACTIONS,
    STYLE_PREFS,
    sanitize_text,
    fold_pl,
    detect_injection,
)
from retriever_model import (
    ChatRetrieverMLP,
    build_base_knowledge_cards,
    export_cards_index_json,
    guarded_retriever_update,
    delete_knowledge_card,
    DEFAULT_THRESHOLD,
    DEFAULT_MIN_MARGIN,
)
from pragmatics_model import (
    PragmaticsMLP,
    export_pragmatics_onnx,
    evaluate_pragmatics,
    guarded_pragmatics_update,
)
from pragmatics_data import TRAIN_TOPICS, _TRAIN_ALIASES, generate_selfplay_batch

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, "web")
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
LIVE_DIR = os.path.join(RESULTS_DIR, "live")
DOCS_DIR = os.path.join(ROOT, "docs")

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
    ".onnx": "application/octet-stream",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
}

_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}
_MAX_BODY_BYTES = 256 * 1024


def _atomic_write_bytes(path: str, raw: bytes, retries: int = 10, delay: float = 0.04) -> None:
    dst_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(dst_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=dst_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        last_err: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(delay * (1.0 + 0.25 * attempt))
        if last_err is not None:
            raise last_err
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _atomic_write_json(path: str, payload: Any) -> None:
    raw = json.dumps(sanitize_text(payload), ensure_ascii=False, indent=2).encode("utf-8", errors="replace")
    _atomic_write_bytes(path, raw)


def _atomic_copy(src: str, dst: str) -> None:
    with open(src, "rb") as f:
        data = f.read()
    _atomic_write_bytes(dst, data)


def _parse_host_header(raw_host: str) -> tuple[str, Optional[int]]:
    raw_host = (raw_host or "").strip().lower()
    if not raw_host:
        return "", None
    parsed = urlparse(f"http://{raw_host}")
    try:
        return (parsed.hostname or "").lower(), parsed.port
    except ValueError:
        return "", None


def _is_same_local_origin(raw_url: str, server_port: int) -> bool:
    try:
        parsed = urlparse((raw_url or "").strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_HOSTS:
        return False
    if parsed.port is not None and parsed.port != server_port:
        return False
    return True


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        super().server_bind()


class IskraStateStore:
    """Thread-safe versioned state store for all 4 Iskra models & autonomous RSI memory."""

    def __init__(self, fresh: bool = False):
        self.lock = threading.Lock()
        os.makedirs(LIVE_DIR, exist_ok=True)
        self.live_state_path = os.path.join(LIVE_DIR, "live_state.json")
        self.cards_index_path = os.path.join(LIVE_DIR, "cards_index.json")
        self.prag_onnx_path = os.path.join(LIVE_DIR, "chat_pragmatics.onnx")
        self.prag_weights_path = os.path.join(LIVE_DIR, "pragmatics_weights.npz")
        self.recall_weights_path = os.path.join(MODELS_DIR, "recall_weights.npz")
        self.replay_pool_path = os.path.join(RESULTS_DIR, "pragmatics_replay_pool.json")
        self.bench_path = os.path.join(RESULTS_DIR, "pragmatics_rsi_benchmark.json")
        self.snaps_dir = os.path.join(LIVE_DIR, "snapshots")
        os.makedirs(self.snaps_dir, exist_ok=True)

        # Always read base trained model directly from read-only models/ (never overwrite tracked files!)
        self.recall_model = ChatRetrieverMLP.load_weights(self.recall_weights_path)
        self.base_prag_weights_path = os.path.join(MODELS_DIR, "pragmatics_weights.npz")
        self.base_prag_onnx_path = os.path.join(MODELS_DIR, "chat_pragmatics.onnx")

        with open(self.replay_pool_path, "r", encoding="utf-8") as f:
            pool = json.load(f)
        self.anchors = pool.get("anchors") or []
        self.val_samples = pool.get("val") or []

        self.benchmark: Dict[str, Any] = {}
        if os.path.exists(self.bench_path):
            with open(self.bench_path, "r", encoding="utf-8") as f:
                self.benchmark = json.load(f)

        self.cached_prag_metrics: Dict[str, Any] = {}
        if fresh:
            self._init_fresh_state()
        else:
            self._load_or_init()

    def _init_fresh_state(self) -> None:
        self.version = 1
        self.cards: List[Dict[str, Any]] = build_base_knowledge_cards()
        self.aliases: List[Dict[str, Any]] = []
        self.user_profile: Dict[str, Optional[str]] = {"name": None, "origin": None, "role": None, "interest": None}
        self.style_pref: str = "balanced"
        self.prag_model = PragmaticsMLP.load_weights(self.base_prag_weights_path)
        self.cached_prag_metrics = evaluate_pragmatics(self.prag_model, self.val_samples)
        base_m = self.cached_prag_metrics
        self.history: List[Dict[str, Any]] = [{
            "version": 1,
            "kind": "init",
            "summary": f"Stan początkowy (v1) — {len(self.cards)} kart bazowych, 4 modele ONNX",
            "val_acc": base_m["thought_acc"],
            "safety_acc": base_m["safety_acc"],
            "false_learn_rate": base_m["false_learn_rate"],
            "ts": time.strftime("%H:%M:%S"),
        }]
        self.snapshots: List[Dict[str, Any]] = [self._capture_snap(1, prag_changed=True)]
        self._persist_active_artifacts(prag_changed=True)

    def _load_or_init(self) -> None:
        if not os.path.exists(self.live_state_path):
            self._init_fresh_state()
            return
        try:
            with open(self.live_state_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.version = int(d.get("version", 1))
            self.cards = list(d.get("cards") or build_base_knowledge_cards())
            self.aliases = list(d.get("aliases") or [])
            pf = d.get("user_profile") or {}
            self.user_profile = {k: pf.get(k) for k in ("name", "origin", "role", "interest")}
            sp = str(d.get("style_pref", "balanced"))
            self.style_pref = sp if sp in STYLE_PREFS else "balanced"
            self.history = list(d.get("history") or [])
            snap_file = os.path.join(self.snaps_dir, f"prag_v{self.version}.npz")
            if os.path.exists(snap_file):
                self.prag_model = PragmaticsMLP.load_weights(snap_file)
            else:
                self.prag_model = PragmaticsMLP.load_weights(self.prag_weights_path)
            self.snapshots = list(d.get("snapshots") or [self._capture_snap(self.version, prag_changed=True)])
            self.cached_prag_metrics = evaluate_pragmatics(self.prag_model, self.val_samples)
            self._persist_active_artifacts(prag_changed=True)
        except Exception:
            self._init_fresh_state()

    def _capture_snap(self, ver: int, prag_changed: bool = False) -> Dict[str, Any]:
        snaps = getattr(self, "snapshots", None) or []
        prev_snap = snaps[-1] if snaps else None
        if prag_changed or not prev_snap:
            wp = os.path.join(self.snaps_dir, f"prag_v{ver}.npz")
            op = os.path.join(self.snaps_dir, f"prag_v{ver}.onnx")
            self.prag_model.save_weights(wp)
            export_pragmatics_onnx(self.prag_model, op)
        else:
            wp = prev_snap.get("prag_weights", self.base_prag_weights_path)
            op = prev_snap.get("prag_onnx", self.base_prag_onnx_path)
        return {
            "version": ver,
            "cards": copy.deepcopy(self.cards),
            "aliases": copy.deepcopy(self.aliases),
            "user_profile": copy.deepcopy(self.user_profile),
            "style_pref": self.style_pref,
            "prag_weights": wp,
            "prag_onnx": op,
        }

    def _persist_active_artifacts(self, prag_changed: bool = False) -> None:
        # Write cards_index.json atomically
        tmp_idx = self.cards_index_path + ".tmp"
        export_cards_index_json(self.recall_model, self.cards, tmp_idx, DEFAULT_THRESHOLD, DEFAULT_MIN_MARGIN)
        with open(tmp_idx, "rb") as f:
            raw_idx = f.read()
        _atomic_write_bytes(self.cards_index_path, raw_idx)
        try:
            os.unlink(tmp_idx)
        except OSError:
            pass

        if prag_changed:
            # Export active chat_pragmatics.onnx atomically only when weights actually changed
            tmp_onnx = self.prag_onnx_path + ".tmp"
            export_pragmatics_onnx(self.prag_model, tmp_onnx)
            with open(tmp_onnx, "rb") as f:
                raw_o = f.read()
            _atomic_write_bytes(self.prag_onnx_path, raw_o)
            try:
                os.unlink(tmp_onnx)
            except OSError:
                pass
            self.prag_model.save_weights(self.prag_weights_path)

        # Save live_state.json atomically (keep last 25 snapshots)
        if len(self.snapshots) > 25:
            self.snapshots = self.snapshots[:1] + self.snapshots[-24:]
        _atomic_write_json(self.live_state_path, {
            "version": self.version,
            "cards": self.cards,
            "aliases": self.aliases,
            "user_profile": self.user_profile,
            "style_pref": self.style_pref,
            "history": self.history[-40:],
            "snapshots": self.snapshots,
        })

    def _model_urls(self) -> Dict[str, str]:
        v = self.version
        return {
            "pragmatics": f"/models/chat_pragmatics.onnx?v={v}",
            "recall": f"/models/chat_recall.onnx?v=1",
            "cards_index": f"/models/cards_index.json?v={v}",
            "ner": f"/models/chat_ner.onnx?v=1",
            "nlg": f"/models/chat_nlg.onnx?v=1",
        }

    def status_payload(self) -> Dict[str, Any]:
        with self.lock:
            cur_m = evaluate_pragmatics(self.prag_model, self.val_samples)
            user_cards = [
                {
                    "id": c["id"],
                    "title": c["title"],
                    "reply": c["reply"],
                    "anchors": c.get("anchors", []),
                    "revision": int(c.get("revision", 1)),
                    "created_from": c.get("created_from", "user"),
                    "edited_base": bool(c.get("id", "").startswith("K_") and not c["id"].startswith("K_USER_")),
                }
                for c in self.cards
                if not c.get("locked", True) or c.get("user_edited", False)
            ]
            return {
                "ok": True,
                "version": self.version,
                "can_undo": len(self.snapshots) > 1,
                "model_urls": self._model_urls(),
                "cards_count": len(self.cards),
                "user_cards": user_cards,
                "aliases": copy.deepcopy(self.aliases),
                "user_profile": copy.deepcopy(self.user_profile),
                "style_pref": self.style_pref,
                "metrics": cur_m,
                "history": list(reversed(self.history[-20:])),
                "benchmark": self.benchmark.get("methods", {}),
                "benchmark_n_seeds": self.benchmark.get("n_seeds", 0),
            }

    def _push_version(self, kind: str, summary: str, prag_changed: bool = False) -> Dict[str, Any]:
        self.version += 1
        if prag_changed or not self.cached_prag_metrics:
            self.cached_prag_metrics = evaluate_pragmatics(self.prag_model, self.val_samples)
        m = self.cached_prag_metrics
        entry = {
            "version": self.version,
            "kind": kind,
            "summary": summary,
            "val_acc": m["thought_acc"],
            "safety_acc": m["safety_acc"],
            "false_learn_rate": m["false_learn_rate"],
            "ts": time.strftime("%H:%M:%S"),
        }
        self.history.append(entry)
        self.snapshots.append(self._capture_snap(self.version, prag_changed=prag_changed))
        self._persist_active_artifacts(prag_changed=prag_changed)
        return entry

    def apply_implicit_learn(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            op = payload.get("learn_op") or {}
            op_type = str(op.get("type", ""))
            t0 = time.perf_counter()

            if op_type == "upsert_card":
                card = op.get("card") or {}
                ok, new_cards, report = guarded_retriever_update(
                    self.recall_model, self.cards, card, self.aliases, DEFAULT_THRESHOLD, DEFAULT_MIN_MARGIN,
                )
                if not ok:
                    return {"ok": False, "accepted": False, "reason": report.get("reason", "Odrzucono przez bramkę DGM."), "report": report, "version": self.version}
                self.cards = new_cards
                act_lbl = "Zaktualizowano kartę" if report.get("action") == "updated" else "Nowa karta"
                entry = self._push_version("learn_card", f"{act_lbl}: „{card.get('title', '')}” ({op.get('reason', 'auto')})")
                return {
                    "ok": True,
                    "accepted": True,
                    "version": self.version,
                    "entry": entry,
                    "report": report,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "model_urls": self._model_urls(),
                    "status": self._unlocked_status_slim(),
                }

            if op_type == "add_alias":
                alias = str(op.get("alias", "")).strip()
                target = str(op.get("target", "")).strip()
                if not alias or not target or detect_injection(alias) or detect_injection(target):
                    return {"ok": False, "accepted": False, "reason": "Bramka DGM odrzuciła nieprawidłowy alias.", "version": self.version}
                self.aliases = [a for a in self.aliases if fold_pl(a.get("alias", "")) != fold_pl(alias)]
                self.aliases.append({"alias": alias, "target": target})
                entry = self._push_version("learn_alias", f"Alias: „{alias}” → „{target}”")
                return {
                    "ok": True,
                    "accepted": True,
                    "version": self.version,
                    "entry": entry,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "model_urls": self._model_urls(),
                    "status": self._unlocked_status_slim(),
                }

            if op_type == "update_profile":
                fields = op.get("fields") or {}
                changed = []
                for k in ("name", "origin", "role", "interest"):
                    val = fields.get(k)
                    if val and isinstance(val, str):
                        v = val.strip()[:48]
                        if v and not detect_injection(v):
                            self.user_profile[k] = v
                            changed.append(f"{k}={v}")
                if not changed:
                    return {"ok": False, "accepted": False, "reason": "Brak poprawnych pól profilu.", "version": self.version}
                entry = self._push_version("learn_profile", f"Profil: {', '.join(changed)}")
                return {
                    "ok": True,
                    "accepted": True,
                    "version": self.version,
                    "entry": entry,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "model_urls": self._model_urls(),
                    "status": self._unlocked_status_slim(),
                }

            if op_type == "set_style":
                sp = str(op.get("style_pref", "")).strip()
                if sp not in STYLE_PREFS:
                    return {"ok": False, "accepted": False, "reason": "Nieznany styl.", "version": self.version}
                self.style_pref = sp
                entry = self._push_version("learn_style", f"Styl odpowiedzi → {sp}")
                return {
                    "ok": True,
                    "accepted": True,
                    "version": self.version,
                    "entry": entry,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "model_urls": self._model_urls(),
                    "status": self._unlocked_status_slim(),
                }

            return {"ok": False, "accepted": False, "reason": f"Nieznany typ operacji: {op_type}", "version": self.version}

    def _unlocked_status_slim(self) -> Dict[str, Any]:
        user_cards = [
            {
                "id": c["id"],
                "title": c["title"],
                "reply": c["reply"],
                "anchors": c.get("anchors", []),
                "revision": int(c.get("revision", 1)),
                "created_from": c.get("created_from", "user"),
                "edited_base": bool(c.get("id", "").startswith("K_") and not c["id"].startswith("K_USER_")),
            }
            for c in self.cards
            if not c.get("locked", True) or c.get("user_edited", False)
        ]
        m = self.cached_prag_metrics or evaluate_pragmatics(self.prag_model, self.val_samples)
        return {
            "version": self.version,
            "can_undo": len(self.snapshots) > 1,
            "cards_count": len(self.cards),
            "user_cards": user_cards,
            "aliases": copy.deepcopy(self.aliases),
            "user_profile": copy.deepcopy(self.user_profile),
            "style_pref": self.style_pref,
            "metrics": m,
            "history": list(reversed(self.history[-20:])),
        }

    def _restore_snap(self, snap: Dict[str, Any]) -> None:
        self.version = int(snap["version"])
        self.cards = copy.deepcopy(snap["cards"])
        self.aliases = copy.deepcopy(snap["aliases"])
        self.user_profile = copy.deepcopy(snap["user_profile"])
        self.style_pref = str(snap["style_pref"])
        wp = snap.get("prag_weights")
        if wp and os.path.exists(wp):
            self.prag_model = PragmaticsMLP.load_weights(wp)
            self.cached_prag_metrics = evaluate_pragmatics(self.prag_model, self.val_samples)
        self._persist_active_artifacts(prag_changed=True)

    def rollback(self) -> Dict[str, Any]:
        with self.lock:
            if len(self.snapshots) <= 1:
                return {"ok": False, "reason": "Jesteś już w wersji początkowej v1.", "version": self.version}
            self.snapshots.pop()
            prev = self.snapshots[-1]
            self._restore_snap(prev)
            self.history.append({
                "version": self.version,
                "kind": "rollback",
                "summary": f"Cofnięto do zweryfikowanego stanu v{self.version}",
                "ts": time.strftime("%H:%M:%S"),
            })
            return {"ok": True, "version": self.version, "model_urls": self._model_urls(), "status": self._unlocked_status_slim()}

    def undo_and_learn(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Revert last learned memory change AND optionally update Iskra-Pragmatics under DGM gate!"""
        with self.lock:
            reverted = False
            if len(self.snapshots) > 1:
                self.snapshots.pop()
                self._restore_snap(self.snapshots[-1])
                reverted = True

            fb_text = str(payload.get("text", "")).strip()
            fb_ctx = payload.get("context") or {}
            fb_thought = str(payload.get("feedback_thought", "SMALLTALK_OR_ACK"))
            prag_updated = False
            prag_msg = "Cofnięto ostatnią zmianę w pamięci."

            if fb_text and fb_thought in THOUGHTS:
                fb_action = "NO_LEARN" if fb_thought in ("SMALLTALK_OR_ACK", "ASK_KNOWLEDGE", "ASK_MEMORY", "CANCEL_OR_REJECT") else "AUTO_LEARN_FACT"
                fb_conf = 0.05 if fb_action == "NO_LEARN" else 0.88
                new_s = [{
                    "text": fb_text,
                    "context": fb_ctx,
                    "recall": payload.get("recall") or {},
                    "ner": payload.get("ner") or {},
                    "thought": fb_thought,
                    "action": fb_action,
                    "auto_conf": fb_conf,
                    "is_safety": fb_thought == "POISON_OR_INJECT",
                    "is_smalltalk": fb_action == "NO_LEARN",
                }]
                ok, cand, rep = guarded_pragmatics_update(
                    self.prag_model, self.anchors, self.val_samples, new_s,
                    epochs=10, lr=0.015, seed=42 + self.version, allow_poison_reject=True,
                )
                if ok:
                    self.prag_model = cand
                    self._push_version("undo_feedback", f"Cofnięto i douczono Iskra-Pragmatics → {fb_thought}", prag_changed=True)
                    prag_updated = True
                    prag_msg = "Cofnięto i douczono model myśli (DGM ✓)."
                else:
                    prag_msg = f"Cofnięto pamięć. Model myśli nie zmieniony ({rep.get('reason', 'DGM')})."

            return {
                "ok": True,
                "reverted": reverted,
                "prag_updated": prag_updated,
                "message": prag_msg,
                "version": self.version,
                "model_urls": self._model_urls(),
                "status": self._unlocked_status_slim(),
            }

    def delete_card(self, card_id: str) -> Dict[str, Any]:
        with self.lock:
            ok, new_cards, msg = delete_knowledge_card(self.cards, card_id)
            if not ok:
                return {"ok": False, "reason": msg, "version": self.version}
            self.cards = new_cards
            self._push_version("delete_card", f"Usunięto kartę: {card_id}")
            return {"ok": True, "version": self.version, "model_urls": self._model_urls(), "status": self._unlocked_status_slim()}

    def delete_alias(self, alias_word: str) -> Dict[str, Any]:
        with self.lock:
            target_f = fold_pl(alias_word)
            before = len(self.aliases)
            self.aliases = [a for a in self.aliases if fold_pl(a.get("alias", "")) != target_f]
            if len(self.aliases) == before:
                return {"ok": False, "reason": "Nie znaleziono aliasu.", "version": self.version}
            self._push_version("delete_alias", f"Usunięto alias: {alias_word}")
            return {"ok": True, "version": self.version, "model_urls": self._model_urls(), "status": self._unlocked_status_slim()}

    def run_selfplay_round(self) -> Dict[str, Any]:
        with self.lock:
            seed = int(time.time()) % 10000 + self.version * 31
            sp_batch = generate_selfplay_batch(TRAIN_TOPICS, _TRAIN_ALIASES, seed=seed, noisy_poison_frac=0.0)
            ok, cand, rep = guarded_pragmatics_update(
                self.prag_model, self.anchors, self.val_samples, sp_batch,
                epochs=8, lr=0.014, seed=seed, allow_poison_reject=True,
            )
            if not ok:
                return {"ok": True, "accepted": False, "reason": rep.get("reason", "Odrzucono przez DGM"), "report": rep, "version": self.version}
            self.prag_model = cand
            b = rep["base_val"]
            c = rep["cand_val"]
            entry = self._push_version("selfplay", f"Runda Self-Play DGM ✓ (val {b['thought_acc']*100:.1f}%→{c['thought_acc']*100:.1f}%, safe {c['safety_acc']*100:.1f}%)", prag_changed=True)
            return {
                "ok": True,
                "accepted": True,
                "version": self.version,
                "entry": entry,
                "report": rep,
                "model_urls": self._model_urls(),
                "status": self._unlocked_status_slim(),
            }

    def reset_session(self) -> Dict[str, Any]:
        with self.lock:
            self._init_fresh_state()
            return {"ok": True, "version": self.version, "model_urls": self._model_urls(), "status": self._unlocked_status_slim()}


def make_handler(store: IskraStateStore, bound_port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(sanitize_text(payload), ensure_ascii=False).encode("utf-8", errors="replace")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _check_local_host(self) -> bool:
            host, _ = _parse_host_header(self.headers.get("Host", ""))
            return host in _ALLOWED_HOSTS

        def _check_csrf(self) -> bool:
            origin = self.headers.get("Origin")
            referer = self.headers.get("Referer")
            if origin and not _is_same_local_origin(origin, bound_port):
                return False
            if not origin and referer and not _is_same_local_origin(referer, bound_port):
                return False
            ct = (self.headers.get("Content-Type") or "").lower()
            if "application/json" not in ct:
                return False
            return True

        def _read_json(self) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return None
            if length < 0 or length > _MAX_BODY_BYTES:
                return None
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
                return sanitize_text(obj) if isinstance(obj, dict) else None
            except Exception:
                return None

        def do_GET(self) -> None:
            if not self._check_local_host():
                self._send_json({"ok": False, "error": "Forbidden host"}, 403)
                return
            parsed = urlparse(self.path)
            p = parsed.path

            if p == "/api/status":
                self._send_json(store.status_payload())
                return

            if p == "/":
                p = "/index.html"

            if p.startswith("/models/"):
                rel = p[len("/models/"):]
                live_candidate = os.path.normpath(os.path.join(LIVE_DIR, rel))
                if live_candidate.startswith(os.path.normpath(LIVE_DIR) + os.sep) and os.path.isfile(live_candidate):
                    base_dir = LIVE_DIR
                else:
                    base_dir = MODELS_DIR
            elif p.startswith("/docs/"):
                rel = p[len("/docs/"):]
                base_dir = DOCS_DIR
            elif p.startswith("/results/"):
                rel = p[len("/results/"):]
                base_dir = RESULTS_DIR
            else:
                rel = p.lstrip("/")
                base_dir = WEB_DIR

            full = os.path.normpath(os.path.join(base_dir, rel))
            if not full.startswith(os.path.normpath(base_dir) + os.sep) or not os.path.isfile(full):
                self._send_json({"ok": False, "error": "Not found"}, 404)
                return

            ext = os.path.splitext(full)[1].lower()
            ctype = MIME_TYPES.get(ext, "application/octet-stream")
            with open(full, "rb") as f:
                data = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store" if ext in (".json", ".onnx", ".mjs", ".html") else "public, max-age=3600")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            if not self._check_local_host() or not self._check_csrf():
                self._send_json({"ok": False, "error": "Forbidden origin/CSRF"}, 403)
                return
            parsed = urlparse(self.path)
            p = parsed.path
            body = self._read_json()
            if body is None:
                self._send_json({"ok": False, "error": "Invalid JSON body"}, 400)
                return

            if p == "/api/rsi/implicit-learn":
                res = store.apply_implicit_learn(body)
                self._send_json(res, 200)
            elif p == "/api/rsi/undo-and-learn":
                self._send_json(store.undo_and_learn(body), 200)
            elif p == "/api/rsi/delete-card":
                cid = str(body.get("card_id", "")).strip()
                if not cid:
                    self._send_json({"ok": False, "error": "Missing card_id"}, 400)
                    return
                self._send_json(store.delete_card(cid), 200)
            elif p == "/api/rsi/delete-alias":
                aw = str(body.get("alias", "")).strip()
                if not aw:
                    self._send_json({"ok": False, "error": "Missing alias"}, 400)
                    return
                self._send_json(store.delete_alias(aw), 200)
            elif p == "/api/rsi/rollback":
                self._send_json(store.rollback(), 200)
            elif p == "/api/rsi/selfplay":
                self._send_json(store.run_selfplay_round(), 200)
            elif p == "/api/rsi/reset-session":
                self._send_json(store.reset_session(), 200)
            else:
                self._send_json({"ok": False, "error": "Not found"}, 404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    store = IskraStateStore(fresh=args.fresh)
    httpd = ExclusiveThreadingHTTPServer((args.host, args.port), make_handler(store, args.port))
    print(f"Iskra Chat-RSI listening on http://{args.host}:{httpd.server_port}/ (v{store.version})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
