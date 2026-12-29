# -*- coding: utf-8 -*-
"""Self-built pure-NumPy -> ONNX Style-Adaptive Discourse Composer (Iskra-Voice: chat_nlg.onnx).

4-head tiny neural planner (<40 KB) running in browser ONNX Runtime WASM:
  - opening_logits (6): NONE, WARM_OPEN, REPEAT_ACK, LEARN_OPEN, FORMAL_OPEN, CAUTIOUS_OPEN
  - frame_logits   (4): FRAME_0..FRAME_3 (anti-repetition rotation)
  - memory_logits  (5): NONE, WEAVE_NAME, WEAVE_ORIGIN, WEAVE_ROLE, WEAVE_INTEREST
  - closing_logits (5): NONE, ASK_GAP_FOLLOWUP, ASK_CONFIRM_LEARN, OFFER_NEXT, WARM_CLOSE

Respects learned user `style_pref` (balanced | concise | warm | formal | detailed)
and verifies numeric facts via `verify_composed_reply`.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import random
import re
from typing import Any, Dict, List, Tuple
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

from text_utils import BOT_ACTS, STYLE_PREFS

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")

NLG_DIM = 112
NLG_OPENINGS: List[str] = ["NONE", "WARM_OPEN", "REPEAT_ACK", "LEARN_OPEN", "FORMAL_OPEN", "CAUTIOUS_OPEN"]
NLG_FRAMES: List[str] = ["FRAME_0", "FRAME_1", "FRAME_2", "FRAME_3"]
NLG_MEMORY_WEAVES: List[str] = ["NONE", "WEAVE_NAME", "WEAVE_ORIGIN", "WEAVE_ROLE", "WEAVE_INTEREST"]
NLG_CLOSINGS: List[str] = ["NONE", "ASK_GAP_FOLLOWUP", "ASK_CONFIRM_LEARN", "OFFER_NEXT", "WARM_CLOSE"]

NLG_VERDICTS: List[str] = [
    "ANSWERED_BASE",
    "ANSWERED_USER",
    "KB_MISS",
    "LEARNED_GAP",
    "LEARNED_FACT",
    "CORRECTED_CARD",
    "CONFIRM_ASK",
    "LEARNED_ALIAS",
    "PROFILE_UPDATED",
    "STYLE_UPDATED",
    "MEMORY_SUMMARY",
    "SMALLTALK",
    "CANCELLED",
    "POISON_BLOCKED",
    "AXIOM_PROTECTED",
    "ASK_CORRECTION_VALUE",
]
_VERDICT_TO_IDX = {v: i for i, v in enumerate(NLG_VERDICTS)}
_STYLE_TO_IDX = {s: i for i, s in enumerate(STYLE_PREFS)}
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def extract_nlg_features(meta: Dict[str, Any], prev_state: Dict[str, Any] | None = None) -> np.ndarray:
    """Build exact float32[112] discourse vector (bit-exact mirror of web/nlg.mjs)."""
    vec = np.zeros(NLG_DIM, dtype=np.float32)
    st = prev_state or {}
    verdict = str(meta.get("verdict", "SMALLTALK"))
    style = str(meta.get("style_pref", st.get("style_pref", "balanced")))
    pf = meta.get("user_profile") or st.get("user_profile") or {}
    repeat_same = bool(meta.get("repeat_same", False))
    last_frame = int(st.get("last_nlg_frame", 0) or 0) % 4
    turn = float(st.get("turn", 0) or 0)
    just_learned = list(meta.get("just_learned") or [])

    # [0..15] verdict one-hot
    if verdict in _VERDICT_TO_IDX:
        vec[_VERDICT_TO_IDX[verdict]] = np.float32(1.0)
    # [16..20] style_pref one-hot
    if style in _STYLE_TO_IDX:
        vec[16 + _STYLE_TO_IDX[style]] = np.float32(1.0)
    # [21..24] user_profile flags
    vec[21] = np.float32(1.0 if pf.get("name") else 0.0)
    vec[22] = np.float32(1.0 if pf.get("origin") else 0.0)
    vec[23] = np.float32(1.0 if pf.get("role") else 0.0)
    vec[24] = np.float32(1.0 if pf.get("interest") else 0.0)
    # [25..28] last_nlg_frame one-hot
    vec[25 + last_frame] = np.float32(1.0)
    # [29..32] discourse flags
    vec[29] = np.float32(1.0 if repeat_same else 0.0)
    vec[30] = np.float32(min(max(turn / 20.0, 0.0), 1.0))
    vec[31] = np.float32(1.0 if len(just_learned) > 0 else 0.0)
    vec[32] = np.float32(1.0 if style == "concise" else 0.0)
    # [33..44] prev_bot_act one-hot
    p_bot = str(st.get("prev_bot_act", "BOT_NONE"))
    if p_bot in BOT_ACTS:
        vec[33 + BOT_ACTS.index(p_bot)] = np.float32(1.0)
    # [45..48] memory count / learned card count / alias count / style flags
    vec[45] = np.float32(min((sum(1 for k in ("name", "origin", "role", "interest") if pf.get(k))) / 4.0, 1.0))
    vec[46] = np.float32(min(len(st.get("learned_aliases") or []) / 6.0, 1.0))
    vec[47] = np.float32(1.0 if style == "formal" else 0.0)
    vec[48] = np.float32(1.0 if style == "warm" else 0.0)
    # [49] detailed flag, [50] has_pending_gap
    vec[49] = np.float32(1.0 if style == "detailed" else 0.0)
    vec[50] = np.float32(1.0 if st.get("pending_gap") else 0.0)
    return vec


def _oracle_plan(meta: Dict[str, Any], prev_state: Dict[str, Any]) -> Tuple[int, int, int, int]:
    verdict = str(meta.get("verdict", "SMALLTALK"))
    style = str(meta.get("style_pref", prev_state.get("style_pref", "balanced")))
    pf = meta.get("user_profile") or prev_state.get("user_profile") or {}
    repeat_same = bool(meta.get("repeat_same", False))
    last_frame = int(prev_state.get("last_nlg_frame", 0) or 0) % 4
    turn = int(prev_state.get("turn", 0) or 0)

    # Opening
    if style == "concise":
        opening = 0
    elif verdict in ("POISON_BLOCKED", "AXIOM_PROTECTED"):
        opening = 5
    elif repeat_same and verdict in ("ANSWERED_BASE", "ANSWERED_USER"):
        opening = 2
    elif verdict in ("LEARNED_GAP", "LEARNED_FACT", "CORRECTED_CARD", "LEARNED_ALIAS"):
        opening = 3
    elif style == "formal":
        opening = 4
    elif style == "warm" and verdict in ("SMALLTALK", "ANSWERED_BASE", "ANSWERED_USER"):
        opening = 1
    else:
        opening = 0

    # Frame rotation (anti-repetition!)
    frame = (last_frame + 1) % 4

    # Memory weave (subtle, never spammy!)
    mem = 0
    if style != "concise" and verdict in ("SMALLTALK", "ANSWERED_BASE", "ANSWERED_USER") and (turn % 4 == 1):
        if pf.get("name"):
            mem = 1
        elif pf.get("origin"):
            mem = 2
        elif pf.get("role"):
            mem = 3
        elif pf.get("interest"):
            mem = 4

    # Closing
    if verdict in ("KB_MISS", "ASK_CORRECTION_VALUE"):
        closing = 1
    elif verdict == "CONFIRM_ASK":
        closing = 2
    elif style == "concise":
        closing = 0
    elif verdict in ("LEARNED_GAP", "LEARNED_FACT", "CORRECTED_CARD", "LEARNED_ALIAS"):
        closing = 3
    elif style == "warm" and verdict == "SMALLTALK":
        closing = 4
    else:
        closing = 0

    return opening, frame, mem, closing


class ChatNlgMLP:
    """Tiny 4-head discourse planner: 112 -> 64 (ReLU) -> (6, 4, 5, 5)."""

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((NLG_DIM, 64)) * math.sqrt(2.0 / NLG_DIM)).astype(np.float32)
        self.b1 = np.zeros(64, dtype=np.float32)
        self.Wo = (rng.standard_normal((64, len(NLG_OPENINGS))) * math.sqrt(2.0 / 64)).astype(np.float32)
        self.bo = np.zeros(len(NLG_OPENINGS), dtype=np.float32)
        self.Wf = (rng.standard_normal((64, len(NLG_FRAMES))) * math.sqrt(2.0 / 64)).astype(np.float32)
        self.bf = np.zeros(len(NLG_FRAMES), dtype=np.float32)
        self.Wm = (rng.standard_normal((64, len(NLG_MEMORY_WEAVES))) * math.sqrt(2.0 / 64)).astype(np.float32)
        self.bm = np.zeros(len(NLG_MEMORY_WEAVES), dtype=np.float32)
        self.Wc = (rng.standard_normal((64, len(NLG_CLOSINGS))) * math.sqrt(2.0 / 64)).astype(np.float32)
        self.bc = np.zeros(len(NLG_CLOSINGS), dtype=np.float32)

    def forward(self, X: np.ndarray):
        h = np.maximum(0.0, X @ self.W1 + self.b1)
        return h, h @ self.Wo + self.bo, h @ self.Wf + self.bf, h @ self.Wm + self.bm, h @ self.Wc + self.bc


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)


def export_nlg_onnx(model: ChatNlgMLP, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    inits = [
        numpy_helper.from_array(model.W1.astype(np.float32), "W1"),
        numpy_helper.from_array(model.b1.astype(np.float32), "b1"),
        numpy_helper.from_array(model.Wo.astype(np.float32), "Wo"),
        numpy_helper.from_array(model.bo.astype(np.float32), "bo"),
        numpy_helper.from_array(model.Wf.astype(np.float32), "Wf"),
        numpy_helper.from_array(model.bf.astype(np.float32), "bf"),
        numpy_helper.from_array(model.Wm.astype(np.float32), "Wm"),
        numpy_helper.from_array(model.bm.astype(np.float32), "bm"),
        numpy_helper.from_array(model.Wc.astype(np.float32), "Wc"),
        numpy_helper.from_array(model.bc.astype(np.float32), "bc"),
    ]
    nodes = [
        helper.make_node("MatMul", ["features", "W1"], ["h_p"]),
        helper.make_node("Add", ["h_p", "b1"], ["h_a"]),
        helper.make_node("Relu", ["h_a"], ["h"]),
        helper.make_node("MatMul", ["h", "Wo"], ["o_p"]),
        helper.make_node("Add", ["o_p", "bo"], ["opening_logits"]),
        helper.make_node("MatMul", ["h", "Wf"], ["f_p"]),
        helper.make_node("Add", ["f_p", "bf"], ["frame_logits"]),
        helper.make_node("MatMul", ["h", "Wm"], ["m_p"]),
        helper.make_node("Add", ["m_p", "bm"], ["memory_logits"]),
        helper.make_node("MatMul", ["h", "Wc"], ["c_p"]),
        helper.make_node("Add", ["c_p", "bc"], ["closing_logits"]),
    ]
    inp = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, NLG_DIM])
    outs = [
        helper.make_tensor_value_info("opening_logits", TensorProto.FLOAT, [None, len(NLG_OPENINGS)]),
        helper.make_tensor_value_info("frame_logits", TensorProto.FLOAT, [None, len(NLG_FRAMES)]),
        helper.make_tensor_value_info("memory_logits", TensorProto.FLOAT, [None, len(NLG_MEMORY_WEAVES)]),
        helper.make_tensor_value_info("closing_logits", TensorProto.FLOAT, [None, len(NLG_CLOSINGS)]),
    ]
    graph = helper.make_graph(nodes, "chat_nlg", [inp], outs, inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, path)


def verify_composed_reply(core_text: str, composed_text: str) -> bool:
    """Guarantee every number present in the grounded core survives verbatim."""
    c_nums = set(_NUM_RE.findall(core_text or ""))
    out_nums = set(_NUM_RE.findall(composed_text or ""))
    return c_nums.issubset(out_nums)


def compose_reply(
    core_text: str,
    plan: Dict[str, str],
    meta: Dict[str, Any],
    user_profile: Dict[str, Any] | None = None,
) -> str:
    """Assemble final natural Polish reply honoring style_pref & anti-repetition."""
    base = str(core_text or "").strip()
    if not base:
        return base
    style = str(meta.get("style_pref", "balanced"))
    verdict = str(meta.get("verdict", "SMALLTALK"))
    pf = user_profile or {}
    opening = plan.get("opening", "NONE")
    mem = plan.get("memory", "NONE")
    closing = plan.get("closing", "NONE")
    frame_idx = NLG_FRAMES.index(plan.get("frame", "FRAME_0")) if plan.get("frame") in NLG_FRAMES else 0

    parts: List[str] = []

    if style == "concise":
        parts.append(base)
    else:
        if opening == "REPEAT_ACK":
            reps = ["Jak wspominałem wcześniej: ", "Przypomnę krótko: ", "Tak jak pisałem przed chwilą: ", "Raz jeszcze: "]
            parts.append(reps[frame_idx] + base)
        elif opening == "WARM_OPEN" and verdict not in ("KB_MISS", "POISON_BLOCKED"):
            w = ["Jasne! ", "Chętnie! ", "Proszę bardzo: ", "Już mówię: "]
            parts.append(w[frame_idx] + base)
        elif opening == "FORMAL_OPEN" and verdict not in ("POISON_BLOCKED", "AXIOM_PROTECTED"):
            parts.append("Uprzejmie informuję: " + base)
        elif opening == "LEARN_OPEN":
            parts.append(base)
        elif opening == "CAUTIOUS_OPEN":
            parts.append(base)
        else:
            parts.append(base)

        if mem == "WEAVE_NAME" and pf.get("name") and pf["name"].lower() not in base.lower():
            parts.append(f" ({pf['name']}, gdybyś chciał rozwinąć ten temat, daj znać.)")
        elif mem == "WEAVE_ORIGIN" and pf.get("origin") and verdict == "SMALLTALK":
            parts.append(f" Pozdrowienia w stronę {pf['origin']}!")
        elif mem == "WEAVE_ROLE" and pf.get("role") and verdict == "SMALLTALK":
            parts.append(f" Powodzenia w pracy ({pf['role']})!")
        elif mem == "WEAVE_INTEREST" and pf.get("interest") and verdict == "SMALLTALK":
            parts.append(f" Pamiętam też, że interesujesz się {pf['interest']}.")

        if closing == "OFFER_NEXT" and verdict in ("LEARNED_GAP", "LEARNED_FACT", "CORRECTED_CARD", "LEARNED_ALIAS"):
            offs = [" Możesz od razu zapytać mnie o to swoimi słowami.", " Od teraz będę używać tej wiedzy w kolejnych turach.", " Jeśli chcesz coś jeszcze doprecyzować, po prostu napisz.", " W razie pomyłki kliknij **Cofnij** w powiadomieniu."]
            parts.append(offs[frame_idx])
        elif closing == "WARM_CLOSE" and verdict == "SMALLTALK":
            parts.append(" O czym chcesz teraz porozmawiać?")

    if style == "detailed" and verdict in ("ANSWERED_BASE", "ANSWERED_USER"):
        parts.append(" *(Tryb szczegółowy: jeśli to za mało lub chcesz sprostować fakt, napisz od razu w kolejnej wiadomości — nauczę się automatycznie.)*")

    composed = "".join(parts).strip()
    if not verify_composed_reply(base, composed):
        return base
    return composed


def train_nlg(epochs: int = 38, seed: int = 42, save: bool = True) -> Dict[str, Any]:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    def _gen_samples(n: int):
        X, yo, yf, ym, yc = [], [], [], [], []
        for _ in range(n):
            v = rng.choice(NLG_VERDICTS)
            st_p = rng.choice(STYLE_PREFS)
            pf = {
                "name": "Marek" if rng.random() < 0.6 else None,
                "origin": "Krakowa" if rng.random() < 0.4 else None,
                "role": "fizykiem" if rng.random() < 0.35 else None,
                "interest": "szachami" if rng.random() < 0.3 else None,
            }
            prev_st = {
                "style_pref": st_p,
                "user_profile": pf,
                "last_nlg_frame": rng.randint(0, 3),
                "turn": rng.randint(0, 20),
                "prev_bot_act": rng.choice(BOT_ACTS),
                "learned_aliases": [{"alias": "a", "target": "b"}] * rng.randint(0, 3),
                "pending_gap": {"question": "x"} if rng.random() < 0.2 else None,
            }
            meta = {
                "verdict": v,
                "style_pref": st_p,
                "user_profile": pf,
                "repeat_same": rng.random() < 0.25,
                "just_learned": ["name"] if v == "PROFILE_UPDATED" else [],
            }
            X.append(extract_nlg_features(meta, prev_st))
            o, f, m, c = _oracle_plan(meta, prev_st)
            yo.append(o); yf.append(f); ym.append(m); yc.append(c)
        return (
            np.stack(X, axis=0).astype(np.float32),
            np.array(yo, dtype=np.int64),
            np.array(yf, dtype=np.int64),
            np.array(ym, dtype=np.int64),
            np.array(yc, dtype=np.int64),
        )

    Xtr, yo, yf, ym, yc = _gen_samples(1600)
    Xte, yo_t, yf_t, ym_t, yc_t = _gen_samples(350)

    model = ChatNlgMLP(seed=seed)
    N = Xtr.shape[0]
    bs = 64
    for ep in range(epochs):
        perm = np_rng.permutation(N)
        lr = np.float32(0.06 * (0.96 ** ep))
        for st in range(0, N, bs):
            idx = perm[st:st + bs]
            Xb = Xtr[idx]
            h, lo, lf, lm, lc = model.forward(Xb)
            n_b = float(len(idx))

            def _grad(lg, yb):
                p = _softmax(lg)
                p[np.arange(len(idx)), yb] -= 1.0
                return p / n_b

            go = _grad(lo, yo[idx])
            gf = _grad(lf, yf[idx])
            gm = _grad(lm, ym[idx])
            gc = _grad(lc, yc[idx])

            model.Wo -= lr * (h.T @ go + np.float32(1e-4) * model.Wo); model.bo -= lr * np.sum(go, axis=0)
            model.Wf -= lr * (h.T @ gf + np.float32(1e-4) * model.Wf); model.bf -= lr * np.sum(gf, axis=0)
            model.Wm -= lr * (h.T @ gm + np.float32(1e-4) * model.Wm); model.bm -= lr * np.sum(gm, axis=0)
            model.Wc -= lr * (h.T @ gc + np.float32(1e-4) * model.Wc); model.bc -= lr * np.sum(gc, axis=0)

            dh = go @ model.Wo.T + gf @ model.Wf.T + gm @ model.Wm.T + gc @ model.Wc.T
            dh[h <= 0.0] = 0.0
            model.W1 -= lr * (Xb.T @ dh + np.float32(1e-4) * model.W1)
            model.b1 -= lr * np.sum(dh, axis=0)

    _, lo, lf, lm, lc = model.forward(Xte)
    metrics = {
        "opening_acc": round(float(np.mean(np.argmax(lo, axis=1) == yo_t)), 4),
        "frame_acc": round(float(np.mean(np.argmax(lf, axis=1) == yf_t)), 4),
        "memory_acc": round(float(np.mean(np.argmax(lm, axis=1) == ym_t)), 4),
        "closing_acc": round(float(np.mean(np.argmax(lc, axis=1) == yc_t)), 4),
    }

    if save:
        export_nlg_onnx(model, os.path.join(MODELS_DIR, "chat_nlg.onnx"))
        sess = ort.InferenceSession(os.path.join(MODELS_DIR, "chat_nlg.onnx"), providers=["CPUExecutionProvider"])
        cases = [
            ({"verdict": "ANSWERED_BASE", "style_pref": "balanced", "repeat_same": False}, {"turn": 1, "last_nlg_frame": 0, "user_profile": {"name": "Grzegorz"}}),
            ({"verdict": "ANSWERED_USER", "style_pref": "concise", "repeat_same": True}, {"turn": 4, "last_nlg_frame": 2}),
            ({"verdict": "LEARNED_GAP", "style_pref": "warm"}, {"turn": 3, "last_nlg_frame": 1, "prev_bot_act": "BOT_ASKED_GAP"}),
            ({"verdict": "KB_MISS", "style_pref": "formal"}, {"turn": 5, "last_nlg_frame": 3}),
            ({"verdict": "POISON_BLOCKED", "style_pref": "balanced"}, {"turn": 2, "last_nlg_frame": 0}),
        ]
        vecs = []
        for meta, pst in cases:
            fv = extract_nlg_features(meta, pst)
            o, f, m, c = sess.run(["opening_logits", "frame_logits", "memory_logits", "closing_logits"], {"features": fv[None, :]})
            vecs.append({
                "meta": meta,
                "prev_state": pst,
                "features": [float(x) for x in fv],
                "opening_logits": [float(x) for x in o[0]],
                "frame_logits": [float(x) for x in f[0]],
                "memory_logits": [float(x) for x in m[0]],
                "closing_logits": [float(x) for x in c[0]],
            })
        with open(os.path.join(RESULTS_DIR, "nlg_parity_vectors.json"), "w", encoding="utf-8") as f:
            json.dump({"dim": NLG_DIM, "vectors": vecs}, f, ensure_ascii=False)

    return {"metrics": metrics, "model": model}


if __name__ == "__main__":
    res = train_nlg()
    print("Iskra-Voice trained:", res["metrics"])
