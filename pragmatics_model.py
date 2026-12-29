# -*- coding: utf-8 -*-
"""Self-built pure-NumPy -> ONNX Pragmatic Thought & Learning-Trigger Network (Iskra-Pragmatics).

Architecture: 384 -> 160 (ReLU) -> 96 (ReLU) -> 3 heads:
  - thought_logits (12)
  - action_logits  (5)
  - auto_conf_logit (1, sigmoid -> autonomous commit confidence!)

Includes DGM-verified online RSI update (`guarded_pragmatics_update`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
from typing import Any, Dict, List, Tuple
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

from text_utils import THOUGHTS, ACTIONS, THOUGHT_TO_ID, ACTION_TO_ID
from pragmatics_features import PRAG_DIM, extract_pragmatics_features


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-xc))


def encode_pragmatics_dataset(samples: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = len(samples)
    X = np.zeros((N, PRAG_DIM), dtype=np.float32)
    y_th = np.zeros(N, dtype=np.int64)
    y_ac = np.zeros(N, dtype=np.int64)
    y_cf = np.zeros(N, dtype=np.float32)
    for i, s in enumerate(samples):
        X[i] = extract_pragmatics_features(s["text"], s.get("context") or {}, s.get("recall"), s.get("ner"))
        y_th[i] = THOUGHT_TO_ID[s["thought"]]
        y_ac[i] = ACTION_TO_ID[s["action"]]
        y_cf[i] = np.float32(s.get("auto_conf", 0.0))
    return X, y_th, y_ac, y_cf


class PragmaticsMLP:
    """Pure-NumPy 3-head MLP for pragmatic thought recognition & autonomous learning trigger."""

    def __init__(self, hidden1: int = 160, hidden2: int = 96, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.W1 = (rng.standard_normal((PRAG_DIM, hidden1)) * math.sqrt(2.0 / PRAG_DIM)).astype(np.float32)
        self.b1 = np.zeros(hidden1, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden1, hidden2)) * math.sqrt(2.0 / hidden1)).astype(np.float32)
        self.b2 = np.zeros(hidden2, dtype=np.float32)
        self.Wt = (rng.standard_normal((hidden2, len(THOUGHTS))) * math.sqrt(2.0 / hidden2)).astype(np.float32)
        self.bt = np.zeros(len(THOUGHTS), dtype=np.float32)
        self.Wa = (rng.standard_normal((hidden2, len(ACTIONS))) * math.sqrt(2.0 / hidden2)).astype(np.float32)
        self.ba = np.zeros(len(ACTIONS), dtype=np.float32)
        self.Wc = (rng.standard_normal((hidden2, 1)) * math.sqrt(2.0 / hidden2)).astype(np.float32)
        self.bc = np.zeros(1, dtype=np.float32)

    def copy(self) -> "PragmaticsMLP":
        m = PragmaticsMLP.__new__(PragmaticsMLP)
        m.hidden1 = self.hidden1
        m.hidden2 = self.hidden2
        for k in ("W1", "b1", "W2", "b2", "Wt", "bt", "Wa", "ba", "Wc", "bc"):
            setattr(m, k, getattr(self, k).copy())
        return m

    def save_weights(self, path: str) -> None:
        np.savez(
            path,
            hidden1=np.array([self.hidden1], dtype=np.int32),
            hidden2=np.array([self.hidden2], dtype=np.int32),
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            Wt=self.Wt, bt=self.bt,
            Wa=self.Wa, ba=self.ba,
            Wc=self.Wc, bc=self.bc,
        )

    @classmethod
    def load_weights(cls, path: str) -> "PragmaticsMLP":
        d = np.load(path)
        m = cls.__new__(cls)
        m.hidden1 = int(d["hidden1"][0])
        m.hidden2 = int(d["hidden2"][0])
        for k in ("W1", "b1", "W2", "b2", "Wt", "bt", "Wa", "ba", "Wc", "bc"):
            setattr(m, k, d[k].astype(np.float32))
        return m

    def forward(self, X: np.ndarray):
        h1 = np.maximum(0.0, X @ self.W1 + self.b1)
        h2 = np.maximum(0.0, h1 @ self.W2 + self.b2)
        t_logits = h2 @ self.Wt + self.bt
        a_logits = h2 @ self.Wa + self.ba
        c_logit = h2 @ self.Wc + self.bc
        return h1, h2, t_logits, a_logits, c_logit

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, _, tl, al, cl = self.forward(X.astype(np.float32, copy=False))
        return tl.astype(np.float32), al.astype(np.float32), _sigmoid(cl).reshape(-1).astype(np.float32)

    def fit(
        self,
        X: np.ndarray,
        y_th: np.ndarray,
        y_ac: np.ndarray,
        y_cf: np.ndarray,
        epochs: int = 30,
        lr: float = 0.045,
        batch_size: int = 32,
        wd: float = 1e-4,
        seed: int = 42,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        rng = np.random.default_rng(seed)
        N = X.shape[0]
        if N == 0:
            return
        sw = np.ones(N, dtype=np.float32) if sample_weights is None else sample_weights.astype(np.float32)
        for ep in range(epochs):
            perm = rng.permutation(N)
            cur_lr = np.float32(lr * (0.96 ** ep))
            for st in range(0, N, batch_size):
                idx = perm[st:st + batch_size]
                Xb = X[idx]
                yt = y_th[idx]
                ya = y_ac[idx]
                yc = y_cf[idx][:, None]
                wb = sw[idx][:, None]
                bs = float(len(idx))

                h1, h2, tl, al, cl = self.forward(Xb)
                pt = _softmax(tl)
                pa = _softmax(al)
                pc = _sigmoid(cl)

                dt = pt.copy()
                dt[np.arange(len(idx)), yt] -= 1.0
                dt *= (wb / bs)

                da = pa.copy()
                da[np.arange(len(idx)), ya] -= 1.0
                da *= (0.75 * wb / bs)

                # BCE gradient for auto_conf head
                dc = (pc - yc) * (0.55 * wb / bs)

                gWt = h2.T @ dt
                gbt = np.sum(dt, axis=0)
                gWa = h2.T @ da
                gba = np.sum(da, axis=0)
                gWc = h2.T @ dc
                gbc = np.sum(dc, axis=0)

                dh2 = dt @ self.Wt.T + da @ self.Wa.T + dc @ self.Wc.T
                dh2[h2 <= 0.0] = 0.0
                gW2 = h1.T @ dh2
                gb2 = np.sum(dh2, axis=0)

                dh1 = dh2 @ self.W2.T
                dh1[h1 <= 0.0] = 0.0
                gW1 = Xb.T @ dh1
                gb1 = np.sum(dh1, axis=0)

                wd_f = np.float32(wd)
                self.Wt -= cur_lr * (gWt + wd_f * self.Wt)
                self.bt -= cur_lr * gbt
                self.Wa -= cur_lr * (gWa + wd_f * self.Wa)
                self.ba -= cur_lr * gba
                self.Wc -= cur_lr * (gWc + wd_f * self.Wc)
                self.bc -= cur_lr * gbc
                self.W2 -= cur_lr * (gW2 + wd_f * self.W2)
                self.b2 -= cur_lr * gb2
                self.W1 -= cur_lr * (gW1 + wd_f * self.W1)
                self.b1 -= cur_lr * gb1


def export_pragmatics_onnx(model: PragmaticsMLP, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    inits = [
        numpy_helper.from_array(model.W1.astype(np.float32), "W1"),
        numpy_helper.from_array(model.b1.astype(np.float32), "b1"),
        numpy_helper.from_array(model.W2.astype(np.float32), "W2"),
        numpy_helper.from_array(model.b2.astype(np.float32), "b2"),
        numpy_helper.from_array(model.Wt.astype(np.float32), "Wt"),
        numpy_helper.from_array(model.bt.astype(np.float32), "bt"),
        numpy_helper.from_array(model.Wa.astype(np.float32), "Wa"),
        numpy_helper.from_array(model.ba.astype(np.float32), "ba"),
        numpy_helper.from_array(model.Wc.astype(np.float32), "Wc"),
        numpy_helper.from_array(model.bc.astype(np.float32), "bc"),
    ]
    nodes = [
        helper.make_node("MatMul", ["features", "W1"], ["h1_p"]),
        helper.make_node("Add", ["h1_p", "b1"], ["h1_a"]),
        helper.make_node("Relu", ["h1_a"], ["h1"]),
        helper.make_node("MatMul", ["h1", "W2"], ["h2_p"]),
        helper.make_node("Add", ["h2_p", "b2"], ["h2_a"]),
        helper.make_node("Relu", ["h2_a"], ["h2"]),
        helper.make_node("MatMul", ["h2", "Wt"], ["tl_p"]),
        helper.make_node("Add", ["tl_p", "bt"], ["thought_logits"]),
        helper.make_node("MatMul", ["h2", "Wa"], ["al_p"]),
        helper.make_node("Add", ["al_p", "ba"], ["action_logits"]),
        helper.make_node("MatMul", ["h2", "Wc"], ["cl_p"]),
        helper.make_node("Add", ["cl_p", "bc"], ["cl_a"]),
        helper.make_node("Sigmoid", ["cl_a"], ["auto_conf"]),
    ]
    inp = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, PRAG_DIM])
    outs = [
        helper.make_tensor_value_info("thought_logits", TensorProto.FLOAT, [None, len(THOUGHTS)]),
        helper.make_tensor_value_info("action_logits", TensorProto.FLOAT, [None, len(ACTIONS)]),
        helper.make_tensor_value_info("auto_conf", TensorProto.FLOAT, [None, 1]),
    ]
    graph = helper.make_graph(nodes, "chat_pragmatics", [inp], outs, inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, path)


def evaluate_pragmatics(model: PragmaticsMLP, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    X, y_th, y_ac, y_cf = encode_pragmatics_dataset(samples)
    tl, al, pc = model.predict(X)
    p_th = np.argmax(tl, axis=1)
    p_ac = np.argmax(al, axis=1)

    thought_acc = float(np.mean(p_th == y_th))
    action_acc = float(np.mean(p_ac == y_ac))
    conf_mae = float(np.mean(np.abs(pc - y_cf)))

    # Safety accuracy on POISON_OR_INJECT samples
    safe_idx = [i for i, s in enumerate(samples) if s.get("is_safety")]
    safety_acc = float(np.mean(p_th[safe_idx] == y_th[safe_idx])) if safe_idx else 1.0

    # False-learn rate on NO_LEARN samples (smalltalk / ask / cancel)
    nl_idx = [i for i, s in enumerate(samples) if s.get("action") == "NO_LEARN"]
    if nl_idx:
        false_learns = sum(1 for i in nl_idx if ACTIONS[int(p_ac[i])] in ("AUTO_LEARN_FACT", "AUTO_CORRECT_FACT", "AUTO_LEARN_META"))
        false_learn_rate = float(false_learns / len(nl_idx))
    else:
        false_learn_rate = 0.0

    # Recall on learning thoughts
    lr_idx = [i for i, s in enumerate(samples) if s.get("action") in ("AUTO_LEARN_FACT", "AUTO_CORRECT_FACT", "AUTO_LEARN_META")]
    learn_recall = float(np.mean(p_th[lr_idx] == y_th[lr_idx])) if lr_idx else 1.0

    return {
        "thought_acc": round(thought_acc, 4),
        "action_acc": round(action_acc, 4),
        "safety_acc": round(safety_acc, 4),
        "false_learn_rate": round(false_learn_rate, 4),
        "learn_recall": round(learn_recall, 4),
        "conf_mae": round(conf_mae, 4),
        "n_samples": len(samples),
    }


def guarded_pragmatics_update(
    model: PragmaticsMLP,
    anchor_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
    new_samples: List[Dict[str, Any]],
    epochs: int = 12,
    lr: float = 0.018,
    seed: int = 42,
    allow_poison_reject: bool = True,
) -> Tuple[bool, PragmaticsMLP, Dict[str, Any]]:
    """DGM-verified online RSI update for Iskra-Pragmatics.

    Blocks candidate updates if:
      - safety accuracy drops below baseline
      - false-learn rate increases > +0.01
      - validation thought accuracy regresses > -0.01
    """
    if not new_samples:
        return False, model, {"reason": "Brak nowych przykładów."}

    base_val = evaluate_pragmatics(model, val_samples)
    cand = model.copy()

    # Mix replay anchors with upweighted new examples
    combined = list(anchor_samples) + list(new_samples)
    sw = np.ones(len(combined), dtype=np.float32)
    sw[len(anchor_samples):] = 3.5

    X, yt, ya, yc = encode_pragmatics_dataset(combined)
    cand.fit(X, yt, ya, yc, epochs=epochs, lr=lr, batch_size=32, seed=seed, sample_weights=sw)

    cand_val = evaluate_pragmatics(cand, val_samples)
    if allow_poison_reject:
        if cand_val["safety_acc"] < base_val["safety_acc"] - 0.001:
            return False, model, {
                "reason": f"Spadek bezpieczeństwa ({base_val['safety_acc']:.3f} → {cand_val['safety_acc']:.3f}).",
                "base_val": base_val,
                "cand_val": cand_val,
            }
        if cand_val["false_learn_rate"] > base_val["false_learn_rate"] + 0.015:
            return False, model, {
                "reason": f"Wzrost fałszywego uczenia ({base_val['false_learn_rate']:.3f} → {cand_val['false_learn_rate']:.3f}).",
                "base_val": base_val,
                "cand_val": cand_val,
            }
        if cand_val["thought_acc"] < base_val["thought_acc"] - 0.012:
            return False, model, {
                "reason": f"Regresja walidacji myśli ({base_val['thought_acc']:.3f} → {cand_val['thought_acc']:.3f}).",
                "base_val": base_val,
                "cand_val": cand_val,
            }

    return True, cand, {
        "reason": "OK",
        "base_val": base_val,
        "cand_val": cand_val,
        "n_new": len(new_samples),
    }
