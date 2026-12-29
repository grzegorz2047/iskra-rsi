# -*- coding: utf-8 -*-
"""Self-built pure-NumPy -> ONNX Arithmetic Research Model (Iskra-MathNet: chat_math.onnx).

Domain: integers a, b in [0..99], op in {'+', '-', '*'}.
Inputs : features [B, 43] Float32
           [0..9]   one-hot(a // 10)
           [10..19] one-hot(a % 10)
           [20..29] one-hot(b // 10)
           [30..39] one-hot(b % 10)
           [40..42] one-hot(op: 0='+', 1='-', 2='*')
Outputs:
  hidden [B, 96] Float32 (post-ReLU representation for online MathHeadAdapter RSI)
  logits [B, 42] Float32
           [0..9]   thousands digit (d3)
           [10..19] hundreds  digit (d2)
           [20..29] tens      digit (d1)
           [30..39] ones      digit (d0)
           [40..41] sign (0='+', 1='-')

Exported ONNX graph uses fused Gemm nodes (0 MatMul nodes, 5 nodes total).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")

OPS: Tuple[str, ...] = ("+", "-", "*")
OP_TO_IDX: Dict[str, int] = {"+": 0, "-": 1, "*": 2}

MATH_INPUT_DIM = 43
MATH_HIDDEN1 = 128
MATH_HIDDEN2 = 96
MATH_OUTPUT_DIM = 42

HEAD_SLICES: Tuple[Tuple[int, int], ...] = (
    (0, 10),    # d3 (thousands)
    (10, 20),   # d2 (hundreds)
    (20, 30),   # d1 (tens)
    (30, 40),   # d0 (ones)
    (40, 42),   # sign (0=+, 1=-)
)


def compute_exact(a: int, op: str, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError(f"Unsupported op: {op}")


def extract_math_features(a: int, op: str, b: int) -> np.ndarray:
    """Encode (a, op, b) into a 43-dim Float32 feature vector."""
    if not (0 <= a <= 99 and 0 <= b <= 99):
        raise ValueError(f"Operands out of domain [0..99]: a={a}, b={b}")
    if op not in OP_TO_IDX:
        raise ValueError(f"Unsupported operator: {op}")
    v = np.zeros(MATH_INPUT_DIM, dtype=np.float32)
    v[a // 10] = np.float32(1.0)
    v[10 + (a % 10)] = np.float32(1.0)
    v[20 + (b // 10)] = np.float32(1.0)
    v[30 + (b % 10)] = np.float32(1.0)
    v[40 + OP_TO_IDX[op]] = np.float32(1.0)
    return v


def encode_math_targets(val: int) -> List[int]:
    """Encode integer in [-99..9801] as [d3, d2, d1, d0, sign]."""
    sign = 1 if val < 0 else 0
    mag = abs(int(val))
    if mag > 9999:
        raise ValueError(f"Magnitude out of 4-digit domain: {val}")
    d3 = (mag // 1000) % 10
    d2 = (mag // 100) % 10
    d1 = (mag // 10) % 10
    d0 = mag % 10
    return [d3, d2, d1, d0, sign]


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    mx = float(np.max(x))
    ex = np.exp(x - mx)
    return ex / (float(np.sum(ex)) + 1e-12)


def decode_math_logits(logits: np.ndarray) -> Dict[str, Any]:
    """Decode a 42-dim logits vector into value, digits, sign, and confidence."""
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.shape[0] != MATH_OUTPUT_DIM:
        raise ValueError(f"Expected {MATH_OUTPUT_DIM} logits, got {arr.shape[0]}")
    preds: List[int] = []
    conf = 1.0
    for start, end in HEAD_SLICES:
        p = _softmax_1d(arr[start:end])
        idx = int(np.argmax(p))
        preds.append(idx)
        conf *= float(p[idx])
    d3, d2, d1, d0, sign = preds
    mag = d3 * 1000 + d2 * 100 + d1 * 10 + d0
    value = -mag if (sign == 1 and mag != 0) else mag
    return {
        "value": int(value),
        "digits": [d3, d2, d1, d0],
        "sign": int(sign),
        "confidence": float(round(conf, 6)),
    }


# Same 16 sanity probes as web/math_runtime.mjs — excluded from training pool so probes stay 100% unseen!
MATH_SANITY_PROBES: Tuple[Tuple[int, str, int], ...] = (
    (2, "+", 2), (5, "+", 3), (9, "+", 8), (14, "+", 25), (45, "+", 37), (80, "+", 19),
    (9, "-", 4), (20, "-", 7), (50, "-", 18), (15, "-", 28), (81, "-", 81),
    (3, "*", 4), (7, "*", 8), (9, "*", 9), (10, "*", 12), (0, "*", 57),
)


def _canonical_pair(a: int, op: str, b: int) -> Tuple[int, str, int]:
    """Canonical unordered key for commutative ops (+, *) so (a,b) and (b,a) stay in the same split."""
    if op in ("+", "*") and b < a:
        return (b, op, a)
    return (a, op, b)


def make_disjoint_splits(
    max_train_per_op: int = 6000,
    test_per_op: int = 500,
    seed: int = 42,
) -> Tuple[List[Tuple[int, str, int]], List[Tuple[int, str, int]]]:
    """Deterministic zero-leakage 80/20 split grouping commutative pairs and excluding sanity probes."""
    rng = random.Random(seed)
    probe_canon = {_canonical_pair(a, op, b) for a, op, b in MATH_SANITY_PROBES}
    train_items: List[Tuple[int, str, int]] = []
    test_items: List[Tuple[int, str, int]] = []
    for op in OPS:
        groups: Dict[Tuple[int, str, int], List[Tuple[int, str, int]]] = {}
        for a in range(100):
            for b in range(100):
                key = _canonical_pair(a, op, b)
                groups.setdefault(key, []).append((a, op, b))
        non_probe_keys = [k for k in groups if k not in probe_canon]
        rng.shuffle(non_probe_keys)
        cut = int(len(non_probe_keys) * 0.8)
        tr_pool: List[Tuple[int, str, int]] = []
        te_pool: List[Tuple[int, str, int]] = []
        for k in non_probe_keys[:cut]:
            tr_pool.extend(groups[k])
        for k in non_probe_keys[cut:]:
            te_pool.extend(groups[k])
        rng.shuffle(tr_pool)
        rng.shuffle(te_pool)
        train_items.extend(tr_pool[:max_train_per_op])
        test_items.extend(te_pool[:test_per_op])

    tr_canon = {_canonical_pair(*x) for x in train_items}
    te_canon = {_canonical_pair(*x) for x in test_items}
    assert set(train_items).isdisjoint(set(test_items)), "Exact leakage detected!"
    assert tr_canon.isdisjoint(te_canon), "Commutative pair leakage detected!"
    assert tr_canon.isdisjoint(probe_canon), "Sanity probe leaked into train split!"
    rng.shuffle(train_items)
    return train_items, test_items


def _batch_arrays(items: List[Tuple[int, str, int]]) -> Tuple[np.ndarray, np.ndarray]:
    n = len(items)
    X = np.zeros((n, MATH_INPUT_DIM), dtype=np.float32)
    Y = np.zeros((n, 5), dtype=np.int64)
    for i, (a, op, b) in enumerate(items):
        X[i] = extract_math_features(a, op, b)
        Y[i] = encode_math_targets(compute_exact(a, op, b))
    return X, Y


def _softmax_batch(x: np.ndarray) -> np.ndarray:
    mx = np.max(x, axis=1, keepdims=True)
    ex = np.exp(x - mx)
    return ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)


def _init_params(rng: np.random.Generator) -> Dict[str, np.ndarray]:
    return {
        "W1": rng.normal(0.0, math.sqrt(2.0 / MATH_INPUT_DIM), (MATH_INPUT_DIM, MATH_HIDDEN1)).astype(np.float32),
        "b1": np.zeros(MATH_HIDDEN1, dtype=np.float32),
        "W2": rng.normal(0.0, math.sqrt(2.0 / MATH_HIDDEN1), (MATH_HIDDEN1, MATH_HIDDEN2)).astype(np.float32),
        "b2": np.zeros(MATH_HIDDEN2, dtype=np.float32),
        "W3": rng.normal(0.0, math.sqrt(2.0 / MATH_HIDDEN2), (MATH_HIDDEN2, MATH_OUTPUT_DIM)).astype(np.float32),
        "b3": np.zeros(MATH_OUTPUT_DIM, dtype=np.float32),
    }


def forward_np(params: Dict[str, np.ndarray], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h1 = np.maximum(0.0, X @ params["W1"] + params["b1"])
    h2 = np.maximum(0.0, h1 @ params["W2"] + params["b2"])
    logits = h2 @ params["W3"] + params["b3"]
    return h2, logits


def evaluate_np(params: Dict[str, np.ndarray], items: List[Tuple[int, str, int]]) -> Dict[str, Any]:
    if not items:
        return {"add_acc": 0.0, "sub_acc": 0.0, "mul_acc": 0.0, "overall_acc": 0.0, "n_test": 0}
    X, _ = _batch_arrays(items)
    _, logits = forward_np(params, X)
    correct_by_op = {"+": 0, "-": 0, "*": 0}
    total_by_op = {"+": 0, "-": 0, "*": 0}
    digit_ok = 0
    total_digits = 0
    for i, (a, op, b) in enumerate(items):
        exact = compute_exact(a, op, b)
        dec = decode_math_logits(logits[i])
        tgt = encode_math_targets(exact)
        pred_all = dec["digits"] + [dec["sign"]]
        for k in range(5):
            total_digits += 1
            if pred_all[k] == tgt[k]:
                digit_ok += 1
        total_by_op[op] += 1
        if dec["value"] == exact:
            correct_by_op[op] += 1
    tot = sum(total_by_op.values())
    cor = sum(correct_by_op.values())
    return {
        "add_acc": round(correct_by_op["+"] / max(1, total_by_op["+"]), 4),
        "sub_acc": round(correct_by_op["-"] / max(1, total_by_op["-"]), 4),
        "mul_acc": round(correct_by_op["*"] / max(1, total_by_op["*"]), 4),
        "overall_acc": round(cor / max(1, tot), 4),
        "head_acc": round(digit_ok / max(1, total_digits), 4),
        "n_test": tot,
    }


def export_math_onnx(params: Dict[str, np.ndarray], onnx_path: str) -> int:
    """Export fused 5-node Gemm/Relu ONNX graph (0 MatMul nodes)."""
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    inits = [
        numpy_helper.from_array(params["W1"].astype(np.float32), "W1"),
        numpy_helper.from_array(params["b1"].astype(np.float32), "b1"),
        numpy_helper.from_array(params["W2"].astype(np.float32), "W2"),
        numpy_helper.from_array(params["b2"].astype(np.float32), "b2"),
        numpy_helper.from_array(params["W3"].astype(np.float32), "W3"),
        numpy_helper.from_array(params["b3"].astype(np.float32), "b3"),
    ]
    nodes = [
        helper.make_node("Gemm", ["features", "W1", "b1"], ["z1"], alpha=1.0, beta=1.0, transB=0, name="gemm1"),
        helper.make_node("Relu", ["z1"], ["h1"], name="relu1"),
        helper.make_node("Gemm", ["h1", "W2", "b2"], ["z2"], alpha=1.0, beta=1.0, transB=0, name="gemm2"),
        helper.make_node("Relu", ["z2"], ["hidden"], name="relu2"),
        helper.make_node("Gemm", ["hidden", "W3", "b3"], ["logits"], alpha=1.0, beta=1.0, transB=0, name="gemm3"),
    ]
    inp = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", MATH_INPUT_DIM])
    out_h = helper.make_tensor_value_info("hidden", TensorProto.FLOAT, ["batch", MATH_HIDDEN2])
    out_l = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", MATH_OUTPUT_DIM])
    graph = helper.make_graph(nodes, "iskra_math_net", [inp], [out_h, out_l], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    return os.path.getsize(onnx_path)


def train_math(
    out_models_dir: Optional[str] = None,
    out_results_dir: Optional[str] = None,
    max_train_per_op: int = 6000,
    test_per_op: int = 500,
    epochs: int = 110,
    batch_size: int = 128,
    lr: float = 0.01,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    models_dir = out_models_dir or MODELS_DIR
    results_dir = out_results_dir or RESULTS_DIR
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    train_items, test_items = make_disjoint_splits(
        max_train_per_op=max_train_per_op,
        test_per_op=test_per_op,
        seed=seed,
    )
    X_tr, Y_tr = _batch_arrays(train_items)
    n_tr = X_tr.shape[0]

    np_rng = np.random.default_rng(seed)
    params = _init_params(np_rng)
    names = ["W1", "b1", "W2", "b2", "W3", "b3"]
    m_adam = {k: np.zeros_like(params[k]) for k in names}
    v_adam = {k: np.zeros_like(params[k]) for k in names}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    order = np.arange(n_tr)

    for ep in range(epochs):
        np_rng.shuffle(order)
        # Smooth cosine-ish linear decay from lr -> 0.15*lr
        ep_lr = lr * (1.0 - 0.85 * (ep / max(1, epochs - 1)))
        for start in range(0, n_tr, batch_size):
            idx = order[start:start + batch_size]
            xb = X_tr[idx]
            yb = Y_tr[idx]
            bs = float(xb.shape[0])

            z1 = xb @ params["W1"] + params["b1"]
            h1 = np.maximum(0.0, z1)
            z2 = h1 @ params["W2"] + params["b2"]
            h2 = np.maximum(0.0, z2)
            logits = h2 @ params["W3"] + params["b3"]

            dlogits = np.zeros_like(logits)
            for h_idx, (hs, he) in enumerate(HEAD_SLICES):
                probs = _softmax_batch(logits[:, hs:he])
                probs[np.arange(int(bs)), yb[:, h_idx]] -= 1.0
                dlogits[:, hs:he] = probs / bs

            grads = {
                "W3": h2.T @ dlogits,
                "b3": np.sum(dlogits, axis=0),
            }
            dh2 = dlogits @ params["W3"].T
            dz2 = dh2 * (z2 > 0.0)
            grads["W2"] = h1.T @ dz2
            grads["b2"] = np.sum(dz2, axis=0)
            dh1 = dz2 @ params["W2"].T
            dz1 = dh1 * (z1 > 0.0)
            grads["W1"] = xb.T @ dz1
            grads["b1"] = np.sum(dz1, axis=0)

            step += 1
            b1_corr = 1.0 - beta1 ** step
            b2_corr = 1.0 - beta2 ** step
            for k in names:
                g = grads[k]
                m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g
                v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g * g)
                m_hat = m_adam[k] / b1_corr
                v_hat = v_adam[k] / b2_corr
                params[k] -= np.float32(ep_lr) * (m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

    metrics = evaluate_np(params, test_items)
    onnx_path = os.path.join(models_dir, "chat_math.onnx")
    file_bytes = export_math_onnx(params, onnx_path)

    # Verify ONNX Runtime numerical agreement
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    parity_cases = [
        (2, "+", 2),
        (9, "+", 8),
        (45, "+", 37),
        (99, "+", 99),
        (50, "-", 18),
        (15, "-", 28),
        (81, "-", 81),
        (7, "*", 8),
        (12, "*", 12),
        (47, "*", 23),
        (99, "*", 99),
        (0, "*", 57),
    ]
    X_par = np.stack([extract_math_features(a, op, b) for a, op, b in parity_cases], axis=0)
    h_np, l_np = forward_np(params, X_par)
    h_ort, l_ort = sess.run(["hidden", "logits"], {"features": X_par})
    h_diff = float(np.max(np.abs(h_np - h_ort)))
    l_diff = float(np.max(np.abs(l_np - l_ort)))
    max_abs_diff = max(h_diff, l_diff)
    if h_diff >= 2e-5 or l_diff >= 2e-4:
        raise AssertionError(f"chat_math.onnx ORT mismatch: h_diff={h_diff}, l_diff={l_diff}")

    param_count = int(sum(params[k].size for k in names))
    dt = round(time.perf_counter() - t0, 2)
    tr_canon = {_canonical_pair(*x) for x in train_items}
    te_canon = {_canonical_pair(*x) for x in test_items}
    probe_canon = {_canonical_pair(a, op, b) for a, op, b in MATH_SANITY_PROBES}
    bench = {
        "model": "chat_math.onnx",
        "domain": "a, b in [0..99], op in {+, -, *}",
        "split_policy": "commutative-grouped 80/20 (probes excluded from train)",
        "architecture": f"{MATH_INPUT_DIM}->{MATH_HIDDEN1}->{MATH_HIDDEN2}->{MATH_OUTPUT_DIM} (5-head digit+sign)",
        "params": param_count,
        "file_bytes": file_bytes,
        "train_samples": n_tr,
        "test_samples": len(test_items),
        "overlap_count": len(set(train_items).intersection(set(test_items))),
        "comm_overlap_count": len(tr_canon.intersection(te_canon)),
        "probes_in_train": len(tr_canon.intersection(probe_canon)),
        "epochs": epochs,
        "seed": seed,
        "train_seconds": dt,
        "ort_max_abs_diff": max_abs_diff,
        "metrics": metrics,
        "sample_preds": [
            {
                "expr": f"{a} {op} {b}",
                "exact": compute_exact(a, op, b),
                "pred": decode_math_logits(l_ort[i])["value"],
                "conf": decode_math_logits(l_ort[i])["confidence"],
                "ok": decode_math_logits(l_ort[i])["value"] == compute_exact(a, op, b),
            }
            for i, (a, op, b) in enumerate(parity_cases)
        ],
    }
    bench_path = os.path.join(results_dir, "math_benchmark.json")
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(bench, f, ensure_ascii=False, indent=2)

    parity_payload = {
        "input_dim": MATH_INPUT_DIM,
        "hidden_dim": MATH_HIDDEN2,
        "output_dim": MATH_OUTPUT_DIM,
        "cases": [
            {
                "a": a,
                "op": op,
                "b": b,
                "exact": compute_exact(a, op, b),
                "features": [float(x) for x in X_par[i]],
                "hidden": [float(x) for x in h_ort[i]],
                "logits": [float(x) for x in l_ort[i]],
                "decoded": decode_math_logits(l_ort[i]),
            }
            for i, (a, op, b) in enumerate(parity_cases)
        ],
    }
    parity_path = os.path.join(results_dir, "math_parity_vectors.json")
    with open(parity_path, "w", encoding="utf-8") as f:
        json.dump(parity_payload, f, ensure_ascii=False, indent=2)

    return bench


if __name__ == "__main__":
    res = train_math()
    print(json.dumps(res["metrics"], ensure_ascii=False, indent=2))
    print(f"Saved chat_math.onnx ({res['file_bytes']} B, {res['params']} params, {res['train_seconds']} s)")
