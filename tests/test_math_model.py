# -*- coding: utf-8 -*-
"""Unit tests for Iskra-MathNet (math_model.py): encoding, zero-leakage split, mini-train & ONNX export."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import tempfile
import onnx
import onnxruntime as ort
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from math_model import (
    MATH_INPUT_DIM,
    MATH_HIDDEN2,
    MATH_OUTPUT_DIM,
    MATH_SANITY_PROBES,
    _canonical_pair,
    compute_exact,
    extract_math_features,
    encode_math_targets,
    decode_math_logits,
    make_disjoint_splits,
    train_math,
)


def main() -> None:
    # 1. Feature & target encoding checks
    v = extract_math_features(47, "*", 23)
    assert v.shape == (MATH_INPUT_DIM,)
    assert v.dtype == np.float32
    assert float(np.sum(v)) == 5.0
    assert v[4] == 1.0 and v[17] == 1.0 and v[22] == 1.0 and v[33] == 1.0 and v[42] == 1.0

    assert encode_math_targets(0) == [0, 0, 0, 0, 0]
    assert encode_math_targets(1081) == [1, 0, 8, 1, 0]
    assert encode_math_targets(-13) == [0, 0, 1, 3, 1]

    fake_logits = np.full(MATH_OUTPUT_DIM, -4.0, dtype=np.float32)
    for k, cls in enumerate([0, 0, 1, 3, 1]):
        fake_logits[[0, 10, 20, 30, 40][k] + cls] = 5.0
    dec = decode_math_logits(fake_logits)
    assert dec["value"] == -13
    assert dec["confidence"] > 0.99

    # 2. Zero-leakage commutative + probe-excluded split check
    tr, te = make_disjoint_splits(max_train_per_op=3000, test_per_op=500, seed=42)
    assert len(tr) == 9000 and len(te) == 1500
    assert set(tr).isdisjoint(set(te)), "Exact leakage between train and test splits!"
    tr_c = {_canonical_pair(*x) for x in tr}
    te_c = {_canonical_pair(*x) for x in te}
    pr_c = {_canonical_pair(*x) for x in MATH_SANITY_PROBES}
    assert tr_c.isdisjoint(te_c), "Commutative pair leakage!"
    assert tr_c.isdisjoint(pr_c), "Sanity probe leaked into train!"

    # 3. Fast mini-train + fused Gemm ONNX export in temp directory (<1 s)
    with tempfile.TemporaryDirectory(prefix="iskra_math_test_") as td:
        m_dir = os.path.join(td, "models")
        r_dir = os.path.join(td, "results")
        bench = train_math(
            out_models_dir=m_dir,
            out_results_dir=r_dir,
            max_train_per_op=120,
            test_per_op=30,
            epochs=3,
            batch_size=64,
            seed=7,
        )
        assert bench["overlap_count"] == 0
        assert bench["comm_overlap_count"] == 0
        assert bench["probes_in_train"] == 0
        assert bench["ort_max_abs_diff"] < 1e-5
        par_data = json.loads(open(os.path.join(r_dir, "math_parity_vectors.json"), encoding="utf-8").read())
        assert "hidden" in par_data["cases"][0] and len(par_data["cases"][0]["hidden"]) == MATH_HIDDEN2
        onnx_path = os.path.join(m_dir, "chat_math.onnx")
        m = onnx.load(onnx_path)
        onnx.checker.check_model(m)
        op_types = [n.op_type for n in m.graph.node]
        assert "MatMul" not in op_types, f"Expected 0 MatMul nodes, got {op_types}"
        assert len(op_types) == 5, f"Expected 5 fused nodes, got {op_types}"
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        h_out, l_out = sess.run(["hidden", "logits"], {"features": extract_math_features(2, "+", 2).reshape(1, -1)})
        assert h_out.shape == (1, MATH_HIDDEN2)
        assert l_out.shape == (1, MATH_OUTPUT_DIM)

    # 4. If full CI-trained artifact exists locally, verify accuracy floors & parity vectors
    prod_bench_path = os.path.join(ROOT, "results", "math_benchmark.json")
    prod_onnx_path = os.path.join(ROOT, "models", "chat_math.onnx")
    if os.path.isfile(prod_bench_path) and os.path.isfile(prod_onnx_path):
        with open(prod_bench_path, "r", encoding="utf-8") as f:
            pb = json.load(f)
        assert pb["overlap_count"] == 0
        assert pb["metrics"]["add_acc"] >= 0.85, f"add_acc too low: {pb['metrics']}"
        assert pb["metrics"]["sub_acc"] >= 0.80, f"sub_acc too low: {pb['metrics']}"
        print(f"test_math_model: verified production chat_math.onnx {pb['metrics']}")

    print("test_math_model PASSED (encoding, zero-leakage, 5-node Gemm ONNX export, ORT match)")


if __name__ == "__main__":
    main()
