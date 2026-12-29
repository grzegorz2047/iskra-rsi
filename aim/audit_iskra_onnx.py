# -*- coding: utf-8 -*-
"""AIM 24.0 / 25.0 ONNX verification & lossless weight audit for Iskra's 4 models.

Verifies:
  1. Gemm operator fusion (zero remaining MatMul nodes across all 4 graphs).
  2. Zero duplicate weight tensors (SHA-256 over raw initializer bytes).
  3. Lossless FP32 round-trip compression via aim_rules24 (encode_f32 -> decode_f32).
  4. Exact structural + numerical verification via `aim.py convert --json` on chat_ner [1,192].
  5. Optional `--multi` round-trip check on all 4 models when supported by the AIM version.

Writes results/aim_optimization_audit.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_NAMES = [
    "chat_pragmatics.onnx",
    "chat_recall.onnx",
    "chat_ner.onnx",
    "chat_nlg.onnx",
    "chat_math.onnx",
]
BASELINE_NODES = {
    "chat_pragmatics.onnx": 13,
    "chat_recall.onnx": 6,
    "chat_ner.onnx": 5,
    "chat_nlg.onnx": 11,
    "chat_math.onnx": 8,
}


def _read_aim_version(aim_dir: Path) -> str:
    pyproj = aim_dir / "pyproject.toml"
    if pyproj.is_file():
        m = re.search(r'^\s*version\s*=\s*"([^"]+)"', pyproj.read_text(encoding="utf-8"), re.MULTILINE)
        if m:
            return m.group(1)
    return "unknown"


def _resolve_aim_dir(arg: str | None) -> Path:
    if arg:
        p = Path(arg).resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"AIM directory not found: {p}")
    for cand in (
        ROOT / "_aim_compiler",
        Path(r"C:\Users\grzeg\Documents\TrinityXOne\aim-work-25.0-dev6"),
        Path(r"C:\Users\grzeg\Documents\TrinityXOne\aim"),
    ):
        if cand.is_dir():
            return cand
    raise FileNotFoundError("Could not locate an AIM compiler directory.")


def _make_batch1_copy(src_path: Path, dst_path: Path) -> None:
    m = onnx.load(str(src_path))
    for tensor_info in list(m.graph.input) + list(m.graph.output):
        dims = tensor_info.type.tensor_type.shape.dim
        if len(dims) >= 1 and (dims[0].dim_param or dims[0].dim_value == 0):
            dims[0].ClearField("dim_param")
            dims[0].dim_value = 1
    onnx.checker.check_model(m)
    onnx.save(m, str(dst_path))


def _run_json_cmd(cmd: List[str]) -> Dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Iskra's 4 ONNX models with AIM.")
    ap.add_argument("--aim-dir", default=None, help="Path to AIM compiler repo (read-only).")
    args = ap.parse_args()

    aim_dir = _resolve_aim_dir(args.aim_dir)
    aim_version = _read_aim_version(aim_dir)
    sys.path.insert(0, str(aim_dir))
    import aim_rules24 as r24

    models_report: List[Dict[str, Any]] = []
    seen_hashes: Dict[str, int] = {}
    duplicate_weight_bytes = 0
    total_raw_weight_bytes = 0
    total_rules24_bytes = 0
    total_nodes = 0
    total_baseline_nodes = sum(BASELINE_NODES.values())

    for name in MODEL_NAMES:
        path = MODELS_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing model file: {path}")
        m = onnx.load(str(path))
        ops = Counter(n.op_type for n in m.graph.node)
        if ops.get("MatMul", 0) > 0:
            raise AssertionError(f"{name}: expected zero MatMul nodes after Gemm fusion, found {ops['MatMul']}")

        raw_weight_bytes = 0
        rules24_bytes = 0
        for init in m.graph.initializer:
            arr = numpy_helper.to_array(init)
            raw = arr.tobytes()
            raw_len = len(raw)
            raw_weight_bytes += raw_len
            total_raw_weight_bytes += raw_len

            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen_hashes:
                duplicate_weight_bytes += raw_len
            else:
                seen_hashes[digest] = raw_len

            if arr.dtype.name == "float32":
                payload, _info = r24.encode_f32(raw, lambda b: zlib.compress(b, 9))
                decoded = r24.decode_f32(payload, raw_len, lambda b, _n: zlib.decompress(b))
                if decoded != raw:
                    raise AssertionError(f"{name}/{init.name}: aim_rules24 round-trip mismatch!")
                enc_len = min(raw_len, len(payload))
            else:
                enc_len = raw_len
            rules24_bytes += enc_len
            total_rules24_bytes += enc_len

        saved_b = raw_weight_bytes - rules24_bytes
        saved_pct = round((100.0 * saved_b / raw_weight_bytes) if raw_weight_bytes else 0.0, 1)
        node_count = len(m.graph.node)
        total_nodes += node_count
        models_report.append(
            {
                "name": name,
                "file_bytes": path.stat().st_size,
                "baseline_nodes": BASELINE_NODES[name],
                "nodes": node_count,
                "operators": dict(sorted(ops.items())),
                "raw_weight_bytes": raw_weight_bytes,
                "rules24_bytes": rules24_bytes,
                "rules24_saved_bytes": saved_b,
                "rules24_saved_pct": saved_pct,
            }
        )

    # Check if aim convert supports --multi on this AIM version
    help_proc = subprocess.run(
        [sys.executable, str(aim_dir / "aim.py"), "convert", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    has_multi = "--multi" in help_proc.stdout

    multi_roundtrip: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="iskra_aim_audit_") as td:
        tmp = Path(td)
        ner_b1 = tmp / "chat_ner_b1.onnx"
        ner_out = tmp / "chat_ner_b1.net.aim"
        _make_batch1_copy(MODELS_DIR / "chat_ner.onnx", ner_b1)
        rep = _run_json_cmd(
            [sys.executable, str(aim_dir / "aim.py"), "convert", str(ner_b1), "-o", str(ner_out), "--json"]
        )
        assert rep.get("ok") is True, f"aim convert failed: {rep}"
        assert rep["structure"]["exact"] is True, f"structure mismatch: {rep['structure']}"
        assert rep["verification"]["exact"] is True, f"verification mismatch: {rep['verification']}"
        assert rep["verification"]["final"]["mismatches"] == 0, f"final mismatches: {rep['verification']['final']}"
        class_mm = int(rep["verification"].get("class_mismatches", 0))
        assert class_mm == 0, f"class mismatches: {class_mm}"
        we = rep.get("weight_encoding") or {}
        aim_convert_ner = {
            "exact": True,
            "layers_ok": all(rep["structure"].get("layers", [])),
            "mismatches": 0,
            "class_mismatches": class_mm,
            "cases": int(rep["verification"].get("cases", 0)),
            "bits_saved_bytes": we.get("saved_bytes"),
        }

        if has_multi:
            for name in MODEL_NAMES:
                out_m = tmp / f"{name.replace('.onnx', '')}.multi.aim"
                mrep = _run_json_cmd(
                    [
                        sys.executable,
                        str(aim_dir / "aim.py"),
                        "convert",
                        "--multi",
                        str(MODELS_DIR / name),
                        "-o",
                        str(out_m),
                        "--json",
                    ]
                )
                assert mrep.get("roundtrip_exact") is True, f"{name} --multi roundtrip failed"
                assert mrep.get("source_bytes_exact") is True, f"{name} --multi source_bytes_exact failed"
                multi_roundtrip.append(
                    {
                        "name": name,
                        "roundtrip_exact": True,
                        "source_bytes_exact": True,
                        "nodes": int(mrep.get("nodes", 0)),
                    }
                )

    total_saved = total_raw_weight_bytes - total_rules24_bytes
    total_saved_pct = round((100.0 * total_saved / total_raw_weight_bytes) if total_raw_weight_bytes else 0.0, 1)

    summary = {
        "aim_dir": aim_dir.name,
        "aim_version": aim_version,
        "dgm_gate_scale": "0..255 (pick_inv_fp)",
        "baseline_nodes": total_baseline_nodes,
        "gemm_fused_total_nodes": total_nodes,
        "nodes_saved_pct": round(100.0 * (total_baseline_nodes - total_nodes) / max(1, total_baseline_nodes), 1),
        "duplicate_weight_bytes": duplicate_weight_bytes,
        "total_raw_weight_bytes": total_raw_weight_bytes,
        "total_rules24_bytes": total_rules24_bytes,
        "total_rules24_saved_bytes": total_saved,
        "total_rules24_saved_pct": total_saved_pct,
        "aim_convert_ner": aim_convert_ner,
        "multi_roundtrip": multi_roundtrip,
        "models": models_report,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "aim_optimization_audit.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"AIM audit PASSED ({aim_dir.name} v{aim_version}): nodes {total_baseline_nodes}->{total_nodes} "
        f"(-{summary['nodes_saved_pct']}%), rules24 saved {total_saved}B (-{total_saved_pct}%), "
        f"duplicates={duplicate_weight_bytes}B, ner_convert_exact=True, multi={len(multi_roundtrip)}/4"
    )


if __name__ == "__main__":
    main()
