# -*- coding: utf-8 -*-
"""Compile aim/dgm_gate.aim into:
  - web/aim-gate.html      (standalone verified AIM decision page)
  - web/aim-gate.wasm      (raw AIM WebAssembly module used directly by the chat)
  - web/aim-gate-meta.json (record offset, output offset, policy, checks, sha256)

Strictly fails non-zero if the AIM compiler or aim/dgm_gate.test.csv is missing
(never leaves a stale or example-free page behind with exit code 0).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AIM_CANDIDATES = [
    ROOT / "_aim_compiler",
    Path(r"C:\Users\grzeg\Documents\TrinityXOne\aim-work-25.0-dev6"),
    Path(r"C:\Users\grzeg\Documents\TrinityXOne\aim"),
]


def _pick_aim_repo(arg: str | None = None) -> Path:
    if arg:
        p = Path(arg).resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"AIM compiler repo not found: {p}")
    for cand in AIM_CANDIDATES:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        "AIM compiler repo not found in expected paths: "
        + ", ".join(str(c) for c in AIM_CANDIDATES)
    )


def _read_aim_version(aim_repo: Path) -> str:
    pyproj = aim_repo / "pyproject.toml"
    if pyproj.is_file():
        m = re.search(r'^\s*version\s*=\s*"([^"]+)"', pyproj.read_text(encoding="utf-8"), re.MULTILINE)
        if m:
            return m.group(1)
    return "unknown"


def _extract_embedded_wasm(html_text: str) -> tuple[bytes, dict]:
    """Extract the embedded `data` JSON object and raw WASM bytes from aim_pack_decide HTML."""
    m = re.search(r"const\s+data\s*=\s*(\{.*?\});\s+function\s+setupUnknowns", html_text, re.DOTALL)
    if not m:
        raise RuntimeError("Could not locate embedded AIM data JSON inside generated aim-gate.html")
    data = json.loads(m.group(1))
    wasm_b64 = data.get("wasm")
    if not isinstance(wasm_b64, str) or not wasm_b64:
        raise RuntimeError("Missing embedded base64 WASM payload in generated aim-gate.html")
    wasm_bytes = base64.b64decode(wasm_b64)
    if len(wasm_bytes) == 0:
        raise RuntimeError("Decoded AIM WASM payload is empty")
    meta = {
        "input": int(data["input"]),
        "at": int(data["at"]),
        "policy": data["policy"],
        "sum": int(data["sum"]),
        "checks": int(data["checks"]),
        "wasm_bytes": len(wasm_bytes),
        "wasm_sha256": hashlib.sha256(wasm_bytes).hexdigest(),
    }
    return wasm_bytes, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile aim/dgm_gate.aim into WASM & standalone page.")
    ap.add_argument("--aim-dir", default=None, help="Path to AIM compiler repo (read-only).")
    args = ap.parse_args()

    aim_repo = _pick_aim_repo(args.aim_dir)
    aim_version = _read_aim_version(aim_repo)
    src = ROOT / "aim" / "dgm_gate.aim"
    cases = ROOT / "aim" / "dgm_gate.test.csv"
    out_html = ROOT / "web" / "aim-gate.html"
    out_wasm = ROOT / "web" / "aim-gate.wasm"
    out_meta = ROOT / "web" / "aim-gate-meta.json"

    if not src.is_file():
        raise FileNotFoundError(f"Missing AIM program: {src}")
    if not cases.is_file():
        raise FileNotFoundError(f"Missing AIM test cases CSV: {cases}")

    sys.path.insert(0, str(aim_repo))
    from aim_pack import load, page
    from aim_pack_decide import decision_page
    from aim_values import record_layout
    from frame_io import metadata

    supports_layout = "layout" in inspect.signature(decision_page).parameters
    tmp_path = None
    if supports_layout:
        byte_cases_path = cases
    else:
        raw, _prog = load(src)
        layout = record_layout(metadata(raw, ".safetensors"))
        lines = []
        for raw_line in cases.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            obj, end = json.JSONDecoder().raw_decode(line)
            right = line[end:].lstrip()[1:].strip()
            encoded = layout.encode(obj)
            lines.append(" ".join(str(b) for b in encoded) + "," + right)
        if not lines:
            raise ValueError(f"Test cases CSV is empty: {cases}")
        fd, tmp_name = tempfile.mkstemp(prefix="dgm_bytes_", suffix=".csv")
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        byte_cases_path = tmp_path

    try:
        html_text, _meta = page(
            src,
            title="Iskra DGM Gate — WebAssembly (AIM)",
            cases=byte_cases_path,
        )
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass

    wasm_bytes, meta_obj = _extract_embedded_wasm(html_text)
    meta_obj["aim_version"] = aim_version
    out_html.write_text(html_text, encoding="utf-8")
    out_wasm.write_bytes(wasm_bytes)
    out_meta.write_text(json.dumps(meta_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    mode = "direct-json-layout" if supports_layout else "byte-encoded-csv"
    print(
        f"Compiled {src.name} via {aim_repo.name} (AIM {aim_version}, {mode}, embedded {cases.name}) -> "
        f"{out_html.name} ({len(html_text)} B), {out_wasm.name} ({len(wasm_bytes)} B), "
        f"{out_meta.name} (input={meta_obj['input']}, at={meta_obj['at']})"
    )


if __name__ == "__main__":
    main()
