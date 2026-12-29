# -*- coding: utf-8 -*-
"""Compile aim/dgm_gate.aim into a standalone WASM HTML page (web/aim-gate.html).

Uses the local AIM compiler in strictly READ-ONLY mode (zero edits to aim repo).
Prefers aim-work-25.0-dev6 (layout support + mobile footer fix) with fallback to aim.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AIM_CANDIDATES = [
    Path(r"C:\Users\grzeg\Documents\TrinityXOne\aim-work-25.0-dev6"),
    Path(r"C:\Users\grzeg\Documents\TrinityXOne\aim"),
]


def _pick_aim_repo() -> Path | None:
    for cand in AIM_CANDIDATES:
        if cand.is_dir():
            return cand
    return None


def main() -> None:
    aim_repo = _pick_aim_repo()
    if aim_repo is None:
        print("AIM compiler repo not found; keeping existing web/aim-gate.html")
        return
    sys.path.insert(0, str(aim_repo))
    from aim_pack import load, page
    from aim_pack_decide import decision_page
    from aim_values import record_layout
    from frame_io import metadata

    src = ROOT / "aim" / "dgm_gate.aim"
    cases = ROOT / "aim" / "dgm_gate.test.csv"
    out = ROOT / "web" / "aim-gate.html"

    supports_layout = "layout" in inspect.signature(decision_page).parameters
    byte_cases_path = None
    tmp_path = None
    if cases.is_file():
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
    out.write_text(html_text, encoding="utf-8")
    mode = "direct-json-layout" if supports_layout else "byte-encoded-csv"
    print(
        f"Compiled {src.name} via {aim_repo.name} ({mode}, embedded {cases.name if cases.is_file() else 'none'}) "
        f"-> {out} ({len(html_text)} bytes)"
    )


if __name__ == "__main__":
    main()
