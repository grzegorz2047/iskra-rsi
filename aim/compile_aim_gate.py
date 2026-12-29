# -*- coding: utf-8 -*-
"""Compile aim/dgm_gate.aim into a standalone WASM HTML page (web/aim-gate.html).

Uses the local AIM compiler in strictly READ-ONLY mode (zero edits to aim repo).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AIM_REPO = Path(r"C:\Users\grzeg\Documents\TrinityXOne\aim")


def main() -> None:
    if not AIM_REPO.is_dir():
        print(f"AIM compiler repo not found at {AIM_REPO}; keeping existing web/aim-gate.html")
        return
    sys.path.insert(0, str(AIM_REPO))
    import json
    import tempfile
    from aim_pack import load, page
    from frame_io import metadata
    from aim_values import record_layout

    src = ROOT / "aim" / "dgm_gate.aim"
    cases = ROOT / "aim" / "dgm_gate.test.csv"
    out = ROOT / "web" / "aim-gate.html"

    byte_cases_path = None
    tmp_path = None
    if cases.is_file():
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
    print(f"Compiled {src.name} (embedded {cases.name if cases.is_file() else 'none'}) -> {out} ({len(html_text)} bytes)")


if __name__ == "__main__":
    main()
