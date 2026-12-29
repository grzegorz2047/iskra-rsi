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
    from aim_pack import page

    src = ROOT / "aim" / "dgm_gate.aim"
    out = ROOT / "web" / "aim-gate.html"
    html_text, _meta = page(src, title="Iskra DGM Gate — WebAssembly (AIM)")
    out.write_text(html_text, encoding="utf-8")
    print(f"Compiled {src.name} -> {out} ({len(html_text)} bytes)")


if __name__ == "__main__":
    main()
