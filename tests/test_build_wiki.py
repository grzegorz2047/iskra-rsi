# -*- coding: utf-8 -*-
"""Unit tests for tools/build_pl_wiki.py (seed build, 27 shards, manifest, filters)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_pl_wiki as bw


def main() -> None:
    # 1. Filtering & summary extraction checks
    assert bw.should_skip_article("Lista gmin w Polsce", "x" * 1000) is True
    assert bw.should_skip_article("Mars (ujednoznacznienie)", "x" * 1000) is True
    assert bw.should_skip_article("Krótki stub", "Za krótki.") is True
    assert bw.should_skip_article("Mars", "Mars może dotyczyć kilku pojęć. " + "x" * 800) is True
    assert bw.should_skip_article("Pizza", "Pizza to włoska potrawa " + "smaczna " * 120) is False

    lead = bw.clean_intro_summary(
        "Pizza – potrawa kuchni włoskiej z ciasta drożdżowego. "
        "Zwykle dzieli się ją na 6 lub 8 kawałków. "
        "Dodatkowe zdanie po ponad dwustu znakach powinno zostać naturalnie pominięte jeśli przekracza limit. "
        + "a" * 300,
        max_chars=260,
    )
    assert "Pizza" in lead and len(lead) <= 260

    # 2. Seed build into temp dir -> 27 shards + manifest + key commonsense entries
    with tempfile.TemporaryDirectory(prefix="iskra_wiki_test_") as td:
        out = Path(td)
        entries, aliases = {}, {}
        bw.overlay_seed(entries, aliases)
        manifest = bw.write_shards(entries, aliases, out, "test-seed")
        assert manifest["articles_count"] >= 50
        assert len(manifest["shards"]) == 27
        assert (out / "manifest.json").is_file()
        for sh in manifest["shards"]:
            assert (out / sh).is_file()
        p_shard = json.loads((out / "p.json").read_text(encoding="utf-8"))
        assert "pizza" in p_shard["entries"]
        assert "8" in p_shard["entries"]["pizza"]["s"]
        assert p_shard["aliases"]["pizze"] == "pizza"
        j_shard = json.loads((out / "j.json").read_text(encoding="utf-8"))
        assert "jajko" in j_shard["entries"]
        n_shard = json.loads((out / "n.json").read_text(encoding="utf-8"))
        assert "niebo" in n_shard["entries"]

    print("test_build_wiki PASSED (filters, clean lead, 27 shards + manifest, pizza/jajko/niebo)")


if __name__ == "__main__":
    main()
