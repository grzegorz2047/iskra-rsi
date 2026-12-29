# -*- coding: utf-8 -*-
"""Unit test for tools/build_pl_dictionary.py using a temporary mock Kaikki .jsonl.gz."""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sample_rows = [
        # Non-Polish entry MUST be skipped
        {"word": "apple", "lang_code": "en", "pos": "noun", "senses": [{"glosses": ["jabłko"]}]},
        # Valid Polish entry with redirect gloss (skipped) + real gloss + forms (incl. bad tag)
        {
            "word": "abolicja",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [
                {"glosses": ["zob. abolicjonizm"]},
                {"glosses": ["zniesienie kary lub umorzenie postępowania karnego aktem łaski"]},
            ],
            "forms": [
                {"form": "abolicji", "tags": ["genitive", "singular"]},
                {"form": "ignored-table-tag", "tags": ["table-tags"]},
            ],
        },
        # Polish entry with only cross-reference gloss MUST NOT be added
        {
            "word": "przeczytać",
            "lang_code": "pl",
            "pos": "verb",
            "senses": [{"glosses": ["zob. czytać"]}],
        },
        # Polish entry with diacritic & non-ASCII starting letter
        {
            "word": "żółw",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [{"glosses": ["gad lądowy lub wodny o ciele chronionym pancerzem"]}],
            "forms": [{"form": "żółwia", "tags": ["genitive", "singular"]}],
        },
    ]

    with tempfile.TemporaryDirectory(prefix="iskra_dict_test_") as td:
        tmp = Path(td)
        jsonl_gz = tmp / "mock_pl.jsonl.gz"
        with gzip.open(jsonl_gz, "wt", encoding="utf-8") as gz:
            for r in sample_rows:
                gz.write(json.dumps(r, ensure_ascii=False) + "\n")

        out_dir = tmp / "dict_out"
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "build_pl_dictionary.py"),
                "--source", "kaikki",
                "--input-jsonl", str(jsonl_gz),
                "--out", str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"build_pl_dictionary failed:\n{proc.stdout}\n{proc.stderr}"

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["schema"] == "iskra-dict-v1"
        assert manifest["shards"] == 27
        assert manifest["lemmas_count"] >= 158  # 156 seed + abolicja + żółw

        a_shard = json.loads((out_dir / "a.json").read_text(encoding="utf-8"))
        assert "abolicja" in a_shard["entries"]
        assert "abolicja" not in a_shard["entries"]["abolicja"]["d"][0].lower() or "postępowania" in a_shard["entries"]["abolicja"]["d"][0]
        assert a_shard["entries"]["abolicja"]["p"] == "rzecz."
        assert a_shard["forms"].get("abolicji") == "abolicja"
        assert "ignored-table-tag" not in a_shard["forms"]
        assert "apple" not in a_shard["entries"]

        p_shard = json.loads((out_dir / "p.json").read_text(encoding="utf-8"))
        assert "przeczytac" not in p_shard["entries"]

        z_shard = json.loads((out_dir / "z.json").read_text(encoding="utf-8"))
        assert "zolw" in z_shard["entries"]
        assert z_shard["forms"].get("zolwia") == "zolw"

        print("test_build_dict PASSED (lang filter, gloss skip, forms, 27 shards + manifest)")


if __name__ == "__main__":
    main()
