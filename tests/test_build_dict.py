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
        # Homograph test: proper noun seen BEFORE common noun + >12 forms with syncretic duplicates
        {
            "word": "Borek",
            "lang_code": "pl",
            "pos": "name",
            "senses": [{"glosses": ["nazwa własna miejscowości lub osady"]}],
            "forms": [{"form": "Borka", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "borek",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [{"glosses": ["niewielki las iglasty"]}],
            "forms": [
                {"form": "borek", "tags": ["nominative", "singular"]},
                {"form": "borek", "tags": ["accusative", "singular"]},
                {"form": "borek", "tags": ["vocative", "singular"]},
                {"form": "borka", "tags": ["genitive", "singular"]},
                {"form": "borka", "tags": ["genitive", "singular"]},
                {"form": "borkowi", "tags": ["dative", "singular"]},
                {"form": "borkiem", "tags": ["instrumental", "singular"]},
                {"form": "borku", "tags": ["locative", "singular"]},
                {"form": "borki", "tags": ["nominative", "plural"]},
                {"form": "borki", "tags": ["accusative", "plural"]},
                {"form": "borki", "tags": ["vocative", "plural"]},
                {"form": "borków", "tags": ["genitive", "plural"]},
                {"form": "borkom", "tags": ["dative", "plural"]},
                {"form": "borkami", "tags": ["instrumental", "plural"]},
                {"form": "borkach", "tags": ["locative", "plural"]},
                {"form": "borkowe", "tags": ["adj"]},
                {"form": "boreczek", "tags": ["dim"]},
                {"form": "boreczku", "tags": ["locative"]},
                {"form": "boreczkiem", "tags": ["instrumental"]},
                {"form": "boreczki", "tags": ["plural"]},
                {"form": "boreczkow", "tags": ["genitive", "plural"]},
            ],
        },
        # Inflected form colliding with proper noun lemma (proper seen first!)
        {
            "word": "Lasko",
            "lang_code": "pl",
            "pos": "name",
            "senses": [{"glosses": ["przykładowa nazwa własna miejscowości"]}],
            "forms": [{"form": "Laska", "tags": ["genitive", "singular"]}],
        },
        # Proper vs common with identical folded key (`Łódź`/`łódź`, `Hel`/`hel`, `Piła`/`piła`) + diacritic pair (`sąd`/`sad`)
        {
            "word": "Łódź",
            "lang_code": "pl",
            "pos": "name",
            "senses": [{"glosses": ["miasto w środkowej Polsce"]}],
            "forms": [{"form": "Łodzi", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "łódź",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [{"glosses": ["niewielka jednostka pływająca"]}],
            "forms": [{"form": "łodzi", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "Hel",
            "lang_code": "pl",
            "pos": "name",
            "senses": [{"glosses": ["miasto na Mierzei Helskiej"]}],
            "forms": [{"form": "Helu", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "hel",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [{"glosses": ["pierwiastek chemiczny, gaz szlachetny"]}],
            "forms": [{"form": "helu", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "sad",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [{"glosses": ["teren obsadzony drzewami owocowymi"]}],
            "forms": [{"form": "sadu", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "sąd",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [{"glosses": ["organ wymiaru sprawiedliwości"]}],
            "forms": [{"form": "sądu", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "Piła",
            "lang_code": "pl",
            "pos": "name",
            "senses": [{"glosses": ["miasto w województwie wielkopolskim"]}],
            "forms": [{"form": "Piły", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "piła",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [{"glosses": ["narzędzie do cięcia drewna lub metalu"]}],
            "forms": [{"form": "piły", "tags": ["genitive", "singular"]}],
        },
        {
            "word": "lasek",
            "lang_code": "pl",
            "pos": "noun",
            "senses": [{"glosses": ["mały las, zagajnik"]}],
            "forms": [
                {"form": "lasek", "tags": ["nominative"]},
                {"form": "lasku", "tags": ["genitive"]},
                {"form": "laskowi", "tags": ["dative"]},
                {"form": "laskiem", "tags": ["instrumental"]},
                {"form": "laskow", "tags": ["genitive", "plural"]},
                {"form": "laskom", "tags": ["dative", "plural"]},
                {"form": "laskami", "tags": ["instrumental", "plural"]},
                {"form": "laskach", "tags": ["locative", "plural"]},
                {"form": "laskowy", "tags": ["adj"]},
                {"form": "lasko", "tags": ["vocative", "singular"]},
            ],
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

        # Homograph checks: common noun replaces proper in entries, forms map survives proper collision,
        # and deduplication keeps forms beyond position 12 (up to 20 unique non-self forms).
        b_shard = json.loads((out_dir / "b.json").read_text(encoding="utf-8"))
        assert b_shard["entries"]["borek"]["w"] == "borek"
        assert b_shard["entries"]["borek"]["p"] == "rzecz."
        assert "niewielki las" in b_shard["entries"]["borek"]["d"][0]
        assert b_shard["forms"].get("boreczkow") == "borek"
        assert b_shard["forms"].get("borku") == "borek"

        l_shard = json.loads((out_dir / "l.json").read_text(encoding="utf-8"))
        assert l_shard["entries"]["lasko"]["p"] == "nazwa wł."
        assert l_shard["forms"].get("lasko") == "lasek"
        # Displaced proper nouns & diacritic twins survive in `exact`
        assert l_shard["entries"]["lodz"]["w"] == "łódź"
        assert l_shard["entries"]["lodz"]["p"] == "rzecz."
        assert l_shard["exact"]["Łódź"]["p"] == "nazwa wł."
        h_shard = json.loads((out_dir / "h.json").read_text(encoding="utf-8"))
        assert h_shard["entries"]["hel"]["w"] == "hel"
        assert h_shard["exact"]["Hel"]["p"] == "nazwa wł."
        p_shard2 = json.loads((out_dir / "p.json").read_text(encoding="utf-8"))
        assert p_shard2["entries"]["pila"]["w"] == "piła"
        assert p_shard2["exact"]["Piła"]["p"] == "nazwa wł."
        s_shard = json.loads((out_dir / "s.json").read_text(encoding="utf-8"))
        assert s_shard["entries"]["sad"]["w"] == "sad"
        assert s_shard["exact"]["sąd"]["w"] == "sąd"
        assert manifest.get("exact_count", 0) >= 4

        print("test_build_dict PASSED (lang filter, gloss skip, forms, homographs, exact collisions, 27 shards + manifest)")


if __name__ == "__main__":
    main()
