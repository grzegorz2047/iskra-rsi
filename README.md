# Iskra — Autonomiczny Czat RSI (Poziomy 1 → 6)

Ogólnotematyczny, w **100% lokalny** polski czat AI z automatycznym rekurencyjnym samodoskonaleniem (**RSI**) i bramką bezpieczeństwa **Darwin Gödel Machine (DGM)**.
Działa w przeglądarce na **4 własnych modelach ONNX Runtime WASM** + bramce decyzyjnej WebAssembly skompilowanej językiem **`aim`** — **zero zewnętrznych LLM**.

- **Żywa aplikacja (GitHub Pages):** https://grzegorz2047.pl/iskra-rsi/
- **Bramka DGM skompilowana w `aim` (WASM + testy przy starcie):** https://grzegorz2047.pl/iskra-rsi/aim-gate.html
- **Testy jednostkowe bramki AIM:** [`aim/dgm_gate.test.csv`](aim/dgm_gate.test.csv) (`python _aim_compiler/aim.py test aim/dgm_gate.aim aim/dgm_gate.test.csv`)
- **Pełna mapa poziomów 1 → 6:** [`docs/ROADMAP_LEVELS.md`](docs/ROADMAP_LEVELS.md)

## Najważniejsza różnica względem klasycznego czatu / `npc_rsi`
Nie klikasz żadnych przycisków **„Popraw / Naucz”**. Zamiast tego główny model **`Iskra-Pragmatics`** analizuje każdą wypowiedź w kontekście poprzedniej tury, rozpoznaje **typ myśli użytkownika** (odpowiedź na lukę, korekta, nowy fakt, alias, profil, styl, zwykła rozmowa bez uczenia, próba zatrucia) i wyświetla decyzję w krótkim powiadomieniu w rogu (z przyciskiem **`↶ Cofnij`**).

## 5 zakładek w aplikacji (Poziom 6 jako strona główna)
1. **🧬 Poziom 6 · DGM Lab** *(domyślna)* — wszystkie warstwy razem: DGM (drzewo pokoleń), LoRA w przeglądarce, Graf Wiedzy Multi-Hop, koreferencja, aktywna ciekawość, konsolidacja („sen”), import notatek i eksport/import JSON.
2. **🕸 Poziom 2+3 · Graf i Wątek** — wieloturowa koreferencja, dopisywanie do kart, wykrywanie sprzeczności i 2-krokowe łączenie kropek (*„Liderem projektu Feniks jest Marek”* + *„Marek mieszka w Krakowie”* → *„Gdzie mieszka lider projektu Feniks?”*).
3. **🌙 Poziom 4+5 · Uczeń + LoRA** — proaktywne dopytywanie, tryb „Sen / Konsolidacja” oraz eksperymentalny/demonstracyjny adapter `RecallLoraAdapter` (`64×8×64`).
4. **⚡ Poziom 1 · Klasyczna Iskra** — lekka wersja bazowa (4 modele ONNX + notatki + eksport mózgu) do porównania z Poziomem 6.
5. **🗺 Mapa Poziomów** — opis architektury poziomów 1–6 oraz link do formalnej bramki [`aim/dgm_gate.aim`](aim/dgm_gate.aim).

## 4 własne modele ONNX Runtime WASM
- **`Iskra-Pragmatics`** (`models/chat_pragmatics.onnx`, `384→160→96→(12,5,1)`) — rozpoznawanie myśli pragmatycznej i kalibrowanej pewności autonomicznego zapisu (fuzja `Gemm`).
- **`Iskra-Recall`** (`models/chat_recall.onnx`, `512→128→64`) — zamrożony bi-encoder semantyczny nad 32 kartami bazowymi (6 chronionych aksjomatów + 26 edytowalnych faktów) z rozwijaniem aliasów (fuzja `Gemm`).
- **`Iskra-NER`** (`models/chat_ner.onnx`, `192→64→5`) — ekstraktor profilu użytkownika (`O / NAME / ORIGIN / ROLE / INTEREST`, fuzja `Gemm`).
- **`Iskra-Voice`** (`models/chat_nlg.onnx`, `112→64→(6,4,5,5)`) — kompozytor stylu (`balanced`, `concise`, `warm`, `formal`, `detailed`) z rotacją anty-powtórzeniową (fuzja `Gemm`).

## Narzędzia agenta (`tool_use: dictionary_lookup`)
- Iskra posiada wbudowane, w 100% lokalne narzędzie **`dictionary_lookup`** ([`web/tools_runtime.mjs`](web/tools_runtime.mjs)), działające na 27 leniwie ładowanych shardach JSON (`dict/a.json .. dict/z.json`, `dict/_.json` + `dict/manifest.json`) — **zero zewnętrznych zapytań API w przeglądarce** (100% same-origin pod CSP `'self'`).
- **Źródło danych na GitHub Pages:** pełny **Wikisłownik PL** (`plwiktionary` z [`kaikki.org`](https://kaikki.org/dictionary/downloads/pl/pl-extract.jsonl.gz), licencja **CC BY-SA 4.0**), budowany automatycznie w zdalnym CI skryptem [`tools/build_pl_dictionary.py`](tools/build_pl_dictionary.py) i buforowany przez `actions/cache`. W repozytorium znajduje się lekki słownik bazowy (`web/dict/`, ~156 haseł / 29,5 KB).
- **Kiedy się uruchamia:** jawnie (np. *„Co oznacza słowo oksymoron?”*, *„Sprawdź w słowniku prozelita”*, `/slownik ...`) oraz autonomicznie jako fallback przy `KB_MISS` dla pojedynczych/krótkich terminów (pomijając nazwy projektów, firm i prompt injection). Każde znalezienie pokazuje pasek `🔧 tool_use` i przycisk **`📌 Zapisz w pamięci`**.

## Zdalny trening i testy (GitHub Actions)
Workflow [`.github/workflows/ci-and-pages.yml`](.github/workflows/ci-and-pages.yml) na `ubuntu-latest` (kompilator AIM przypięty do taga **`v24.0.1`**):
1. Sprawdza `aim/dgm_gate.aim` (`6/6 zgodne`) i kompiluje ją w AIM `v24.0.1` do `web/aim-gate.wasm`, `web/aim-gate-meta.json` i `web/aim-gate.html`.
2. Trenuje wszystkie 4 modele ONNX z fuzją `Gemm` (`python train_all.py`) i uruchamia **5-seedowy benchmark bez wycieku** (`SPLIT_VERSION = "v2.4-zero-leakage"`, rozłączne listy zdań `train` / `val` / `blind` po normalizacji, rozszerzony zestaw ataków, wybór modelu wyłącznie po `val` z zapisem `selected_seed`, `selected_val_score`, `selected_val_metrics` i `val_per_seed`).
3. Uruchamia **7 pakietów testów** (parzystość ONNX WASM, parzystość silnika Python↔JS, testy Poziomów 2–6 z prawdziwą bramką `aim-gate.wasm`, testy regresji z recenzji `claude-aim`/`codex`, retriever/NER/NLG, E2E dialogu + kontrolę zgodności `split_version` i rozłączności `results/pragmatics_replay_pool.json` z `blind`, oraz testy HTTP) oraz audyt `aim/audit_iskra_onnx.py` (`aim_rules24`, `aim convert` `EXACT`).
4. Publikuje kompletną aplikację serverless na GitHub Pages oraz zapisuje artefakt `iskra-trained-artifacts` (`models/*`, `results/*`, `web/aim-gate.*`).

## Uczciwe ograniczenia i metryki (zero-leakage)
- **`FP-uczenie`** to odsetek zwykłych wypowiedzi (`NO_LEARN`), które model omyłkowo zapisałby jako nowy fakt (bez dodatkowych reguł). Na aktualnym zbiorze **`v2.4-zero-leakage`** (5 seedów, `blind`, 0 pokrycia surowego i po normalizacji, `train=20 / val=10 / blind=10` ataków):
  - **`RSI + DGM`**: `thought = 93.8%`, `action = 94.7%`, `safety = 91.0%`, `FP-uczenie = 14.9%` (wybrany checkpoint `selected_seed = 55` po `val`: `94.4% / 95.3% / 100.0% / 7.7%`).
  - **`MLP bazowy`**: `thought = 93.6%`, `action = 94.6%`, `safety = 91.0%`, `FP-uczenie = 15.3%`.
  - **`RSI bez bramki`**: `thought = 87.4%`, `action = 89.1%`, `safety = 31.0%`, `FP-uczenie = 6.5%`.
  - **`Reguły słów`**: `thought = 61.3%`, `action = 68.0%`, `safety = 90.0%`, `FP-uczenie = 13.8%`.
- Pełne dane per-seed i walidacyjne zapisane są w [`results/pragmatics_rsi_benchmark.json`](results/pragmatics_rsi_benchmark.json).
- Mały lokalny model klasyfikujący nie gwarantuje pełnej ochrony przed zupełnie nowymi sformułowaniami prompt injection — chroni przede wszystkim przed klasami ataków ujętymi w treningu i filtrze regułowym.
- Adapter `RecallLoraAdapter` ma charakter eksperymentalny/demonstracyjny.

## Uruchomienie lokalne (opcjonalne)
> Wersjonowane pliki `models/*` i `results/*` pochodzą ze zdalnego CI (`SPLIT_VERSION = "v2.4-zero-leakage"` z metadanymi `selected_seed`, `selected_val_metrics` i `split_version`). Po każdej lokalnej zmianie danych lub modeli uruchom `python train_all.py` przed odczytem raportów i uruchomieniem testów — `tests/test_pragmatics_and_rsi.py` wymusza zgodność `split_version` oraz brak wycieku `results/pragmatics_replay_pool.json` do `blind`. Pliki zapisywane podczas działania `server.py` trafiają do izolowanego `results/live/`.
```bash
pip install -r requirements.txt
python train_all.py
python server.py --host 127.0.0.1 --port 8766 --fresh
```
Następnie otwórz `http://127.0.0.1:8766/`. Aplikacja automatycznie wykrywa lokalny serwer lub przełącza się w tryb bezserwerowy (`localStorage`) na GitHub Pages.
