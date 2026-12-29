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

## Zdalny trening i testy (GitHub Actions)
Workflow [`.github/workflows/ci-and-pages.yml`](.github/workflows/ci-and-pages.yml) na `ubuntu-latest`:
1. Sprawdza `aim/dgm_gate.aim` (`6/6 zgodne`) i kompiluje ją do `web/aim-gate.wasm` + `web/aim-gate.html`.
2. Trenuje wszystkie 4 modele ONNX z fuzją `Gemm` (`python train_all.py`) i uruchamia **5-seedowy benchmark bez wycieku** (rozłączne listy zdań `train` / `val` / `blind`, wybór modelu po `val`).
3. Uruchamia **7 pakietów testów** (parzystość ONNX WASM, parzystość silnika Python↔JS, testy Poziomów 2–6 z prawdziwą bramką `aim-gate.wasm`, testy regresji z recenzji `claude-aim`/`codex`, retriever/NER/NLG, E2E dialogu i testy HTTP) oraz audyt `aim/audit_iskra_onnx.py` (`aim_rules24`, `aim convert` `EXACT`).
4. Publikuje kompletną aplikację serverless na GitHub Pages.

## Uruchomienie lokalne (opcjonalne)
> Przed uruchomieniem `aim/audit_iskra_onnx.py` lokalnie wykonaj `python train_all.py`, aby zaktualizować lokalne pliki `models/*.onnx` (pliki `server.py` podczas pracy trafiają do izolowanego `results/live/`).
```bash
pip install -r requirements.txt
python train_all.py
python server.py --host 127.0.0.1 --port 8766 --fresh
```
Następnie otwórz `http://127.0.0.1:8766/`. Aplikacja automatycznie wykrywa lokalny serwer lub przełącza się w tryb bezserwerowy (`localStorage`) na GitHub Pages.
