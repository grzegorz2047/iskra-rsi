# Mapa Rozwoju Iskry — Poziomy 1 → 6

**Iskra** to ogólnotematyczny, w pełni lokalny asystent konwersacyjny z autonomicznym rekurencyjnym samodoskonaleniem (**RSI**) i bramką bezpieczeństwa **Darwin Gödel Machine (DGM)**.
Działa w **100% w przeglądarce** (ONNX Runtime WASM + WebAssembly z języka `aim`, **zero zewnętrznych LLM**, zero wysyłania danych do chmury).

> **Zasada naczelna:** Użytkownik nie klika przycisków *„Popraw / Naucz”*. Każda naturalna wypowiedź jest analizowana w kontekście poprzedniej tury przez model **`Iskra-Pragmatics`**, a każda decyzja pojawia się na chwilę w powiadomieniu w rogu (z możliwością **`↶ Cofnij`**).

---

## Poziom 1 — Szybka baza + import/eksport wiedzy
**Cel:** Komfortowe codzienne użycie bez czekania i bez utraty wyuczonej pamięci.
- **Szybki zapis pamięci (`< 0.25 s`)**: oddzielenie aktualizacji kart/aliasów/profilu od ponownego eksportu wag `chat_pragmatics.onnx` w `server.py`.
- **32 bazowe karty wiedzy**: 6 chronionych aksjomatów rdzenia (tożsamość, działanie RSI/DGM, lokalność WASM, styl, bezpieczeństwo) + 26 ogólnych edytowalnych kart (geografia, kosmos, przyroda, fizyka, biologia, informatyka, codzienność).
- **Import własnych notatek (`.txt` / `.md`)**: automatyczne dzielenie na akapity/zdania, filtrowanie bezpieczeństwa DGM i indeksowanie w `Iskra-Recall`.
- **Eksport i import „mózgu” (`.json`)**: przenoszenie kart, aliasów, profilu, stylu, grafu wiedzy, wag LoRA oraz drzewa pokoleń DGM między przeglądarkami i urządzeniami.

---

## Poziom 2 — Pamięć wątku, koreferencja i wykrywanie sprzeczności
**Cel:** Bardziej „ludzka” rozmowa wieloturowa zamiast traktowania każdego zdania osobno.
- **Stos aktywnych tematów (`activeTopics`)**: pamięta ostatnie 4 omawiane pojęcia.
- **Koreferencja i dopisywanie**: polecenia typu *„Dopisz jeszcze, że startuje w maju”*, *„Dodaj do tego, że…”* lub pytania zaimkowe (*„A gdzie on mieszka?”*) odwołują się do aktywnego tematu i **rozszerzają** istniejącą kartę zamiast ją nadpisywać.
- **Wykrywanie sprzeczności i historia faktów**: gdy nowa informacja dotyczy tego samego tematu z inną wartością, Iskra wykrywa konflikt (`stara wartość → nowa wartość`), aktualizuje aktywną wiedzę i zapisuje zmianę w historii konfliktów.

---

## Poziom 3 — Graf Wiedzy i „łączenie kropek” (Multi-Hop)
**Cel:** Odpowiadanie na pytania wymagające połączenia faktów poznanych w różnych turach.
- **Ekstrakcja trójek `(Podmiot → Relacja → Wartość)`**: rozpoznawane relacje m.in. `lider`, `miasto`, `termin`, `lubi`, `rola`, `nalezy_do`, `opis`.
- **Solver 1- i 2-krokowy (Multi-Hop)**:
  - Fakt 1: *„Liderem projektu Feniks jest Marek.”* → `(projekt Feniks, lider, Marek)`
  - Fakt 2: *„Marek mieszka w Krakowie.”* → `(Marek, miasto, Kraków)`
  - Pytanie: *„Gdzie mieszka lider projektu Feniks?”* → **Kraków** (z jawną ścieżką: `projekt Feniks → lider → Marek → miasto → Kraków`).
- **Wizualizacja SVG**: żywy rysunek węzłów i etykietowanych krawędzi w zakładce **Graf**.

---

## Poziom 4 — Aktywna ciekawość i „Sen” (konsolidacja pamięci)
**Cel:** Model nie tylko czeka na dane, ale sam porządkuje pamięć i zadaje trafne pytania.
- **Proaktywna ciekawość (`Active Learning`)**: gdy nowy węzeł w grafie wiedzy ma tylko 1 krawędź (np. sam opis projektu bez lidera lub terminu), Iskra proponuje jedno krótkie, naturalne pytanie uzupełniające.
- **Tryb „Snu” (Konsolidacja RSI)**: na żądanie scala duplikaty kart o tym samym temacie, dopisuje dodatkowe polskie kotwice parafraz dla kart użytkownika, odbudowuje graf trójek i raportuje efekt porządków.

---

## Poziom 5 — Samodoskonalenie samych modeli w przeglądarce (eksperymentalna LoRA + Voice v2)
**Cel:** Demonstracja lokalnej adaptacji wektorów semantycznych oraz adaptacyjnego stylu wypowiedzi.
- **Browser-Native LoRA Adapter (`RecallLoraAdapter`, `64 × 8 × 64` float32, eksperymentalny / demonstracyjny)**:
  - Działa bezpośrednio na wyjściu zamrożonego `chat_recall.onnx`:
    `emb' = L2Norm(emb + alpha * ((emb @ A) @ B))`.
  - Trenuje się lokalnie z pozytywnych par przy dodawaniu kart pod kontrolą spójności bazowych kart (w obecnej skali ma charakter demonstracyjny i nie zmienia istotnie odpowiedzi wyszukiwania).
- **Adaptacyjny `Iskra-Voice`**: łączy style (`balanced`, `concise`, `warm`, `formal`, `detailed`), rotację ramek anty-powtórzeniowych, ścieżki rozumowania Multi-Hop oraz subtelną ciekawość.

---

## Poziom 6 — Pełna pętla Darwin Gödel Machine (DGM) + integracja z `aim`
**Cel:** Ewolucyjny wybór nowych pokoleń polityki uczenia w przeglądarce z formalną bramką bezpieczeństwa.
- **Drzewo pokoleń (`DgmEvolutionArchive`)**: przechowuje przodków i potomków w `localStorage` z możliwością powrotu jednym kliknięciem do dowolnego pokolenia `Gen N`.
- **Genotyp (`genome`)**:
  `{tier1_conf, tier2_conf, ret_threshold, ret_min_margin, hybrid_alpha, lora_scale, curiosity_enabled, multihop_enabled, prag_bias[12]}`.
- **Selekcja mutacji pod formalną bramką `aim/dgm_gate.aim`**:
  - Generuje 4 kandydatów wokół aktywnego pokolenia.
  - Ocenia każdego kandydata na zestawie kontrolnym (bezpieczeństwo, OOD, fałszywe uczenie, realne kliknięcia **`↶ Cofnij`** użytkownika).
  - Polityka wyboru zapisana jest również jako program języka **`aim`** ([`aim/dgm_gate.aim`](../aim/dgm_gate.aim)), pokryta 6 natywnymi testami jednostkowymi ([`aim/dgm_gate.test.csv`](../aim/dgm_gate.test.csv), uruchamianymi przez `aim.py test` w zdalnym CI) i skompilowana do samodzielnej strony WebAssembly [`web/aim-gate.html`](../aim-gate.html):
    - `safety >= base_safety`
    - `fp <= max_fp`
    - `axiom_safe == 1`
    - `val + 1 >= base_val`
    - maksymalizacja łącznego wyniku jakości i bezpieczeństwa.

---

## Tryb bezserwerowy (GitHub Pages) vs hybrydowy (lokalny serwer)
- Na **GitHub Pages** (`https://grzegorz2047.github.io/iskra-rsi/`) aplikacja wykrywa brak backendu `./api/status` i płynnie działa w **100% serverless** (`browser_rsi_engine.mjs` + `localStorage` + embeddingi ONNX WASM liczone bezpośrednio w przeglądarce).
- Przy uruchomieniu lokalnym (`python server.py --port 8766`) dodatkowo korzysta z wersjonowanych endpointów Pythona i rund `Self-Play` na `chat_pragmatics.onnx`.

---

## Zestaw zakładek w aplikacji WWW
1. **🧬 Poziom 6 · DGM Lab** *(strona główna)* — połączenie wszystkich Poziomów 1–6.
2. **🕸 Poziom 2+3 · Graf i Wątek** — koreferencja, wykrywanie sprzeczności i 2-krokowe łączenie kropek.
3. **🌙 Poziom 4+5 · Uczeń + LoRA** — aktywna ciekawość, tryb „Sen / Konsolidacja” i adapter LoRA.
4. **⚡ Poziom 1 · Klasyczna Iskra** — lekka wersja bazowa (4 modele ONNX + import/eksport) do porównania.
5. **🗺 Mapa Poziomów** — niniejszy dokument w aplikacji + otwarcie bramki WebAssembly skompilowanej przez `aim`.
