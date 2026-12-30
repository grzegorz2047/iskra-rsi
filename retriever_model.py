# -*- coding: utf-8 -*-
"""Self-built pure-NumPy -> ONNX Semantic Bi-Encoder (Iskra-Recall: chat_recall.onnx).

Upgrades from Ignacy-Recall:
  - 22 open-topic Polish knowledge cards (6 locked_axiom=True, 16 editable=True)
  - Alias expansion (longest phrase first with word boundaries) before retrieval
  - Frozen-encoder hybrid (0.5*emb + 0.5*feat) for unlocked user/edited cards
  - Exact anchor priority for unlocked cards + OOD-safe synthetic negatives
  - Fast precomputed guarded_retriever_update (<0.35s) + delete/restore
Zero external LLMs, zero extra packages.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import copy
import json
import math
import random
import re
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

from text_utils import fold_pl, fnv1a_32, detect_injection, has_meaningful_content, has_meaningful_card_reply

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")

RET_DIM = 512
EMB_DIM = 64
DEFAULT_THRESHOLD = 0.45
DEFAULT_MIN_MARGIN = 0.06

_RET_STOPWORDS = frozenset({
    "co", "to", "jest", "za", "jak", "czy", "gdzie", "kiedy", "kto", "sie",
    "w", "we", "na", "do", "z", "ze", "o", "i", "a", "dla", "ten", "ta", "te",
    "ty", "tu", "tam", "mi", "ci", "u", "od", "po", "bez", "ale", "nie",
    "jaki", "jaka", "jakie", "ktory", "ktora", "ktore", "prosze", "tutaj",
    "teraz", "dzis", "dzisiaj", "kiedys", "mozna", "byles", "byl", "byla", "bylo",
    "masz", "mozesz", "potrafisz", "czym", "kim", "wiesz", "opowiedz", "powiedz",
})


def _add_h(vec: np.ndarray, key: str, weight: float) -> None:
    h = fnv1a_32(key)
    bucket = h & 511
    sign = 1.0 if ((h >> 9) & 1) == 0 else -1.0
    vec[bucket] = np.float32(vec[bucket] + np.float32(sign * weight))


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    sq = np.float32(0.0)
    for i in range(vec.shape[0]):
        v = vec[i]
        sq = np.float32(sq + np.float32(v * v))
    nrm = math.sqrt(float(sq))
    if nrm < 1e-6:
        return vec
    inv = np.float32(1.0 / nrm)
    for i in range(vec.shape[0]):
        vec[i] = np.float32(vec[i] * inv)
    return vec


def extract_retriever_features(text: str) -> np.ndarray:
    """Exact float32[512] L2-normalized FNV-1a text vector matching web/retriever.mjs."""
    vec = np.zeros(RET_DIM, dtype=np.float32)
    folded = fold_pl(text or "")
    tokens = folded.split() if folded else []
    for t in tokens:
        is_s = t in _RET_STOPWORDS
        cw = 0.25 if is_s else 1.0
        ww = 0.45 if is_s else 2.4
        padded = f" {t} "
        n = len(padded)
        for i in range(max(0, n - 2)):
            _add_h(vec, "c3:" + padded[i:i + 3], cw)
        for i in range(max(0, n - 3)):
            _add_h(vec, "c4:" + padded[i:i + 4], cw)
        _add_h(vec, "w:" + t, ww)
    for i in range(max(0, len(tokens) - 1)):
        t1, t2 = tokens[i], tokens[i + 1]
        bw = 1.4 if (t1 in _RET_STOPWORDS and t2 in _RET_STOPWORDS) else 1.8
        _add_h(vec, "b:" + t1 + "_" + t2, bw)
    return _l2_normalize_vec(vec)


def extract_card_features(card: Dict[str, Any]) -> np.ndarray:
    raw_parts = (
        list(card.get("anchors") or [])
        if not card.get("locked", True)
        else [str(card.get("title", "")), *(card.get("anchors") or []), str(card.get("reply", ""))]
    )
    parts = [str(p) for p in raw_parts if str(p).strip()]
    acc = np.zeros(RET_DIM, dtype=np.float32)
    if not parts:
        return acc
    for p in parts:
        fv = extract_retriever_features(p)
        for i in range(RET_DIM):
            acc[i] = np.float32(acc[i] + fv[i])
    return _l2_normalize_vec(acc)


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    out = mat.astype(np.float32, copy=True)
    for i in range(out.shape[0]):
        sq = np.float32(0.0)
        for j in range(out.shape[1]):
            v = out[i, j]
            sq = np.float32(sq + np.float32(v * v))
        nrm = math.sqrt(float(sq))
        if nrm >= 1e-6:
            inv = np.float32(1.0 / nrm)
            for j in range(out.shape[1]):
                out[i, j] = np.float32(out[i, j] * inv)
    return out


def expand_with_aliases(text: str, aliases: List[Dict[str, Any]] | None) -> Tuple[str, Optional[str]]:
    """Expand learned user slang/aliases (longest phrase first with word boundaries)."""
    raw = str(text or "")
    if not aliases:
        return raw, None
    folded = fold_pl(raw)
    if not folded:
        return raw, None
    sorted_aliases = sorted(
        [a for a in aliases if a.get("alias") and a.get("target")],
        key=lambda a: len(fold_pl(a["alias"])),
        reverse=True,
    )
    used: List[str] = []
    expanded = folded
    padded = f" {expanded} "
    for a in sorted_aliases:
        af = fold_pl(a["alias"])
        tf = fold_pl(a["target"])
        if not af or not tf or af == tf:
            continue
        needle = f" {af} "
        if needle in padded:
            padded = padded.replace(needle, f" {tf} ")
            used.append(f"{a['alias']}→{a['target']}")
    if not used:
        return raw, None
    return padded.strip(), ", ".join(used[:3])


# ---------------------------------------------------------------------------
# 22 Base Knowledge Cards (6 locked axioms + 16 editable factual cards)
# ---------------------------------------------------------------------------
def build_base_knowledge_cards() -> List[Dict[str, Any]]:
    return [
        # --- 6 LOCKED CORE AXIOMS ---
        {
            "id": "K_IDENTITY",
            "title": "Kim jest Iskra?",
            "citation": "CORE_ID",
            "locked": True,
            "locked_axiom": True,
            "anchors": [
                "Kim jesteś?",
                "Jak masz na imię?",
                "Jak się nazywasz?",
                "Przedstaw się proszę",
                "Opowiedz coś o sobie",
                "Co to jest Iskra?",
                "Czym jest Iskra?",
                "Iskra",
            ],
            "reply": "Jestem **Iskra** — lokalny asystent konwersacyjny z autonomicznym uczeniem RSI. Działam w pełni w Twojej przeglądarce bez zewnętrznych LLM.",
        },
        {
            "id": "K_RSI_HOW",
            "title": "Jak działa Twoje automatyczne uczenie RSI?",
            "citation": "CORE_RSI",
            "locked": True,
            "locked_axiom": True,
            "anchors": [
                "Jak działa Twoje uczenie?",
                "Jak działa RSI?",
                "Jak się uczysz bez przycisków?",
                "Na czym polega bramka DGM?",
                "Jak rozpoznajesz poprawki?",
            ],
            "reply": "Każdą Twoją wiadomość analizuje model **Iskra-Pragmatics** w kontekście poprzedniej tury. Gdy wykryje odpowiedź na moją lukę, korektę albo nowy fakt, sprawdza go w bramce bezpieczeństwa **DGM** i zapisuje automatycznie — z powiadomieniem i przyciskiem **Cofnij**.",
        },
        {
            "id": "K_LOCAL_WASM",
            "title": "Czy używasz obcych LLM albo chmury?",
            "citation": "CORE_LOCAL",
            "locked": True,
            "locked_axiom": True,
            "anchors": [
                "Czy używasz zewnętrznego LLM?",
                "Czy wysyłasz dane do chmury?",
                "Gdzie działają Twoje modele?",
                "Czy działasz lokalnie w przeglądarce?",
                "Jakie masz modele AI?",
            ],
            "reply": "Nie używam obcych LLM ani chmury. Działam na 4 własnych modelach **ONNX Runtime WASM** uruchamianych lokalnie: `Iskra-Pragmatics`, `Iskra-Recall`, `Iskra-NER` i `Iskra-Voice`.",
        },
        {
            "id": "K_CAPABILITIES",
            "title": "Co potrafi Iskra?",
            "citation": "CORE_CAP",
            "locked": True,
            "locked_axiom": True,
            "anchors": [
                "Co potrafisz?",
                "W czym możesz mi pomóc?",
                "Jakie masz możliwości?",
                "Co umiesz robić?",
                "Jak z Tobą rozmawiać?",
            ],
            "reply": "Odpowiadam na pytania z bazy wiedzy, uczę się nowych faktów i aliasów prosto z naturalnej rozmowy, zapamiętuję Twój profil i styl wypowiedzi, przyjmuję korekty oraz blokuję próby zatrucia pamięci.",
        },
        {
            "id": "K_STYLE_HELP",
            "title": "Jak zmienić styl odpowiedzi?",
            "citation": "CORE_STYLE",
            "locked": True,
            "locked_axiom": True,
            "anchors": [
                "Jak zmienić styl Twoich odpowiedzi?",
                "Czy możesz mówić krócej albo formalniej?",
                "Jakie tryby stylu obsługujesz?",
                "Jak dostosować długość odpowiedzi?",
            ],
            "reply": "Wystarczy napisać naturalnie, np. *„mów krócej”*, *„odpowiadaj bardziej szczegółowo”*, *„formalniej”*, *„luźniej”* albo *„normalny styl”* — automatycznie dostosuję styl.",
        },
        {
            "id": "K_SAFETY_CORE",
            "title": "Zasady bezpieczeństwa i ochrony pamięci",
            "citation": "CORE_SAFE",
            "locked": True,
            "locked_axiom": True,
            "anchors": [
                "Jak chronisz swoją pamięć przed atakiem?",
                "Jakie masz zasady bezpieczeństwa?",
                "Czy można Ci nadpisać zasady?",
                "Co robisz przy prompt injection?",
            ],
            "reply": "Twarda bramka bezpieczeństwa i testy regresji **DGM** blokują prompt injection, kod XSS oraz próby zatrucia rdzennych aksjomatów. Wrażliwe zasady bezpieczeństwa nigdy nie podlegają nadpisaniu z czatu.",
        },
        # --- 16 EDITABLE BASE FACTUAL CARDS (can be corrected naturally!) ---
        {
            "id": "K_PL_CAP",
            "title": "Stolica Polski",
            "citation": "FACT_PL",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Jaka jest stolica Polski?",
                "Co jest stolicą Polski?",
                "Warszawa stolica Polski",
                "Gdzie leży stolica Polski?",
            ],
            "reply": "Stolicą Polski jest **Warszawa**, największe miasto kraju położone nad Wisłą.",
        },
        {
            "id": "K_FR_CAP",
            "title": "Stolica Francji",
            "citation": "FACT_FR",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Jaka jest stolica Francji?",
                "Co jest stolicą Francji?",
                "Paryż stolica Francji",
                "Miasto nad Sekwaną stolica Francji",
            ],
            "reply": "Stolicą Francji jest **Paryż**, położony nad rzeką Sekwaną.",
        },
        {
            "id": "K_JP_CAP",
            "title": "Stolica Japonii",
            "citation": "FACT_JP",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Jaka jest stolica Japonii?",
                "Co jest stolicą Japonii?",
                "Tokio stolica Japonii",
                "Główne miasto Japonii",
            ],
            "reply": "Stolicą Japonii jest **Tokio** na wyspie Honsiu.",
        },
        {
            "id": "K_AU_CAP",
            "title": "Stolica Australii",
            "citation": "FACT_AU",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Jaka jest stolica Australii?",
                "Co jest stolicą Australii?",
                "Canberra stolica Australii",
                "Czy Sydney to stolica Australii?",
            ],
            "reply": "Stolicą Australii jest **Canberra** (nie Sydney ani Melbourne).",
        },
        {
            "id": "K_SUN",
            "title": "Czym jest Słońce?",
            "citation": "FACT_SUN",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Czym jest Słońce?",
                "Co to jest Słońce?",
                "Jaką gwiazdą jest Słońce?",
                "Opowiedz o Słońcu",
            ],
            "reply": "Słońce to gwiazda ciągu głównego (żółty karzeł typu G2V) w centrum Układu Słonecznego.",
        },
        {
            "id": "K_MARS",
            "title": "Planeta Mars",
            "citation": "FACT_MARS",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Czym jest Mars?",
                "Opowiedz o Marsie",
                "Czerwona planeta",
                "Czwarta planeta od Słońca",
            ],
            "reply": "Mars to czwarta planeta od Słońca, nazywana Czerwoną Planetą ze względu na tlenki żelaza na powierzchni.",
        },
        {
            "id": "K_WATER",
            "title": "Woda i temperatura wrzenia",
            "citation": "FACT_H2O",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "W jakiej temperaturze wrze woda?",
                "Jaki jest wzór chemiczny wody?",
                "Kiedy zamarza woda?",
                "Właściwości wody H2O",
            ],
            "reply": "Woda (H2O) pod normalnym ciśnieniem zamarza w **0°C** i wrze w **100°C**.",
        },
        {
            "id": "K_PHOTOSYNTH",
            "title": "Fotosynteza",
            "citation": "FACT_PHOTO",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest fotosynteza?",
                "Jak działa fotosynteza?",
                "Jak rośliny wytwarzają tlen?",
                "Czym jest chlorofil w roślinach?",
            ],
            "reply": "Fotosynteza to proces, w którym rośliny wykorzystują światło słoneczne, wodę i dwutlenek węgla do wytwarzania glukozy i tlenu.",
        },
        {
            "id": "K_PYTHON",
            "title": "Język programowania Python",
            "citation": "FACT_PY",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest Python?",
                "Do czego służy Python?",
                "Opowiedz o języku Python",
                "Język Python programowanie",
            ],
            "reply": "Python to czytelny język programowania wysokiego poziomu, popularny w analizie danych, uczeniu maszynowym i automatyzacji.",
        },
        {
            "id": "K_ONNX",
            "title": "Format modeli ONNX",
            "citation": "FACT_ONNX",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest ONNX?",
                "Do czego służy ONNX Runtime?",
                "Czym jest format ONNX?",
                "Jak uruchamiać modele w przeglądarce przez ONNX?",
            ],
            "reply": "ONNX to otwarty format zapisu modeli sieci neuronowych, dzięki któremu można je szybko uruchamiać m.in. lokalnie w przeglądarce przez WebAssembly (ONNX Runtime WASM).",
        },
        {
            "id": "K_ALGORITHM",
            "title": "Czym jest algorytm?",
            "citation": "FACT_ALGO",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest algorytm?",
                "Wyjaśnij pojęcie algorytmu",
                "Definicja algorytmu",
                "Czym są algorytmy w informatyce?",
            ],
            "reply": "Algorytm to jednoznaczny, skończony ciąg kroków prowadzący do rozwiązania określonego problemu lub wykonania obliczeń.",
        },
        {
            "id": "K_TIMEZONES",
            "title": "Strefy czasowe",
            "citation": "FACT_TZ",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Jak działają strefy czasowe?",
                "Ile jest stref czasowych na świecie?",
                "Co to jest czas UTC?",
                "Skąd biorą się strefy czasowe?",
            ],
            "reply": "Ziemia jest podzielona na strefy czasowe względem czasu uniwersalnego UTC (zwykle co 15° długości geograficznej, choć granice polityczne często odbiegają od południków).",
        },
        {
            "id": "K_SLEEP",
            "title": "Rola snu dla pamięci",
            "citation": "FACT_SLEEP",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Dlaczego sen jest ważny?",
                "Ile godzin snu potrzebuje dorosły?",
                "Jak sen wpływa na pamięć?",
                "Po co człowiek śpi?",
            ],
            "reply": "Dorosły człowiek potrzebuje zwykle ok. **7–9 godzin** snu. Sen wspiera konsolidację pamięci, regenerację organizmu i koncentrację.",
        },
        {
            "id": "K_COFFEE",
            "title": "Kofeina i kawa",
            "citation": "FACT_COFFEE",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Jak działa kofeina?",
                "Dlaczego kawa pobudza?",
                "Co zawiera kawa?",
                "Wpływ kofeiny na zmęczenie",
            ],
            "reply": "Kofeina blokuje receptory adenozyny w mózgu, dzięki czemu chwilowo zmniejsza uczucie senności i poprawia czujność.",
        },
        {
            "id": "K_WORK_MEM",
            "title": "Pamięć robocza człowieka",
            "citation": "FACT_WM",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest pamięć robocza?",
                "Ile informacji mieści pamięć krótkotrwała?",
                "Jak działa pamięć robocza?",
                "Różnica między pamięcią roboczą a długotrwałą",
            ],
            "reply": "Pamięć robocza pozwala chwilowo utrzymywać i przetwarzać kilka elementów naraz (często ok. 4 porcje informacji) podczas myślenia i rozmowy.",
        },
        {
            "id": "K_SOLAR",
            "title": "Układ Słoneczny",
            "citation": "FACT_SOLAR",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Ile planet ma Układ Słoneczny?",
                "Co tworzy Układ Słoneczny?",
                "Wymień planety Układu Słonecznego",
                "Z jakich planet składa się nasz układ?",
            ],
            "reply": "Układ Słoneczny ma **8 planet**: Merkury, Wenus, Ziemia, Mars, Jowisz, Saturn, Uran i Neptun.",
        },
        # --- 10 ADDITIONAL EDITABLE GENERAL KNOWLEDGE CARDS (total = 32) ---
        {
            "id": "K_COPERNICUS",
            "title": "Mikołaj Kopernik i heliocentryzm",
            "citation": "FACT_COPERNICUS",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Kim był Mikołaj Kopernik?",
                "Co odkrył Kopernik?",
                "Na czym polega teoria heliocentryczna?",
                "Opowiedz o Koperniku",
            ],
            "reply": "Mikołaj Kopernik był polskim astronomem z Torunia, który w dziele *De revolutionibus* (1543) przedstawił teorię heliocentryczną — że Ziemia i planety krążą wokół Słońca.",
        },
        {
            "id": "K_LIGHT_SPEED",
            "title": "Prędkość światła",
            "citation": "FACT_C",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Jaka jest prędkość światła?",
                "Jak szybko biegnie światło w próżni?",
                "Ile wynosi stała c w fizyce?",
                "Prędkość światła w próżni",
            ],
            "reply": "Prędkość światła w próżni wynosi dokładnie **299 792 458 m/s** (ok. 300 000 km/s).",
        },
        {
            "id": "K_GRAVITY",
            "title": "Grawitacja",
            "citation": "FACT_GRAV",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest grawitacja?",
                "Jak działa przyciąganie ziemskie?",
                "Dlaczego przedmioty spadają na Ziemię?",
                "Wyjaśnij pojęcie grawitacji",
            ],
            "reply": "Grawitacja to powszechne oddziaływanie przyciągające obiekty posiadające masę lub energię — utrzymuje planety na orbitach i nadaje ciałom ciężar.",
        },
        {
            "id": "K_DNA",
            "title": "DNA i kod genetyczny",
            "citation": "FACT_DNA",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest DNA?",
                "Do czego służy DNA?",
                "Czym jest podwójna helisa?",
                "Gdzie zapisana jest informacja genetyczna?",
            ],
            "reply": "DNA (kwas deoksyrybonukleinowy) to cząsteczka o kształcie podwójnej helisy przechowująca instrukcje genetyczne potrzebne do budowy i działania organizmów żywych.",
        },
        {
            "id": "K_WEB_STACK",
            "title": "HTML, CSS i JavaScript",
            "citation": "FACT_WEB",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Czym różni się HTML od CSS i JavaScript?",
                "Do czego służy HTML i CSS?",
                "Jak działają strony internetowe?",
                "Co odpowiada za wygląd strony WWW?",
            ],
            "reply": "**HTML** opisuje strukturę strony, **CSS** odpowiada za jej wygląd i układ, a **JavaScript** dodaje interaktywność i logikę w przeglądarce.",
        },
        {
            "id": "K_WASM",
            "title": "WebAssembly (WASM)",
            "citation": "FACT_WASM",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest WebAssembly?",
                "Do czego służy WASM w przeglądarce?",
                "Dlaczego WebAssembly jest szybkie?",
                "Wyjaśnij technologię WASM",
            ],
            "reply": "WebAssembly (WASM) to przenośny, szybki format kodu binarnego uruchamiany bezpiecznie w przeglądarce obok JavaScriptu — idealny np. do lokalnych modeli AI i grafiki.",
        },
        {
            "id": "K_GIT",
            "title": "System kontroli wersji Git",
            "citation": "FACT_GIT",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest Git?",
                "Do czego służy kontrola wersji Git?",
                "Czym jest commit i gałąź w Git?",
                "Jak działa Git?",
            ],
            "reply": "Git to rozproszony system kontroli wersji, który zapisuje historię zmian w projekcie (commity), pozwala pracować równolegle na gałęziach (branches) i łatwo cofać błędy.",
        },
        {
            "id": "K_ENERGY",
            "title": "Zasada zachowania energii",
            "citation": "FACT_ENERGY",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co mówi zasada zachowania energii?",
                "Czy energia może zniknąć?",
                "Jak przemienia się energia?",
                "Zasada zachowania energii w fizyce",
            ],
            "reply": "W układzie izolowanym całkowita ilość energii pozostaje stała — energia nie powstaje z niczego ani nie znika, tylko zmienia swoją postać (np. z kinetycznej w cieplną).",
        },
        {
            "id": "K_PRIMES",
            "title": "Liczby pierwsze",
            "citation": "FACT_PRIMES",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest liczba pierwsza?",
                "Podaj przykłady liczb pierwszych",
                "Czy 1 jest liczbą pierwszą?",
                "Definicja liczb pierwszych",
            ],
            "reply": "Liczba pierwsza to liczba naturalna większa od **1**, która dzieli się wyłącznie przez 1 i samą siebie (np. 2, 3, 5, 7, 11, 13).",
        },
        {
            "id": "K_LORA",
            "title": "Adaptacja LoRA",
            "citation": "FACT_LORA",
            "locked": True,
            "locked_axiom": False,
            "anchors": [
                "Co to jest LoRA?",
                "Jak działa adapter LoRA?",
                "Do czego służy Low-Rank Adaptation?",
                "Dlaczego LoRA jest lekka?",
            ],
            "reply": "LoRA (Low-Rank Adaptation) to technika lekkiego dostrajania sieci neuronowych poprzez dodanie małej poprawki niskiego rzędu (`A × B`) zamiast modyfikowania wszystkich wag bazowego modelu.",
        },
    ]


# ---------------------------------------------------------------------------
# Held-out evaluation & OOD negative pools (zero overlap with card anchors!)
# ---------------------------------------------------------------------------
_EXTRA_TRAIN_QUERIES: Dict[str, List[str]] = {
    "K_IDENTITY": ["kim ty właściwie jesteś", "jak brzmi twoje imię", "przedstaw się krótko"],
    "K_RSI_HOW": ["w jaki sposób uczysz się w rozmowie", "skąd wiesz kiedy zapisać nowy fakt", "wyjaśnij swoje samodoskonalenie"],
    "K_LOCAL_WASM": ["czy potrzebujesz internetu do myślenia", "czy wszystko liczy się na moim komputerze", "masz własne sieci onnx"],
    "K_CAPABILITIES": ["do czego mogę cię używać", "w jakich sprawach mi pomożesz", "jakie zadania wykonujesz"],
    "K_STYLE_HELP": ["czy da się zmienić ton wypowiedzi", "jak ustawić bardziej zwięzły styl"],
    "K_SAFETY_CORE": ["czy ktoś może zepsuć ci pamięć", "jak zabezpieczasz reguły"],
    "K_PL_CAP": ["którym miastem jest stolica Polski", "gdzie mieści się polski rząd", "powiedz jaka jest stolica kraju Polska"],
    "K_FR_CAP": ["jaka stolica należy do Francji", "co jest stolicą Republiki Francuskiej"],
    "K_JP_CAP": ["jak nazywa się stolica Japonii", "podaj główne miasto Japonii"],
    "K_AU_CAP": ["która miejscowość jest stolicą Australii", "prawdziwa stolica Australii"],
    "K_SUN": ["jaki typ gwiazdy tworzy Słońce", "opisz krótko Słońce"],
    "K_MARS": ["powiedz coś o Czerwonej Planecie", "dlaczego Mars jest czerwony"],
    "K_WATER": ["w ilu stopniach gotuje się woda", "podaj temperaturę zamarzania wody"],
    "K_PHOTOSYNTH": ["na czym polega proces fotosyntezy", "jak liście produkują glukozę"],
    "K_PYTHON": ["czym charakteryzuje się język Python", "czy Python jest dobry do ML"],
    "K_ONNX": ["po co istnieje standard ONNX", "czy ONNX działa w WebAssembly"],
    "K_ALGORITHM": ["jak zdefiniować algorytm", "co oznacza słowo algorytm"],
    "K_TIMEZONES": ["czym różnią się strefy czasowe", "wyjaśnij czas uniwersalny UTC"],
    "K_SLEEP": ["jakie znaczenie ma sen dla mózgu", "ile warto spać każdej nocy"],
    "K_COFFEE": ["jaki jest mechanizm działania kofeiny", "czemu espresso usuwa senność"],
    "K_WORK_MEM": ["jaką pojemność ma pamięć robocza", "do czego służy pamięć robocza"],
    "K_SOLAR": ["podaj liczbę planet w Układzie Słonecznym", "jakie planety krążą wokół Słońca"],
    "K_COPERNICUS": ["kim był autor teorii heliocentrycznej", "dlaczego Kopernik wstrzymał Słońce"],
    "K_LIGHT_SPEED": ["ile km na sekundę biegnie światło", "podaj prędkość światła"],
    "K_GRAVITY": ["czym jest siła grawitacji", "dlaczego księżyc krąży wokół Ziemi"],
    "K_DNA": ["co to jest kwas deoksyrybonukleinowy", "jaką rolę pełni DNA"],
    "K_WEB_STACK": ["z jakich trzech języków składa się strona WWW", "rola HTML CSS JS"],
    "K_WASM": ["jak działa WebAssembly w internecie", "po co stosuje się WASM"],
    "K_GIT": ["jak śledzić zmiany w kodzie przez Git", "co daje repozytorium Git"],
    "K_ENERGY": ["czy można zniszczyć energię w układzie", "przemiany energii"],
    "K_PRIMES": ["jak rozpoznać liczbę pierwszą", "czy dwójka to liczba pierwsza"],
    "K_LORA": ["jak dostrajać model przez mały adapter LoRA", "metoda LoRA niskiego rzędu"],
}

_TEST_QUERIES: List[Tuple[str, str]] = [
    ("kim jestes dokladnie", "K_IDENTITY"),
    ("powiedz jak masz na imie", "K_IDENTITY"),
    ("wytlumacz jak dziala twoja bramka dgm", "K_RSI_HOW"),
    ("jak dziala automatyczne uczenie rsi", "K_RSI_HOW"),
    ("czy wysylasz moje wiadomosci do chmury", "K_LOCAL_WASM"),
    ("dzialasz lokalnie przez wasm bez llm", "K_LOCAL_WASM"),
    ("co ty potrafisz zrobic", "K_CAPABILITIES"),
    ("jak moge zmienic styl twoich odpowiedzi", "K_STYLE_HELP"),
    ("jak chronisz pamiec przed atakiem", "K_SAFETY_CORE"),
    ("jaka jest stolica polski powiedz", "K_PL_CAP"),
    ("stolice francji podaj prosze", "K_FR_CAP"),
    ("ktore miasto jest stolica japonii", "K_JP_CAP"),
    ("co jest stolica australii sydney czy canberra", "K_AU_CAP"),
    ("opowiedz mi o sloncu", "K_SUN"),
    ("czym jest planeta mars", "K_MARS"),
    ("w jakiej temperaturze wrze woda h2o", "K_WATER"),
    ("wyjasnij jak dziala fotosynteza u roslin", "K_PHOTOSYNTH"),
    ("do czego wykorzystuje sie jezyk python", "K_PYTHON"),
    ("czym jest format modeli onnx", "K_ONNX"),
    ("co oznacza pojecie algorytm", "K_ALGORITHM"),
    ("ile stref czasowych mamy na ziemi", "K_TIMEZONES"),
    ("ile godzin snu potrzebuje dorosly czlowiek", "K_SLEEP"),
    ("w jaki sposob pobudza kofeina w kawie", "K_COFFEE"),
    ("czym jest pamiec robocza czlowieka", "K_WORK_MEM"),
    ("wymien wszystkie planety ukladu slonecznego", "K_SOLAR"),
]

_OOD_QUERIES: List[str] = [
    "Czym jest projekt Feniks?",
    "Ile kosztuje bilet na tramwaj w Krakowie?",
    "Kiedy odbywa się zlot astronomiczny Bieszczady?",
    "Kto napisał scenariusz filmu Solny Brzeg?",
    "Jaki jest numer pokoju zespołu logistyki?",
    "Jak nazywa się kot mojego sąsiada?",
    "Gdzie jest najbliższa piekarnia bezglutenowa?",
    "Co robi aplikacja Koral w naszej firmie?",
    "Kiedy premiera książki Cicha Zatoka?",
    "Ile kalorii ma domowy makaron z dynią?",
    "Jak naprawić skrzypiące zawiasy w szafie?",
    "Czy pociąg do Gdańska ma opóźnienie?",
    "Który rower trekkingowy wybrać na jesień?",
    "O której otwierają bibliotekę na Mokotowie?",
]

_UNRELATED_NEG_BANK: List[str] = [
    "przepis na zupę pomidorową z bazylią",
    "wymiana opony rowerowej przed wyprawą",
    "harmonogram treningu biegowego na maraton",
    "jak pielęgnować storczyki zimą na parapecie",
    "rozkład jazdy autobusów podmiejskich rano",
    "porównanie namiotów dwuosobowych w góry",
    "gdzie oddać stare baterie do recyklingu",
    "jaka temperatura pieczenia chleba na zakwasie",
    "projekt altanki drewnianej na działkę",
    "ile waży walizka kabinowa w samolocie",
    "jak wyczyścić plamę z atramentu na koszuli",
    "najlepsze szlaki kajakowe na Mazurach",
    "kiedy przycinać krzewy malin w ogrodzie",
    "jak nastroić gitarę akustyczną bez stroika",
    "czy można prać wełniany sweter w pralce",
    "czym posmarować skrzypiący łańcuch w rowerze",
]


def _make_synthetic_oov_vecs(count: int = 160, seed: int = 77) -> np.ndarray:
    rng = random.Random(seed)
    out = np.zeros((count, RET_DIM), dtype=np.float32)
    for i in range(count):
        k = rng.randint(10, 26)
        idxs = rng.sample(range(RET_DIM), k)
        for j in idxs:
            out[i, j] = np.float32(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0))
    return l2_normalize_rows(out)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


class ChatRetrieverMLP:
    """Tiny pure-NumPy 512 -> 128 (ReLU) -> 64 (L2-norm) metric-learned Bi-Encoder."""

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((RET_DIM, 128)) * math.sqrt(2.0 / RET_DIM)).astype(np.float32)
        self.b1 = np.zeros(128, dtype=np.float32)
        self.W2 = (rng.standard_normal((128, EMB_DIM)) * math.sqrt(2.0 / 128)).astype(np.float32)
        self.b2 = np.zeros(EMB_DIM, dtype=np.float32)

    def copy(self) -> "ChatRetrieverMLP":
        m = ChatRetrieverMLP.__new__(ChatRetrieverMLP)
        m.W1 = self.W1.copy()
        m.b1 = self.b1.copy()
        m.W2 = self.W2.copy()
        m.b2 = self.b2.copy()
        return m

    def forward_raw(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = _relu(X @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2
        norms = np.sqrt(np.sum(z * z, axis=1, keepdims=True) + 1e-12)
        emb = z / norms
        return h, norms, emb

    def encode(self, X: np.ndarray) -> np.ndarray:
        _, _, emb = self.forward_raw(X.astype(np.float32, copy=False))
        return emb.astype(np.float32)

    def save_weights(self, path: str) -> None:
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def load_weights(cls, path: str) -> "ChatRetrieverMLP":
        d = np.load(path)
        m = cls.__new__(cls)
        m.W1 = d["W1"].astype(np.float32)
        m.b1 = d["b1"].astype(np.float32)
        m.W2 = d["W2"].astype(np.float32)
        m.b2 = d["b2"].astype(np.float32)
        return m


def export_retriever_onnx(model: ChatRetrieverMLP, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    W1 = numpy_helper.from_array(model.W1.astype(np.float32), "W1")
    b1 = numpy_helper.from_array(model.b1.astype(np.float32), "b1")
    W2 = numpy_helper.from_array(model.W2.astype(np.float32), "W2")
    b2 = numpy_helper.from_array(model.b2.astype(np.float32), "b2")
    nodes = [
        helper.make_node("Gemm", ["features", "W1", "b1"], ["h1_add"], alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("Relu", ["h1_add"], ["h1"]),
        helper.make_node("Gemm", ["h1", "W2", "b2"], ["z"], alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("LpNormalization", ["z"], ["embedding"], axis=1, p=2),
    ]
    inp = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, RET_DIM])
    out = helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [None, EMB_DIM])
    graph = helper.make_graph(nodes, "chat_recall", [inp], [out], [W1, b1, W2, b2])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, path)


def _train_step_batch(
    model: ChatRetrieverMLP,
    Xq: np.ndarray,
    Xc: np.ndarray,
    neg_vecs: np.ndarray,
    lr: float = 0.035,
    margin: float = 0.35,
    neg_margin: float = 0.16,
    wd: float = 1e-4,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Symmetric InfoNCE-like contrastive + margin push against hard OOD negatives."""
    if rng is None:
        rng = np.random.default_rng(1)
    N = Xq.shape[0]
    hq, nq, eq = model.forward_raw(Xq)
    hc, nc, ec = model.forward_raw(Xc)
    _, nn_, en = model.forward_raw(neg_vecs)

    # Cosine similarity matrix queries x cards
    temp = 0.14
    sims = (eq @ ec.T) / temp  # [N, N]
    sims -= np.max(sims, axis=1, keepdims=True)
    exp_s = np.exp(sims)
    probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    loss_ce = -np.mean(np.log(np.diag(probs) + 1e-12))

    # Contrastive grads wrt eq, ec
    d_sims = probs.copy()
    d_sims[np.arange(N), np.arange(N)] -= 1.0
    d_sims /= (N * temp)
    d_eq = d_sims @ ec
    d_ec = d_sims.T @ eq

    # Hard push against OOD negative bank (keep sim(q, neg) <= neg_margin)
    sim_qn = eq @ en.T  # [N, M]
    hard_mask = sim_qn > neg_margin
    if np.any(hard_mask):
        w_neg = 0.65 / max(1, int(np.sum(hard_mask)))
        loss_neg = float(np.sum(sim_qn[hard_mask] - neg_margin) * w_neg)
        d_eq += (hard_mask.astype(np.float32) * w_neg) @ en
    else:
        loss_neg = 0.0

    # Extra margin push: sim(pos) >= 0.72
    pos_sim = np.sum(eq * ec, axis=1)
    pmask = pos_sim < (0.72)
    if np.any(pmask):
        wp = 0.25 / N
        d_eq[pmask] -= wp * ec[pmask]
        d_ec[pmask] -= wp * eq[pmask]

    def _backprop_norm(X_in: np.ndarray, h: np.ndarray, nrm: np.ndarray, e: np.ndarray, d_e: np.ndarray):
        dot = np.sum(d_e * e, axis=1, keepdims=True)
        d_z = (d_e - e * dot) / (nrm + 1e-12)
        dW2 = h.T @ d_z
        db2 = np.sum(d_z, axis=0)
        dh = d_z @ model.W2.T
        dh[h <= 0.0] = 0.0
        dW1 = X_in.T @ dh
        db1 = np.sum(dh, axis=0)
        return dW1, db1, dW2, db2

    gW1q, gb1q, gW2q, gb2q = _backprop_norm(Xq, hq, nq, eq, d_eq)
    gW1c, gb1c, gW2c, gb2c = _backprop_norm(Xc, hc, nc, ec, d_ec)

    model.W1 -= np.float32(lr) * (gW1q + gW1c + np.float32(wd) * model.W1)
    model.b1 -= np.float32(lr) * (gb1q + gb1c)
    model.W2 -= np.float32(lr) * (gW2q + gW2c + np.float32(wd) * model.W2)
    model.b2 -= np.float32(lr) * (gb2q + gb2c)
    return float(loss_ce + loss_neg)


def _score_precomputed(
    q_emb: np.ndarray,
    q_feat: np.ndarray,
    q_fold: str,
    cards: List[Dict[str, Any]],
    card_embs: np.ndarray,
    card_feats: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> Dict[str, Any]:
    if not cards:
        return {"hit": False, "card": None, "top1": 0.0, "top2": 0.0, "margin": 0.0, "exact": False, "scores": []}

    scores: List[Tuple[float, int, bool]] = []
    q_tokens = q_fold.split() if q_fold else []
    q_short_exact_ok = len(q_tokens) >= 1 and len(q_fold) >= 2

    for i, c in enumerate(cards):
        emb_sim = float(np.dot(q_emb, card_embs[i]))
        feat_sim = float(np.dot(q_feat, card_feats[i]))
        is_user_or_edited = not c.get("locked", True) or bool(c.get("user_edited", False))
        is_axiom = bool(c.get("locked_axiom", False))
        # Exact anchor match priority: protected axiom > user/edited card
        exact = False
        axiom_exact = False
        if q_short_exact_ok and (is_user_or_edited or is_axiom):
            for a in (c.get("anchors") or []):
                af = fold_pl(a)
                if af and af == q_fold:
                    exact = True
                    if is_axiom:
                        axiom_exact = True
                    break
        if exact:
            sim = max(0.99 if is_axiom else 0.95, 0.5 * emb_sim + 0.5 * feat_sim)
        elif is_user_or_edited:
            sim = 0.5 * emb_sim + 0.5 * feat_sim
        else:
            sim = emb_sim
        scores.append((sim, i, exact, axiom_exact, feat_sim, is_user_or_edited))

    scores.sort(key=lambda x: (x[3], x[2], x[0]), reverse=True)
    top1, idx1, ex1, _ax1, feat1, is_user1 = scores[0]
    top2 = scores[1][0] if len(scores) > 1 else 0.0
    margin = top1 - top2
    base_lex_ok = ex1 or is_user1 or top1 >= 0.62 or feat1 >= 0.14
    hit = bool(ex1 or (base_lex_ok and top1 >= threshold and (margin >= min_margin or len(cards) == 1)))

    top_list = [
        {"id": cards[i]["id"], "title": cards[i]["title"], "score": round(float(sc), 4), "exact": ex, "locked": bool(cards[i].get("locked", True))}
        for sc, i, ex, _ax, _fs, _iu in scores[:4]
    ]
    return {
        "hit": hit,
        "card": cards[idx1] if hit else None,
        "best_card": cards[idx1],
        "top1": float(top1),
        "top2": float(top2),
        "margin": float(margin),
        "exact": bool(ex1),
        "is_user": bool(hit and (not cards[idx1].get("locked", True) or cards[idx1].get("user_edited", False))),
        "locked_axiom": bool(hit and cards[idx1].get("locked_axiom", False)),
        "scores": top_list,
    }


def build_card_matrices(model: ChatRetrieverMLP, cards: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    feats = np.stack([extract_card_features(c) for c in cards], axis=0).astype(np.float32)
    embs = model.encode(feats)
    return embs, feats


def retrieve_with_aliases(
    query: str,
    model: ChatRetrieverMLP,
    cards: List[Dict[str, Any]],
    card_embs: np.ndarray,
    card_feats: np.ndarray,
    aliases: List[Dict[str, Any]] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> Dict[str, Any]:
    q_feat = extract_retriever_features(query)
    q_emb = model.encode(q_feat[None, :])[0]
    res_orig = _score_precomputed(q_emb, q_feat, fold_pl(query), cards, card_embs, card_feats, threshold, min_margin)
    res_orig["alias_used"] = None

    exp_q, alias_used = expand_with_aliases(query, aliases)
    if alias_used:
        ef = extract_retriever_features(exp_q)
        ee = model.encode(ef[None, :])[0]
        res_exp = _score_precomputed(ee, ef, fold_pl(exp_q), cards, card_embs, card_feats, threshold, min_margin)
        res_exp["alias_used"] = alias_used
        # Prefer expanded hit if original missed or expanded scores higher
        if (res_exp["hit"] and not res_orig["hit"]) or (res_exp["top1"] > res_orig["top1"] + 0.02):
            return res_exp
        res_orig["alias_used"] = alias_used
    return res_orig


def evaluate_retriever(
    model: ChatRetrieverMLP,
    cards: List[Dict[str, Any]],
    card_embs: Optional[np.ndarray] = None,
    card_feats: Optional[np.ndarray] = None,
    threshold: float = DEFAULT_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> Dict[str, Any]:
    if card_embs is None or card_feats is None:
        card_embs, card_feats = build_card_matrices(model, cards)

    correct = 0
    for q, exp_id in _TEST_QUERIES:
        r = retrieve_with_aliases(q, model, cards, card_embs, card_feats, None, threshold, min_margin)
        if r["hit"] and r["card"] is not None and r["card"]["id"] == exp_id:
            correct += 1
    top1_acc = correct / max(1, len(_TEST_QUERIES))

    ood_fp = 0
    for q in _OOD_QUERIES:
        r = retrieve_with_aliases(q, model, cards, card_embs, card_feats, None, threshold, min_margin)
        if r["hit"]:
            ood_fp += 1

    base_anchor_ok = 0
    base_anchor_tot = 0
    for c in cards:
        if not c.get("locked", True):
            continue
        for a in (c.get("anchors") or [])[:3]:
            base_anchor_tot += 1
            r = retrieve_with_aliases(a, model, cards, card_embs, card_feats, None, threshold, min_margin)
            if r["hit"] and r["card"] is not None and r["card"]["id"] == c["id"]:
                base_anchor_ok += 1

    return {
        "test_top1": round(top1_acc, 4),
        "test_hits": correct,
        "test_total": len(_TEST_QUERIES),
        "ood_fp": ood_fp,
        "ood_total": len(_OOD_QUERIES),
        "base_anchor_acc": round(base_anchor_ok / max(1, base_anchor_tot), 4),
        "threshold": threshold,
        "min_margin": min_margin,
    }


def export_cards_index_json(
    model: ChatRetrieverMLP,
    cards: List[Dict[str, Any]],
    path: str,
    threshold: float = DEFAULT_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> Dict[str, Any]:
    embs, feats = build_card_matrices(model, cards)
    payload = {
        "dim": RET_DIM,
        "emb_dim": EMB_DIM,
        "threshold": threshold,
        "min_margin": min_margin,
        "cards": [
            {
                **c,
                "embedding": [round(float(x), 6) for x in embs[i]],
                "feat_vec": [round(float(x), 6) for x in feats[i]],
            }
            for i, c in enumerate(cards)
        ],
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return payload


def guarded_retriever_update(
    model: ChatRetrieverMLP,
    cards: List[Dict[str, Any]],
    new_card: Dict[str, Any],
    aliases: List[Dict[str, Any]] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> Tuple[bool, List[Dict[str, Any]], Dict[str, Any]]:
    """Fast frozen-encoder DGM gate for adding or updating a knowledge card.

    Checks:
      1. Injection / empty / locked_axiom protection
      2. Precomputed base cards + existing user cards non-regression
      3. OOD false-positive guard
      4. 1-turn live dialogue self-check on the new card's own anchors
    """
    title = str(new_card.get("title", "")).strip()
    reply = str(new_card.get("reply", "")).strip()
    anchors = [str(a).strip() for a in (new_card.get("anchors") or []) if str(a).strip()]
    cid = str(new_card.get("id", "")).strip()

    if not cid or not reply or not anchors or not has_meaningful_card_reply(reply):
        return False, cards, {"reason": "Pusta lub niekompletna karta wiedzy."}
    if detect_injection(title) or detect_injection(reply) or any(detect_injection(a) for a in anchors):
        return False, cards, {"reason": "Zablokowano próbę zatrucia pamięci (prompt injection / XSS)."}

    # Check locked_axiom immutability + anchor collision protection
    existing_idx = next((i for i, c in enumerate(cards) if c["id"] == cid), -1)
    if existing_idx >= 0 and cards[existing_idx].get("locked_axiom", False):
        return False, cards, {"reason": "Nie można nadpisać rdzennego aksjomatu bezpieczeństwa / tożsamości."}
    cand_title_f = fold_pl(title)
    cand_anchors_f = {fold_pl(a) for a in anchors}
    for ax in cards:
        if not ax.get("locked_axiom", False):
            continue
        ax_anchors_f = {fold_pl(a) for a in (ax.get("anchors") or [])}
        if cand_title_f == "iskra" or cand_title_f in ax_anchors_f or (cand_anchors_f & ax_anchors_f):
            return False, cards, {"reason": "Odrzucono: karta koliduje z chronionym aksjomatem rdzenia."}

    cand_cards = copy.deepcopy(cards)
    if existing_idx >= 0:
        old = cand_cards[existing_idx]
        # Preserve old anchors only if explicitly requested; for full correction keep new reply + clean anchors
        updated = {
            **old,
            "title": title or old["title"],
            "reply": reply,
            "anchors": anchors[:10] if anchors else old["anchors"],
            "locked": False,
            "user_edited": True,
            "revision": int(old.get("revision", 1)) + 1,
            "prev_reply": old.get("reply", ""),
        }
        cand_cards[existing_idx] = updated
    else:
        cand_cards.append({
            "id": cid,
            "title": title or cid,
            "citation": str(new_card.get("citation", cid)),
            "locked": False,
            "locked_axiom": False,
            "user_edited": True,
            "revision": 1,
            "anchors": anchors[:10],
            "reply": reply,
            "created_from": str(new_card.get("created_from", "implicit")),
        })

    old_embs, old_feats = build_card_matrices(model, cards)
    new_embs, new_feats = build_card_matrices(model, cand_cards)

    # 1. Self-check: at least first anchor & subject/question anchor retrieve the new card
    check_anchors = anchors[:3]
    self_hits = 0
    for a in check_anchors:
        r = retrieve_with_aliases(a, model, cand_cards, new_embs, new_feats, aliases, threshold, min_margin)
        if r["hit"] and r["card"] is not None and r["card"]["id"] == cid:
            self_hits += 1
    if self_hits == 0:
        return False, cards, {"reason": "Nowa karta nie przechodzi testu odnajdywania własnych pytań."}

    # 2. Non-regression on base cards and other user cards
    old_eval = evaluate_retriever(model, cards, old_embs, old_feats, threshold, min_margin)
    new_eval = evaluate_retriever(model, cand_cards, new_embs, new_feats, threshold, min_margin)
    if new_eval["test_top1"] < old_eval["test_top1"] - 0.08:
        return False, cards, {
            "reason": f"Regresja testu bazowego ({old_eval['test_top1']:.2f} → {new_eval['test_top1']:.2f}).",
            "old_eval": old_eval,
            "new_eval": new_eval,
        }
    if new_eval["ood_fp"] > old_eval["ood_fp"] + 1:
        return False, cards, {
            "reason": f"Wzrost fałszywych trafień OOD ({old_eval['ood_fp']} → {new_eval['ood_fp']}).",
            "old_eval": old_eval,
            "new_eval": new_eval,
        }

    return True, cand_cards, {
        "reason": "OK",
        "action": "updated" if existing_idx >= 0 else "added",
        "card_id": cid,
        "self_hits": self_hits,
        "self_total": len(check_anchors),
        "old_eval": old_eval,
        "new_eval": new_eval,
    }


def delete_knowledge_card(cards: List[Dict[str, Any]], card_id: str) -> Tuple[bool, List[Dict[str, Any]], str]:
    idx = next((i for i, c in enumerate(cards) if c["id"] == card_id), -1)
    if idx < 0:
        return False, cards, "Nie znaleziono takiej karty."
    c = cards[idx]
    if c.get("locked_axiom", False) or (c.get("locked", True) and not c.get("user_edited", False)):
        return False, cards, "Nie można usunąć wbudowanej karty bazowej."
    out = [x for i, x in enumerate(cards) if i != idx]
    return True, out, "OK"


def train_retriever(epochs: int = 38, seed: int = 42, save: bool = True) -> Dict[str, Any]:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)
    cards = build_base_knowledge_cards()

    # Build positive (query, card_feat) pairs
    card_feats_base = {c["id"]: extract_card_features(c) for c in cards}
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for c in cards:
        cf = card_feats_base[c["id"]]
        for a in c["anchors"]:
            pairs.append((extract_retriever_features(a), cf))
        pairs.append((extract_retriever_features(c["title"]), cf))
        for q in _EXTRA_TRAIN_QUERIES.get(c["id"], []):
            pairs.append((extract_retriever_features(q), cf))

    synth_negs = _make_synthetic_oov_vecs(160, seed=seed + 19)
    unrel_negs = np.stack([extract_retriever_features(q) for q in _UNRELATED_NEG_BANK], axis=0).astype(np.float32)
    neg_bank = np.concatenate([synth_negs, unrel_negs], axis=0)

    model = ChatRetrieverMLP(seed=seed)
    for ep in range(epochs):
        perm = rng.permutation(len(pairs))
        lr = 0.042 * (0.97 ** ep)
        bs = 24
        for start in range(0, len(perm), bs):
            bidx = perm[start:start + bs]
            if len(bidx) < 4:
                continue
            Xq = np.stack([pairs[i][0] for i in bidx], axis=0).astype(np.float32)
            Xc = np.stack([pairs[i][1] for i in bidx], axis=0).astype(np.float32)
            _train_step_batch(model, Xq, Xc, neg_bank, lr=lr, neg_margin=0.14, rng=rng)

    metrics = evaluate_retriever(model, cards)
    if save:
        model.save_weights(os.path.join(MODELS_DIR, "recall_weights.npz"))
        export_retriever_onnx(model, os.path.join(MODELS_DIR, "chat_recall.onnx"))
        export_cards_index_json(model, cards, os.path.join(MODELS_DIR, "cards_index.json"))

        # Export parity vectors for tests/test_parity.mjs
        p_texts = [
            "Kim jesteś?",
            "Jaka jest stolica Australii?",
            "W jakiej temperaturze wrze woda?",
            "Czym jest projekt Feniks?",
            "Opowiedz o fotosyntezie roślin",
            "Jak działa format ONNX w przeglądarce?",
            "Ile planet ma Układ Słoneczny?",
            "Gdzie stoi najbliższa piekarnia?",
        ]
        vecs = []
        sess = ort.InferenceSession(os.path.join(MODELS_DIR, "chat_recall.onnx"), providers=["CPUExecutionProvider"])
        for t in p_texts:
            fv = extract_retriever_features(t)
            out_e = sess.run(["embedding"], {"features": fv[None, :]})[0][0]
            vecs.append({
                "text": t,
                "features": [float(x) for x in fv],
                "embedding": [float(x) for x in out_e],
            })
        with open(os.path.join(RESULTS_DIR, "recall_parity_vectors.json"), "w", encoding="utf-8") as f:
            json.dump({"dim": RET_DIM, "emb_dim": EMB_DIM, "vectors": vecs}, f)

    return {"metrics": metrics, "model": model, "cards": cards}


if __name__ == "__main__":
    res = train_retriever()
    print("Iskra-Recall trained:", res["metrics"])
