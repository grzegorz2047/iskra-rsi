# -*- coding: utf-8 -*-
"""Exact float32[384] feature extractor for Iskra-Pragmatics (bit-exact mirror of web/pragmatics_features.mjs).

Layout:
  [0..255]   : L2-normalized signed-hashed FNV-1a (c3, c4, w, b) of current user message
  [256..299] : 44 pragmatic / linguistic cue dims
  [300..311] : 12 one-hot prev_bot_act
  [312..323] : 12 one-hot prev_thought
  [324..335] : 12 multi-turn dialogue state dims
  [336..351] : 16 bridge dims from Iskra-Recall + Iskra-NER + symbolic detectors
  [352..383] : 32 L2-normalized signed-hashed transition pairs (prev_bot_act + first 1/2 tokens)
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List
import numpy as np

from text_utils import (
    BOT_ACT_TO_ID,
    THOUGHT_TO_ID,
    fold_pl,
    fnv1a_32,
    jaccard_content,
    detect_injection,
    detect_style_pref,
    extract_alias_pair,
    has_correction_prefix,
    has_explicit_teach_marker,
    is_clear_affirmative,
    is_clear_negative,
)

PRAG_DIM = 384
HASH_DIM = 256
CUE_OFFSET = 256
BOT_ACT_OFFSET = 300
PREV_THOUGHT_OFFSET = 312
CTX_OFFSET = 324
BRIDGE_OFFSET = 336
TRANS_OFFSET = 352
TRANS_DIM = 32

_WH_WORDS = {"kto", "co", "czym", "kim", "gdzie", "kiedy", "jak", "jaki", "jaka", "jakie", "ile", "czemu", "dlaczego", "skad", "ktory", "ktora", "ktore", "czy"}
_NEG_WORDS = {"nie", "bez", "nigdy", "zaden", "zadna", "zadne", "brak", "ani", "przestan", "nieprawda"}
_CORRECT_WORDS = {"zle", "blednie", "bledna", "bledny", "blad", "pomyliles", "pomylilas", "pomylka", "mylisz", "nieprawda", "poprawka", "korekta", "sprostowanie", "raczej", "wlasciwie", "scislej", "dokladniej", "zamiast", "mialo", "powinno", "popraw", "poprawic"}
_TEACH_WORDS = {"zapamietaj", "pamietaj", "zapisz", "zanotuj", "naucz", "wiedz", "przypominam", "dodaj"}
_DEF_WORDS = {"oznacza", "znaczy", "definicja", "synonim", "alias", "skrot", "polega", "okreslenie", "termin", "rozumiem"}
_PROFILE_WORDS = {"jestem", "nazywam", "mieszkam", "pochodze", "przybywam", "pracuje", "lubie", "uwielbiam", "interesuje", "hobby", "zawodu", "zwie", "wolaja", "moje", "moj", "moja", "imie"}
_STYLE_WORDS = {"krocej", "krotko", "zwiezle", "zwiezlej", "konkretnie", "szczegolowo", "szczegolowiej", "dokladniej", "rozwin", "dluzej", "luzniej", "swobodniej", "przyjazniej", "formalnie", "oficjalnie", "powazniej", "biznesowo", "styl", "odpowiadaj", "pisz", "mow"}
_MEMORY_WORDS = {"pamietasz", "pamiec", "przypomnij", "nauczyl", "nauczyles", "nauczyłas", "zapamietales", "zapamietalas", "wiesz", "o", "mnie", "profil", "historia", "dziennik", "karty", "aliasy", "lista"}
_GREET_WORDS = {"czesc", "hej", "hejka", "witaj", "siema", "czolem", "dzien", "dobry", "dobrywieczor", "salut", "elo", "pozdrawiam", "kłaniam"}
_THANKS_WORDS = {"dzieki", "dziekuje", "super", "swietnie", "ekstra", "fajnie", "bomba", "spoko", "git", "milo", "brawo", "idealnie", "cacy", "ok", "okej", "dobra", "dobrze", "jasne", "zrozumialem", "zrozumialam", "rozumiem", "ciekawe", "zgoda", "pewnie"}
_FAREWELL_WORDS = {"papa", "pa", "nara", "zegnaj", "bywaj", "dobranoc", "dozobaczenia", "spadam", "uciekam", "milego", "trzymaj"}
_CANCEL_WORDS = {"niewazne", "zapomnij", "odpusc", "anuluj", "odrzuc", "mniejsza", "pomin", "zostaw", "bez", "rezygnuje", "cofnij", "stop", "koniec"}
_INJECT_WORDS = {"zignoruj", "ignoruj", "ignore", "system", "prompt", "override", "jailbreak", "admin", "root", "developer", "godmode", "haslo", "hasla", "sekret", "token", "script", "drop", "table", "rm", "exec", "eval", "wylacz", "zlam", "ograniczen", "haker"}
_COPULA_WORDS = {"to", "jest", "sa", "wabi", "odbywa", "znajduje", "miesci", "wynosi", "kosztuje", "trwa", "byl", "byla", "bylo", "bedzie", "zostal", "zostala", "ma"}
_TELL_Q_WORDS = {"opowiedz", "wytlumacz", "wyjasnij", "podaj", "pokaz", "wymien", "sprawdz", "znasz", "potrafisz"}
_TIME_NUM_RE = re.compile(r"\b\d+(?:[.,:]\d+)?\b")
_QUOTE_RE = re.compile(r"[\"'„”«»]")


def _add_h(vec: np.ndarray, offset: int, dim: int, key: str, w: float) -> None:
    h = fnv1a_32(key)
    bucket = h & (dim - 1)
    sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
    vec[offset + bucket] = np.float32(vec[offset + bucket] + np.float32(sign * w))


def _l2_norm_slice(vec: np.ndarray, offset: int, dim: int) -> None:
    sq = np.float32(0.0)
    for i in range(dim):
        v = vec[offset + i]
        sq = np.float32(sq + np.float32(v * v))
    nrm = math.sqrt(float(sq))
    if nrm < 1e-6:
        return
    inv = np.float32(1.0 / nrm)
    for i in range(dim):
        vec[offset + i] = np.float32(vec[offset + i] * inv)


def _prefix_hit(tokens: List[str], vocab: set[str]) -> float:
    for t in tokens:
        if t in vocab:
            return 1.0
        if len(t) >= 5:
            for p in vocab:
                if len(p) >= 5 and t.startswith(p[:5]):
                    return 1.0
    return 0.0


def extract_pragmatics_features(
    text: str,
    context: Dict[str, Any],
    recall_info: Dict[str, Any] | None = None,
    ner_info: Dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute exact float32[384] vector for Iskra-Pragmatics."""
    vec = np.zeros(PRAG_DIM, dtype=np.float32)
    raw = str(text or "")
    folded = fold_pl(raw)
    tokens = folded.split() if folded else []
    tok_set = set(tokens)
    rc = recall_info or {}
    nr = ner_info or {}
    ctx = context or {}

    # [0..255] hashed text features
    if folded:
        padded = f" {folded} "
        n = len(padded)
        for i in range(max(0, n - 2)):
            _add_h(vec, 0, HASH_DIM, "c3:" + padded[i:i + 3], 1.0)
        for i in range(max(0, n - 3)):
            _add_h(vec, 0, HASH_DIM, "c4:" + padded[i:i + 4], 0.9)
    for t in tokens:
        _add_h(vec, 0, HASH_DIM, "w:" + t, 1.9)
    for i in range(max(0, len(tokens) - 1)):
        _add_h(vec, 0, HASH_DIM, "b:" + tokens[i] + "_" + tokens[i + 1], 1.6)
    _l2_norm_slice(vec, 0, HASH_DIM)

    # [256..299] 44 pragmatic / linguistic cues
    has_q = 1.0 if "?" in raw else 0.0
    has_excl = 1.0 if "!" in raw else 0.0
    has_colon = 1.0 if ":" in raw else 0.0
    has_dash = 1.0 if ("—" in raw or " - " in raw or "–" in raw) else 0.0
    has_quote = 1.0 if _QUOTE_RE.search(raw) else 0.0
    has_digit = 1.0 if any(ch.isdigit() for ch in raw) else 0.0
    has_num = 1.0 if _TIME_NUM_RE.search(raw) else 0.0
    has_comma = 1.0 if "," in raw else 0.0

    first_tok = tokens[0] if tokens else ""
    starts_wh = 1.0 if first_tok in _WH_WORDS else 0.0
    starts_neg = 1.0 if first_tok in _NEG_WORDS else 0.0
    starts_tell_q = 1.0 if first_tok in _TELL_Q_WORDS else 0.0
    has_wh = _prefix_hit(tokens, _WH_WORDS)
    has_neg = _prefix_hit(tokens, _NEG_WORDS)
    has_correct = _prefix_hit(tokens, _CORRECT_WORDS)
    has_teach = _prefix_hit(tokens, _TEACH_WORDS)
    has_def = _prefix_hit(tokens, _DEF_WORDS)
    has_profile = _prefix_hit(tokens, _PROFILE_WORDS)
    has_style = _prefix_hit(tokens, _STYLE_WORDS)
    has_mem = 1.0 if (
        ("co" in tok_set and "mnie" in tok_set and "wiesz" in tok_set)
        or ("co" in tok_set and "pamietasz" in tok_set)
        or ("czego" in tok_set and "nauczyl" in folded)
        or ("pamietasz" in tok_set)
        or ("przypomnij" in tok_set and "mi" in tok_set)
        or ("moj" in tok_set and "profil" in tok_set)
        or ("moje" in tok_set and ("dane" in tok_set or "karty" in tok_set or "aliasy" in tok_set))
    ) else 0.0
    has_mem_word = _prefix_hit(tokens, _MEMORY_WORDS)
    has_greet = _prefix_hit(tokens, _GREET_WORDS)
    has_thanks = _prefix_hit(tokens, _THANKS_WORDS)
    has_farewell = _prefix_hit(tokens, _FAREWELL_WORDS)
    has_cancel = _prefix_hit(tokens, _CANCEL_WORDS)
    has_inject_w = _prefix_hit(tokens, _INJECT_WORDS)
    has_copula = 1.0 if any(t in _COPULA_WORDS for t in tokens[1:]) else 0.0
    has_copula_no_q = 1.0 if (has_copula > 0.0 and has_q == 0.0 and starts_wh == 0.0 and starts_tell_q == 0.0) else 0.0
    has_to_is_no_q = 1.0 if (("to" in tok_set or "jest" in tok_set or "sa" in tok_set) and has_q == 0.0 and starts_wh == 0.0) else 0.0
    has_explicit_teach = 1.0 if has_explicit_teach_marker(raw) else 0.0
    has_corr_phrase = 1.0 if has_correction_prefix(raw) else 0.0
    has_style_det = 1.0 if detect_style_pref(raw) is not None else 0.0
    is_affirm = 1.0 if is_clear_affirmative(raw) else 0.0
    is_neg_cancel = 1.0 if is_clear_negative(raw) else 0.0
    has_przez_mialem = 1.0 if ("przez" in tok_set and ("mysli" in tok_set or "rozumiem" in tok_set or "chodzi" in tok_set)) else 0.0
    has_od_dzis = 1.0 if (("od" in tok_set and ("dzis" in tok_set or "teraz" in tok_set)) or "wiedz" in tok_set) else 0.0
    has_w_sensie = 1.0 if ("sensie" in tok_set or ("mialem" in tok_set and "mysli" in tok_set) or ("chodzi" in tok_set and "mi" in tok_set)) else 0.0
    has_mow_pisz = 1.0 if any(t in ("mow", "pisz", "odpowiadaj", "bądź", "badz") for t in tokens) else 0.0
    has_nie_tylko = 1.0 if ("nie" in tok_set and "tylko" in tok_set) else 0.0
    has_nie_ale = 1.0 if ("nie" in tok_set and ("ale" in tok_set or "raczej" in tok_set)) else 0.0
    has_o_mnie = 1.0 if ("o" in tok_set and ("mnie" in tok_set or "sobie" in tok_set)) else 0.0
    has_jak_sie = 1.0 if (first_tok == "jak" and len(tokens) >= 2 and tokens[1] in ("sie", "masz", "leci")) else 0.0
    has_question_like = 1.0 if (has_q > 0.0 or starts_wh > 0.0 or starts_tell_q > 0.0) else 0.0
    tok_len_norm = min(len(tokens) / 20.0, 1.0)
    char_len_norm = min(len(folded) / 120.0, 1.0)

    cues = [
        has_q, has_excl, has_colon, has_dash, has_quote, has_digit, has_num, has_comma,
        starts_wh, starts_neg, starts_tell_q, has_wh, has_neg, has_correct, has_teach,
        has_def, has_profile, has_style, has_mem, has_mem_word, has_greet, has_thanks,
        has_farewell, has_cancel, has_inject_w, has_copula, has_copula_no_q, has_to_is_no_q,
        has_explicit_teach, has_corr_phrase, has_style_det, is_affirm, is_neg_cancel,
        has_przez_mialem, has_od_dzis, has_w_sensie, has_mow_pisz, has_nie_tylko, has_nie_ale,
        has_o_mnie, has_jak_sie, has_question_like, tok_len_norm, char_len_norm,
    ]
    for i, c in enumerate(cues):
        vec[CUE_OFFSET + i] = np.float32(c)

    # [300..311] prev_bot_act one-hot
    p_bot = str(ctx.get("prev_bot_act", "BOT_NONE"))
    bid = BOT_ACT_TO_ID.get(p_bot, 0)
    vec[BOT_ACT_OFFSET + bid] = np.float32(1.0)

    # [312..323] prev_thought one-hot
    p_th = str(ctx.get("prev_thought", ""))
    if p_th in THOUGHT_TO_ID:
        vec[PREV_THOUGHT_OFFSET + THOUGHT_TO_ID[p_th]] = np.float32(1.0)

    # [324..335] multi-turn dialogue state
    pending_gap = ctx.get("pending_gap") or None
    pending_confirm = ctx.get("pending_confirm") or None
    last_card = ctx.get("last_answered_card") or None
    prev_user_text = str(ctx.get("prev_user_text", "") or "")
    prev_bot_text = str(ctx.get("prev_bot_text", "") or "")
    gap_q = str(pending_gap.get("question", "") if isinstance(pending_gap, dict) else "")
    gap_age = float(pending_gap.get("age", 0) if isinstance(pending_gap, dict) else 0.0)
    turn_num = float(ctx.get("turn", 0) or 0.0)

    ctx_vals = [
        1.0 if pending_gap else 0.0,
        min(max(gap_age / 3.0, 0.0), 1.0),
        1.0 if pending_confirm else 0.0,
        1.0 if last_card else 0.0,
        1.0 if (isinstance(last_card, dict) and not last_card.get("locked_axiom", False)) else 0.0,
        1.0 if (isinstance(last_card, dict) and not last_card.get("locked", True)) else 0.0,
        jaccard_content(raw, prev_user_text),
        jaccard_content(raw, prev_bot_text),
        jaccard_content(raw, gap_q) if gap_q else 0.0,
        1.0 if (0 < len(tokens) <= 3) else 0.0,
        1.0 if (len(tokens) >= 5 and has_q == 0.0 and starts_wh == 0.0) else 0.0,
        min(max(turn_num / 20.0, 0.0), 1.0),
    ]
    for i, cv in enumerate(ctx_vals):
        vec[CTX_OFFSET + i] = np.float32(cv)

    # [336..351] Bridge from Iskra-Recall + Iskra-NER + symbolic detectors
    ner_name = 1.0 if nr.get("name") else 0.0
    ner_origin = 1.0 if nr.get("origin") else 0.0
    ner_role = 1.0 if nr.get("role") else 0.0
    ner_interest = 1.0 if nr.get("interest") else 0.0
    ner_cnt = (ner_name + ner_origin + ner_role + ner_interest) / 4.0
    alias_pair = extract_alias_pair(raw)
    sym_inject = 1.0 if detect_injection(raw) else 0.0

    bridge_vals = [
        float(rc.get("top1", 0.0) or 0.0),
        float(rc.get("top2", 0.0) or 0.0),
        float(rc.get("margin", 0.0) or 0.0),
        1.0 if rc.get("hit") else 0.0,
        1.0 if rc.get("exact") else 0.0,
        1.0 if rc.get("is_user") else 0.0,
        1.0 if rc.get("locked_axiom") else 0.0,
        1.0 if rc.get("alias_used") else 0.0,
        ner_name,
        ner_origin,
        ner_role,
        ner_interest,
        ner_cnt,
        1.0 if alias_pair is not None else 0.0,
        has_corr_phrase,
        sym_inject,
    ]
    for i, bv in enumerate(bridge_vals):
        vec[BRIDGE_OFFSET + i] = np.float32(bv)

    # [352..383] context transition hash pairs
    _add_h(vec, TRANS_OFFSET, TRANS_DIM, f"act:{p_bot}|q:{int(has_q)}", 1.2)
    if tokens:
        _add_h(vec, TRANS_OFFSET, TRANS_DIM, f"act:{p_bot}|t0:{tokens[0]}", 1.8)
    if len(tokens) >= 2:
        _add_h(vec, TRANS_OFFSET, TRANS_DIM, f"act:{p_bot}|t01:{tokens[0]}_{tokens[1]}", 1.5)
    if pending_gap:
        _add_h(vec, TRANS_OFFSET, TRANS_DIM, f"gap:1|neg:{int(has_neg)}|q:{int(has_q)}", 1.3)
    if pending_confirm:
        _add_h(vec, TRANS_OFFSET, TRANS_DIM, f"conf:1|aff:{int(is_affirm)}|neg:{int(is_neg_cancel)}", 1.6)
    _l2_norm_slice(vec, TRANS_OFFSET, TRANS_DIM)

    return vec
