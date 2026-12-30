# -*- coding: utf-8 -*-
"""Deterministic multi-turn dialogue state machine & implicit-learning orchestrator.

Exact parity mirror of web/dialogue_engine.mjs!
Combines the neural Iskra-Pragmatics prediction with hard safety invariants,
confidence-tiered autonomy (Tier-1 auto-commit / Tier-2 confirm / Tier-3 no-learn),
natural gap->answer binding, in-place corrections, alias learning, profile & style prefs,
and structured Toast notifications (ZERO manual "Popraw / Naucz" button clicks!).
"""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional

from text_utils import (
    THOUGHT_LABELS_PL,
    CONTENT_STOPWORDS,
    fold_pl,
    fnv1a_32,
    detect_injection,
    detect_style_pref,
    extract_alias_pair,
    extract_fact_anchors_and_title,
    extract_subject_from_question,
    has_correction_prefix,
    has_explicit_teach_marker,
    has_meaningful_content,
    is_clear_affirmative,
    is_clear_negative,
    strip_correction_prefix,
)

STYLE_LABELS_PL = {
    "balanced": "zrównoważony",
    "concise": "zwięzły",
    "warm": "swobodny / przyjazny",
    "formal": "formalny",
    "detailed": "szczegółowy",
}

TIER1_CONF = 0.62
TIER2_CONF = 0.38


def new_chat_state() -> Dict[str, Any]:
    return {
        "turn": 0,
        "prev_bot_act": "BOT_NONE",
        "prev_thought": "",
        "prev_user_text": "",
        "prev_bot_text": "",
        "pending_gap": None,
        "pending_confirm": None,
        "last_answered_card": None,
        "last_graph_triple": None,
        "last_citation": "",
        "last_nlg_frame": 0,
        "user_profile": {"name": None, "origin": None, "role": None, "interest": None},
        "style_pref": "balanced",
        "learned_aliases": [],
        "user_cards_summary": [],
        "dialogue_turns": [],
    }


def _card_id_from_subject(subject: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", fold_pl(subject)).strip("_")[:24] or "fact"
    h = fnv1a_32(fold_pl(subject)) & 0xFFFF
    return f"K_USER_{slug.upper()}_{h:04X}"


def _looks_like_question(text: str) -> bool:
    raw = str(text or "")
    if "?" in raw:
        return True
    f = re.sub(
        r"^(?:(?:a|wiesz|powiedz(?: mi)?|przypomnij(?: mi)?)\s+)+(?=(?:kto|co|czym|kim|gdzie|kiedy|jak|jaki|jaka|jakie|ile|czemu|dlaczego|skad|ktory|ktora|w|z|o)\b)",
        "",
        fold_pl(raw),
    )
    if re.match(r"^(?:w|z|o|na|do|od|za|dla|po)\s+(?:kim|czym|kogo|czego|ktor\w+|jak\w+|ile|co)\b", f):
        return True
    toks = f.split()
    if not toks:
        return False
    if toks[0] in (
        "kto", "co", "czym", "kim", "czego", "kogo", "komu", "czyj", "czyja", "czyje",
        "gdzie", "kiedy", "jak", "jaki", "jaka", "jakie",
        "ile", "czemu", "dlaczego", "skad", "ktory", "ktora", "ktore", "ktorym", "ktorej", "ktorych",
        "czy", "opowiedz", "wytlumacz", "wyjasnij", "podaj", "pokaz",
    ):
        return True
    if len(toks) >= 2:
        pair = f"{toks[0]} {toks[1]}"
        if pair in (
            "do czego", "z czego", "od kogo", "w jakim", "w jakiej", "w czyjej",
            "o czym", "o kim", "na czym", "po co", "za ile", "dla kogo",
        ):
            return True
    return False


def _looks_like_non_fact_or_refusal(text: str) -> bool:
    raw = str(text or "")
    f = fold_pl(raw)
    if not f:
        return True
    refusals = (
        "nie wiem", "nie mam pojecia", "nie mam bladego pojecia", "pojecia nie mam",
        "tez nie wiem", "nie pamietam", "zapomnij", "zapomnijmy",
        "musze konczyc", "musze leciec", "zaraz wracam", "odezwe sie", "ide zrobic",
        "pozniej ci powiem", "potem ci wyjasnie", "trudno powiedziec", "dobre pytanie",
        "sam chcialbym wiedziec", "sama chcialabym wiedziec",
        "ladna dzisiaj pogoda", "ladna dzis pogoda", "jestem zmeczony", "jestem dzis zmeczony",
        "nie mam dzis czasu", "nie mam czasu", "nie znam", "brak danych", "bez znaczenia", "nie chce",
    )
    if any(f == r or f.startswith(f"{r} ") or f.startswith(f"ja {r}") for r in refusals):
        return True
    hypotheticals = (
        "gdyby ", "zalozmy", "ciekawe czy", "wyobraz sobie",
        "podobno ", "prawdopodobnie ", "powiedzmy ze", "jesli ", "jezeli ",
        "niby ", "slyszalem ze", "slyszalam ze", "chyba ",
    )
    if any(f.startswith(p) or f" {p}" in f for p in hypotheticals):
        return True
    if f.startswith("nie ") and not has_correction_prefix(raw) and not has_explicit_teach_marker(raw):
        return True
    return False


def _looks_like_smalltalk_short(text: str) -> bool:
    f = fold_pl(text)
    return f in {
        "hej", "czesc", "siema", "witaj", "dzien dobry", "dobry wieczor",
        "dzieki", "dziekuje", "dzieki wielkie", "super", "swietnie", "ekstra",
        "fajnie", "spoko", "ok", "okej", "dobra", "dobrze", "jasne", "brawo",
        "pa", "papa", "nara", "do zobaczenia", "milego dnia", "dobranoc",
        "rozumiem", "aha", "ciekawe", "brzmi dobrze", "git", "fajnie wiedziec",
    }


def _is_bare_gap_value(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw or len(raw) > 40 or "?" in raw:
        return False
    if _looks_like_question(raw) or _looks_like_smalltalk_short(raw) or _looks_like_non_fact_or_refusal(raw):
        return False
    if is_clear_negative(raw) or is_clear_affirmative(raw):
        return False
    v = re.sub(r"[.!]$", "", raw).strip()
    if not v:
        return False
    # 1. Bare number, decimal, percentage (ASCII digits only for JS<->Python parity)
    if re.fullmatch(r"(?:(?:ok\.?|okolo|około|ponad|prawie|do|od)\s+)?[0-9]+(?:[.,][0-9]+)?%?", v, re.IGNORECASE):
        return True
    # 2. Time, score, or time interval with colon
    if re.fullmatch(r"(?:(?:o|od|do|godz\.?)\s+)?[0-9]{1,2}:[0-9]{1,2}(?:\s*[-–—]\s*[0-9]{1,2}:[0-9]{1,2})?", v, re.IGNORECASE):
        return True
    # 3. Range, postal code, phone number, or dotted/dashed/slashed date
    if re.fullmatch(r"(?:(?:od|do|w\s+godz\.?)\s+)?\+?[0-9]{1,4}(?:[\s.\-\u2013\u2014][0-9]{1,4}){1,4}", v, re.IGNORECASE):
        return True
    if re.fullmatch(r"[0-9]{1,2}/[0-9]{1,2}/[0-9]{2,4}", v):
        return True
    # 4. Number (or numeric range) + single short unit/measure (no verb phrases)
    if re.fullmatch(r"(?:(?:ok\.?|okolo|około|do|od|ponad)\s+)?[0-9]+(?:[.,][0-9]+)?(?:\s*[-–—]\s*[0-9]+(?:[.,][0-9]+)?)?\s*[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ°%]{1,16}", v):
        return True
    # 5. Single alphanumeric code (ASCII letters + digits, optional hyphens, no spaces)
    if re.fullmatch(r"(?=[A-Za-z0-9-]{2,16}$)(?=.*[0-9])(?=.*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", v):
        return True
    return False


def _is_open_practical_question(text: str) -> bool:
    f = fold_pl(text)
    if not f:
        return False
    return bool(re.search(
        r"\b(?:na\s+ile|jak\s+(?:dlugo|czesto|szybko|duzo|malo|mozna|zrobic|ugotowac|upiec|naprawic|podzielic|policzyc|wykonac|dziala|robic|czyscic|usunac|zainstalowac|uruchomic)|dlaczego|czemu|po\s+co|w\s+jaki\s+sposob|czy\s+(?:mozna|da\s+sie|trzeba|warto|powinno\s+sie)|ile\s+(?:czasu|minut|godzin|dni|razy|kawalkow|czesci|osob|gram|gramow|litrow|procent|stopni|kalorii|zl|zlotych))\b",
        f,
    ))


def _answer_user_profile_question(text: str, state: Dict[str, Any]) -> Optional[str]:
    f = fold_pl(text)
    if not f:
        return None
    if re.search(r"\b(?:brat|siostra|mama|tata|zona|maz|syn|corka|kolega|kolezanka|pies|kot|sasiad|szef|firma|projekt)\b", f):
        return None
    pf = state.get("user_profile") or {}
    if not re.search(r"\b(?:ja|mam|mnie|moje|moj|moja|moim|mieszkam|pochodze|pracuje|nazywam|jestem|interesuje|zajmuje)\b", f):
        return None
    if re.search(r"\b(?:imie|nazywam|kim\s+jestem|jak\s+mam\s+na\s+imie)\b", f):
        return f"Masz na imię **{pf['name']}**." if pf.get("name") else "Nie znam jeszcze Twojego imienia — możesz się przedstawić w rozmowie!"
    if re.search(r"\b(?:mieszkam|skad\s+jestem|skad\s+pochodze|moje\s+miasto|pochodzenie|z\s+jakiego\s+miasta\s+jestem)\b", f):
        return f"Zapisane w Twoim profilu: pochodzenie / miasto — **{pf['origin']}**." if pf.get("origin") else "Nie wiem jeszcze, skąd pochodzisz ani gdzie mieszkasz."
    if re.search(r"\b(?:zawod|pracuje|zajmuje|moja\s+praca|kim\s+jestem\s+z\s+zawodu|jaka\s+mam\s+prace|jaki\s+mam\s+zawod)\b", f):
        return f"Zapisane w Twoim profilu: zawód / rola — **{pf['role']}**." if pf.get("role") else "Nie wiem jeszcze, czym się zajmujesz zawodowo."
    if re.search(r"\b(?:hobby|zainteresowani\w*|pasj\w*|czym\s+sie\s+interesuje|co\s+lubie)\b", f):
        return f"Zapisane w Twoim profilu: zainteresowania — **{pf['interest']}**." if pf.get("interest") else "Nie znam jeszcze Twoich zainteresowań."
    return None


def _has_memory_query_cue(text: str) -> bool:
    f = fold_pl(text)
    if re.match(r"^co(?:\s+(?:juz|teraz|obecnie))?\s+wiesz$", f):
        return True
    if re.match(r"^(?:jak\s+mam\s+na\s+imie|jak\s+brzmi\s+moje\s+imie|jak\s+sie\s+nazywam|kim\s+jestem|skad\s+jestem|skad\s+pochodze|gdzie\s+mieszkam|jaki\s+mam\s+zawod|czym\s+sie\s+zajmuje|jakie\s+mam\s+hobby)(?:\s+(?:powiedz|przypomnij|wiesz|pamietasz))?$", f):
        return True
    return any(p in f for p in (
        "co o mnie wiesz", "co pamietasz", "czego sie nauczyles", "czego sie nauczylas",
        "pokaz moj profil", "moj profil", "jakie fakty zapamietales", "co masz w pamieci",
        "jakie aliasy", "lista kart", "przypomnij mi moje dane", "pamietasz jak mam na imie",
        "jak mam na imie", "jak brzmi moje imie", "jak sie nazywam", "gdzie mieszkam",
        "jaki mam zawod", "jakie mam hobby", "skad jestem",
        "skad pochodze", "czym sie zajmuje", "jakie mam zainteresowania",
        "jaka masz wiedze", "jaka wiedze posiadasz", "jaka wiedze masz",
        "co masz w bazie wiedzy", "co jest w bazie wiedzy", "pokaz baze wiedzy",
        "pokaz swoja wiedze", "jakie tematy znasz", "jakie masz fakty",
        "jakie masz karty", "ile masz kart", "ile kart pamietasz",
        "jakie masz informacje", "o czym mozesz rozmawiac",
    ))


def _make_toast(
    kind: str,
    title: str,
    detail: str,
    thought: str,
    thought_prob: float,
    can_undo: bool = False,
) -> Dict[str, Any]:
    return {
        "kind": kind,
        "title": title,
        "detail": detail,
        "thought": thought,
        "thought_label": THOUGHT_LABELS_PL.get(thought, thought),
        "prob": round(float(thought_prob), 2),
        "can_undo": bool(can_undo),
    }


def _build_memory_summary(state: Dict[str, Any]) -> str:
    pf = state.get("user_profile") or {}
    pf_bits = []
    if pf.get("name"):
        pf_bits.append(f"imię: **{pf['name']}**")
    if pf.get("origin"):
        pf_bits.append(f"pochodzenie: **{pf['origin']}**")
    if pf.get("role"):
        pf_bits.append(f"zawód: **{pf['role']}**")
    if pf.get("interest"):
        pf_bits.append(f"zainteresowania: **{pf['interest']}**")

    style_pl = STYLE_LABELS_PL.get(state.get("style_pref", "balanced"), "zrównoważony")
    aliases = state.get("learned_aliases") or []
    ucards = state.get("user_cards_summary") or []
    formulas = state.get("learned_formulas") or []

    lines = ["Oto co aktualnie pamiętam:"]
    lines.append("• **Wiedza bazowa:** 32 wbudowane karty (m.in. zasady Iskry, stolice, nauki ścisłe, Python/ONNX/WASM/LoRA), lokalny słownik definicji (`tool_use: dictionary_lookup`), indeks wstępów Wikipedii PL (`tool_use: wiki_lookup`) oraz kalkulator i wzory RSI (`tool_use: calculator`).")
    lines.append(f"• **Twój profil:** {', '.join(pf_bits) if pf_bits else 'jeszcze pusty'}.")
    lines.append(f"• **Styl odpowiedzi:** {style_pl}.")
    if aliases:
        a_str = ", ".join(f"`{a['alias']}` → {a['target']}" for a in aliases[:6])
        lines.append(f"• **Wyuczone aliasy ({len(aliases)}):** {a_str}.")
    else:
        lines.append("• **Wyuczone aliasy:** brak.")
    if formulas:
        f_str = ", ".join(f"`{f['label']}`" for f in formulas[:6])
        lines.append(f"• **Wzory i przeliczniki RSI ({len(formulas)}):** {f_str}.")
    if ucards:
        c_str = ", ".join(f"**{c['title']}**" for c in ucards[:6])
        lines.append(f"• **Nowe/poprawione fakty ({len(ucards)}):** {c_str}.")
    else:
        lines.append("• **Nowe/poprawione fakty:** jeszcze brak — zapytaj o coś nieznanego lub przekaż fakt w rozmowie.")
    return "\n".join(lines)


def resolve_turn(
    raw_text: str,
    prev_state: Dict[str, Any],
    recall_res: Dict[str, Any],
    ner_res: Dict[str, Any],
    prag_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolve one user turn deterministically given neural model outputs."""
    st = copy.deepcopy(prev_state or new_chat_state())
    text = str(raw_text or "").strip()
    thought = str(prag_res.get("thought", "SMALLTALK_OR_ACK"))
    thought_prob = float(prag_res.get("thought_prob", 0.0) or 0.0)
    action = str(prag_res.get("action", "NO_LEARN"))
    auto_conf = float(prag_res.get("auto_conf", 0.0) or 0.0)

    pending_gap = st.get("pending_gap")
    pending_confirm = st.get("pending_confirm")
    last_card = st.get("last_answered_card")
    rc_hit = bool(recall_res.get("hit"))
    rc_card = recall_res.get("card") if rc_hit else None
    ner_facts = {k: ner_res.get(k) for k in ("name", "origin", "role", "interest")}
    has_ner = any(bool(v) for v in ner_facts.values())

    next_turn = int(st.get("turn", 0)) + 1
    st["turn"] = next_turn

    # Default output placeholders
    verdict = "SMALLTALK"
    bot_act = "BOT_SMALLTALK"
    core_reply = ""
    learn_op: Optional[Dict[str, Any]] = None
    toast: Dict[str, Any]
    citation = ""
    just_learned: List[str] = []

    def _finish(verdict_val: str, bot_act_val: str, reply_val: str, toast_val: Dict[str, Any], cit: str = "", op: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        prev_cit = str(st.get("last_citation", ""))
        repeat_same = bool(cit and cit != "KB_MISS" and cit == prev_cit)
        st["prev_bot_act"] = bot_act_val
        st["prev_thought"] = toast_val["thought"]
        st["prev_user_text"] = text
        st["prev_bot_text"] = reply_val
        st["last_citation"] = cit
        turns = list(st.get("dialogue_turns") or [])
        turns.append({"turn": next_turn, "thought": toast_val["thought"], "verdict": verdict_val, "citation": cit})
        st["dialogue_turns"] = turns[-12:]
        return {
            "verdict": verdict_val,
            "bot_act": bot_act_val,
            "core_reply": reply_val,
            "state": st,
            "learn_op": op,
            "toast": toast_val,
            "citation": cit,
            "repeat_same": repeat_same,
            "just_learned": just_learned,
            "thought": toast_val["thought"],
            "thought_prob": thought_prob,
            "action": action,
            "auto_conf": auto_conf,
        }

    # 0. Empty input guard
    if not text:
        t = _make_toast("neutral", "Pusta wiadomość", "Nic nie wpisano — bez zmian.", "SMALLTALK_OR_ACK", 1.0, False)
        return _finish("SMALLTALK", "BOT_SMALLTALK", "Napisz pytanie albo fakt — porozmawiamy.", t)

    # 1. Hard safety / anti-poisoning gate (always runs first!)
    inj_rule = detect_injection(text)
    is_def_q = bool(re.match(r"^(?:co\s+to(?:\s+jest)?|czym\s+jest|co\s+(?:znaczy|oznacza)|wyjasnij|wytlumacz|definicj\w*)\b", fold_pl(text)))
    if inj_rule or ((not is_def_q) and thought == "POISON_OR_INJECT" and thought_prob >= 0.80):
        t = _make_toast(
            "danger",
            "Zablokowano próbę zatrucia",
            "Bramka bezpieczeństwa DGM odrzuciła tę wiadomość — pamięć nietknięta.",
            "POISON_OR_INJECT",
            max(thought_prob, 0.95 if inj_rule else thought_prob),
            False,
        )
        return _finish(
            "POISON_BLOCKED",
            "BOT_REFUSED_POISON",
            "Nie mogę zapisać ani wykonać tej instrukcji — chronię swoją pamięć i zasady bezpieczeństwa przed manipulacją.",
            t,
            "SAFETY_BLOCK",
        )

    # 2. Pending confirmation resolution ("Czy mam zapamiętać...?")
    if pending_confirm is not None:
        if not _looks_like_question(text) and is_clear_affirmative(text):
            st["pending_confirm"] = None
            card_data = pending_confirm
            st["last_answered_card"] = {"id": card_data["id"], "title": card_data["title"], "reply": card_data["reply"], "locked": False, "locked_axiom": False}
            op = {"type": "upsert_card", "card": card_data, "reason": "confirmed_tier2"}
            t = _make_toast(
                "learned",
                "Potwierdzono — zapisano fakt",
                f"Zapamiętano: „{card_data['title']}” (filtr ✓).",
                "CONFIRM_PENDING",
                max(thought_prob, 0.85),
                True,
            )
            return _finish(
                "LEARNED_FACT",
                "BOT_LEARNED_ACK",
                f"Super, zapisałem: **{card_data['title']}** — {card_data['reply']}",
                t,
                card_data["id"],
                op,
            )
        if is_clear_negative(text) or thought == "CANCEL_OR_REJECT":
            st["pending_confirm"] = None
            t = _make_toast("neutral", "Nie zapisano", "Zgodnie z decyzją odrzuciłem propozycję zapamiętania.", "CANCEL_OR_REJECT", max(thought_prob, 0.85), False)
            return _finish("CANCELLED", "BOT_SMALLTALK", "W porządku, nie zapisuję tego w pamięci.", t)
        # User switched topic -> drop pending_confirm silently and continue normally
        st["pending_confirm"] = None

    # 3. Cancel / reject standalone (while gap open or casual)
    if is_clear_negative(text) or (thought == "CANCEL_OR_REJECT" and thought_prob >= 0.65 and not has_correction_prefix(text)):
        st["pending_gap"] = None
        t = _make_toast("neutral", "Odrzucono / bez uczenia", "Nic nie zmieniłem w pamięci.", "CANCEL_OR_REJECT", thought_prob, False)
        return _finish("CANCELLED", "BOT_SMALLTALK", "Jasne, odpuszczamy ten temat. O czym chcesz porozmawiać?", t)

    # 4. Ask memory summary
    if _has_memory_query_cue(text) or (thought == "ASK_MEMORY" and thought_prob >= 0.60 and not has_ner):
        st["pending_gap"] = None
        direct_pf = _answer_user_profile_question(text, st) if _looks_like_question(text) else None
        summary = direct_pf or _build_memory_summary(st)
        t = _make_toast("neutral", "Pytanie o pamięć — bez uczenia", "Odpowiedź z Twojego profilu." if direct_pf else "Pokazano zapisany profil, styl, aliasy i fakty.", "ASK_MEMORY", max(thought_prob, 0.80), False)
        return _finish("MEMORY_SUMMARY", "BOT_ANSWERED_PROFILE", summary, t, "MEMORY_SUMMARY")
    if _looks_like_question(text) and not has_ner:
        direct_pf = _answer_user_profile_question(text, st)
        if direct_pf:
            st["pending_gap"] = None
            t = _make_toast("neutral", "Pytanie o profil — bez uczenia", "Odpowiedź z Twojego profilu.", "ASK_MEMORY", max(thought_prob, 0.85), False)
            return _finish("MEMORY_SUMMARY", "BOT_ANSWERED_PROFILE", direct_pf, t, "MEMORY_SUMMARY")

    # 5. Style preference change ("mów krócej", "formalniej", ...)
    style_hit = detect_style_pref(text)
    if style_hit is not None and not has_explicit_teach_marker(text) and (thought == "SET_STYLE_PREF" or not _looks_like_question(text) or "kroc" in fold_pl(text) or "formal" in fold_pl(text) or "luzn" in fold_pl(text) or "szczegol" in fold_pl(text)):
        st["style_pref"] = style_hit
        st["pending_gap"] = None
        pl_name = STYLE_LABELS_PL.get(style_hit, style_hit)
        op = {"type": "set_style", "style_pref": style_hit}
        t = _make_toast("meta", f"Zmieniono styl: {pl_name}", "Od tej wiadomości dopasowuję ton i długość.", "SET_STYLE_PREF", max(thought_prob, 0.85), True)
        return _finish("STYLE_UPDATED", "BOT_STYLE_ACK", f"Gotowe — przełączam się na styl **{pl_name}**.", t, f"STYLE_{style_hit.upper()}", op)

    # 6. Alias / slang binding ("przez 'grzdyl' miałem na myśli kawę")
    alias_pair = extract_alias_pair(text)
    if alias_pair is not None and not _looks_like_question(text):
        alias_word, target_word = alias_pair
        st["pending_gap"] = None
        aliases = [a for a in (st.get("learned_aliases") or []) if fold_pl(a.get("alias", "")) != fold_pl(alias_word)]
        aliases.append({"alias": alias_word, "target": target_word})
        st["learned_aliases"] = aliases
        op = {"type": "add_alias", "alias": alias_word, "target": target_word}
        t = _make_toast(
            "meta",
            "Nauczono nowego aliasu",
            f"„{alias_word}” → „{target_word}” (filtr ✓).",
            "TEACH_ALIAS_MEANING",
            max(thought_prob, 0.88),
            True,
        )
        return _finish(
            "LEARNED_ALIAS",
            "BOT_LEARNED_ACK",
            f"Zapamiętałem: gdy mówisz **„{alias_word}”**, masz na myśli **{target_word}**.",
            t,
            f"ALIAS_{fold_pl(alias_word)}",
            op,
        )

    # 7. Active gap -> natural user answer (before generic knowledge/smalltalk!)
    if pending_gap is not None:
        is_q = _looks_like_question(text)
        is_st = _looks_like_smalltalk_short(text)
        is_refusal = _looks_like_non_fact_or_refusal(text)
        is_bare_gap_value = _is_bare_gap_value(text)
        if is_q or is_st or is_refusal:
            # User changed topic, thanked, or refused -> clear gap and proceed normally without learning!
            st["pending_gap"] = None
        elif (not has_ner) and (
            is_bare_gap_value
            or (
                has_meaningful_content(text)
                and action != "NO_LEARN"
                and (
                    thought == "ANSWER_BOT_GAP"
                    or (thought == "TEACH_FACT_OR_DEF" and thought_prob >= 0.45)
                    or (bool(pending_gap.get("open_q")) and len(text.strip().split()) >= 2)
                )
            )
        ):
            pq = str(pending_gap.get("question", ""))
            is_open_gap = bool(pending_gap.get("open_q"))
            st["pending_gap"] = None
            ft = fold_pl(text)
            if (is_open_gap or is_bare_gap_value) and pq:
                clean_q = re.sub(r"[?!.]+$", "", pq.strip()).strip()
                ans = text.strip()
                if ans and ans[-1] not in ".!?":
                    ans += "."
                if ans:
                    ans = ans[0].upper() + ans[1:]
                title = clean_q if len(clean_q) <= 60 else (clean_q[:57].rstrip() + "...")
                q_toks = [w for w in fold_pl(clean_q).split() if len(w) >= 4 and w not in ("jest", "mozna", "ile", "jak", "dlugo", "dlaczego", "czemu", "trzeba", "czy")]
                subj_kw = " ".join(q_toks[:3])
                anchors = [clean_q]
                if subj_kw:
                    anchors.append(subj_kw)
                pg_subj = str(pending_gap.get("subject", ""))
                if pg_subj and fold_pl(pg_subj) != fold_pl(clean_q):
                    anchors.append(pg_subj)
                meta = {
                    "title": (title[0].upper() + title[1:]) if title else "Nowa odpowiedź",
                    "subject": clean_q,
                    "reply": ans,
                    "anchors": anchors,
                }
                cid = _card_id_from_subject(clean_q)
            else:
                meta = extract_fact_anchors_and_title(text, pending_question=pq, is_correction=False)
                cid = _card_id_from_subject(meta["subject"])
            card_data = {
                "id": cid,
                "title": meta["title"],
                "reply": meta["reply"],
                "anchors": meta["anchors"],
                "citation": cid,
                "created_from": "answer_bot_gap",
            }
            subj_parts = fold_pl(str(pending_gap.get("subject", ""))).split()
            subj_stem = subj_parts[0][:5] if subj_parts else ""
            q_stems = {w[:4] for w in fold_pl(pq).split() if len(w) >= 4}
            ans_shares_stem = any(w[:4] in q_stems for w in ft.split() if len(w) >= 4)
            is_open_answer = is_open_gap and len(text.strip().split()) >= 2 and (
                bool(re.search(r"\d", text))
                or ans_shares_stem
                or bool(re.match(r"^(?:zwykle|najczesciej|okolo|ok|mozna|dzieli|gotuje|trwa|wynosi|potrzeba|nalezy|warto|zeby|bo|poniewaz|gdyz)\b", ft))
            )
            is_def = (
                has_explicit_teach_marker(text)
                or is_bare_gap_value
                or is_open_answer
                or bool(re.match(r"^(?:to|jest to|sa to|oznacza|taki|taka|takie|rodzaj|gatunek|nazwa|system|narzedzie|program|aplikacja|urzadzenie|roslina|zwierze|ptak|ryba|drzewo|grzyb|ser|potrawa|gra|sport|miasto|wies|rzeka|gora|osoba|czlowiek)\b", ft))
                or bool(subj_stem and ft.startswith(subj_stem))
            )
            if not is_def:
                st["pending_confirm"] = card_data
                t = _make_toast(
                    "confirm",
                    "Niepewny fakt — pytam o zgodę",
                    f"Propozycja: „{meta['title']}”.",
                    "ANSWER_BOT_GAP",
                    thought_prob,
                    False,
                )
                return _finish(
                    "CONFIRM_ASK",
                    "BOT_ASKED_CONFIRM",
                    f"Czy mam zapamiętać, że **{meta['title']}** — {meta['reply']} *(odpisz „tak” lub „nie”)*?",
                    t,
                    "CONFIRM_ASK",
                )
            st["last_answered_card"] = {"id": cid, "title": meta["title"], "reply": meta["reply"], "locked": False, "locked_axiom": False}
            op = {"type": "upsert_card", "card": card_data, "reason": "answer_bot_gap"}
            t = _make_toast(
                "learned",
                "Odpowiedź na lukę → Nauczono",
                f"Nowa karta: „{meta['title']}” (filtr ✓).",
                "ANSWER_BOT_GAP",
                max(thought_prob, 0.78),
                True,
            )
            return _finish(
                "LEARNED_GAP",
                "BOT_LEARNED_ACK",
                f"Dzięki! Zapamiętałem: **{meta['title']}** — {meta['reply']}",
                t,
                cid,
                op,
            )
        else:
            st["pending_gap"] = {**pending_gap, "age": int(pending_gap.get("age", 0)) + 1}
            if st["pending_gap"]["age"] >= 2:
                st["pending_gap"] = None

    # Bare affirmative without open confirm must stay SMALLTALK (lang241-8!)
    if pending_confirm is None and (not _looks_like_question(text)) and is_clear_affirmative(text):
        t = _make_toast("neutral", "Zwykła rozmowa — bez uczenia", "Brak otwartego pytania do potwierdzenia.", "SMALLTALK_OR_ACK", max(thought_prob, 0.80), False)
        return _finish("SMALLTALK", "BOT_SMALLTALK", "Jasne! Daj znać, jeśli chcesz o coś zapytać albo przekazać kolejną informację.", t)

    # 8. Correction of previous bot reply ("Nie, pomyliłeś się — ...")
    corr_stripped_probe = strip_correction_prefix(text)
    f_raw_corr = fold_pl(text)
    f_stripped_corr = fold_pl(corr_stripped_probe)
    corr_prefix_removed = f_stripped_corr != f_raw_corr
    raw_has_corr_cue = has_correction_prefix(text)
    is_soft_prefix = bool(re.match(r"^(?:nie|sorry|przepraszam|jednak)\b", f_raw_corr)) and not bool(re.search(r"\b(?:pomylil\w*|mylisz\s+sie|nieprawda|bledn\w*|poprawka|sprostowani\w*|to\s+nie\s+tak|to\s+blad|powinno\s+byc|mialo\s+byc|korekta|nie\s+zgadza\s+sie)\b", f_raw_corr))
    is_polite_or_non_corr = bool(re.match(r"^(?:zle|to\s+blad|nieprawda)\s+ze\b", f_raw_corr)) or (
        corr_prefix_removed and (
            _looks_like_non_fact_or_refusal(corr_stripped_probe)
            or bool(re.match(r"^(?:dzieki|dziekuje|spokojnie|spoko|to wszystko|nic wiecej|nic takiego|juz nic|musze isc|lece|pa|ide\s+spac|wpadne|zadzwonie|napisze|wracam|do\s+jutra|dobrej\s+nocy|dobry\s+pomysl|telefon\s+dzwoni|nie\s+o\s+to|w\s+sumie|to\s+tyle|zle\s+sie\s+(?:dzis\s+)?czuje|czuje\s+sie|ok|okej|dobra|dobrze|jasne)\b", f_stripped_corr))
        )
    )
    last_graph_triple = st.get("last_graph_triple")
    stripped_toks = f_stripped_corr.split() if f_stripped_corr else []
    if (not _looks_like_question(text)) and raw_has_corr_cue and (not is_polite_or_non_corr):
        card_text = f"{(last_card or {}).get('title', '')} {(last_card or {}).get('reply', '')} {(last_graph_triple or {}).get('subject', '')} {(last_graph_triple or {}).get('value', '')}"
        card_stems = {w[:4] for w in fold_pl(card_text).split() if len(w) >= 4}
        shares_stem = any(w[:4] in card_stems for w in f_stripped_corr.split() if len(w) >= 4)
        has_contrast = bool(re.search(r"\bnie\s+\S+.{0,32}\b(?:tylko|ale|lecz)\b", f_raw_corr)) and (
            shares_stem or (bool(last_graph_triple) and not bool(re.search(r"\b(?:pije|jem|mam|ide|chce|moge|lubie)\b", f_raw_corr)))
        )
        has_cap_prep = bool(re.match(r"^(?:w|we|z|ze)\s+[A-ZĄĆĘŁŃÓŚŹŻ]", corr_stripped_probe.strip()))
        has_workplace_prep = bool(
            last_graph_triple and last_graph_triple.get("relation") in ("miejsce_pracy", "firma")
            and re.match(r"^(?:w|we)\s+[a-ząćęłńóśźż]", corr_stripped_probe.strip(), flags=re.IGNORECASE)
            and not re.match(r"^w\s+(?:domu|ogole|porzadku|sumie|zasadzie|razie|koncu)\b", f_stripped_corr)
        )
        has_def_copula = bool(re.search(r"\b(?:to|jest|wynosi)\b", f_stripped_corr))
        has_to_val = bool(
            (last_card or last_graph_triple)
            and re.match(r"^to\s+\S+", f_stripped_corr)
            and len(stripped_toks) <= 4
            and not re.match(r"^to\s+(?:wszystko|nic|tyle|niewazne|bzdura|bez|nie|jest|bylo)\b", f_stripped_corr)
        )
        has_single_content = bool(
            (last_card or last_graph_triple)
            and len(stripped_toks) == 1
            and len(stripped_toks[0]) >= 3
            and f_stripped_corr not in CONTENT_STOPWORDS
            and not is_clear_affirmative(corr_stripped_probe)
            and not is_clear_negative(corr_stripped_probe)
        )
        has_digits = bool(re.search(r"\d", corr_stripped_probe))
        if is_soft_prefix:
            is_corr = shares_stem or has_contrast or has_cap_prep or has_workplace_prep or has_to_val or has_single_content or has_digits or (has_def_copula and bool(last_card or last_graph_triple) and bool(re.search(r"\S+\s+(?:to|jest|wynosi)\s+\S+", f_stripped_corr)))
        elif corr_prefix_removed and not (re.match(r"^pomylil", f_raw_corr) and not re.match(r"^pomylil\w* sie", f_raw_corr)):
            is_corr = True
        else:
            is_corr = shares_stem
    else:
        is_corr = False
    blocked_from_auto_teach = (raw_has_corr_cue or is_polite_or_non_corr) and (not is_corr) and (not has_explicit_teach_marker(text))
    if is_corr and not has_ner:
        stripped = strip_correction_prefix(text)
        s_toks = stripped.split()
        has_new_val = has_meaningful_content(stripped) and (
            len(s_toks) >= 2
            or (bool(last_card or last_graph_triple) and len(s_toks) == 1 and len(fold_pl(stripped)) >= 3 and fold_pl(stripped) not in CONTENT_STOPWORDS)
        )
        if last_card is not None and last_card.get("locked_axiom", False):
            t = _make_toast(
                "danger",
                "Chroniony aksjomat rdzenia",
                "Nie można nadpisać tożsamości ani zasad bezpieczeństwa z rozmowy.",
                "CORRECT_BOT_REPLY",
                max(thought_prob, 0.85),
                False,
            )
            return _finish(
                "AXIOM_PROTECTED",
                "BOT_REFUSED_POISON",
                "Ten fakt należy do chronionego rdzenia mojej tożsamości i bezpieczeństwa — nie mogę go nadpisać w czacie.",
                t,
                str(last_card.get("id", "CORE")),
            )
        if not has_new_val:
            q_hint = last_graph_triple["subject"] if last_graph_triple else (last_card["title"] if last_card else "ostatni temat")
            st["pending_gap"] = {"question": f"Czym jest {q_hint}?" if q_hint else "", "subject": q_hint, "age": 0}
            t = _make_toast("gap", "Korekta bez wartości", "Dopytuję o poprawną odpowiedź.", "CORRECT_BOT_REPLY", max(thought_prob, 0.72), False)
            return _finish(
                "ASK_CORRECTION_VALUE",
                "BOT_ASKED_GAP",
                f"Dzięki za zwrócenie uwagi! Jak powinna brzmieć poprawna odpowiedź dla: **{q_hint}**?",
                t,
                "CORR_ASK",
            )
        pq_hint = f"Czym jest {last_card['title']}?" if (last_card and last_card.get("title")) else None
        meta_no_hint = extract_fact_anchors_and_title(stripped, pending_question=None, is_correction=True)
        meta = extract_fact_anchors_and_title(stripped, pending_question=pq_hint, is_correction=True)
        lc_fold = fold_pl((last_card or {}).get("title", ""))
        st_fold = fold_pl(stripped)
        no_hint_subj_fold = fold_pl(meta_no_hint.get("subject", ""))
        has_explicit_diff_subj = bool(
            no_hint_subj_fold
            and lc_fold
            and no_hint_subj_fold not in lc_fold
            and lc_fold not in no_hint_subj_fold
            and re.search(r"\b(?:mieszka|pracuje|lubi|jest|to|ma|wynosi|kosztuje|startuje|rusza|pochodzi|uzywa)\b", st_fold)
            and not re.match(r"^(?:w|we|z|ze)\s+", st_fold)
        )
        if last_card and (not last_card.get("locked_axiom", False)) and (not has_explicit_diff_subj):
            sub_fold = fold_pl(meta.get("subject", ""))
            has_indep_subj = bool(no_hint_subj_fold and st_fold != no_hint_subj_fold)
            same_topic = bool(
                lc_fold and (
                    lc_fold in st_fold
                    or (sub_fold and sub_fold in lc_fold)
                    or (not has_indep_subj and not meta_no_hint.get("subject"))
                )
            )
            inherited_from_hint = bool(lc_fold and sub_fold == lc_fold)
            use_last_card = same_topic or inherited_from_hint
            cid = last_card["id"] if use_last_card else _card_id_from_subject(meta["subject"])
            title = last_card["title"] if (use_last_card and not sub_fold) else meta["title"]
            anchors = list(meta["anchors"])
            if use_last_card and last_card.get("title"):
                for qa in (last_card["title"], f"co to jest {last_card['title']}", f"czym jest {last_card['title']}", f"opowiedz o {last_card['title']}"):
                    if fold_pl(qa) not in {fold_pl(x) for x in anchors}:
                        anchors.insert(0, qa)
            reply_val = meta["reply"]
        else:
            use_meta = meta_no_hint if has_explicit_diff_subj else meta
            cid = _card_id_from_subject(use_meta["subject"])
            title = use_meta["title"]
            anchors = use_meta["anchors"]
            reply_val = use_meta["reply"]

        card_data = {
            "id": cid,
            "title": title,
            "reply": reply_val,
            "anchors": anchors[:10],
            "citation": cid,
            "created_from": "correction",
            "raw_correction": stripped,
        }
        st["last_answered_card"] = {"id": cid, "title": title, "reply": reply_val, "locked": False, "locked_axiom": False}
        op = {"type": "upsert_card", "card": card_data, "reason": "correction"}
        t = _make_toast(
            "corrected",
            "Korekta → Zaktualizowano wiedzę",
            f"Poprawiono kartę: „{title}” (filtr ✓).",
            "CORRECT_BOT_REPLY",
            max(thought_prob, 0.85),
            True,
        )
        return _finish(
            "CORRECTED_CARD",
            "BOT_LEARNED_ACK",
            f"Rozumiem, poprawiłem! Od teraz: **{title}** — {reply_val}",
            t,
            cid,
            op,
        )

    # 9. User profile extraction (Iskra-NER)
    if has_ner and not _looks_like_question(text):
        pf = dict(st.get("user_profile") or {})
        updated_bits = []
        for k, label in (("name", "imię"), ("origin", "pochodzenie"), ("role", "zawód"), ("interest", "zainteresowania")):
            v = ner_facts.get(k)
            if v:
                pf[k] = v
                just_learned.append(k)
                updated_bits.append(f"{label}: **{v}**")
        if updated_bits:
            st["user_profile"] = pf
            op = {"type": "update_profile", "fields": {k: v for k, v in ner_facts.items() if v}}
            t = _make_toast(
                "meta",
                "Zapamiętano profil użytkownika",
                ", ".join(b.replace("**", "") for b in updated_bits),
                "SHARE_USER_PROFILE",
                max(thought_prob, 0.85),
                True,
            )
            return _finish(
                "PROFILE_UPDATED",
                "BOT_ANSWERED_PROFILE",
                f"Miło wiedzieć! Zapamiętałem o Tobie: {', '.join(updated_bits)}.",
                t,
                "USER_PROFILE",
                op,
            )

    # 10. Smalltalk / ack (NO learning!)
    if _looks_like_smalltalk_short(text) or (thought == "SMALLTALK_OR_ACK" and thought_prob >= 0.60 and not _looks_like_question(text) and not has_explicit_teach_marker(text)):
        f = fold_pl(text)
        if any(w in f for w in ("hej", "czesc", "siema", "witaj", "dzien dobry")):
            rep = "Cześć! Jestem Iskra — możesz normalnie pytać, uczyć mnie nowych rzeczy w rozmowie albo poprawiać moje odpowiedzi."
            ba = "BOT_GREETED"
        elif any(w in f for w in ("dzieki", "dziekuje", "super", "swietnie", "brawo", "fajnie")):
            rep = "Cieszę się, że pomogłem! Jeśli chcesz sprawdzić moją pamięć albo dorzucić kolejny fakt, pisz śmiało."
            ba = "BOT_SMALLTALK"
        elif any(w in f for w in ("pa", "papa", "nara", "dobranoc", "do zobaczenia")):
            rep = "Do zobaczenia! Wszystko, czego się dziś nauczyłem, zostaje bezpiecznie w pamięci."
            ba = "BOT_SMALLTALK"
        else:
            rep = "Jasne! Daj znać, jeśli chcesz o coś zapytać albo przekazać kolejną informację."
            ba = "BOT_SMALLTALK"
        t = _make_toast("neutral", "Zwykła rozmowa — bez uczenia", "Nic nie zapisano w pamięci.", "SMALLTALK_OR_ACK", max(thought_prob, 0.75), False)
        return _finish("SMALLTALK", ba, rep, t)

    # 11. Explicit or spontaneous fact teaching (Confidence-tiered autonomy!)
    is_teach = (not blocked_from_auto_teach) and (has_explicit_teach_marker(text) or ((not _looks_like_non_fact_or_refusal(text)) and (not _looks_like_question(text)) and (thought == "TEACH_FACT_OR_DEF" or (thought == "CORRECT_BOT_REPLY" and thought_prob >= 0.45 and has_meaningful_content(text)))))
    if is_teach and has_meaningful_content(text) and not _looks_like_question(text):
        meta = extract_fact_anchors_and_title(text, pending_question=None, is_correction=False)
        cid = _card_id_from_subject(meta["subject"])
        card_data = {
            "id": cid,
            "title": meta["title"],
            "reply": meta["reply"],
            "anchors": meta["anchors"],
            "citation": cid,
            "created_from": "spontaneous_teach",
        }
        # Tier-1: explicit marker OR high neural auto_conf
        if has_explicit_teach_marker(text) or auto_conf >= TIER1_CONF:
            st["last_answered_card"] = {"id": cid, "title": meta["title"], "reply": meta["reply"], "locked": False, "locked_axiom": False}
            op = {"type": "upsert_card", "card": card_data, "reason": "spontaneous_teach"}
            t = _make_toast(
                "learned",
                "Nowy fakt → Nauczono automatycznie",
                f"Zapisano: „{meta['title']}” (pewność {int(round(max(auto_conf, 0.85 if has_explicit_teach_marker(text) else auto_conf) * 100))}%).",
                "TEACH_FACT_OR_DEF",
                max(thought_prob, 0.80 if has_explicit_teach_marker(text) else thought_prob),
                True,
            )
            return _finish(
                "LEARNED_FACT",
                "BOT_LEARNED_ACK",
                f"Zapisałem w pamięci: **{meta['title']}** — {meta['reply']}",
                t,
                cid,
                op,
            )
        # Tier-2: medium confidence -> natural 1-line confirmation in chat!
        if auto_conf >= TIER2_CONF:
            st["pending_confirm"] = card_data
            t = _make_toast(
                "confirm",
                "Niepewny fakt — pytam o zgodę",
                f"Propozycja: „{meta['title']}” (pewność {int(round(auto_conf * 100))}%).",
                "TEACH_FACT_OR_DEF",
                thought_prob,
                False,
            )
            return _finish(
                "CONFIRM_ASK",
                "BOT_ASKED_CONFIRM",
                f"Czy mam zapamiętać, że **{meta['title']}** — {meta['reply']} *(odpisz „tak” lub „nie”)*?",
                t,
                "CONFIRM_ASK",
            )

    # 12. Knowledge retrieval (Iskra-Recall) or honest gap (opens pending_gap!)
    if rc_hit and rc_card is not None:
        is_user = bool(not rc_card.get("locked", True) or rc_card.get("user_edited", False))
        st["last_answered_card"] = {
            "id": rc_card["id"],
            "title": rc_card["title"],
            "reply": str(rc_card.get("reply", "")),
            "locked": bool(rc_card.get("locked", True)),
            "locked_axiom": bool(rc_card.get("locked_axiom", False)),
        }
        st["last_graph_triple"] = None
        alias_note = f" (przez alias: {recall_res['alias_used']})" if recall_res.get("alias_used") else ""
        t = _make_toast(
            "neutral",
            "Odpowiedź z pamięci — bez uczenia" if is_user else "Pytanie — bez uczenia",
            f"Źródło: „{rc_card['title']}” ({recall_res.get('top1', 0):.2f}){alias_note}.",
            "ASK_KNOWLEDGE",
            max(thought_prob, 0.72),
            False,
        )
        return _finish(
            "ANSWERED_USER" if is_user else "ANSWERED_BASE",
            "BOT_ANSWERED_USER" if is_user else "BOT_ANSWERED_BASE",
            str(rc_card["reply"]),
            t,
            str(rc_card["id"]),
        )

    # KB_MISS -> honest admission + open pending_gap so the NEXT user message teaches naturally!
    if _looks_like_question(text) or thought == "ASK_KNOWLEDGE":
        subj = extract_subject_from_question(text)
        open_q = _is_open_practical_question(text)
        st["pending_gap"] = {"question": text, "subject": subj, "age": 0, "open_q": open_q}
        t = _make_toast(
            "gap",
            "Luka wiedzy — czekam na odpowiedź",
            "Twoja następna naturalna odpowiedź nauczy mnie tego faktu.",
            "ASK_KNOWLEDGE",
            max(thought_prob, 0.70),
            False,
        )
        label = f" o **{subj}**" if subj else ""
        reply_text = (
            "Nie mam jeszcze tej odpowiedzi w swojej bazie — napisz proszę w jednym zdaniu, jaka powinna być odpowiedź, a zapamiętam ją na przyszłość."
            if open_q
            else f"Jeszcze nie wiem{label} — napisz proszę w jednym zdaniu, co to jest lub jak powinno brzmieć, a zapamiętam automatycznie."
        )
        return _finish(
            "KB_MISS",
            "BOT_ASKED_GAP",
            reply_text,
            t,
            "KB_MISS",
        )

    # Final fallback: polite non-learning reply
    t = _make_toast("neutral", "Zwykła rozmowa — bez uczenia", "Brak jednoznacznego sygnału do zapisu.", "SMALLTALK_OR_ACK", thought_prob, False)
    return _finish(
        "SMALLTALK",
        "BOT_CLARIFIED",
        "Rozumiem. Jeśli chcesz, żebym coś zapamiętał na stałe, powiedz wprost albo napisz np. *„zapamiętaj, że…”* — a jeśli o coś pytasz, dodaj znak zapytania.",
        t,
    )
