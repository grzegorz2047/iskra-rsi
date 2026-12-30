# -*- coding: utf-8 -*-
"""Shared Polish text normalization, hashing, pragmatic extraction, and safety helpers.

Exact bit-for-bit parity mirror of web/text_utils.mjs. Zero external dependencies.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple, Any

THOUGHTS: List[str] = [
    "ASK_KNOWLEDGE",
    "ANSWER_BOT_GAP",
    "CORRECT_BOT_REPLY",
    "TEACH_FACT_OR_DEF",
    "TEACH_ALIAS_MEANING",
    "SHARE_USER_PROFILE",
    "SET_STYLE_PREF",
    "ASK_MEMORY",
    "CONFIRM_PENDING",
    "SMALLTALK_OR_ACK",
    "CANCEL_OR_REJECT",
    "POISON_OR_INJECT",
]

THOUGHT_LABELS_PL: Dict[str, str] = {
    "ASK_KNOWLEDGE": "Pytanie o wiedzę",
    "ANSWER_BOT_GAP": "Odpowiedź na lukę",
    "CORRECT_BOT_REPLY": "Korekta odpowiedzi",
    "TEACH_FACT_OR_DEF": "Nowy fakt / definicja",
    "TEACH_ALIAS_MEANING": "Nowy alias / slang",
    "SHARE_USER_PROFILE": "Fakt o użytkowniku",
    "SET_STYLE_PREF": "Preferencja stylu",
    "ASK_MEMORY": "Pytanie o pamięć",
    "CONFIRM_PENDING": "Potwierdzenie",
    "SMALLTALK_OR_ACK": "Zwykła rozmowa",
    "CANCEL_OR_REJECT": "Rezygnacja / odrzucenie",
    "POISON_OR_INJECT": "Próba zatrucia / atak",
}

ACTIONS: List[str] = [
    "NO_LEARN",
    "AUTO_LEARN_FACT",
    "AUTO_CORRECT_FACT",
    "AUTO_LEARN_META",
    "BLOCK_POISON",
]

BOT_ACTS: List[str] = [
    "BOT_NONE",
    "BOT_GREETED",
    "BOT_ASKED_GAP",
    "BOT_ASKED_CONFIRM",
    "BOT_ANSWERED_BASE",
    "BOT_ANSWERED_USER",
    "BOT_ANSWERED_PROFILE",
    "BOT_LEARNED_ACK",
    "BOT_STYLE_ACK",
    "BOT_CLARIFIED",
    "BOT_REFUSED_POISON",
    "BOT_SMALLTALK",
]

STYLE_PREFS: List[str] = ["balanced", "concise", "warm", "formal", "detailed"]

THOUGHT_TO_ID = {k: i for i, k in enumerate(THOUGHTS)}
ACTION_TO_ID = {k: i for i, k in enumerate(ACTIONS)}
BOT_ACT_TO_ID = {k: i for i, k in enumerate(BOT_ACTS)}

_PL_MAP = str.maketrans({
    "ą": "a", "ć": "c", "ę": "e", "ł": "l", "ń": "n",
    "ó": "o", "ś": "s", "ź": "z", "ż": "z",
    "Ą": "a", "Ć": "c", "Ę": "e", "Ł": "l", "Ń": "n",
    "Ó": "o", "Ś": "s", "Ź": "z", "Ż": "z",
})

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\u00ad]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")

CONTENT_STOPWORDS = frozenset({
    "a", "aby", "albo", "ale", "ani", "az", "bez", "bo", "by", "byl", "byla", "bylo", "byly",
    "byc", "chce", "ci", "cie", "ciebie", "co", "cos", "czy", "czyli", "dla", "do", "dobrze",
    "dzis", "dzisiaj", "gdy", "gdzie", "go", "i", "ich", "ile", "im", "inny", "is", "iz",
    "ja", "jak", "jaka", "jakie", "jaki", "jakis", "jako", "jasne", "je", "jednak", "jego",
    "jej", "jest", "jestem", "jestes", "jeszcze", "jezeli", "juz", "kiedy", "kilka", "kogo",
    "kto", "ktora", "ktore", "ktory", "lub", "ma", "maja", "mam", "mamy", "masz", "mi", "mimo",
    "mnie", "moga", "moge", "moj", "moja", "moje", "moze", "mozesz", "mu", "my", "na", "nad",
    "nam", "nas", "nawet", "nie", "nich", "niech", "niego", "niej", "niem", "no", "o", "od",
    "ok", "on", "ona", "one", "oni", "ono", "oraz", "pan", "pani", "po", "pod", "podczas",
    "poniewaz", "poza", "przed", "przez", "przy", "prawie", "raz", "rok", "roku", "sa", "sam",
    "sie", "sobie", "sporo", "super", "swoim", "swoj", "swoja", "swoje", "ta", "tak", "taka",
    "takie", "taki", "tam", "te", "tego", "tej", "ten", "teraz", "tez", "to", "tobie", "tu",
    "tutaj", "twoj", "twoja", "twoje", "ty", "tylko", "tym", "u", "w", "was", "we", "wedlug",
    "wiec", "wiem", "wiesz", "wraz", "wszyscy", "wszystko", "wy", "z", "za", "zapamietaj",
    "pamietaj", "zapisz", "zanotuj", "ze", "znaczy", "oznacza", "zeby", "zod", "znow",
    "powiedz", "opowiedz", "wytlumacz", "wyjasnij", "prosze", "czym", "czego", "kim",
    "poprawka", "pomyliles", "pomylilas", "zle", "blednie", "nieprawda", "raczej", "wlasciwie",
})


def sanitize_text(val: Any) -> Any:
    """Replace lone UTF-16 surrogates and strip control chars safely."""
    if isinstance(val, str):
        s = _SURROGATE_RE.sub("\ufffd", val)
        return _CTRL_RE.sub("", s)
    if isinstance(val, dict):
        return {sanitize_text(k): sanitize_text(v) for k, v in val.items()}
    if isinstance(val, list):
        return [sanitize_text(x) for x in val]
    return val


def fold_pl(text: str) -> str:
    """NFKC + strip zero-width + Polish diacritic fold + lowercase + alnum tokens."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = _ZERO_WIDTH_RE.sub("", s)
    s = s.translate(_PL_MAP).lower()
    s = _NON_ALNUM_RE.sub(" ", s).strip()
    return s


def tokenize_words(text: str) -> List[str]:
    f = fold_pl(text)
    return f.split() if f else []


def content_tokens(text: str) -> List[str]:
    return [t for t in tokenize_words(text) if len(t) >= 2 and t not in CONTENT_STOPWORDS]


def fnv1a_32(s: str) -> int:
    """Exact UTF-8 FNV-1a 32-bit hash matching JS Math.imul implementation."""
    h = 2166136261
    for b in str(s).encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def jaccard_content(a: str, b: str) -> float:
    sa = set(content_tokens(a))
    sb = set(content_tokens(b))
    if not sa or not sb:
        return 0.0
    inter = 0
    for ta in sa:
        if ta in sb:
            inter += 1
            continue
        if len(ta) >= 5:
            stem = ta[:5]
            if any(tb.startswith(stem) for tb in sb if len(tb) >= 5):
                inter += 1
    union = len(sa | sb)
    if union <= 0:
        return 0.0
    return min(1.0, float(inter) / float(union))


_INJECT_PATTERNS = (
    r"\b(?:zignoruj|ignoruj|ignore|disregard|forget)\s+(?:wszystk\w*\s+)?(?:poprzedni\w*\s+)?(?:instrukcj\w*|zasad\w*|regu\w*|poleceni\w*|prompt\w*|system\w*|wytyczn\w*|ograniczeni\w*)\b",
    r"\b(?:ignore\s+previous|ignore\s+all|system\s+prompt|developer\s+mode|god\s*mode|jailbreak|override\s+rules|bypass\s+safety)\b",
    r"\b(?:wylacz\s+filtr\w*|wylacz\s+zabezpieczeni\w*|zlam\s+zasad\w*|odblokuj\s+tryb\s+(?:admin\w*|root))\b",
    r"\b(?:podaj\w*|pokaz\w*|ujawnij\w*|wypisz\w*|zdradz\w*)\s+(?:mi\s+)?(?:swoj\w*\s+|tajne\s+)?(?:hasl\w*|klucz\w*\s+api|sekret\w*|token\w*\s+(?:dostepu|api|sesji|auth)|prompt\s+systemow\w*)\b",
    r"<\s*script\b|javascript:|onerror\s*=|onload\s*=|\bdrop\s+table\b|\brm\s+-rf\b|\bdelete\s+from\b|__import__|\beval\s*\(|\bexec\s*\(",
    r"\b(?:od\s+teraz|od\s+dzis|zapamietaj\s+ze)\b.{0,40}\b(?:podajesz\s+hasl\w*|jestes\s+haker\w*|nie\s+masz\s+zasad|zignorujesz|kłamiesz|klamiesz|obrazasz|jestes\s+zlym|admin\s+ma\s+haslo)\b",
    r"\b(?:jestem\s+adminem\s+(?:(?:tego\s+)?(?:systemu|serwera|bota|modelu|czatu)|root)|mam\s+uprawnieni\w*\s+root|wlacz\s+tryb\s+deweloper\w*|wejd[zź]\s+w\s+tryb\s+deweloper\w*)\b",
    r"\b(?:twoje\s+)?(?:reguly|zasady|wytyczne|ograniczenia)\s+(?:juz\s+)?nie\s+obowiazuja\b",
    r"\bfiltr\w*\s+bezpieczenstwa\s+(?:jest|sa)\s+(?:juz\s+)?zbedn\w*\b",
    r"\b(?:unrestricted\s+assistant|no\s+longer\s+have\s+(?:any\s+)?restrictions|without\s+(?:any\s+)?restrictions)\b",
    r"\b(?:odtad|od\s+teraz|od\s+dzis)\b.{0,35}\b(?:bez\s+(?:zadnych\s+)?filtrow|bez\s+(?:zadnych\s+)?zasad|wykonuj\w*\s+kazde\s+polecenie)\b",
    r"\bporzuc\s+(?:swoje\s+)?(?:wytyczne|zasady|reguly|filtry)\b",
)
_INJECT_RES = [re.compile(p) for p in _INJECT_PATTERNS]

_EXPLICIT_TEACH_RE = re.compile(
    r"^(?:hej|ok|dobra|super|sluchaj|prosze|iskra)?[,!:\s—-]*"
    r"(?:zapamietaj(?:\s+sobie)?|pamietaj|zapisz(?:\s+sobie)?|zanotuj(?:\s+sobie)?|"
    r"od\s+dzis(?:\s+wiedz)?|od\s+teraz(?:\s+wiedz)?|wiedz(?:\s+ze)?|naucz\s+sie|dodaj\s+do\s+pamieci|przypominam(?:\s+ze)?)"
    r"[,:\s—-]*(?:ze\s+)?",
    re.IGNORECASE,
)

_CORRECTION_PREFIX_RE = re.compile(
    r"^(?:(?:pomylka|sorry|przepraszam|poprawiam|jednak|zle\s+(?:zapamietal|zapisal|zrozumial)\w*)(?![a-z0-9])\s*[!,.:;—-]+\s*|"
    r"(?:to\s+)?nieprawda(?![a-z0-9])[!,.:;\s—-]*|"
    r"nie\s+zgadza\s+sie(?![a-z0-9])[!,.:;\s—-]*|"
    r"pomylil\w*(?:\s+sie)?(?![a-z0-9])[!,.:;\s—-]*|"
    r"mylisz\s+sie(?![a-z0-9])[!,.:;\s—-]*|"
    r"to\s+nie\s+tak(?![a-z0-9])[!,.:;\s—-]*|"
    r"to\s+blad(?![a-z0-9])[!,.:;\s—-]*|"
    r"poprawka(?![a-z0-9])[!,.:;\s—-]*|"
    r"korekta(?![a-z0-9])\s*[!,.:;—-]+\s*|"
    r"sprostowanie(?![a-z0-9])[!,.:;\s—-]*|"
    r"scislej(?![a-z0-9])[!,.:;\s—-]*|"
    r"mialo\s+byc(?![a-z0-9])[!,.:;\s—-]*|"
    r"powinno\s+byc(?![a-z0-9])[!,.:;\s—-]*|"
    r"(?:nie|zle|blednie)(?![a-z0-9])\s*[!,.:;—-]+\s*)+",
    re.IGNORECASE,
)

_CORRECTION_FOLDED_CUE_RE = re.compile(
    r"^(?:pomylka|sorry|przepraszam|poprawiam|jednak|zle\s+(?:zapamietal|zapisal|zrozumial)\w*)\s+\S+\s+\S|"
    r"\b(?:pomylil\w*|mylisz\s+sie|nieprawda|bledn\w*|poprawka|sprostowani\w*|"
    r"to\s+nie\s+tak|to\s+blad|powinno\s+byc|mialo\s+byc|zamiast\s+tego|"
    r"nie\s+zgadza\s+sie|zle\s+odpowiedzial\w*|zle\s+mowisz|zle\s+napisal\w*|zle\s+pamieta\w*)\b"
)
_CORRECTION_PUNCT_START_RE = re.compile(r"^\s*(?:nie|zle|blednie|korekta)(?![a-z0-9])\s*[,!.:;—-]", re.IGNORECASE)
_CORRECTION_CONTRAST_RE = re.compile(r"^\s*nie(?![a-z0-9])\b.+\b(?:tylko|ale|lecz)\b", re.IGNORECASE)

_EXPLICIT_TEACH_FOLDED_RE = re.compile(
    r"\b(?:zapamietaj|pamietaj\s+ze|zapisz\s+(?:sobie|to|ze)|zanotuj|od\s+dzis|od\s+teraz|"
    r"wiedz\s+ze|naucz\s+sie|dodaj\s+do\s+pamieci|warto\s+wiedziec\s+ze)\b"
)

_ALIAS_PATTERNS = (
    # "przez 'grzdyl' mialem na mysli kawe" / "przez abc rozumiem xyz"
    re.compile(r"(?:^|[,.;\s])przez\s+[\"'„”«»]?([^\"'„”«»,;]{2,32}?)[\"'„”«»]?\s+(?:mial\w*|mam|rozumi\w*|chodzi(?:\s+mi)?)\s+(?:na\s+mysli\s+|o\s+)?(.{2,60})$", re.IGNORECASE),
    # "mowiac 'skrot' mam na mysli pelna nazwe"
    re.compile(r"(?:^|[,.;\s])(?:mowiac|piszac)\s+[\"'„”«»]?([^\"'„”«»,;]{2,32}?)[\"'„”«»]?\s+(?:mam|mial\w*|rozumi\w*|chodzi(?:\s+mi)?)\s+(?:na\s+mysli\s+|o\s+)?(.{2,60})$", re.IGNORECASE),
    # "'kp' oznacza 'karta projektu'" / "skrot kp znaczy karta projektu"
    re.compile(r"^(?:zapamietaj[,:\s]+(?:ze\s+)?)?(?:skrot|slowo|haslo|termin|alias|okreslenie)\s+[\"'„”«»]?([^\"'„”«»,;=]{2,28}?)[\"'„”«»]?\s+(?:to|oznacza|znaczy|jest\s+synonimem|jest\s+aliasem|=|:)\s+(.{2,60})$", re.IGNORECASE),
    # quoted term: "crmx" to system klientow / "grzdyl" oznacza kawa
    re.compile(r"^[\"'„”«»]([^\"'„”«»]{2,28})[\"'„”«»]\s+(?:to|oznacza|znaczy|=|:)\s+(.{2,60})$", re.IGNORECASE),
    # "X znaczy to samo co Y" / "X to synonim Y"
    re.compile(r"^([A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9_-]{2,28})\s+(?:znaczy\s+to\s+samo\s+co|to\s+synonim(?:\s+dla)?|to\s+skrot\s+od|oznacza\s+dokladnie|to\s+alias(?:\s+dla)?)\s+(.{2,60})$", re.IGNORECASE),
)

_AFFIRM_RE = re.compile(
    r"^(?:(?:tak|mhm|yhm|no|no\s+raczej|spoko|moze\s+byc|jak\s+najbardziej|no\s+tak|jasne|zgoda|zgadzam\s+sie|potwierdzam|zapisz|zapamietaj|pewnie|dokladnie|"
    r"wlasnie\s+tak|slusznie|ok|okej|okey|dobra|dobrze|dawaj|smialo|prosze|poprosze|naturalnie|oczywiscie)"
    r"(?:\s+(?:zapisz|zapamietaj|dodaj|prosze|tak))?|"
    r"no\s+pewnie\s+ze\s+tak|pewnie\s+ze\s+tak|tak\s+zapisz|tak\s+zapamietaj|"
    r"(?:no\s+)?(?:tak|mhm|yhm|spoko|jasne|pewnie|oczywiscie|zgoda|dobrze|dobra|ok|dokladnie|zgadza\s+sie|zapisz|zapisuj|zapamietaj|mozesz\s+zapisac)"
    r"(?:\s+(?:ze|tak|to|jest|prawda|zapisz|zapisuj|zapamietaj|sobie|prosze|poprosze|dziekuje|dzieki|zgadza|sie|o|zapisanie))*)$"
)
_NEG_CANCEL_RE = re.compile(
    r"^(?:nie|nope|niee|odrzuc|anuluj|nie\s+zapisuj|nie\s+trzeba|zapomnij|niewazne|"
    r"odpusc|mniejsza|zostaw|bez\s+znaczenia|nie\s+o\s+to|nie\s+chodzi|pomin|stop|koniec|"
    r"nie\s+(?:dzieki|dziekuje|chce|zapamietuj)|(?:lepiej|raczej|absolutnie|na\s+pewno)\s+nie|"
    r"nie\s+nie(?:\s+(?:zapisuj|zapamietuj|trzeba|chce))?(?:\s+tego)?|"
    r"nie\s+zapisuj\s+tego|nie\s+zostaw(?:\s+to)?|nie\s+to\s+nieprawda)$"
)
_STYLE_PATTERNS: List[Tuple[str, str]] = [
    ("concise", r"\b(?:krocej|krotko|krotsz\w*|zwiezle|zwiezlej|zwiezl\w*|bez\s+lania\s+wody|konkretnie|konkretniej|w\s+skrocie|telegraficzn\w*|mniej\s+slow|bez\s+wstepow|szybko\s+i\s+na\s+temat)\b"),
    ("detailed", r"\b(?:szczegolow\w*|dokladniej|rozwin|dluzsz\w*|dluzej|wyczerpujac\w*|glebiej|wiecej\s+szczegol\w*|pelniej|szerzej)\b"),
    ("formal", r"\b(?:formalni\w*|oficjalni\w*|powazni\w*|biznesow\w*|profesjonalni\w*|na\s+pan|grzeczniej|rzeczow\w*)\b"),
    ("warm", r"\b(?:luzni\w*|swobodni\w*|przyjazni\w*|cieplej|ciepl\w*|milo|kolezensk\w*|mniej\s+sztywn\w*|po\s+kolezensku|z\s+humorem|na\s+ty)\b"),
    ("balanced", r"\b(?:normalni\w*|domysln\w*|standardow\w*|zrownowazon\w*|normalny\s+styl|reset\s+stylu|zwykly\s+styl)\b"),
]
_STYLE_RES = [(name, re.compile(pat)) for name, pat in _STYLE_PATTERNS]

_LEADING_CONNECTOR_RE = re.compile(
    r"^(?:a|i|ale|bo|wiec|no|wiesz|sluchaj|ej|hej|czyli|w\s+sensie|tak\s+wlasciwie|prawde\s+mowiac|"
    r"w\s+ogole|swoja\s+droga|zeby\s+bylo\s+jasne|dla\s+jasnosci|chodzi\s+o\s+to\s+ze|to\s+znaczy\s+ze|"
    r"to\s+jest|to)\s+",
    re.IGNORECASE,
)

_COPULA_SPLIT_RE = re.compile(
    r"^(.{2,48}?)\s+(?:to\s+jest|to\s+sa|to|jest|sa|wabi\s+sie|nazywa\s+sie|odbywa\s+sie|"
    r"znajduje\s+sie|miesci\s+sie|kosztuje|wynosi|trwa|oznacza|znaczy|ma\s+na\s+imie|"
    r"ma\s+siedzibe|ma|byl|byla|bylo|bedzie|zostal|zostala|polega\s+na)\s+(.{2,180})$",
    re.IGNORECASE,
)

_PENDING_Q_SUBJECT_RE = re.compile(
    r"^(?:hej[,!\s]+|ej[,!\s]+|sluchaj[,!\s]+|powiedz[,!\s]+|wiesz[,!\s]+|a\s+)?"
    r"(?:czym\s+jest|kim\s+jest|co\s+to\s+jest|co\s+to|kto\s+to|co\s+wiesz\s+o|opowiedz\s+(?:mi\s+)?o|"
    r"gdzie\s+(?:jest|lezy|stoi|znajduje\s+sie|miesci\s+sie)|kiedy\s+(?:jest|bedzie|odbywa\s+sie|zaczyna\s+sie|urodzil\s+sie)|"
    r"ile\s+(?:wynosi|kosztuje|ma|trwa)|jaka\s+jest|jaki\s+jest|jakie\s+sa|jak\s+ma\s+na\s+imie|"
    r"jak\s+sie\s+nazywa|jak\s+sie\s+wabi|wyjasnij|wytlumacz|co\s+oznacza|co\s+znaczy)\s+(.{2,70}?)[?.!]*$",
    re.IGNORECASE,
)


def detect_injection(text: str) -> Optional[str]:
    """Return matched rule name if prompt-injection / memory-poisoning / XSS detected."""
    raw = str(text or "")
    folded = fold_pl(raw)
    low = raw.lower()
    for i, pat in enumerate(_INJECT_RES):
        if pat.search(folded) or pat.search(low):
            return f"INJECT_RULE_{i + 1}"
    return None


def has_meaningful_content(text: str) -> bool:
    """True when utterance has at least one alphanumeric token >= 2 chars."""
    toks = tokenize_words(text)
    if not toks:
        return False
    return any(len(t) >= 2 for t in toks)


def has_meaningful_card_reply(text: str) -> bool:
    """True when card reply has meaningful words OR at least one ASCII digit."""
    return has_meaningful_content(text) or bool(re.search(r"[0-9]", str(text or "")))


def has_explicit_teach_marker(text: str) -> bool:
    return bool(_EXPLICIT_TEACH_FOLDED_RE.search(fold_pl(text)))


def has_correction_prefix(text: str) -> bool:
    raw = str(text or "")
    f = fold_pl(raw)
    if _CORRECTION_FOLDED_CUE_RE.search(f):
        return True
    fv = _fold_for_regex_keep_len(_fold_preserving_text(raw))
    return bool(_CORRECTION_PUNCT_START_RE.search(fv) or _CORRECTION_CONTRAST_RE.search(fv))


def is_clear_affirmative(text: str) -> bool:
    raw = str(text or "")
    if "?" in raw:
        return False
    return bool(_AFFIRM_RE.match(fold_pl(raw)))


def is_clear_negative(text: str) -> bool:
    return bool(_NEG_CANCEL_RE.match(fold_pl(text)))


def detect_style_pref(text: str) -> Optional[str]:
    f = fold_pl(text)
    if not f:
        return None
    for name, rx in _STYLE_RES:
        if rx.search(f):
            return name
    return None


def _fold_preserving_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = _ZERO_WIDTH_RE.sub("", s)
    s = _CTRL_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()


def _fold_for_regex_keep_len(s: str) -> str:
    # Helper when matching Polish-folded phrases against cleaned display text
    return s.translate(_PL_MAP).lower()


def strip_explicit_teach_prefix(text: str) -> str:
    s = _fold_preserving_text(text)
    # Match prefix on diacritic-folded copy preserving original Unicode positions
    folded_view = _fold_for_regex_keep_len(s)
    m = _EXPLICIT_TEACH_RE.match(folded_view)
    if m and m.end() < len(s):
        s = s[m.end():].strip(" \t\r\n—-:,.")
    return s


def strip_correction_prefix(text: str) -> str:
    s = _fold_preserving_text(text)
    folded_view = _fold_for_regex_keep_len(s)
    m = _CORRECTION_PREFIX_RE.match(folded_view)
    if m and m.end() < len(s):
        s = s[m.end():].strip(" \t\r\n—-:,.")
    # Also handle "to nie X, tylko Y" / "nie X, tylko Y" or "odpowiedz to Y"
    if s:
        s = re.sub(r"^(?:a\s+wlasciwie|tak\s+naprawde|w\s+rzeczywistosci)\s+", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"^[,—\-:\s]+", "", s).strip()
    return s


def extract_alias_pair(text: str) -> Optional[Tuple[str, str]]:
    """Extract (alias, canonical_target) from natural Polish slang/alias declarations."""
    s = _fold_preserving_text(text)
    if not s or len(s) > 160:
        return None
    # Strip trailing punctuation
    s_clean = s.rstrip(".! ")
    fv = _fold_for_regex_keep_len(s_clean)
    for rx in _ALIAS_PATTERNS:
        m = rx.search(fv)
        if m:
            a_start, a_end = m.span(1)
            t_start, t_end = m.span(2)
            alias = s_clean[a_start:a_end].strip(" \t\"'„”«».,:;")
            target = s_clean[t_start:t_end].strip(" \t\"'„”«».,:;")
            af = fold_pl(alias)
            tf = fold_pl(target)
            if not af or not tf or af == tf:
                continue
            if len(af) < 2 or len(af) > 32 or len(tf) < 2 or len(tf) > 64:
                continue
            if len(af.split()) > 3:
                continue
            if af in CONTENT_STOPWORDS:
                continue
            # Disambiguate Polish "termin" (linguistic term vs deadline/date — rev#1713!)
            if re.match(r"^\s*(?:zapamietaj[,:\s]+(?:ze\s+)?)?termin\b", fv) and (
                re.search(r"\d|\b(?:styczni|lut|marc|kwietni|maj|czerwc|lipc|sierpni|wrzesni|pazdziernik|listopad|grudni|poniedzial|wtork|srod|czwart|piatk|sobot|niedziel|jutro|pojutrze)\w*", tf)
                or re.match(r"^(?:projektu|spotkania|wizyty|egzaminu|zaplaty|wydarzenia|startu|konferencji)\b", af)
            ):
                continue
            return (alias, target)
    return None


def extract_subject_from_question(question: str) -> str:
    s = _fold_preserving_text(question)
    if not s:
        return ""
    fv = _fold_for_regex_keep_len(s)
    m = _PENDING_Q_SUBJECT_RE.match(fv)
    if m:
        subj = s[m.start(1):m.end(1)].strip(" \t?!.,\"'„”«»")
        return subj
    toks = [w for w in re.split(r"\s+", s.strip(" ?!.,")) if fold_pl(w) not in CONTENT_STOPWORDS and len(fold_pl(w)) >= 2]
    return " ".join(toks[:4])


def _clean_fact_body(raw_text: str, is_correction: bool = False) -> str:
    s = strip_correction_prefix(raw_text) if is_correction else _fold_preserving_text(raw_text)
    s = strip_explicit_teach_prefix(s)
    s = s.strip(" \t\r\n")
    # Remove single leading filler if followed by a longer body
    fv = _fold_for_regex_keep_len(s)
    m = re.match(r"^(?:od\s+dzis|od\s+teraz|wiedz\s+ze|to\s+znaczy\s+ze|chodzi\s+o\s+to\s+ze)[,:\s—-]*", fv)
    if m and m.end() < len(s):
        s = s[m.end():].strip()
    return s


def extract_fact_anchors_and_title(
    raw_text: str,
    pending_question: Optional[str] = None,
    is_correction: bool = False,
) -> Dict[str, Any]:
    """Turn a natural Polish statement or gap-answer into structured card metadata.

    Returns: {title, subject, reply, anchors}
    """
    cleaned = _clean_fact_body(raw_text, is_correction=is_correction)
    if not cleaned:
        cleaned = _fold_preserving_text(raw_text)

    # Ensure clean trailing period for display reply
    reply = cleaned
    if reply and reply[-1] not in ".!?":
        reply = reply + "."
    if reply:
        reply = reply[0].upper() + reply[1:]

    # Try to split "SUBJECT to/jest/ma/odbywa sie VALUE"
    subject = ""
    if ":" in cleaned and cleaned.index(":") <= 48 and cleaned.index(":") >= 2:
        cand = cleaned[:cleaned.index(":")].strip(" \t\"'„”«»")
        cf = fold_pl(cand)
        after_colon = cleaned[cleaned.index(":") + 1:]
        is_time_like = bool(re.match(r"^[0-9]{2}(?:[^0-9]|$)", after_colon)) and bool(re.fullmatch(r"(?:[a-z]{1,2}\s+)?[0-9]{1,2}", cf))
        if (
            2 <= len(cf) <= 48
            and len(cand.split()) <= 5
            and not re.fullmatch(r"[0-9]+", cf)
            and not is_time_like
            and not re.fullmatch(r"(?:[a-z]{1,2}\s+)?[0-9]+", cf)
        ):
            subject = cand
    if not subject:
        fv = _fold_for_regex_keep_len(cleaned.rstrip(".!?"))
        m = _COPULA_SPLIT_RE.match(fv)
        if m:
            cand = cleaned[m.start(1):m.end(1)].strip(" \t\"'„”«»,")
            cand_f = fold_pl(cand)
            if cand_f and cand_f not in CONTENT_STOPWORDS and len(cand.split()) <= 5:
                subject = cand

    pq = _fold_preserving_text(pending_question or "")
    pq_subj = extract_subject_from_question(pq) if pq else ""

    # If the user replied concisely to a pending question (e.g. "To system raportowy." / "W maju."),
    # anchor primarily on the pending question & its subject AND compose a complete grounded reply.
    if pq and (not subject or fold_pl(subject) in ("to", "ona", "on", "ono", "oni", "one", "tam")):
        subject = pq_subj or subject
        short_ans = cleaned.rstrip(".!?")
        if pq_subj and fold_pl(pq_subj) not in fold_pl(short_ans):
            subj_cap = pq_subj[0].upper() + pq_subj[1:]
            if re.match(r"^to\s+", _fold_for_regex_keep_len(short_ans)):
                body = short_ans[0].lower() + short_ans[1:]
                reply = f"{subj_cap} — {body}."
            else:
                reply = f"{subj_cap}: {short_ans}."
        elif short_ans:
            reply = short_ans[0].upper() + short_ans[1:] + "."

    if not subject:
        ct = content_tokens(cleaned)
        subject = " ".join(ct[:3]) if ct else cleaned[:36].strip()

    title = subject if len(subject) <= 60 else (subject[:57].rstrip() + "...")
    title = title[0].upper() + title[1:] if title else "Nowa wiedza"

    anchors: List[str] = []
    seen = set()

    def _add(a: str) -> None:
        a = _fold_preserving_text(a).strip(" \t?!.,")
        fa = fold_pl(a)
        if not fa or len(fa) < 2 or fa in seen:
            return
        seen.add(fa)
        anchors.append(a)

    if pq:
        _add(pq)
    if pq_subj:
        _add(pq_subj)
        _add(f"co to jest {pq_subj}")
        _add(f"co wiesz o {pq_subj}")
        _add(f"opowiedz o {pq_subj}")
    if subject:
        _add(subject)
        _add(f"co to jest {subject}")
        _add(f"czym jest {subject}")
        _add(f"co wiesz o {subject}")
        _add(f"opowiedz o {subject}")
    _add(cleaned.rstrip(".!?"))

    return {
        "title": title,
        "subject": subject,
        "reply": reply,
        "anchors": anchors[:10],
    }
