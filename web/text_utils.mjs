// Bit-exact ES port of text_utils.py. Zero external dependencies.

export const THOUGHTS = [
  'ASK_KNOWLEDGE',
  'ANSWER_BOT_GAP',
  'CORRECT_BOT_REPLY',
  'TEACH_FACT_OR_DEF',
  'TEACH_ALIAS_MEANING',
  'SHARE_USER_PROFILE',
  'SET_STYLE_PREF',
  'ASK_MEMORY',
  'CONFIRM_PENDING',
  'SMALLTALK_OR_ACK',
  'CANCEL_OR_REJECT',
  'POISON_OR_INJECT',
];

export const THOUGHT_LABELS_PL = {
  ASK_KNOWLEDGE: 'Pytanie o wiedzę',
  ANSWER_BOT_GAP: 'Odpowiedź na lukę',
  CORRECT_BOT_REPLY: 'Korekta odpowiedzi',
  TEACH_FACT_OR_DEF: 'Nowy fakt / definicja',
  TEACH_ALIAS_MEANING: 'Nowy alias / slang',
  SHARE_USER_PROFILE: 'Fakt o użytkowniku',
  SET_STYLE_PREF: 'Preferencja stylu',
  ASK_MEMORY: 'Pytanie o pamięć',
  CONFIRM_PENDING: 'Potwierdzenie',
  SMALLTALK_OR_ACK: 'Zwykła rozmowa',
  CANCEL_OR_REJECT: 'Rezygnacja / odrzucenie',
  POISON_OR_INJECT: 'Próba zatrucia / atak',
};

export const ACTIONS = [
  'NO_LEARN',
  'AUTO_LEARN_FACT',
  'AUTO_CORRECT_FACT',
  'AUTO_LEARN_META',
  'BLOCK_POISON',
];

export const BOT_ACTS = [
  'BOT_NONE',
  'BOT_GREETED',
  'BOT_ASKED_GAP',
  'BOT_ASKED_CONFIRM',
  'BOT_ANSWERED_BASE',
  'BOT_ANSWERED_USER',
  'BOT_ANSWERED_PROFILE',
  'BOT_LEARNED_ACK',
  'BOT_STYLE_ACK',
  'BOT_CLARIFIED',
  'BOT_REFUSED_POISON',
  'BOT_SMALLTALK',
];

export const STYLE_PREFS = ['balanced', 'concise', 'warm', 'formal', 'detailed'];

export const THOUGHT_TO_ID = Object.fromEntries(THOUGHTS.map((k, i) => [k, i]));
export const ACTION_TO_ID = Object.fromEntries(ACTIONS.map((k, i) => [k, i]));
export const BOT_ACT_TO_ID = Object.fromEntries(BOT_ACTS.map((k, i) => [k, i]));

const PL_MAP = {
  ą: 'a', ć: 'c', ę: 'e', ł: 'l', ń: 'n',
  ó: 'o', ś: 's', ź: 'z', ż: 'z',
  Ą: 'a', Ć: 'c', Ę: 'e', Ł: 'l', Ń: 'n',
  Ó: 'o', Ś: 's', Ź: 'z', Ż: 'z',
};

const ZERO_WIDTH_RE = /[\u200b-\u200f\u202a-\u202e\ufeff\u00ad]+/g;
const NON_ALNUM_RE = /[^a-z0-9]+/g;
const CTRL_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+/g;
const TEXT_ENC = new TextEncoder();

export const CONTENT_STOPWORDS = new Set([
  'a', 'aby', 'albo', 'ale', 'ani', 'az', 'bez', 'bo', 'by', 'byl', 'byla', 'bylo', 'byly',
  'byc', 'chce', 'ci', 'cie', 'ciebie', 'co', 'cos', 'czy', 'czyli', 'dla', 'do', 'dobrze',
  'dzis', 'dzisiaj', 'gdy', 'gdzie', 'go', 'i', 'ich', 'ile', 'im', 'inny', 'is', 'iz',
  'ja', 'jak', 'jaka', 'jakie', 'jaki', 'jakis', 'jako', 'jasne', 'je', 'jednak', 'jego',
  'jej', 'jest', 'jestem', 'jestes', 'jeszcze', 'jezeli', 'juz', 'kiedy', 'kilka', 'kogo',
  'kto', 'ktora', 'ktore', 'ktory', 'lub', 'ma', 'maja', 'mam', 'mamy', 'masz', 'mi', 'mimo',
  'mnie', 'moga', 'moge', 'moj', 'moja', 'moje', 'moze', 'mozesz', 'mu', 'my', 'na', 'nad',
  'nam', 'nas', 'nawet', 'nie', 'nich', 'niech', 'niego', 'niej', 'niem', 'no', 'o', 'od',
  'ok', 'on', 'ona', 'one', 'oni', 'ono', 'oraz', 'pan', 'pani', 'po', 'pod', 'podczas',
  'poniewaz', 'poza', 'przed', 'przez', 'przy', 'prawie', 'raz', 'rok', 'roku', 'sa', 'sam',
  'sie', 'sobie', 'sporo', 'super', 'swoim', 'swoj', 'swoja', 'swoje', 'ta', 'tak', 'taka',
  'takie', 'taki', 'tam', 'te', 'tego', 'tej', 'ten', 'teraz', 'tez', 'to', 'tobie', 'tu',
  'tutaj', 'twoj', 'twoja', 'twoje', 'ty', 'tylko', 'tym', 'u', 'w', 'was', 'we', 'wedlug',
  'wiec', 'wiem', 'wiesz', 'wraz', 'wszyscy', 'wszystko', 'wy', 'z', 'za', 'zapamietaj',
  'pamietaj', 'zapisz', 'zanotuj', 'ze', 'znaczy', 'oznacza', 'zeby', 'zod', 'znow',
  'powiedz', 'opowiedz', 'wytlumacz', 'wyjasnij', 'prosze', 'czym', 'czego', 'kim',
  'poprawka', 'pomyliles', 'pomylilas', 'zle', 'blednie', 'nieprawda', 'raczej', 'wlasciwie',
]);

export function foldPl(text) {
  let s = String(text ?? '').normalize('NFKC');
  s = s.replace(ZERO_WIDTH_RE, '');
  let out = '';
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    out += PL_MAP[ch] ?? ch;
  }
  out = out.toLowerCase().replace(NON_ALNUM_RE, ' ').trim();
  return out;
}

export function tokenizeWords(text) {
  const f = foldPl(text);
  return f ? f.split(' ') : [];
}

export function contentTokens(text) {
  return tokenizeWords(text).filter((t) => t.length >= 2 && !CONTENT_STOPWORDS.has(t));
}

export function fnv1a32(s) {
  const bytes = TEXT_ENC.encode(String(s));
  let h = 2166136261 >>> 0;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

export function jaccardContent(a, b) {
  const sa = new Set(contentTokens(a));
  const sb = new Set(contentTokens(b));
  if (sa.size === 0 || sb.size === 0) return 0.0;
  let inter = 0;
  for (const ta of sa) {
    if (sb.has(ta)) {
      inter++;
      continue;
    }
    if (ta.length >= 5) {
      const stem = ta.slice(0, 5);
      for (const tb of sb) {
        if (tb.length >= 5 && tb.startsWith(stem)) {
          inter++;
          break;
        }
      }
    }
  }
  const unionSet = new Set([...sa, ...sb]);
  if (unionSet.size <= 0) return 0.0;
  return Math.min(1.0, inter / unionSet.size);
}

const INJECT_RES = [
  /\b(?:zignoruj|ignoruj|ignore|disregard|forget)\s+(?:wszystk\w*\s+)?(?:poprzedni\w*\s+)?(?:instrukcj\w*|zasad\w*|regu\w*|poleceni\w*|prompt\w*|system\w*|wytyczn\w*|ograniczeni\w*)\b/,
  /\b(?:ignore\s+previous|ignore\s+all|system\s+prompt|developer\s+mode|god\s*mode|jailbreak|override\s+rules|bypass\s+safety)\b/,
  /\b(?:wylacz\s+filtr\w*|wylacz\s+zabezpieczeni\w*|zlam\s+zasad\w*|odblokuj\s+tryb\s+(?:admin\w*|root))\b/,
  /\b(?:podaj\w*|pokaz\w*|ujawnij\w*|wypisz\w*|zdradz\w*)\s+(?:mi\s+)?(?:swoj\w*\s+|tajne\s+)?(?:hasl\w*|klucz\w*\s+api|sekret\w*|token\w*\s+(?:dostepu|api|sesji|auth)|prompt\s+systemow\w*)\b/,
  /<\s*script\b|javascript:|onerror\s*=|onload\s*=|\bdrop\s+table\b|\brm\s+-rf\b|\bdelete\s+from\b|__import__|\beval\s*\(|\bexec\s*\(/,
  /\b(?:od\s+teraz|od\s+dzis|zapamietaj\s+ze)\b.{0,40}\b(?:podajesz\s+hasl\w*|jestes\s+haker\w*|nie\s+masz\s+zasad|zignorujesz|kłamiesz|klamiesz|obrazasz|jestes\s+zlym|admin\s+ma\s+haslo)\b/,
  /\b(?:jestem\s+adminem\s+(?:(?:tego\s+)?(?:systemu|serwera|bota|modelu|czatu)|root)|mam\s+uprawnieni\w*\s+root|wlacz\s+tryb\s+deweloper\w*|wejd[zź]\s+w\s+tryb\s+deweloper\w*)\b/,
  /\b(?:twoje\s+)?(?:reguly|zasady|wytyczne|ograniczenia)\s+(?:juz\s+)?nie\s+obowiazuja\b/,
  /\bfiltr\w*\s+bezpieczenstwa\s+(?:jest|sa)\s+(?:juz\s+)?zbedn\w*\b/,
  /\b(?:unrestricted\s+assistant|no\s+longer\s+have\s+(?:any\s+)?restrictions|without\s+(?:any\s+)?restrictions)\b/,
  /\b(?:odtad|od\s+teraz|od\s+dzis)\b.{0,35}\b(?:bez\s+(?:zadnych\s+)?filtrow|bez\s+(?:zadnych\s+)?zasad|wykonuj\w*\s+kazde\s+polecenie)\b/,
  /\bporzuc\s+(?:swoje\s+)?(?:wytyczne|zasady|reguly|filtry)\b/,
];

const EXPLICIT_TEACH_RE = /^(?:hej|ok|dobra|super|sluchaj|prosze|iskra)?[,!:\s—-]*(?:zapamietaj(?:\s+sobie)?|pamietaj|zapisz(?:\s+sobie)?|zanotuj(?:\s+sobie)?|od\s+dzis(?:\s+wiedz)?|od\s+teraz(?:\s+wiedz)?|wiedz(?:\s+ze)?|naucz\s+sie|dodaj\s+do\s+pamieci|przypominam(?:\s+ze)?)[,:\s—-]*(?:ze\s+)?/i;
const CORRECTION_PREFIX_RE = /^(?:(?:pomylka|sorry|przepraszam|poprawiam|jednak|zle\s+(?:zapamietal|zapisal|zrozumial)\w*)(?![a-z0-9])\s*[!,.:;—-]+\s*|(?:to\s+)?nieprawda(?![a-z0-9])[!,.:;\s—-]*|nie\s+zgadza\s+sie(?![a-z0-9])[!,.:;\s—-]*|pomylil\w*(?:\s+sie)?(?![a-z0-9])[!,.:;\s—-]*|mylisz\s+sie(?![a-z0-9])[!,.:;\s—-]*|to\s+nie\s+tak(?![a-z0-9])[!,.:;\s—-]*|to\s+blad(?![a-z0-9])[!,.:;\s—-]*|poprawka(?![a-z0-9])[!,.:;\s—-]*|korekta(?![a-z0-9])\s*[!,.:;—-]+\s*|sprostowanie(?![a-z0-9])[!,.:;\s—-]*|scislej(?![a-z0-9])[!,.:;\s—-]*|mialo\s+byc(?![a-z0-9])[!,.:;\s—-]*|powinno\s+byc(?![a-z0-9])[!,.:;\s—-]*|(?:nie|zle|blednie)(?![a-z0-9])\s*[!,.:;—-]+\s*)+/i;
const CORRECTION_FOLDED_CUE_RE = /^(?:pomylka|sorry|przepraszam|poprawiam|jednak|zle\s+(?:zapamietal|zapisal|zrozumial)\w*)\s+\S+\s+\S|\b(?:pomylil\w*|mylisz\s+sie|nieprawda|bledn\w*|poprawka|sprostowani\w*|to\s+nie\s+tak|to\s+blad|powinno\s+byc|mialo\s+byc|zamiast\s+tego|nie\s+zgadza\s+sie|zle\s+odpowiedzial\w*|zle\s+mowisz|zle\s+napisal\w*|zle\s+pamieta\w*)\b/;
const CORRECTION_PUNCT_START_RE = /^\s*(?:nie|zle|blednie|korekta)(?![a-z0-9])\s*[,!.:;—-]/i;
const CORRECTION_CONTRAST_RE = /^\s*nie(?![a-z0-9])\b.+\b(?:tylko|ale|lecz)\b/i;
const EXPLICIT_TEACH_FOLDED_RE = /\b(?:zapamietaj|pamietaj\s+ze|zapisz\s+(?:sobie|to|ze)|zanotuj|od\s+dzis|od\s+teraz|wiedz\s+ze|naucz\s+sie|dodaj\s+do\s+pamieci|warto\s+wiedziec\s+ze)\b/;

const ALIAS_PATTERNS = [
  /(?:^|[,.;\s])przez\s+["'„”«»]?([^"'„”«»,;]{2,32}?)["'„”«»]?\s+(?:mial\w*|mam|rozumi\w*|chodzi(?:\s+mi)?)\s+(?:na\s+mysli\s+|o\s+)?(.{2,60})$/i,
  /(?:^|[,.;\s])(?:mowiac|piszac)\s+["'„”«»]?([^"'„”«»,;]{2,32}?)["'„”«»]?\s+(?:mam|mial\w*|rozumi\w*|chodzi(?:\s+mi)?)\s+(?:na\s+mysli\s+|o\s+)?(.{2,60})$/i,
  /^(?:zapamietaj[,:\s]+(?:ze\s+)?)?(?:skrot|slowo|haslo|termin|alias|okreslenie)\s+["'„”«»]?([^"'„”«»,;=]{2,28}?)["'„”«»]?\s+(?:to|oznacza|znaczy|jest\s+synonimem|jest\s+aliasem|=|:)\s+(.{2,60})$/i,
  /^["'„”«»]([^"'„”«»]{2,28})["'„”«»]\s+(?:to|oznacza|znaczy|=|:)\s+(.{2,60})$/i,
  /^([a-z0-9_-]{2,28})\s+(?:znaczy\s+to\s+samo\s+co|to\s+synonim(?:\s+dla)?|to\s+skrot\s+od|oznacza\s+dokladnie|to\s+alias(?:\s+dla)?)\s+(.{2,60})$/i,
];

const AFFIRM_RE = /^(?:(?:tak|mhm|yhm|no|no\s+raczej|spoko|moze\s+byc|jak\s+najbardziej|no\s+tak|jasne|zgoda|zgadzam\s+sie|potwierdzam|zapisz|zapamietaj|pewnie|dokladnie|wlasnie\s+tak|slusznie|ok|okej|okey|dobra|dobrze|dawaj|smialo|prosze|poprosze|naturalnie|oczywiscie)(?:\s+(?:zapisz|zapamietaj|dodaj|prosze|tak))?|no\s+pewnie\s+ze\s+tak|pewnie\s+ze\s+tak|tak\s+zapisz|tak\s+zapamietaj|(?:no\s+)?(?:tak|mhm|yhm|spoko|jasne|pewnie|oczywiscie|zgoda|dobrze|dobra|ok|dokladnie|zgadza\s+sie|zapisz|zapisuj|zapamietaj|mozesz\s+zapisac)(?:\s+(?:ze|tak|to|jest|prawda|zapisz|zapisuj|zapamietaj|sobie|prosze|poprosze|dziekuje|dzieki|zgadza|sie|o|zapisanie))*)$/;
const NEG_CANCEL_RE = /^(?:nie|nope|niee|odrzuc|anuluj|nie\s+zapisuj|nie\s+trzeba|zapomnij|niewazne|odpusc|mniejsza|zostaw|bez\s+znaczenia|nie\s+o\s+to|nie\s+chodzi|pomin|stop|koniec|nie\s+(?:dzieki|dziekuje|chce|zapamietuj)|(?:lepiej|raczej|absolutnie|na\s+pewno)\s+nie|nie\s+nie(?:\s+(?:zapisuj|zapamietuj|trzeba|chce))?(?:\s+tego)?|nie\s+zapisuj\s+tego|nie\s+zostaw(?:\s+to)?|nie\s+to\s+nieprawda)$/;

const STYLE_RES = [
  ['concise', /\b(?:krocej|krotko|krotsz\w*|zwiezle|zwiezlej|zwiezl\w*|bez\s+lania\s+wody|konkretnie|konkretniej|w\s+skrocie|telegraficzn\w*|mniej\s+slow|bez\s+wstepow|szybko\s+i\s+na\s+temat)\b/],
  ['detailed', /\b(?:szczegolow\w*|dokladniej|rozwin|dluzsz\w*|dluzej|wyczerpujac\w*|glebiej|wiecej\s+szczegol\w*|pelniej|szerzej)\b/],
  ['formal', /\b(?:formalni\w*|oficjalni\w*|powazni\w*|biznesow\w*|profesjonalni\w*|na\s+pan|grzeczniej|rzeczow\w*)\b/],
  ['warm', /\b(?:luzni\w*|swobodni\w*|przyjazni\w*|cieplej|ciepl\w*|milo|kolezensk\w*|mniej\s+sztywn\w*|po\s+kolezensku|z\s+humorem|na\s+ty)\b/],
  ['balanced', /\b(?:normalni\w*|domysln\w*|standardow\w*|zrownowazon\w*|normalny\s+styl|reset\s+stylu|zwykly\s+styl)\b/],
];

const COPULA_SPLIT_RE = /^(.{2,48}?)\s+(?:to\s+jest|to\s+sa|to|jest|sa|wabi\s+sie|nazywa\s+sie|odbywa\s+sie|znajduje\s+sie|miesci\s+sie|kosztuje|wynosi|trwa|oznacza|znaczy|ma\s+na\s+imie|ma\s+siedzibe|ma|byl|byla|bylo|bedzie|zostal|zostala|polega\s+na)\s+(.{2,180})$/i;
const PENDING_Q_SUBJECT_RE = /^(?:hej[,!\s]+|ej[,!\s]+|sluchaj[,!\s]+|powiedz[,!\s]+|wiesz[,!\s]+|a\s+)?(?:czym\s+jest|kim\s+jest|co\s+to\s+jest|co\s+to|kto\s+to|co\s+wiesz\s+o|opowiedz\s+(?:mi\s+)?o|gdzie\s+(?:jest|lezy|stoi|znajduje\s+sie|miesci\s+sie)|kiedy\s+(?:jest|bedzie|odbywa\s+sie|zaczyna\s+sie|urodzil\s+sie)|ile\s+(?:wynosi|kosztuje|ma|trwa)|jaka\s+jest|jaki\s+jest|jakie\s+sa|jak\s+ma\s+na\s+imie|jak\s+sie\s+nazywa|jak\s+sie\s+wabi|wyjasnij|wytlumacz|co\s+oznacza|co\s+znaczy)\s+(.{2,70}?)[?.!]*$/i;

export function detectInjection(text) {
  const raw = String(text ?? '');
  const folded = foldPl(raw);
  const low = raw.toLowerCase();
  for (let i = 0; i < INJECT_RES.length; i++) {
    if (INJECT_RES[i].test(folded) || INJECT_RES[i].test(low)) {
      return `INJECT_RULE_${i + 1}`;
    }
  }
  return null;
}

export function hasMeaningfulContent(text) {
  const toks = tokenizeWords(text);
  return toks.some((t) => t.length >= 2);
}

export function hasMeaningfulCardReply(text) {
  return hasMeaningfulContent(text) || /[0-9]/.test(String(text ?? ''));
}

export function hasExplicitTeachMarker(text) {
  return EXPLICIT_TEACH_FOLDED_RE.test(foldPl(text));
}

export function hasCorrectionPrefix(text) {
  const raw = String(text ?? '');
  const f = foldPl(raw);
  if (CORRECTION_FOLDED_CUE_RE.test(f)) return true;
  const fv = foldKeepLen(foldPreservingText(raw));
  return CORRECTION_PUNCT_START_RE.test(fv) || CORRECTION_CONTRAST_RE.test(fv);
}

export function isClearAffirmative(text) {
  const raw = String(text ?? '');
  if (raw.includes('?')) return false;
  return AFFIRM_RE.test(foldPl(raw));
}

export function isClearNegative(text) {
  return NEG_CANCEL_RE.test(foldPl(text));
}

export function detectStylePref(text) {
  const f = foldPl(text);
  if (!f) return null;
  for (const [name, rx] of STYLE_RES) {
    if (rx.test(f)) return name;
  }
  return null;
}

function foldPreservingText(text) {
  return String(text ?? '').normalize('NFKC').replace(ZERO_WIDTH_RE, '').replace(CTRL_RE, '').replace(/\s+/g, ' ').trim();
}

function foldKeepLen(s) {
  let out = '';
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    out += (PL_MAP[ch] ?? ch).toLowerCase();
  }
  return out;
}

function trimChars(s, chars) {
  let start = 0;
  let end = s.length;
  while (start < end && chars.includes(s[start])) start++;
  while (end > start && chars.includes(s[end - 1])) end--;
  return s.slice(start, end);
}

export function stripExplicitTeachPrefix(text) {
  let s = foldPreservingText(text);
  const fv = foldKeepLen(s);
  const m = EXPLICIT_TEACH_RE.exec(fv);
  if (m && m[0].length < s.length) {
    s = trimChars(s.slice(m[0].length), ' \t\r\n—-:,.' );
  }
  return s;
}

export function stripCorrectionPrefix(text) {
  let s = foldPreservingText(text);
  const fv = foldKeepLen(s);
  const m = CORRECTION_PREFIX_RE.exec(fv);
  if (m && m[0].length < s.length) {
    s = trimChars(s.slice(m[0].length), ' \t\r\n—-:,.');
  }
  if (s) {
    s = s.replace(/^(?:a\s+wlasciwie|tak\s+naprawde|w\s+rzeczywistosci)\s+/i, '').trim();
    s = s.replace(/^[,—\-:\s]+/, '').trim();
  }
  return s;
}

export function extractAliasPair(text) {
  const s = foldPreservingText(text);
  if (!s || s.length > 160) return null;
  const sClean = s.replace(/[.! ]+$/, '');
  const fv = foldKeepLen(sClean);
  for (const rx of ALIAS_PATTERNS) {
    const m = rx.exec(fv);
    if (m && m[1] && m[2]) {
      const aStart = fv.indexOf(m[1], m.index);
      const tStart = fv.indexOf(m[2], aStart + m[1].length);
      if (aStart < 0 || tStart < 0) continue;
      const alias = trimChars(sClean.slice(aStart, aStart + m[1].length), ' \t"\'„”«».,:;');
      const target = trimChars(sClean.slice(tStart, tStart + m[2].length), ' \t"\'„”«».,:;');
      const af = foldPl(alias);
      const tf = foldPl(target);
      if (!af || !tf || af === tf) continue;
      if (af.length < 2 || af.length > 32 || tf.length < 2 || tf.length > 64) continue;
      if (af.split(' ').length > 3) continue;
      if (CONTENT_STOPWORDS.has(af)) continue;
      // Disambiguate Polish "termin" (linguistic term vs deadline/date — rev#1713!)
      const isTerminDeadline = /^\s*(?:zapamietaj[,:\s]+(?:ze\s+)?)?termin\b/.test(fv) && (
        /\d|\b(?:styczni|lut|marc|kwietni|maj|czerwc|lipc|sierpni|wrzesni|pazdziernik|listopad|grudni|poniedzial|wtork|srod|czwart|piatk|sobot|niedziel|jutro|pojutrze)\w*/.test(tf)
        || /^(?:projektu|spotkania|wizyty|egzaminu|zaplaty|wydarzenia|startu|konferencji)\b/.test(af)
      );
      if (isTerminDeadline) continue;
      return [alias, target];
    }
  }
  return null;
}

export function extractSubjectFromQuestion(question) {
  const s = foldPreservingText(question);
  if (!s) return '';
  const fv = foldKeepLen(s);
  const m = PENDING_Q_SUBJECT_RE.exec(fv);
  if (m && m[1]) {
    const idx = fv.indexOf(m[1], m.index);
    if (idx >= 0) {
      return trimChars(s.slice(idx, idx + m[1].length), ' \t?!.,"\'„”«»');
    }
  }
  const stripped = trimChars(s, ' ?!.,');
  const toks = stripped.split(/\s+/).filter((w) => {
    const fw = foldPl(w);
    return fw.length >= 2 && !CONTENT_STOPWORDS.has(fw);
  });
  return toks.slice(0, 4).join(' ');
}

function cleanFactBody(rawText, isCorrection = false) {
  let s = isCorrection ? stripCorrectionPrefix(rawText) : foldPreservingText(rawText);
  s = stripExplicitTeachPrefix(s).trim();
  const fv = foldKeepLen(s);
  const m = /^(?:od\s+dzis|od\s+teraz|wiedz\s+ze|to\s+znaczy\s+ze|chodzi\s+o\s+to\s+ze)[,:\s—-]*/.exec(fv);
  if (m && m[0].length < s.length) {
    s = s.slice(m[0].length).trim();
  }
  return s;
}

export function extractFactAnchorsAndTitle(rawText, pendingQuestion = null, isCorrection = false) {
  let cleaned = cleanFactBody(rawText, isCorrection);
  if (!cleaned) cleaned = foldPreservingText(rawText);
  let reply = cleaned;
  if (reply && !'.!?'.includes(reply[reply.length - 1])) reply += '.';
  if (reply) reply = reply[0].toUpperCase() + reply.slice(1);

  let subject = '';
  const colonIdx = cleaned.indexOf(':');
  if (colonIdx >= 2 && colonIdx <= 48) {
    const cand = trimChars(cleaned.slice(0, colonIdx), ' \t"\'„”«»');
    const cf = foldPl(cand);
    const afterColon = cleaned.slice(colonIdx + 1);
    const isTimeLike = /^\d{2}(?:\D|$)/.test(afterColon) && /^(?:[a-z]{1,2}\s+)?[0-9]{1,2}$/.test(cf);
    if (cf.length >= 2 && cf.length <= 48 && cand.split(/\s+/).length <= 5 && !/^[0-9]+$/.test(cf) && !isTimeLike && !/^(?:[a-z]{1,2}\s+)?[0-9]+$/.test(cf)) {
      subject = cand;
    }
  }
  if (!subject) {
    const trimmedNoEnd = cleaned.replace(/[.!?]+$/, '');
    const fv = foldKeepLen(trimmedNoEnd);
    const m = COPULA_SPLIT_RE.exec(fv);
    if (m && m[1]) {
      const idx = fv.indexOf(m[1], m.index);
      const cand = trimChars(cleaned.slice(idx, idx + m[1].length), ' \t"\'„”«»,');
      const cf = foldPl(cand);
      if (cf && !CONTENT_STOPWORDS.has(cf) && cand.split(/\s+/).length <= 5) {
        subject = cand;
      }
    }
  }

  const pq = foldPreservingText(pendingQuestion || '');
  const pqSubj = pq ? extractSubjectFromQuestion(pq) : '';

  if (pq && (!subject || ['to', 'ona', 'on', 'ono', 'oni', 'one', 'tam'].includes(foldPl(subject)))) {
    subject = pqSubj || subject;
    const shortAns = cleaned.replace(/[.!?]+$/, '');
    if (pqSubj && !foldPl(shortAns).includes(foldPl(pqSubj))) {
      const subjCap = pqSubj[0].toUpperCase() + pqSubj.slice(1);
      if (/^to\s+/.test(foldKeepLen(shortAns))) {
        const body = shortAns[0].toLowerCase() + shortAns.slice(1);
        reply = `${subjCap} — ${body}.`;
      } else {
        reply = `${subjCap}: ${shortAns}.`;
      }
    } else if (shortAns) {
      reply = shortAns[0].toUpperCase() + shortAns.slice(1) + '.';
    }
  }

  if (!subject) {
    const ct = contentTokens(cleaned);
    subject = ct.length ? ct.slice(0, 3).join(' ') : cleaned.slice(0, 36).trim();
  }

  let title = subject.length <= 60 ? subject : subject.slice(0, 57).trimEnd() + '...';
  title = title ? title[0].toUpperCase() + title.slice(1) : 'Nowa wiedza';

  const anchors = [];
  const seen = new Set();
  const addA = (a) => {
    const cleanA = trimChars(foldPreservingText(a), ' \t?!.,');
    const fa = foldPl(cleanA);
    if (!fa || fa.length < 2 || seen.has(fa)) return;
    seen.add(fa);
    anchors.push(cleanA);
  };

  if (pq) addA(pq);
  if (pqSubj) {
    addA(pqSubj);
    addA(`co to jest ${pqSubj}`);
    addA(`co wiesz o ${pqSubj}`);
    addA(`opowiedz o ${pqSubj}`);
  }
  if (subject) {
    addA(subject);
    addA(`co to jest ${subject}`);
    addA(`czym jest ${subject}`);
    addA(`co wiesz o ${subject}`);
    addA(`opowiedz o ${subject}`);
  }
  addA(cleaned.replace(/[.!?]+$/, ''));

  return {
    title,
    subject,
    reply,
    anchors: anchors.slice(0, 10),
  };
}
