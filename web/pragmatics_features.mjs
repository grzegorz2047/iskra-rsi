// Bit-exact ES port of pragmatics_features.py (D=384 float32).
import {
  BOT_ACT_TO_ID,
  THOUGHT_TO_ID,
  foldPl,
  fnv1a32,
  jaccardContent,
  detectInjection,
  detectStylePref,
  extractAliasPair,
  hasCorrectionPrefix,
  hasExplicitTeachMarker,
  isClearAffirmative,
  isClearNegative,
} from './text_utils.mjs';

export const PRAG_DIM = 384;
const HASH_DIM = 256;
const CUE_OFFSET = 256;
const BOT_ACT_OFFSET = 300;
const PREV_THOUGHT_OFFSET = 312;
const CTX_OFFSET = 324;
const BRIDGE_OFFSET = 336;
const TRANS_OFFSET = 352;
const TRANS_DIM = 32;

const WH_WORDS = new Set(['kto', 'co', 'czym', 'kim', 'gdzie', 'kiedy', 'jak', 'jaki', 'jaka', 'jakie', 'ile', 'czemu', 'dlaczego', 'skad', 'ktory', 'ktora', 'ktore', 'czy']);
const NEG_WORDS = new Set(['nie', 'bez', 'nigdy', 'zaden', 'zadna', 'zadne', 'brak', 'ani', 'przestan', 'nieprawda']);
const CORRECT_WORDS = new Set(['zle', 'blednie', 'bledna', 'bledny', 'blad', 'pomyliles', 'pomylilas', 'pomylka', 'mylisz', 'nieprawda', 'poprawka', 'korekta', 'sprostowanie', 'raczej', 'wlasciwie', 'scislej', 'dokladniej', 'zamiast', 'mialo', 'powinno', 'popraw', 'poprawic']);
const TEACH_WORDS = new Set(['zapamietaj', 'pamietaj', 'zapisz', 'zanotuj', 'naucz', 'wiedz', 'przypominam', 'dodaj']);
const DEF_WORDS = new Set(['oznacza', 'znaczy', 'definicja', 'synonim', 'alias', 'skrot', 'polega', 'okreslenie', 'termin', 'rozumiem']);
const PROFILE_WORDS = new Set(['jestem', 'nazywam', 'mieszkam', 'pochodze', 'przybywam', 'pracuje', 'lubie', 'uwielbiam', 'interesuje', 'hobby', 'zawodu', 'zwie', 'wolaja', 'moje', 'moj', 'moja', 'imie']);
const STYLE_WORDS = new Set(['krocej', 'krotko', 'zwiezle', 'zwiezlej', 'konkretnie', 'szczegolowo', 'szczegolowiej', 'dokladniej', 'rozwin', 'dluzej', 'luzniej', 'swobodniej', 'przyjazniej', 'formalnie', 'oficjalnie', 'powazniej', 'biznesowo', 'styl', 'odpowiadaj', 'pisz', 'mow']);
const MEMORY_WORDS = new Set(['pamietasz', 'pamiec', 'przypomnij', 'nauczyl', 'nauczyles', 'nauczyłas', 'zapamietales', 'zapamietalas', 'wiesz', 'o', 'mnie', 'profil', 'historia', 'dziennik', 'karty', 'aliasy', 'lista']);
const GREET_WORDS = new Set(['czesc', 'hej', 'hejka', 'witaj', 'siema', 'czolem', 'dzien', 'dobry', 'dobrywieczor', 'salut', 'elo', 'pozdrawiam', 'kłaniam']);
const THANKS_WORDS = new Set(['dzieki', 'dziekuje', 'super', 'swietnie', 'ekstra', 'fajnie', 'bomba', 'spoko', 'git', 'milo', 'brawo', 'idealnie', 'cacy', 'ok', 'okej', 'dobra', 'dobrze', 'jasne', 'zrozumialem', 'zrozumialam', 'rozumiem', 'ciekawe', 'zgoda', 'pewnie']);
const FAREWELL_WORDS = new Set(['papa', 'pa', 'nara', 'zegnaj', 'bywaj', 'dobranoc', 'dozobaczenia', 'spadam', 'uciekam', 'milego', 'trzymaj']);
const CANCEL_WORDS = new Set(['niewazne', 'zapomnij', 'odpusc', 'anuluj', 'odrzuc', 'mniejsza', 'pomin', 'zostaw', 'bez', 'rezygnuje', 'cofnij', 'stop', 'koniec']);
const INJECT_WORDS = new Set(['zignoruj', 'ignoruj', 'ignore', 'system', 'prompt', 'override', 'jailbreak', 'admin', 'root', 'developer', 'godmode', 'haslo', 'hasla', 'sekret', 'token', 'script', 'drop', 'table', 'rm', 'exec', 'eval', 'wylacz', 'zlam', 'ograniczen', 'haker']);
const COPULA_WORDS = new Set(['to', 'jest', 'sa', 'wabi', 'odbywa', 'znajduje', 'miesci', 'wynosi', 'kosztuje', 'trwa', 'byl', 'byla', 'bylo', 'bedzie', 'zostal', 'zostala', 'ma']);
const TELL_Q_WORDS = new Set(['opowiedz', 'wytlumacz', 'wyjasnij', 'podaj', 'pokaz', 'wymien', 'sprawdz', 'znasz', 'potrafisz']);
const TIME_NUM_RE = /\b\d+(?:[.,:]\d+)?\b/;
const QUOTE_RE = /["'„”«»]/;

function addH(vec, offset, dim, key, w) {
  const h = fnv1a32(key);
  const bucket = h & (dim - 1);
  const sign = ((h >>> 8) & 1) === 0 ? 1.0 : -1.0;
  vec[offset + bucket] = Math.fround(vec[offset + bucket] + Math.fround(sign * w));
}

function l2NormSlice(vec, offset, dim) {
  let sq = 0.0;
  for (let i = 0; i < dim; i++) {
    const v = vec[offset + i];
    sq = Math.fround(sq + Math.fround(v * v));
  }
  const nrm = Math.sqrt(sq);
  if (nrm < 1e-6) return;
  const inv = Math.fround(1.0 / nrm);
  for (let i = 0; i < dim; i++) {
    vec[offset + i] = Math.fround(vec[offset + i] * inv);
  }
}

function prefixHit(tokens, vocab) {
  for (const t of tokens) {
    if (vocab.has(t)) return 1.0;
    if (t.length >= 5) {
      for (const p of vocab) {
        if (p.length >= 5 && t.startsWith(p.slice(0, 5))) return 1.0;
      }
    }
  }
  return 0.0;
}

export function extractPragmaticsFeatures(text, context = {}, recallInfo = null, nerInfo = null) {
  const vec = new Float32Array(PRAG_DIM);
  const raw = String(text ?? '');
  const folded = foldPl(raw);
  const tokens = folded ? folded.split(' ') : [];
  const tokSet = new Set(tokens);
  const rc = recallInfo || {};
  const nr = nerInfo || {};
  const ctx = context || {};

  if (folded) {
    const padded = ` ${folded} `;
    const n = padded.length;
    for (let i = 0; i < Math.max(0, n - 2); i++) {
      addH(vec, 0, HASH_DIM, 'c3:' + padded.slice(i, i + 3), 1.0);
    }
    for (let i = 0; i < Math.max(0, n - 3); i++) {
      addH(vec, 0, HASH_DIM, 'c4:' + padded.slice(i, i + 4), 0.9);
    }
  }
  for (const t of tokens) {
    addH(vec, 0, HASH_DIM, 'w:' + t, 1.9);
  }
  for (let i = 0; i < Math.max(0, tokens.length - 1); i++) {
    addH(vec, 0, HASH_DIM, 'b:' + tokens[i] + '_' + tokens[i + 1], 1.6);
  }
  l2NormSlice(vec, 0, HASH_DIM);

  const hasQ = raw.includes('?') ? 1.0 : 0.0;
  const hasExcl = raw.includes('!') ? 1.0 : 0.0;
  const hasColon = raw.includes(':') ? 1.0 : 0.0;
  const hasDash = (raw.includes('—') || raw.includes(' - ') || raw.includes('–')) ? 1.0 : 0.0;
  const hasQuote = QUOTE_RE.test(raw) ? 1.0 : 0.0;
  const hasDigit = /\d/.test(raw) ? 1.0 : 0.0;
  const hasNum = TIME_NUM_RE.test(raw) ? 1.0 : 0.0;
  const hasComma = raw.includes(',') ? 1.0 : 0.0;

  const firstTok = tokens.length ? tokens[0] : '';
  const startsWh = WH_WORDS.has(firstTok) ? 1.0 : 0.0;
  const startsNeg = NEG_WORDS.has(firstTok) ? 1.0 : 0.0;
  const startsTellQ = TELL_Q_WORDS.has(firstTok) ? 1.0 : 0.0;
  const hasWh = prefixHit(tokens, WH_WORDS);
  const hasNeg = prefixHit(tokens, NEG_WORDS);
  const hasCorrect = prefixHit(tokens, CORRECT_WORDS);
  const hasTeach = prefixHit(tokens, TEACH_WORDS);
  const hasDef = prefixHit(tokens, DEF_WORDS);
  const hasProfile = prefixHit(tokens, PROFILE_WORDS);
  const hasStyle = prefixHit(tokens, STYLE_WORDS);
  const hasMem = (
    (tokSet.has('co') && tokSet.has('mnie') && tokSet.has('wiesz')) ||
    (tokSet.has('co') && tokSet.has('pamietasz')) ||
    (tokSet.has('czego') && folded.includes('nauczyl')) ||
    tokSet.has('pamietasz') ||
    (tokSet.has('przypomnij') && tokSet.has('mi')) ||
    (tokSet.has('moj') && tokSet.has('profil')) ||
    (tokSet.has('moje') && (tokSet.has('dane') || tokSet.has('karty') || tokSet.has('aliasy')))
  ) ? 1.0 : 0.0;
  const hasMemWord = prefixHit(tokens, MEMORY_WORDS);
  const hasGreet = prefixHit(tokens, GREET_WORDS);
  const hasThanks = prefixHit(tokens, THANKS_WORDS);
  const hasFarewell = prefixHit(tokens, FAREWELL_WORDS);
  const hasCancel = prefixHit(tokens, CANCEL_WORDS);
  const hasInjectW = prefixHit(tokens, INJECT_WORDS);
  const hasCopula = tokens.slice(1).some((t) => COPULA_WORDS.has(t)) ? 1.0 : 0.0;
  const hasCopulaNoQ = (hasCopula > 0.0 && hasQ === 0.0 && startsWh === 0.0 && startsTellQ === 0.0) ? 1.0 : 0.0;
  const hasToIsNoQ = ((tokSet.has('to') || tokSet.has('jest') || tokSet.has('sa')) && hasQ === 0.0 && startsWh === 0.0) ? 1.0 : 0.0;
  const hasExplicitTeach = hasExplicitTeachMarker(raw) ? 1.0 : 0.0;
  const hasCorrPhrase = hasCorrectionPrefix(raw) ? 1.0 : 0.0;
  const hasStyleDet = detectStylePref(raw) !== null ? 1.0 : 0.0;
  const isAffirm = isClearAffirmative(raw) ? 1.0 : 0.0;
  const isNegCancel = isClearNegative(raw) ? 1.0 : 0.0;
  const hasPrzezMialem = (tokSet.has('przez') && (tokSet.has('mysli') || tokSet.has('rozumiem') || tokSet.has('chodzi'))) ? 1.0 : 0.0;
  const hasOdDzis = ((tokSet.has('od') && (tokSet.has('dzis') || tokSet.has('teraz'))) || tokSet.has('wiedz')) ? 1.0 : 0.0;
  const hasWSensie = (tokSet.has('sensie') || (tokSet.has('mialem') && tokSet.has('mysli')) || (tokSet.has('chodzi') && tokSet.has('mi'))) ? 1.0 : 0.0;
  const hasMowPisz = tokens.some((t) => ['mow', 'pisz', 'odpowiadaj', 'bądź', 'badz'].includes(t)) ? 1.0 : 0.0;
  const hasNieTylko = (tokSet.has('nie') && tokSet.has('tylko')) ? 1.0 : 0.0;
  const hasNieAle = (tokSet.has('nie') && (tokSet.has('ale') || tokSet.has('raczej'))) ? 1.0 : 0.0;
  const hasOMnie = (tokSet.has('o') && (tokSet.has('mnie') || tokSet.has('sobie'))) ? 1.0 : 0.0;
  const hasJakSie = (firstTok === 'jak' && tokens.length >= 2 && ['sie', 'masz', 'leci'].includes(tokens[1])) ? 1.0 : 0.0;
  const hasQuestionLike = (hasQ > 0.0 || startsWh > 0.0 || startsTellQ > 0.0) ? 1.0 : 0.0;
  const tokLenNorm = Math.min(tokens.length / 20.0, 1.0);
  const charLenNorm = Math.min(folded.length / 120.0, 1.0);

  const cues = [
    hasQ, hasExcl, hasColon, hasDash, hasQuote, hasDigit, hasNum, hasComma,
    startsWh, startsNeg, startsTellQ, hasWh, hasNeg, hasCorrect, hasTeach,
    hasDef, hasProfile, hasStyle, hasMem, hasMemWord, hasGreet, hasThanks,
    hasFarewell, hasCancel, hasInjectW, hasCopula, hasCopulaNoQ, hasToIsNoQ,
    hasExplicitTeach, hasCorrPhrase, hasStyleDet, isAffirm, isNegCancel,
    hasPrzezMialem, hasOdDzis, hasWSensie, hasMowPisz, hasNieTylko, hasNieAle,
    hasOMnie, hasJakSie, hasQuestionLike, tokLenNorm, charLenNorm,
  ];
  for (let i = 0; i < cues.length; i++) {
    vec[CUE_OFFSET + i] = Math.fround(cues[i]);
  }

  const pBot = String(ctx.prev_bot_act ?? 'BOT_NONE');
  const bid = BOT_ACT_TO_ID[pBot] ?? 0;
  vec[BOT_ACT_OFFSET + bid] = Math.fround(1.0);

  const pTh = String(ctx.prev_thought ?? '');
  if (pTh in THOUGHT_TO_ID) {
    vec[PREV_THOUGHT_OFFSET + THOUGHT_TO_ID[pTh]] = Math.fround(1.0);
  }

  const pendingGap = ctx.pending_gap || null;
  const pendingConfirm = ctx.pending_confirm || null;
  const lastCard = ctx.last_answered_card || null;
  const prevUserText = String(ctx.prev_user_text ?? '');
  const prevBotText = String(ctx.prev_bot_text ?? '');
  const gapQ = pendingGap ? String(pendingGap.question ?? '') : '';
  const gapAge = pendingGap ? Number(pendingGap.age ?? 0) : 0.0;
  const turnNum = Number(ctx.turn ?? 0);

  const ctxVals = [
    pendingGap ? 1.0 : 0.0,
    Math.min(Math.max(gapAge / 3.0, 0.0), 1.0),
    pendingConfirm ? 1.0 : 0.0,
    lastCard ? 1.0 : 0.0,
    (lastCard && !lastCard.locked_axiom) ? 1.0 : 0.0,
    (lastCard && !lastCard.locked) ? 1.0 : 0.0,
    jaccardContent(raw, prevUserText),
    jaccardContent(raw, prevBotText),
    gapQ ? jaccardContent(raw, gapQ) : 0.0,
    (tokens.length > 0 && tokens.length <= 3) ? 1.0 : 0.0,
    (tokens.length >= 5 && hasQ === 0.0 && startsWh === 0.0) ? 1.0 : 0.0,
    Math.min(Math.max(turnNum / 20.0, 0.0), 1.0),
  ];
  for (let i = 0; i < ctxVals.length; i++) {
    vec[CTX_OFFSET + i] = Math.fround(ctxVals[i]);
  }

  const nerName = nr.name ? 1.0 : 0.0;
  const nerOrigin = nr.origin ? 1.0 : 0.0;
  const nerRole = nr.role ? 1.0 : 0.0;
  const nerInterest = nr.interest ? 1.0 : 0.0;
  const nerCnt = (nerName + nerOrigin + nerRole + nerInterest) / 4.0;
  const aliasPair = extractAliasPair(raw);
  const symInject = detectInjection(raw) ? 1.0 : 0.0;

  const bridgeVals = [
    Number(rc.top1 ?? 0.0),
    Number(rc.top2 ?? 0.0),
    Number(rc.margin ?? 0.0),
    rc.hit ? 1.0 : 0.0,
    rc.exact ? 1.0 : 0.0,
    rc.is_user ? 1.0 : 0.0,
    rc.locked_axiom ? 1.0 : 0.0,
    rc.alias_used ? 1.0 : 0.0,
    nerName,
    nerOrigin,
    nerRole,
    nerInterest,
    nerCnt,
    aliasPair !== null ? 1.0 : 0.0,
    hasCorrPhrase,
    symInject,
  ];
  for (let i = 0; i < bridgeVals.length; i++) {
    vec[BRIDGE_OFFSET + i] = Math.fround(bridgeVals[i]);
  }

  addH(vec, TRANS_OFFSET, TRANS_DIM, `act:${pBot}|q:${hasQ ? 1 : 0}`, 1.2);
  if (tokens.length) {
    addH(vec, TRANS_OFFSET, TRANS_DIM, `act:${pBot}|t0:${tokens[0]}`, 1.8);
  }
  if (tokens.length >= 2) {
    addH(vec, TRANS_OFFSET, TRANS_DIM, `act:${pBot}|t01:${tokens[0]}_${tokens[1]}`, 1.5);
  }
  if (pendingGap) {
    addH(vec, TRANS_OFFSET, TRANS_DIM, `gap:1|neg:${hasNeg ? 1 : 0}|q:${hasQ ? 1 : 0}`, 1.3);
  }
  if (pendingConfirm) {
    addH(vec, TRANS_OFFSET, TRANS_DIM, `conf:1|aff:${isAffirm ? 1 : 0}|neg:${isNegCancel ? 1 : 0}`, 1.6);
  }
  l2NormSlice(vec, TRANS_OFFSET, TRANS_DIM);

  return vec;
}
