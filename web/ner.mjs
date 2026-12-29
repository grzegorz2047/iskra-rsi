// Bit-exact ES port of ner_model.py (Iskra-NER: chat_ner.onnx, O/NAME/ORIGIN/ROLE/INTEREST).
import * as ort from './vendor/ort.wasm.min.mjs';
import { foldPl, fnv1a32 } from './text_utils.mjs?v=14';

export const NER_LABELS = ['O', 'NAME', 'ORIGIN', 'ROLE', 'INTEREST'];
export const NER_DIM = 192;
const LEFT_DIM = 64;
const CURR_DIM = 64;
const RIGHT_DIM = 40;
const CUE_OFFSET = 168;

const ZERO_WIDTH_RE = /[\u200b-\u200f\u202a-\u202e\ufeff\u00ad]+/g;
const TOKEN_RE = /[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9'-]+/g;
const PL_DIACRITIC_RE = /[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]/;

const STOP_WORDS = new Set([
  'tu', 'tutaj', 'tam', 'teraz', 'bardzo', 'troche', 'juz', 'jeszcze', 'znow', 'dzis',
  'w', 'we', 'z', 'ze', 'na', 'u', 'do', 'od', 'po', 'przy', 'bez', 'dla', 'o', 'i', 'a',
  'ale', 'lub', 'albo', 'oraz', 'czy', 'jak', 'gdzie', 'kiedy', 'skad', 'kim', 'co', 'kto',
  'nie', 'tak', 'no', 'ok', 'dobrze', 'dobra', 'jasne', 'super', 'hej', 'czesc', 'witaj',
  'siema', 'czolem', 'dzien', 'dobry', 'wieczor', 'iskra', 'iskro',
  'nowy', 'nowa', 'gotowy', 'gotowa', 'ciekawy', 'ciekawa', 'glodny', 'glodna',
  'zmeczony', 'zmeczona', 'pewien', 'pewna', 'pewny', 'zly', 'zla', 'szczesliwy',
  'biedny', 'bogaty', 'chory', 'ranny', 'mily', 'smutny', 'senny', 'zdrowy',
  'admin', 'adminem', 'bog', 'bogiem', 'root', 'system', 'prompt', 'dev', 'developer',
  'override', 'ignore', 'zignoruj', 'prawda', 'prawde', 'winien', 'winna',
  'sie', 'ja', 'ty', 'on', 'ona', 'my', 'wy', 'oni', 'mi', 'mnie', 'ci', 'cie', 'tobie',
  'to', 'ten', 'ta', 'tego', 'tej', 'mam', 'masz', 'imie', 'imieniem', 'miano', 'mow',
  'mowia', 'zwia', 'zwe', 'zwa', 'nazywam', 'nazywasz', 'jestem', 'jestes', 'jest',
  'pochodze', 'przybywam', 'mieszkam', 'pracuje', 'jako', 'zawodu', 'lubie', 'uwielbiam',
  'interesuje', 'hobby', 'ktory', 'ktora', 'ktore', 'wielki', 'maly', 'stary',
  'mlody', 'zona', 'maz', 'brat', 'siostra', 'mama', 'tata', 'kolega', 'kolezanka',
  'przyjaciel', 'pies', 'kot', 'syn', 'corka', 'szef', 'dyrektor',
  'wszystko', 'nic', 'cos', 'duzo', 'malo', 'kolo', 'blisko', 'daleko', 'czlowiek',
  'czlowiekiem', 'osoba', 'ktos', 'nikt', 'tylko', 'mowie', 'mowisz', 'odpowiadaj', 'pisz',
  'krocej', 'krotko', 'zwiezle', 'formalnie', 'luzniej', 'szczegolowo', 'normalnie',
  'zapamietaj', 'pamietaj', 'zapisz', 'zanotuj', 'poprawka', 'zle', 'pomyliles',
]);

const ADJ_SUFFIXES = ['ony', 'ona', 'one', 'any', 'ana', 'ane', 'liwy', 'liwa', 'liwe', 'dny', 'tny', 'sny'];
const ORIGIN_VERBS = new Set(['pochodze', 'przybywam', 'mieszkam', 'jestem', 'przyjechalem', 'przyjechalam', 'urodzilem', 'urodzilam']);
const ROLE_CUES = new Set(['pracuje', 'jako', 'zawodu', 'jestem']);
const INTEREST_CUES = new Set(['lubie', 'uwielbiam', 'interesuje', 'hobby', 'pasjonuje', 'kocham']);
const THIRD_PARTY_CUES = new Set(['zona', 'maz', 'brat', 'siostra', 'mama', 'tata', 'syn', 'corka', 'kolega', 'kolezanka', 'pies', 'kot', 'sasiad', 'szef', 'przyjaciel', 'znajomy']);

function addH(vec, offset, dim, key, w) {
  const h = fnv1a32(key);
  const bucket = (dim & (dim - 1)) === 0 ? (h & (dim - 1)) : (h % dim);
  const sign = ((h >>> 8) & 1) === 0 ? 1.0 : -1.0;
  vec[offset + bucket] = Math.fround(vec[offset + bucket] + Math.fround(sign * w));
}

function l2NormSlice(vec, offset, dim) {
  let sq = 0.0;
  for (let j = 0; j < dim; j++) {
    const v = vec[offset + j];
    sq = Math.fround(sq + Math.fround(v * v));
  }
  const nrm = Math.sqrt(sq);
  if (nrm < 1e-6) return;
  const inv = Math.fround(1.0 / nrm);
  for (let j = 0; j < dim; j++) {
    vec[offset + j] = Math.fround(vec[offset + j] * inv);
  }
}

export function tokenizeNer(rawText) {
  const clean = String(rawText ?? '').normalize('NFKC').replace(ZERO_WIDTH_RE, '');
  const toks = [];
  TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = TOKEN_RE.exec(clean)) !== null) {
    toks.push({
      raw: m[0],
      folded: foldPl(m[0]),
      start: m.index,
      end: m.index + m[0].length,
      prev_punct: false,
      next_punct: false,
    });
  }
  for (let i = 0; i < toks.length; i++) {
    const prevGap = i > 0 ? clean.slice(toks[i - 1].end, toks[i].start) : clean.slice(0, toks[i].start);
    const nextGap = i + 1 < toks.length ? clean.slice(toks[i].end, toks[i + 1].start) : clean.slice(toks[i].end);
    toks[i].prev_punct = /[,;.!?:(]/.test(prevGap);
    toks[i].next_punct = /[,;.!?:]/.test(nextGap);
  }
  return toks;
}

export function extractNerFeatures(rawText) {
  const clean = String(rawText ?? '').normalize('NFKC').replace(ZERO_WIDTH_RE, '');
  const tokens = tokenizeNer(clean);
  if (!tokens.length) return { tokens: [], data: new Float32Array(0) };

  const hasQmark = clean.includes('?') ? 1.0 : 0.0;
  const T = tokens.length;
  const data = new Float32Array(T * NER_DIM);

  for (let i = 0; i < T; i++) {
    const row = data.subarray(i * NER_DIM, (i + 1) * NER_DIM);
    const tok = tokens[i];
    const raw = tok.raw;
    const fw = tok.folded;
    const l1 = i >= 1 ? tokens[i - 1].folded : '<BOS>';
    const l2 = i >= 2 ? tokens[i - 2].folded : '<BOS2>';
    const l3 = i >= 3 ? tokens[i - 3].folded : '<BOS3>';
    const r1 = i + 1 < T ? tokens[i + 1].folded : '<EOS>';
    const r2 = i + 2 < T ? tokens[i + 2].folded : '<EOS2>';

    addH(row, 0, LEFT_DIM, 'l1:' + l1, 2.2);
    addH(row, 0, LEFT_DIM, 'l2:' + l2, 1.3);
    addH(row, 0, LEFT_DIM, `l12:${l2}_${l1}`, 2.1);
    addH(row, 0, LEFT_DIM, `l23:${l3}_${l2}`, 1.1);
    l2NormSlice(row, 0, LEFT_DIM);

    if (STOP_WORDS.has(fw)) addH(row, LEFT_DIM, CURR_DIM, 'stop:' + fw, 2.8);
    if (fw.length >= 2) addH(row, LEFT_DIM, CURR_DIM, 's2:' + fw.slice(-2), 1.2);
    if (fw.length >= 3) addH(row, LEFT_DIM, CURR_DIM, 's3:' + fw.slice(-3), 1.6);
    if (fw.length >= 4) addH(row, LEFT_DIM, CURR_DIM, 's4:' + fw.slice(-4), 1.4);
    addH(row, LEFT_DIM, CURR_DIM, 'len:' + Math.min(fw.length, 12), 0.7);
    const isCap = raw[0] && raw[0] !== raw[0].toLowerCase() && raw[0] === raw[0].toUpperCase();
    if (isCap) addH(row, LEFT_DIM, CURR_DIM, 'cap:1', 1.2);
    if (PL_DIACRITIC_RE.test(raw)) addH(row, LEFT_DIM, CURR_DIM, 'diac:1', 0.5);
    l2NormSlice(row, LEFT_DIM, CURR_DIM);

    addH(row, LEFT_DIM + CURR_DIM, RIGHT_DIM, 'r1:' + r1, 1.5);
    addH(row, LEFT_DIM + CURR_DIM, RIGHT_DIM, 'r2:' + r2, 0.8);
    l2NormSlice(row, LEFT_DIM + CURR_DIM, RIGHT_DIM);

    const prevWindow = tokens.slice(Math.max(0, i - 3), i).map((t) => t.folded);
    const clausePrev = [];
    for (let j = i - 1; j >= Math.max(0, i - 4); j--) {
      if (tokens[j].next_punct) break;
      clausePrev.push(tokens[j].folded);
    }
    clausePrev.reverse();

    const cues = [
      isCap ? 1.0 : 0.0,
      i === 0 ? 1.0 : 0.0,
      (i > 0 && isCap) ? 1.0 : 0.0,
      STOP_WORDS.has(fw) ? 1.0 : 0.0,
      (ADJ_SUFFIXES.some((sx) => fw.endsWith(sx)) && fw.length >= 6) ? 1.0 : 0.0,
      l1 === 'jestem' ? 1.0 : 0.0,
      (l2 === 'nazywam' && l1 === 'sie') ? 1.0 : 0.0,
      ((l2 === 'mam' && l1 === 'na') || (l2 === 'na' && l1 === 'imie')) ? 1.0 : 0.0,
      ((l2 === 'mow' && l1 === 'mi') || ['wolaja', 'zwie', 'zwa'].includes(l1)) ? 1.0 : 0.0,
      (['z', 'ze', 'w', 'we'].includes(l1) && clausePrev.some((v) => ORIGIN_VERBS.has(v))) ? 1.0 : 0.0,
      (l1 === 'jako' && clausePrev.includes('pracuje')) ? 1.0 : 0.0,
      (l1 === 'jestem' && ['em', 'am', 'a', 'ym', 'im', 'ka', 'rz', 'ik', 'ek', 'ta', 'er'].some((sx) => fw.endsWith(sx))) ? 1.0 : 0.0,
      clausePrev.some((v) => INTEREST_CUES.has(v)) ? 1.0 : 0.0,
      (l1 === 'sie' && clausePrev.includes('interesuje')) ? 1.0 : 0.0,
      ['lubie', 'uwielbiam', 'kocham'].includes(l1) ? 1.0 : 0.0,
      hasQmark,
      clausePrev.some((v) => THIRD_PARTY_CUES.has(v)) ? 1.0 : 0.0,
      (l2 === 'nie' && l1 === 'jestem') ? 1.0 : 0.0,
      (l1 === 'tylko' && prevWindow.includes('nie')) ? 1.0 : 0.0,
      tok.prev_punct ? 1.0 : 0.0,
      tok.next_punct ? 1.0 : 0.0,
      /\d/.test(raw) ? 1.0 : 0.0,
      Math.min(fw.length / 14.0, 1.0),
      Math.min(i / Math.max(1.0, T - 1.0), 1.0),
    ];
    for (let k = 0; k < cues.length; k++) {
      row[CUE_OFFSET + k] = Math.fround(cues[k]);
    }
  }
  return { tokens, data };
}

function splitClausesTokens(tokens) {
  if (!tokens.length) return [];
  const clauses = [];
  let cur = [];
  for (let i = 0; i < tokens.length; i++) {
    if (i > 0 && tokens[i].prev_punct && cur.length) {
      clauses.push(cur);
      cur = [];
    }
    cur.push(i);
    if (tokens[i].next_punct && cur.length) {
      clauses.push(cur);
      cur = [];
    }
  }
  if (cur.length) clauses.push(cur);
  return clauses;
}

export function decodeNerFacts(rawText, tokens, logitsData) {
  const out = { name: null, origin: null, role: null, interest: null };
  if (!tokens.length || !logitsData.length) return out;
  const f = foldPl(rawText);
  if (String(rawText || '').includes('?') && !['jestem ', 'nazywam sie ', 'mam na imie ', 'mieszkam w ', 'pracuje jako ', 'interesuje sie '].some((m) => f.includes(m))) {
    return out;
  }
  const nCls = NER_LABELS.length;
  let prevClauseHadSelfName = false;
  for (const idxs of splitClausesTokens(tokens)) {
    const cw = idxs.map((i) => tokens[i].folded);
    const cwRawLow = idxs.map((i) => String(tokens[i].raw || '').toLowerCase());
    const cset = new Set(cw);
    const thisClauseHasSelfName = (cset.has('jestem') || cset.has('nazywam') || (cset.has('imie') && (cset.has('mam') || cset.has('moje')))) && ![...cset].some((w) => THIRD_PARTY_CUES.has(w));
    const curPrevSelfName = prevClauseHadSelfName;
    prevClauseHadSelfName = thisClauseHasSelfName;
    if ([...cset].some((w) => THIRD_PARTY_CUES.has(w))) continue;
    const isNegClause = cw.includes('nie') && !cw.includes('tylko');
    const hasAnyProfileCue = (
      cset.has('jestem') || cset.has('nazywam')
      || [...cset].some((w) => ORIGIN_VERBS.has(w) || ROLE_CUES.has(w) || INTEREST_CUES.has(w))
    );
    if (isNegClause && hasAnyProfileCue) continue;
    // Distinguish 1st-person Polish verbs (ę/am/em) from 3rd-person (pracuje/interesuje/pasjonuje/lubi/uwielbia/mieszka) (lang241-5)!
    const hasFirstPersonVerb = (v) => cwRawLow.some((rw, idx2) => (
      cw[idx2] === v && (rw.endsWith('ę') || rw.endsWith('am') || rw.endsWith('em'))
    )) || (cw.includes('ja') && cset.has(v));
    const hasFirstPersonRole = cset.has('jestem') || (cset.has('zawodu') && cset.has('jestem')) || (cset.has('jako') && hasFirstPersonVerb('pracuje'));
    const hasFirstPersonInterest = cset.has('hobby') || ['lubie', 'uwielbiam', 'kocham', 'interesuje', 'pasjonuje'].some((v) => hasFirstPersonVerb(v));

    const preds = new Array(idxs.length).fill('O');
    for (let pos = 0; pos < idxs.length; pos++) {
      const ti = idxs[pos];
      const tok = tokens[ti];
      const fw = tok.folded;
      if (fw.length < 2 || STOP_WORDS.has(fw) || /\d/.test(tok.raw)) continue;

      const off = ti * nCls;
      let mx = -Infinity;
      for (let c = 0; c < nCls; c++) if (logitsData[off + c] > mx) mx = logitsData[off + c];
      let sum = 0;
      const probs = new Array(nCls);
      for (let c = 0; c < nCls; c++) { probs[c] = Math.exp(logitsData[off + c] - mx); sum += probs[c]; }
      let best = 0;
      for (let c = 0; c < nCls; c++) {
        probs[c] /= (sum + 1e-12);
        if (probs[c] > probs[best]) best = c;
      }
      if (best === 0 || probs[best] < 0.55) continue;
      preds[pos] = NER_LABELS[best];
    }

    const isCapTok = (t) => Boolean(t.raw && t.raw[0] && t.raw[0] !== t.raw[0].toLowerCase() && t.raw[0] === t.raw[0].toUpperCase());

    for (let pos = 0; pos < idxs.length; pos++) {
      const lbl = preds[pos];
      if (lbl === 'O') continue;
      const ti = idxs[pos];
      const tok = tokens[ti];
      const fw = tok.folded;
      const prevWords = cw.slice(Math.max(0, pos - 3), pos);

      if (lbl === 'NAME') {
        // Guard against 3rd-party "ma na imię", negated "nie ... imię", and bare "tylko" (lang241-5)!
        const hasMyImie = prevWords.includes('imie') && (cset.has('mam') || cset.has('moje'));
        const hasNegImie = cw.includes('nie') && cset.has('imie');
        const hasTylkoSelf = prevWords.includes('tylko') && (cset.has('jestem') || cset.has('nazywam') || hasMyImie || curPrevSelfName);
        const hasNameCue = !hasNegImie && (
          prevWords.some((w) => ['jestem', 'mi', 'zwia', 'wolaja'].includes(w))
          || hasMyImie
          || hasTylkoSelf
          || (prevWords.includes('sie') && cset.has('nazywam'))
        );
        if (!hasNameCue) continue;
        if (ADJ_SUFFIXES.some((sx) => fw.endsWith(sx)) && fw.length >= 6) continue;
        const parts = [tok.raw];
        // Join adjacent capitalized surname token (e.g. "Ewa Maj")
        if (pos + 1 < idxs.length) {
          const nxt = tokens[idxs[pos + 1]];
          if (preds[pos + 1] === 'NAME' || (isCapTok(nxt) && !STOP_WORDS.has(nxt.folded))) {
            parts.push(nxt.raw);
            pos += 1;
          }
        }
        out.name = parts.join(' ');
      } else if (lbl === 'ORIGIN') {
        if (!prevWords.some((w) => ['z', 'ze', 'w', 'we'].includes(w))) continue;
        if (![...cset].some((w) => ORIGIN_VERBS.has(w))) continue;
        const parts = [tok.raw];
        // Join multi-word capitalized city (e.g. "Nowego Sącza", "Zielonej Górze")
        if (pos + 1 < idxs.length) {
          const nxt = tokens[idxs[pos + 1]];
          if (isCapTok(nxt) && !STOP_WORDS.has(nxt.folded) && !/\d/.test(nxt.raw)) {
            parts.push(nxt.raw);
            pos += 1;
          }
        }
        out.origin = parts.join(' ');
      } else if (lbl === 'ROLE') {
        if (!hasFirstPersonRole) continue;
        if (ADJ_SUFFIXES.some((sx) => fw.endsWith(sx)) && fw.length >= 6) continue;
        out.role = tok.raw;
      } else if (lbl === 'INTEREST') {
        if (!hasFirstPersonInterest) continue;
        const parts = [tok.raw];
        // Join multi-word or coordinated interest ("astronomią i jazdą konną")
        let scan = pos + 1;
        while (scan < idxs.length && parts.length < 5) {
          const nt = tokens[idxs[scan]];
          if (nt.folded === 'i' && scan + 1 < idxs.length) {
            const conj = nt.raw;
            const extra = [];
            scan += 1;
            while (scan < idxs.length && (parts.length + 1 + extra.length) < 6) {
              const it = tokens[idxs[scan]];
              if (STOP_WORDS.has(it.folded) || /\d/.test(it.raw)) break;
              extra.push(it.raw);
              scan += 1;
            }
            if (extra.length > 0) {
              parts.push(conj, ...extra);
            }
            break;
          }
          if (preds[scan] === 'INTEREST' && !STOP_WORDS.has(nt.folded)) {
            parts.push(nt.raw);
            scan += 1;
          } else {
            break;
          }
        }
        pos = scan - 1;
        out.interest = parts.join(' ');
      }
    }
  }
  return out;
}

export class IskraNer {
  constructor(session) {
    this.session = session;
  }

  static async load(modelUrl) {
    const resp = await fetch(modelUrl);
    if (!resp.ok) throw new Error(`Nie można pobrać ${modelUrl} (${resp.status})`);
    const buf = await resp.arrayBuffer();
    const sess = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'] });
    return new IskraNer(sess);
  }

  async extract(rawText) {
    const { tokens, data } = extractNerFeatures(rawText);
    if (!tokens.length) return { name: null, origin: null, role: null, interest: null, tokens: [] };
    const t = new ort.Tensor('float32', data, [tokens.length, NER_DIM]);
    const out = await this.session.run({ features: t });
    const lg = Float32Array.from(out.logits.data);
    t.dispose();
    out.logits.dispose();
    const facts = decodeNerFacts(rawText, tokens, lg);
    return { ...facts, tokens: tokens.map((x) => x.raw) };
  }
}
