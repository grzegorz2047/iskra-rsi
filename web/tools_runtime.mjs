// Offline tool_use runtime for Iskra Chat-RSI: sharded Polish dictionary lookup (`./dict/*.json`),
// offline Polish Wikipedia intros (`./wiki/*.json` with dictionary lemmatization bridge),
// calculator registry entry & 2-step working-memory -> long-term consolidation (Undo-synced).
// Zero external API calls from the browser (100% same-origin under CSP `'self'`).
import { foldPl, detectInjection, hasExplicitTeachMarker } from './text_utils.mjs?v=17';

export const TOOL_REGISTRY = {
  dictionary_lookup: {
    name: 'dictionary_lookup',
    description: 'Wyszukuje polską definicję hasła i podstawową formę odmienionego słowa w lokalnym słowniku (shardy JSON z Wikisłownika PL / Kaikki.org).',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Szukane słowo lub krótki termin po polsku (np. „oksymoron”, „hipokampu”).' },
      },
      required: ['query'],
    },
  },
  wiki_lookup: {
    name: 'wiki_lookup',
    description: 'Wyszukuje encyklopedyczny wstęp artykułu w lokalnym indeksie polskiej Wikipedii (shardy JSON CC BY-SA 4.0) z lematyzacją przez słownik.',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Tytuł artykułu lub kluczowe pojęcie po polsku (np. „Pizza”, „Układ Słoneczny”, „Wawel”).' },
      },
      required: ['query'],
    },
  },
  calculator: {
    name: 'calculator',
    description: 'Bezpieczny deterministyczny parser matematyczny (bez eval) dla wyrażeń symbolicznych, polskich określeń słownych oraz własnych wzorów/przeliczników RSI.',
    parameters: {
      type: 'object',
      properties: {
        expr: { type: 'string', description: 'Wyrażenie matematyczne lub wzór (np. „47 * 23”, „20% z 350”, „sqrt(144)”).' },
      },
      required: ['expr'],
    },
  },
};

const NON_DICT_PREFIXES = new Set([
  'projekt', 'aplikacja', 'firma', 'zespol', 'kod', 'serwer', 'baza', 'program',
  'system', 'modul', 'raport', 'szkolenie', 'konferencja', 'zlot', 'festiwal',
  'pies', 'kot', 'trasa', 'restauracja', 'ksiazka', 'magazyn', 'warsztat',
  'sklep', 'klub', 'osiedle', 'fundacja', 'ulica', 'autobus', 'pani', 'pan',
]);

const STEM_SUFFIXES = [
  'ami', 'ach', 'ego', 'emu', 'owi', 'iem', 'iom', 'owej', 'ych', 'ich',
  'ej', 'ie', 'em', 'om', 'ow', 'a', 'u', 'y', 'i', 'e',
];

export function cleanDictQuery(raw) {
  let s = String(raw ?? '').trim();
  s = s.replace(/^["'„”«»\s]+|["'„”«».,!?;:\s]+$/g, '');
  s = s.replace(/^(?:slowo|słowo|pojecie|pojęcie|termin|wyraz|haslo|hasło|wyrazenie|wyrażenie|definicj[aeę]|znaczeni[ea])\s+/i, '');
  s = s.replace(/^["'„”«»\s]+|["'„”«».,!?;:\s]+$/g, '');
  return s.trim();
}

export function detectExplicitDictionaryToolCall(rawText) {
  const raw = String(rawText ?? '').trim();
  if (!raw || detectInjection(raw) || hasExplicitTeachMarker(raw)) return null;
  const f = foldPl(raw);

  // Reject declarative teaching sentences about meanings ("Znaczenie słowa X to Y", "Definicja słowa X jest ...") (slow-2!)
  if (!raw.includes('?') && /\b(?:to|jest|oznacza|znaczy)\b/.test(f) && !/^(?:\/(?:slownik|dict)|słownik\s*:|slownik\s*:|sprawdz|poszukaj|szukaj|znajdz)/i.test(raw)) {
    return null;
  }

  const patterns = [
    /^(?:hej|ej|prosze|iskra|iskro|czy\s+mozesz|mozesz)?\s*(?:sprawdz|poszukaj|szukaj|znajdz)\s+w\s+slowniku(?:\s+(?:slowo|pojecie|termin|wyraz|haslo|znaczenie|definicje))?\s+(.{2,48})$/,
    /^(?:prosze\s+)?(?:podaj\s+)?(?:definicja|definicje|znaczenie)\s+(?:slowa|pojecia|terminu|wyrazu|hasla)\s+(.{2,48})$/,
    /^(?:powiedz\s+|wiesz\s+)?co\s+(?:oznacza|znaczy)\s+(?:slowo|pojecie|termin|wyraz|haslo)\s+(.{2,48})$/,
    /^(?:slownik|dict)\s+(.{2,48})$/,
  ];
  for (const rx of patterns) {
    const m = f.match(rx);
    if (m) {
      const q = cleanDictQuery(m[1]);
      if (q && q.length >= 2 && !detectInjection(q)) {
        return { tool: 'dictionary_lookup', args: { query: q }, trigger: 'explicit' };
      }
    }
  }
  const slash = raw.match(/^(?:\/(?:slownik|dict)|słownik\s*:|slownik\s*:)\s*(.{2,48})$/i);
  if (slash) {
    const q = cleanDictQuery(slash[1]);
    if (q && q.length >= 2 && !detectInjection(q)) {
      return { tool: 'dictionary_lookup', args: { query: q }, trigger: 'explicit' };
    }
  }
  return null;
}

export function shouldAutoLookupOnGap(subject, rawText = '') {
  if (!subject || detectInjection(subject) || detectInjection(rawText)) return false;
  const fRaw = foldPl(rawText);
  // Only auto-lookup in dictionary for genuinely definitional questions (slow-3!)
  if (rawText && !/^(?:co\s+to(?:\s+jest)?|czym\s+jest|co\s+(?:znaczy|oznacza)|wyjasnij|wytlumacz|definicj\w*|znaczeni\w*)\b/.test(fRaw)) {
    return false;
  }
  if (/\b(?:gdzie|kiedy|ile\s+kosztuje|kim\s+jest)\b/.test(fRaw)) return false;
  const clean = cleanDictQuery(subject);
  if (!clean || clean.length < 3 || clean.length > 40) return false;
  const f = foldPl(clean);
  const toks = f.split(/\s+/).filter(Boolean);
  if (!toks.length || toks.length > 2) return false;
  if (NON_DICT_PREFIXES.has(toks[0])) return false;
  if (toks.length === 1 && /^\d+$/.test(toks[0])) return false;
  return true;
}

function bucketFor(folded) {
  return (folded && folded[0] >= 'a' && folded[0] <= 'z') ? folded[0] : '_';
}

function isProperEntry(entry) {
  return Boolean(entry && (entry.p === 'nazwa wł.' || /^[A-ZĄĆĘŁŃÓŚŹŻ]/.test(String(entry.w || ''))));
}

function nowMs() {
  return (typeof performance !== 'undefined' && typeof performance.now === 'function')
    ? performance.now()
    : Date.now();
}

export class DictionaryTool {
  constructor({ baseUrl = './dict', fetchJson = null } = {}) {
    this.baseUrl = String(baseUrl || './dict').replace(/\/+$/, '');
    this._fetchJson = fetchJson || (async (url) => {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
      return resp.json();
    });
    this.manifest = null;
    this.shardCache = new Map();
    this.workingMemory = new Map();
  }

  recordWorkingMemoryHit(res, alreadySavedInCards = false) {
    if (!res || !res.found || !res.lemma) {
      return { count: 0, shouldAutoConsolidate: false, alreadySaved: false };
    }
    const key = foldPl(res.lemma);
    const prev = this.workingMemory.get(key) || {
      lemma: res.lemma,
      pos: res.pos || '',
      definition: (res.definitions && res.definitions[0]) || '',
      count: 0,
      pinned: false,
      consolidated: false,
    };
    // Undo-sync fix (codex rev#1688 P2): if card was rolled back / deleted, reset sticky flags!
    if (!alreadySavedInCards && (prev.pinned || prev.consolidated)) {
      prev.pinned = false;
      prev.consolidated = false;
      prev.count = 0;
    }
    prev.count += 1;
    if (alreadySavedInCards) prev.pinned = true;
    this.workingMemory.set(key, prev);
    const alreadySaved = Boolean(alreadySavedInCards || prev.pinned || prev.consolidated);
    return {
      count: prev.count,
      shouldAutoConsolidate: !alreadySaved && prev.count >= 2,
      alreadySaved,
      entry: { ...prev },
    };
  }

  async inspectWord(rawWord) {
    const qClean = cleanDictQuery(rawWord);
    const qFold = foldPl(qClean);
    const isLowerInput = /^[a-ząćęłńóśźż]/.test(qClean);
    if (!qClean || detectInjection(qClean) || !qFold || qFold.includes(' ')) {
      return {
        folded: qFold,
        isLowerInput,
        hasEntry: false,
        entryIsProper: false,
        exactDiacriticMatch: false,
        formTarget: '',
        lemmaIsCommon: false,
        lemma: qFold,
        suppressRaw: false,
      };
    }
    const bucket = bucketFor(qFold);
    const shard = await this.loadShard(bucket);
    const entry = Object.prototype.hasOwnProperty.call(shard.entries, qFold) ? shard.entries[qFold] : null;
    const formTargetRaw = Object.prototype.hasOwnProperty.call(shard.forms, qFold) ? String(shard.forms[qFold] || '') : '';
    const formTarget = foldPl(formTargetRaw);
    const entryIsProper = isProperEntry(entry);
    const exactDiacriticMatch = Boolean(entry && String(entry.w || '').toLowerCase() === qClean.toLowerCase());
    let lemmaIsCommon = false;
    if (formTarget) {
      const tBucket = bucketFor(formTarget);
      const tShard = tBucket === bucket ? shard : await this.loadShard(tBucket);
      const lemmaEntry = Object.prototype.hasOwnProperty.call(tShard.entries, formTarget) ? tShard.entries[formTarget] : null;
      lemmaIsCommon = Boolean(lemmaEntry && !isProperEntry(lemmaEntry));
    }
    const preferFormCommon = Boolean(isLowerInput && formTarget && lemmaIsCommon && (!entry || entryIsProper || !exactDiacriticMatch));
    const suppressRaw = Boolean(preferFormCommon && formTarget !== qFold);
    let lemma = qFold;
    if (preferFormCommon || (isLowerInput && formTarget && !entry)) {
      lemma = formTarget;
    } else if (entry) {
      lemma = foldPl(entry.w || qFold);
    } else if (formTarget) {
      lemma = formTarget;
    }
    return {
      folded: qFold,
      isLowerInput,
      hasEntry: Boolean(entry),
      entryIsProper,
      exactDiacriticMatch,
      formTarget,
      lemmaIsCommon,
      lemma,
      suppressRaw,
    };
  }

  async lemmatizeWord(rawWord) {
    const info = await this.inspectWord(rawWord);
    return info.lemma;
  }

  markPinned(lemma) {
    const key = foldPl(lemma || '');
    const entry = this.workingMemory.get(key);
    if (entry) {
      entry.pinned = true;
      this.workingMemory.set(key, entry);
    }
  }

  markConsolidated(lemma) {
    const key = foldPl(lemma || '');
    const entry = this.workingMemory.get(key);
    if (entry) {
      entry.consolidated = true;
      this.workingMemory.set(key, entry);
    }
  }

  clearWorkingMemory() {
    this.workingMemory.clear();
  }

  getWorkingMemorySummary() {
    return Array.from(this.workingMemory.values()).map((e) => ({
      lemma: e.lemma,
      count: e.count,
      pinned: Boolean(e.pinned),
      consolidated: Boolean(e.consolidated),
    }));
  }

  async loadManifest() {
    if (this.manifest) return this.manifest;
    try {
      this.manifest = await this._fetchJson(`${this.baseUrl}/manifest.json`);
    } catch (_) {
      this.manifest = null;
    }
    return this.manifest;
  }

  async loadShard(bucket) {
    const key = /^[a-z]$/.test(bucket) ? bucket : '_';
    if (this.shardCache.has(key)) return this.shardCache.get(key);
    let data;
    try {
      data = await this._fetchJson(`${this.baseUrl}/${key}.json`);
      if (!data || typeof data !== 'object') throw new Error('Invalid shard');
      if (!data.entries || typeof data.entries !== 'object') data.entries = {};
      if (!data.forms || typeof data.forms !== 'object') data.forms = {};
    } catch (_) {
      data = { bucket: key, entries: {}, forms: {} };
    }
    this.shardCache.set(key, data);
    return data;
  }

  async lookup(rawQuery, trigger = 'auto') {
    const t0 = nowMs();
    const qClean = cleanDictQuery(rawQuery);
    const manifest = await this.loadManifest();
    const source = manifest?.source || 'Słownik offline (PL)';
    const license = manifest?.license || 'CC BY-SA 4.0';

    if (!qClean || detectInjection(rawQuery) || detectInjection(qClean)) {
      return {
        tool: 'dictionary_lookup',
        trigger,
        args: { query: qClean.slice(0, 48) },
        ok: false,
        blocked: true,
        found: false,
        match_type: 'blocked',
        source,
        license,
        elapsed_ms: Number((nowMs() - t0).toFixed(2)),
      };
    }

    const qFold = foldPl(qClean);
    const isLowerInput = /^[a-ząćęłńóśźż]/.test(qClean);
    const bucket = bucketFor(qFold);
    const shard = await this.loadShard(bucket);

    const buildHit = (entry, matchType, usedBucket) => ({
      tool: 'dictionary_lookup',
      trigger,
      args: { query: qClean },
      ok: true,
      found: true,
      match_type: matchType,
      lemma: entry.w,
      pos: entry.p || '',
      definitions: Array.isArray(entry.d) ? entry.d.slice(0, 2) : [],
      source,
      license,
      shard: `${usedBucket}.json`,
      elapsed_ms: Number((nowMs() - t0).toFixed(2)),
    });

    // Pass 0: Lowercase input colliding with a proper noun or different-diacritic entry prefers inflected common-word lemma
    const entry0 = Object.prototype.hasOwnProperty.call(shard.entries, qFold) ? shard.entries[qFold] : null;
    const exactDiacriticMatch = Boolean(entry0 && String(entry0.w || '').toLowerCase() === qClean.toLowerCase());
    if (
      isLowerInput
      && entry0
      && (isProperEntry(entry0) || !exactDiacriticMatch)
      && Object.prototype.hasOwnProperty.call(shard.forms, qFold)
    ) {
      const targetFold = String(shard.forms[qFold] || '');
      const tBucket = bucketFor(targetFold);
      const tShard = tBucket === bucket ? shard : await this.loadShard(tBucket);
      if (Object.prototype.hasOwnProperty.call(tShard.entries, targetFold) && !isProperEntry(tShard.entries[targetFold])) {
        return buildHit(tShard.entries[targetFold], 'inflected', tBucket);
      }
    }

    // Pass 1: Exact lemma match
    if (Object.prototype.hasOwnProperty.call(shard.entries, qFold)) {
      return buildHit(shard.entries[qFold], 'exact', bucket);
    }

    // Pass 2: Inflected form -> lemma (cross-shard safe)
    if (Object.prototype.hasOwnProperty.call(shard.forms, qFold)) {
      const targetFold = String(shard.forms[qFold] || '');
      const tBucket = bucketFor(targetFold);
      const tShard = tBucket === bucket ? shard : await this.loadShard(tBucket);
      if (Object.prototype.hasOwnProperty.call(tShard.entries, targetFold)) {
        return buildHit(tShard.entries[targetFold], 'inflected', tBucket);
      }
    }

    // Pass 3: Single-word Polish suffix stem fallback (stem >= 4, delta <= 2)
    if (!qFold.includes(' ') && qFold.length >= 5) {
      for (const sx of STEM_SUFFIXES) {
        if (!qFold.endsWith(sx) || qFold.length - sx.length < 4) continue;
        const stem = qFold.slice(0, qFold.length - sx.length);
        for (const cand of [stem, `${stem}a`, `${stem}o`, `${stem}e`, `${stem}y`, `${stem}i`]) {
          if (Math.abs(cand.length - stem.length) > 2) continue;
          if (Object.prototype.hasOwnProperty.call(shard.entries, cand)) {
            return buildHit(shard.entries[cand], 'stem', bucket);
          }
        }
      }
    }

    return {
      tool: 'dictionary_lookup',
      trigger,
      args: { query: qClean },
      ok: true,
      found: false,
      match_type: 'miss',
      source,
      license,
      shard: `${bucket}.json`,
      elapsed_ms: Number((nowMs() - t0).toFixed(2)),
    };
  }
}

export function formatDictionaryReply(res) {
  if (!res || !res.found) {
    return `Sprawdziłem słownik, ale nie znalazłem hasła **${res?.args?.query || ''}**. Napisz proszę w jednym zdaniu, co to jest, a zapamiętam automatycznie.`;
  }
  const posPart = res.pos ? ` *(${res.pos})*` : '';
  const defs = res.definitions || [];
  let text = `**${res.lemma}**${posPart} — ${defs[0] || ''}`;
  if (defs[1]) text += `\n• *Drugie znaczenie:* ${defs[1]}`;
  text += `\n*(Źródło: ${res.source} · ${res.license})*`;
  return text;
}

// ---------------------------------------------------------------------------
// Offline Polish Wikipedia intros tool (`tool_use: wiki_lookup`)
// ---------------------------------------------------------------------------
const WIKI_STOPWORDS = new Set([
  'a', 'aby', 'albo', 'ale', 'ani', 'bez', 'bo', 'by', 'byl', 'byla', 'bylo', 'byc',
  'co', 'cos', 'czy', 'czemu', 'dlaczego', 'dla', 'do', 'gdzie', 'gdy', 'i', 'ich',
  'ile', 'jak', 'jaka', 'jakie', 'jaki', 'jest', 'sa', 'kiedy', 'kim', 'kto', 'ktory',
  'ktora', 'ktore', 'lub', 'ma', 'maja', 'mozna', 'na', 'nad', 'nie', 'o', 'od', 'oraz',
  'po', 'pod', 'powiedz', 'prosze', 'przez', 'przy', 'sie', 'skad', 'sprawdz', 'szukaj',
  'tak', 'ten', 'ta', 'te', 'to', 'trzeba', 'warto', 'w', 'we', 'wiesz', 'wikipedia',
  'wikipedii', 'encyklopedia', 'encyklopedii', 'z', 'za', 'ze', 'znajdz',
  'dlugo', 'czesto', 'szybko', 'duzo', 'malo', 'zrobic', 'ugotowac', 'gotowac', 'gotuje',
  'upiec', 'piec', 'naprawic', 'podzielic', 'kroic', 'pokroic', 'policzyc', 'dziala',
  'czasu', 'minut', 'godzin', 'dni', 'razy', 'kawalkow', 'kawalki', 'czesci', 'osob',
  'gram', 'gramow', 'litrow', 'procent', 'stopni', 'kalorii', 'kolor', 'koloru',
  'ilez', 'da', 'moze', 'moge', 'powinno', 'wylacz', 'sposob', 'jaki',
  'godzina', 'godziny', 'godzinie', 'godzinach', 'praca', 'pracy', 'prace',
  'przyjec', 'otwarcia', 'numer', 'wynik', 'termin', 'adres', 'znizka', 'finalu', 'szkolnego',
]);

export function detectExplicitWikiToolCall(rawText) {
  const raw = String(rawText ?? '').trim();
  if (!raw || detectInjection(raw)) return null;
  const f = foldPl(raw);
  const patterns = [
    /(?:sprawdz|poszukaj|szukaj|znajdz)\s+w\s+(?:wikipedii|wiki|encyklopedii)(?:\s+(?:haslo|artykul|o))?\s+(.{2,64})$/,
    /^(?:wikipedia|wiki|encyklopedia)\s+(.{2,64})$/,
  ];
  for (const rx of patterns) {
    const m = f.match(rx);
    if (m) {
      const q = cleanDictQuery(m[1]);
      if (q && q.length >= 2 && !detectInjection(q)) {
        return { tool: 'wiki_lookup', args: { query: q }, trigger: 'explicit' };
      }
    }
  }
  const slash = raw.match(/^(?:\/wiki|wikipedia\s*:|wiki\s*:|encyklopedia\s*:)\s*(.{2,64})$/i);
  if (slash) {
    const q = cleanDictQuery(slash[1]);
    if (q && q.length >= 2 && !detectInjection(q)) {
      return { tool: 'wiki_lookup', args: { query: q }, trigger: 'explicit' };
    }
  }
  return null;
}

export async function extractWikiCandidates(rawText, subject = '', dictTool = null) {
  if (detectInjection(rawText) || detectInjection(subject)) return [];
  // Product / model code guard: skip auto-wiki on codes like X99, XYZ99, Pro-200 (seen live in v2.7!)
  if (/\b[A-Za-z]{1,4}[-]?\d{2,4}\b/.test(String(rawText ?? ''))) return [];
  const fRaw = foldPl(rawText);
  if (/\b(?:godziny\s+(?:pracy|otwarcia|przyjec|urzedowania)|numer\s+(?:do|telefonu)|kod\s+(?:do|pocztowy|bramy|domofonu)|termin\s+(?:zaplaty|spotkania|projektu|wizyty)|wynik\s+(?:meczu|finalu|spotkania)|znizka\s+dla)\b/.test(fRaw)) {
    return [];
  }
  const subjClean = cleanDictQuery(subject);
  const subjFold = foldPl(subjClean);
  const subjFirst = subjFold.split(/\s+/)[0] || '';
  if (subjFirst && NON_DICT_PREFIXES.has(subjFirst)) return [];

  const cands = [];
  const seen = new Set();
  const add = (x) => {
    const fx = foldPl(x);
    if (!fx || fx.length < 2 || fx.length > 64 || seen.has(fx) || WIKI_STOPWORDS.has(fx)) return;
    if (/^\d+$/.test(fx)) return;
    seen.add(fx);
    cands.push(fx);
  };

  const subjWords = subjClean.match(/[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9-]+/g) || [];
  const analyzeTok = async (rawTok) => {
    const tokFold = foldPl(rawTok);
    if (!dictTool) return { lemma: tokFold, suppressRaw: false };
    if (typeof dictTool.inspectWord === 'function') {
      try {
        const info = await dictTool.inspectWord(rawTok);
        if (info && typeof info === 'object') {
          return { lemma: info.lemma || tokFold, suppressRaw: Boolean(info.suppressRaw) };
        }
      } catch (_) {}
    } else if (typeof dictTool.lemmatizeWord === 'function') {
      try {
        const lemma = await dictTool.lemmatizeWord(rawTok);
        if (lemma) return { lemma, suppressRaw: false };
      } catch (_) {}
    }
    return { lemma: tokFold, suppressRaw: false };
  };

  if (subjWords.length >= 2 && subjWords.length <= 3) {
    add(subjFold);
  } else if (subjWords.length === 1) {
    const { lemma, suppressRaw } = await analyzeTok(subjWords[0]);
    if (lemma) add(lemma);
    if (!suppressRaw) add(subjFold);
  }

  const rawWords = (String(rawText ?? '').match(/[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9-]+/g) || [])
    .filter((w) => {
      const fw = foldPl(w);
      return fw.length >= 3 && !WIKI_STOPWORDS.has(fw) && !NON_DICT_PREFIXES.has(fw);
    });
  // 2-word phrases first (e.g. "uklad sloneczny", "pilka nozna", "kopalnia soli")
  for (let i = 0; i + 1 < rawWords.length; i++) {
    add(`${foldPl(rawWords[i])} ${foldPl(rawWords[i + 1])}`);
  }
  // Reverse order often puts the key object noun at the end ("Na ile można podzielić pizze?")
  for (let i = rawWords.length - 1; i >= 0; i--) {
    const rawTok = rawWords[i];
    const tok = foldPl(rawTok);
    const { lemma, suppressRaw } = await analyzeTok(rawTok);
    if (lemma) add(lemma);
    if (!suppressRaw) {
      add(tok);
      // Lightweight fallback stem for common Polish plural/accusative endings
      if (tok.length >= 5 && /[eiauy]$/.test(tok)) {
        add(`${tok.slice(0, -1)}a`);
        add(tok.slice(0, -1));
      }
    }
  }
  return cands.slice(0, 12);
}

export class WikiTool {
  constructor({ baseUrl = './wiki', fetchJson = null } = {}) {
    this.baseUrl = String(baseUrl || './wiki').replace(/\/+$/, '');
    this._fetchJson = fetchJson || (async (url) => {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
      return resp.json();
    });
    this.manifest = null;
    this.shardCache = new Map();
    this.workingMemory = new Map();
  }

  async loadManifest() {
    if (this.manifest) return this.manifest;
    try {
      this.manifest = await this._fetchJson(`${this.baseUrl}/manifest.json`);
    } catch (_) {
      this.manifest = null;
    }
    return this.manifest;
  }

  async loadShard(bucket) {
    const key = /^[a-z]$/.test(bucket) ? bucket : '_';
    if (this.shardCache.has(key)) return this.shardCache.get(key);
    let data;
    try {
      data = await this._fetchJson(`${this.baseUrl}/${key}.json`);
      if (!data || typeof data !== 'object') throw new Error('Invalid wiki shard');
      if (!data.entries || typeof data.entries !== 'object') data.entries = {};
      if (!data.aliases || typeof data.aliases !== 'object') data.aliases = {};
    } catch (_) {
      data = { bucket: key, entries: {}, aliases: {} };
    }
    this.shardCache.set(key, data);
    return data;
  }

  recordWorkingMemoryHit(res, alreadySavedInCards = false) {
    if (!res || !res.found || !res.title) {
      return { count: 0, shouldAutoConsolidate: false, alreadySaved: false };
    }
    const key = foldPl(res.title);
    const prev = this.workingMemory.get(key) || {
      title: res.title,
      summary: res.summary || '',
      count: 0,
      pinned: false,
      consolidated: false,
    };
    if (!alreadySavedInCards && (prev.pinned || prev.consolidated)) {
      prev.pinned = false;
      prev.consolidated = false;
      prev.count = 0;
    }
    prev.count += 1;
    if (alreadySavedInCards) prev.pinned = true;
    this.workingMemory.set(key, prev);
    const alreadySaved = Boolean(alreadySavedInCards || prev.pinned || prev.consolidated);
    return {
      count: prev.count,
      shouldAutoConsolidate: !alreadySaved && prev.count >= 2,
      alreadySaved,
      entry: { ...prev },
    };
  }

  markPinned(title) {
    const key = foldPl(title || '');
    const entry = this.workingMemory.get(key);
    if (entry) { entry.pinned = true; this.workingMemory.set(key, entry); }
  }

  markConsolidated(title) {
    const key = foldPl(title || '');
    const entry = this.workingMemory.get(key);
    if (entry) { entry.consolidated = true; this.workingMemory.set(key, entry); }
  }

  clearWorkingMemory() {
    this.workingMemory.clear();
  }

  getWorkingMemorySummary() {
    return Array.from(this.workingMemory.values()).map((e) => ({
      title: e.title,
      count: e.count,
      pinned: Boolean(e.pinned),
      consolidated: Boolean(e.consolidated),
    }));
  }

  async lookup(rawQuery, trigger = 'auto') {
    const t0 = nowMs();
    const qClean = cleanDictQuery(rawQuery);
    const manifest = await this.loadManifest();
    const source = manifest?.source || 'Wikipedia PL (offline)';
    const license = manifest?.license || 'CC BY-SA 4.0 (Wikimedia / Wikipedia)';
    if (!qClean || detectInjection(rawQuery) || detectInjection(qClean)) {
      return {
        tool: 'wiki_lookup', trigger, args: { query: qClean.slice(0, 64) },
        ok: false, blocked: true, found: false, match_type: 'blocked',
        source, license, elapsed_ms: Number((nowMs() - t0).toFixed(2)),
      };
    }
    const qFold = foldPl(qClean);
    const bucket = bucketFor(qFold);
    const shard = await this.loadShard(bucket);

    const buildHit = (entry, matchType, usedBucket) => ({
      tool: 'wiki_lookup', trigger, args: { query: qClean },
      ok: true, found: true, match_type: matchType,
      title: entry.t, summary: entry.s,
      source, license, shard: `${usedBucket}.json`,
      elapsed_ms: Number((nowMs() - t0).toFixed(2)),
    });

    if (Object.prototype.hasOwnProperty.call(shard.entries, qFold)) {
      return buildHit(shard.entries[qFold], 'exact', bucket);
    }
    if (Object.prototype.hasOwnProperty.call(shard.aliases, qFold)) {
      const targetFold = String(shard.aliases[qFold] || '');
      const tBucket = bucketFor(targetFold);
      const tShard = tBucket === bucket ? shard : await this.loadShard(tBucket);
      if (Object.prototype.hasOwnProperty.call(tShard.entries, targetFold)) {
        return buildHit(tShard.entries[targetFold], 'alias', tBucket);
      }
    }
    return {
      tool: 'wiki_lookup', trigger, args: { query: qClean },
      ok: true, found: false, match_type: 'miss',
      source, license, shard: `${bucket}.json`,
      elapsed_ms: Number((nowMs() - t0).toFixed(2)),
    };
  }

  async lookupCandidates(candidates = [], trigger = 'auto_gap_wiki') {
    for (const c of candidates) {
      const r = await this.lookup(c, trigger);
      if (r.found) return r;
    }
    return { tool: 'wiki_lookup', trigger, args: { query: candidates[0] || '' }, ok: true, found: false, match_type: 'miss', elapsed_ms: 0 };
  }
}

export function formatWikiReply(res) {
  if (!res || !res.found) {
    return `Sprawdziłem lokalny indeks Wikipedii PL, ale nie znalazłem artykułu **${res?.args?.query || ''}**.`;
  }
  return `**${res.title}** — ${res.summary}\n*(Źródło: ${res.source} · ${res.license})*`;
}
