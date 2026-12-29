// Offline tool_use runtime for Iskra Chat-RSI: sharded Polish dictionary lookup (`./dict/*.json`)
// + calculator registry entry & 2-step working-memory -> long-term consolidation.
// Zero external API calls from the browser (100% same-origin under CSP `'self'`).
import { foldPl, detectInjection } from './text_utils.mjs?v=11';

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
  if (!raw || detectInjection(raw)) return null;
  const f = foldPl(raw);

  const patterns = [
    /(?:sprawdz|poszukaj|szukaj|znajdz)\s+w\s+slowniku(?:\s+(?:slowo|pojecie|termin|wyraz|haslo|znaczenie|definicje))?\s+(.{2,48})$/,
    /(?:definicja|znaczenie)\s+(?:slowa|pojecia|terminu|wyrazu|hasla)\s+(.{2,48})$/,
    /co\s+(?:oznacza|znaczy)\s+(?:slowo|pojecie|termin|wyraz|haslo)\s+(.{2,48})$/,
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
