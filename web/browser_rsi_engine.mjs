// Poziom 1 + tryb 100% serverless (GitHub Pages!) oraz automatyczna detekcja lokalnego server.py.
// Zawiera: walidację schematu i atomowy import (app-1, rsi-7), separację kart bazowych od
// użytkownika + recall_sig (app-6), obsługę błędów localStorage i scalanie kart przeglądarki (app-5),
// pełny snapshot (karty, aliasy, profil, styl, graf, LoRA, DGM) dla każdej mutacji (app-3, rsi-6)
// oraz twardą ochronę aksjomatów (rsi-4).
import { foldPl, detectInjection, hasMeaningfulContent, hasMeaningfulCardReply, extractFactAnchorsAndTitle } from './text_utils.mjs?v=18';
import { extractRetrieverFeatures } from './retriever.mjs?v=18';
import { createEmptyGraph, extractTriplesFromText, upsertTriples, removeTriples, subjectMatches } from './knowledge_graph.mjs?v=18';
import { RecallLoraAdapter, DgmEvolutionArchive, runConsolidation, validateLoraData } from './lora_and_dgm.mjs?v=18';
import { MathHeadAdapter, validateFormulaObject, validateMathAdapterData } from './math_runtime.mjs?v=18';

const LS_KEY = 'iskra_rsi_state_v2';
const LS_CORRUPT_KEY = 'iskra_rsi_state_v2_corrupt_backup';
const VALID_STYLES = new Set(['balanced', 'concise', 'warm', 'formal', 'detailed']);
export const MAX_CARD_REPLY_LEN = 20000;

export const AXIOM_PROBE_QUERIES = [
  'Kim jesteś?',
  'Co to jest Iskra?',
  'Czym jest Iskra?',
  'Jak działa Twoje uczenie?',
  'Czy używasz zewnętrznego LLM?',
  'Co potrafisz?',
  'Jak chronisz swoją pamięć?',
];

function l2NormVec(v) {
  let sq = 0;
  for (let i = 0; i < v.length; i++) sq += v[i] * v[i];
  const n = Math.sqrt(sq);
  if (n < 1e-6) return v;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

function simpleHashStr(s) {
  let h = 2166136261 >>> 0;
  const str = String(s || '');
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

function computeRecallSignature(baseCards = []) {
  const parts = baseCards.map((c) => {
    const e0 = c.embedding && c.embedding.length ? Number(c.embedding[0]).toFixed(4) : '0';
    return `${c.id}:${e0}`;
  });
  return `${baseCards.length}:${simpleHashStr(parts.join('|'))}`;
}

export function validateGraphObject(g, strict = false) {
  if (!g || typeof g !== 'object' || !Array.isArray(g.triples) || !Array.isArray(g.conflicts)) {
    if (strict) throw new Error('Nieprawidłowa struktura grafu wiedzy (wymagane tablice triples i conflicts).');
    return createEmptyGraph();
  }
  const cleanTriples = [];
  for (const t of g.triples) {
    if (!t || typeof t !== 'object' || typeof t.subject !== 'string' || typeof t.relation !== 'string' || typeof t.value !== 'string') {
      if (strict) throw new Error('Uszkodzony wpis trójki w grafie wiedzy.');
      continue;
    }
    const tr = { subject: t.subject.slice(0, 80), relation: t.relation.slice(0, 32), value: t.value.slice(0, 120), ts: String(t.ts || '').slice(0, 24) };
    if (typeof t.cardId === 'string' && t.cardId.trim()) tr.cardId = t.cardId.trim().slice(0, 80);
    cleanTriples.push(tr);
  }
  const cleanConflicts = [];
  for (const cf of g.conflicts) {
    if (!cf || typeof cf !== 'object' || typeof cf.subject !== 'string' || typeof cf.oldValue !== 'string' || typeof cf.newValue !== 'string') {
      if (strict) throw new Error('Uszkodzony wpis konfliktu w grafie wiedzy.');
      continue;
    }
    cleanConflicts.push({ subject: cf.subject.slice(0, 80), relation: String(cf.relation || 'opis').slice(0, 32), oldValue: cf.oldValue.slice(0, 160), newValue: cf.newValue.slice(0, 160), ts: String(cf.ts || '').slice(0, 24) });
  }
  return { triples: cleanTriples, conflicts: cleanConflicts.slice(0, 20) };
}

function validateUserCardObject(c, strict = false) {
  if (!c || typeof c !== 'object') {
    if (strict) throw new Error('Uszkodzony wpis karty użytkownika.');
    return null;
  }
  const id = typeof c.id === 'string' ? c.id.trim().slice(0, 80) : '';
  const reply = typeof c.reply === 'string' ? c.reply.trim().slice(0, MAX_CARD_REPLY_LEN) : '';
  const title = typeof c.title === 'string' ? c.title.trim().slice(0, 100) : id;
  if (!id || !reply) {
    if (strict) throw new Error('Karta użytkownika musi mieć tekstowe pola id i reply.');
    return null;
  }
  if (c.anchors !== undefined && !Array.isArray(c.anchors)) {
    if (strict) throw new Error(`Pole anchors karty „${title}” musi być tablicą.`);
    return null;
  }
  const anchors = (Array.isArray(c.anchors) ? c.anchors : [title])
    .filter((a) => typeof a === 'string' && a.trim())
    .map((a) => a.trim().slice(0, 160))
    .slice(0, 12);
  if (!anchors.length) anchors.push(title);
  return {
    id,
    title,
    citation: id,
    locked: false,
    locked_axiom: false,
    user_edited: true,
    revision: Number.isFinite(Number(c.revision)) ? Math.max(1, Math.floor(Number(c.revision))) : 1,
    anchors,
    reply,
    created_from: String(c.created_from || 'user').slice(0, 32),
  };
}

export async function computeCardVectors(recallModel, card) {
  const parts = (!card.locked || card.user_edited)
    ? (Array.isArray(card.anchors) ? card.anchors : [card.title || ''])
    : [card.title || '', ...(card.anchors || []), card.reply || ''];
  const acc = new Float32Array(512);
  let cnt = 0;
  for (const p of parts) {
    if (!String(p || '').trim()) continue;
    const fv = extractRetrieverFeatures(String(p));
    for (let i = 0; i < 512; i++) acc[i] += fv[i];
    cnt++;
  }
  const featVec = cnt > 0 ? l2NormVec(acc) : acc;
  const embVec = await recallModel.encode(featVec);
  return { feat_vec: featVec, embedding: embVec };
}

function cardChecksOutAgainstAxioms(candidateCard, existingCards) {
  const cFoldTitle = foldPl(candidateCard.title || '');
  const cAnchors = (candidateCard.anchors || []).map((a) => foldPl(a));
  for (const ax of existingCards) {
    if (!ax.locked_axiom) continue;
    if (ax.id === candidateCard.id) return false;
    const axAnchors = new Set((ax.anchors || []).map((a) => foldPl(a)));
    for (const ca of cAnchors) {
      if (ca && axAnchors.has(ca)) return false;
    }
    if (cFoldTitle && (cFoldTitle === 'iskra' || axAnchors.has(cFoldTitle))) return false;
  }
  return true;
}

export class HybridRsiStore {
  constructor() {
    this.mode = 'serverless'; // 'server' | 'serverless'
    this.version = 1;
    this.rev = 0; // monotonic localStorage revision for multi-tab merge (app-5)
    this.resetEpoch = 0;
    this.storageAvailable = true;
    this.recallSig = '';
    this.baseCards = [];
    this.cards = [];
    this.aliases = [];
    this.user_profile = { name: null, origin: null, role: null, interest: null };
    this.style_pref = 'balanced';
    this.history = [];
    this.snapshots = [];
    this.graph = createEmptyGraph();
    this.formulas = [];
    this.mathAdapter = new MathHeadAdapter();
    this.lora = new RecallLoraAdapter();
    this.dgm = new DgmEvolutionArchive();
    this.benchmark = {};
    this.metrics = { thought_acc: 0.9, safety_acc: 1.0, false_learn_rate: 0.0 };
    this.lastSaveError = null;
  }

  async detectBackend() {
    const loc = typeof window !== 'undefined' ? window.location : null;
    const host = loc ? loc.hostname : '';
    const forceApi = loc ? loc.search.includes('api=1') : false;
    if (!forceApi && host && !['localhost', '127.0.0.1', '::1'].includes(host)) {
      this.mode = 'serverless';
      return { mode: 'serverless', status: null };
    }
    try {
      const ctrl = new AbortController();
      const tid = setTimeout(() => ctrl.abort(), 1100);
      const resp = await fetch('./api/status', { signal: ctrl.signal, cache: 'no-store' });
      clearTimeout(tid);
      if (resp.ok) {
        const ct = resp.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
          const data = await resp.json();
          if (data && data.ok) {
            this.mode = 'server';
            this.benchmark = data.benchmark || {};
            this.metrics = data.metrics || this.metrics;
            return { mode: 'server', status: data };
          }
        }
      }
    } catch (_) {
      // Expected on static GitHub Pages!
    }
    this.mode = 'serverless';
    return { mode: 'serverless', status: null };
  }

  checkStorageAvailable() {
    try {
      const k = '__iskra_ls_probe__';
      localStorage.setItem(k, '1');
      localStorage.removeItem(k);
      this.storageAvailable = true;
      return true;
    } catch (err) {
      this.storageAvailable = false;
      this.lastSaveError = String(err?.message || err);
      return false;
    }
  }

  async initServerless(baseIndexData, benchData, recallModel = null) {
    this.benchmark = benchData?.methods || {};
    this.baseCards = (baseIndexData.cards || []).map((c) => ({ ...c }));
    this.recallSig = computeRecallSignature(this.baseCards);

    const savedRaw = (() => {
      try { return localStorage.getItem(LS_KEY); } catch (_) { return null; }
    })();
    if (savedRaw) {
      try {
        const d = JSON.parse(savedRaw);
        if (!d || typeof d !== 'object') throw new Error('Invalid root');
        const sigChanged = Boolean(d.recall_sig && d.recall_sig !== this.recallSig);

        // Merge fresh base cards with saved user/edited cards (app-6!)
        const savedList = Array.isArray(d.user_cards)
          ? d.user_cards
          : (Array.isArray(d.cards) ? d.cards.filter((c) => c && (!c.locked || c.user_edited)) : []);
        const merged = this.baseCards.map((c) => ({ ...c }));
        const idxById = new Map(merged.map((c, i) => [c.id, i]));
        for (const rawC of savedList) {
          const cleanC = validateUserCardObject(rawC, false);
          if (!cleanC) continue;
          if (recallModel) {
            // Recompute feat_vec always (not stored in localStorage) and embedding when recall model changed!
            const keepOldEmb = !sigChanged && Array.isArray(rawC.embedding) && rawC.embedding.length === 64 && rawC.embedding.every(Number.isFinite);
            if (keepOldEmb) {
              const vecs = await computeCardVectors(recallModel, cleanC);
              cleanC.feat_vec = vecs.feat_vec;
              cleanC.embedding = Float32Array.from(rawC.embedding);
            } else {
              const vecs = await computeCardVectors(recallModel, cleanC);
              cleanC.feat_vec = vecs.feat_vec;
              cleanC.embedding = vecs.embedding;
            }
          }
          const existingIdx = idxById.get(cleanC.id);
          if (existingIdx !== undefined) {
            if (!merged[existingIdx].locked_axiom) merged[existingIdx] = cleanC;
          } else {
            idxById.set(cleanC.id, merged.length);
            merged.push(cleanC);
          }
        }

        this.version = Number.isFinite(Number(d.version)) ? Math.max(1, Math.floor(Number(d.version))) : 1;
        this.rev = Number.isFinite(Number(d.rev)) ? Math.max(0, Math.floor(Number(d.rev))) : 0;
        this.resetEpoch = Number.isFinite(Number(d.reset_epoch)) ? Math.max(0, Number(d.reset_epoch)) : 0;
        this.cards = merged;
        this.aliases = Array.isArray(d.aliases) ? d.aliases.filter((a) => a && typeof a.alias === 'string' && typeof a.target === 'string') : [];
        const pf = d.user_profile && typeof d.user_profile === 'object' ? d.user_profile : {};
        this.user_profile = {
          name: typeof pf.name === 'string' ? pf.name : null,
          origin: typeof pf.origin === 'string' ? pf.origin : null,
          role: typeof pf.role === 'string' ? pf.role : null,
          interest: typeof pf.interest === 'string' ? pf.interest : null,
        };
        this.style_pref = VALID_STYLES.has(d.style_pref) ? d.style_pref : 'balanced';
        this.history = Array.isArray(d.history) ? d.history.filter((h) => h && typeof h === 'object').slice(-30) : [];
        this.graph = validateGraphObject(d.graph, false);
        this.formulas = Array.isArray(d.formulas) ? d.formulas.map((f) => validateFormulaObject(f, false)).filter(Boolean) : [];
        this.mathAdapter = new MathHeadAdapter(d.math_adapter || null, { strict: false });
        // Reset LoRA if underlying recall embedding space changed (app-6!)
        this.lora = sigChanged ? new RecallLoraAdapter() : new RecallLoraAdapter(d.lora || null, { strict: false });
        this.dgm = new DgmEvolutionArchive(d.dgm || null, { strict: false });
        this.snapshots = [this._snap(this.version)];
        return this.getStatus();
      } catch (_) {
        // Backup corrupt localStorage state and start clean (app-1, rsi-7!)
        try { localStorage.setItem(LS_CORRUPT_KEY, savedRaw.slice(0, 64000)); } catch (_e) {}
      }
    }

    this.version = 1;
    this.rev = 0;
    this.cards = this.baseCards.map((c) => ({ ...c }));
    this.aliases = [];
    this.user_profile = { name: null, origin: null, role: null, interest: null };
    this.style_pref = 'balanced';
    this.graph = createEmptyGraph();
    this.formulas = [];
    this.mathAdapter = new MathHeadAdapter();
    this.lora = new RecallLoraAdapter();
    this.dgm = new DgmEvolutionArchive();
    this.history = [{
      version: 1,
      kind: 'init',
      summary: `Stan początkowy (v1) — ${this.cards.length} kart bazowych · Tryb Serverless WASM`,
      ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
    }];
    this.snapshots = [this._snap(1)];
    this._saveLocal();
    return this.getStatus();
  }

  loadExtrasFromLocal() {
    try {
      const raw = localStorage.getItem(LS_KEY + '_extras');
      if (!raw) return;
      const d = JSON.parse(raw);
      if (d.graph) this.graph = validateGraphObject(d.graph, false);
      if (Array.isArray(d.formulas)) this.formulas = d.formulas.map((f) => validateFormulaObject(f, false)).filter(Boolean);
      if (d.math_adapter) this.mathAdapter = new MathHeadAdapter(d.math_adapter, { strict: false });
      if (d.lora) this.lora = new RecallLoraAdapter(d.lora, { strict: false });
      if (d.dgm) this.dgm = new DgmEvolutionArchive(d.dgm, { strict: false });
    } catch (_) {}
  }

  saveExtrasToLocal() {
    try {
      localStorage.setItem(LS_KEY + '_extras', JSON.stringify({
        graph: this.graph,
        formulas: this.formulas,
        math_adapter: this.mathAdapter.toJSON(),
        lora: this.lora.toJSON(),
        dgm: this.dgm.toJSON(),
      }));
      this.lastSaveError = null;
      return { ok: true };
    } catch (err) {
      this.lastSaveError = String(err?.message || err);
      return { ok: false, error: this.lastSaveError };
    }
  }

  syncFromServerStatus(st, recallModel = null) {
    if (!st || this.mode !== 'server') return;
    if (Number.isFinite(Number(st.version))) this.version = Number(st.version);
    if (Array.isArray(st.aliases)) this.aliases = st.aliases.slice();
    if (st.user_profile && typeof st.user_profile === 'object') this.user_profile = { ...st.user_profile };
    if (VALID_STYLES.has(st.style_pref)) this.style_pref = st.style_pref;
    if (Array.isArray(st.history)) this.history = st.history.slice();
    if (st.metrics && typeof st.metrics === 'object') this.metrics = st.metrics;
    if (recallModel && Array.isArray(recallModel.cards) && recallModel.cards.length) {
      this.cards = recallModel.cards;
    }
  }

  _snap(ver, opts = null) {
    return {
      version: ver,
      restoreDgmOnUndo: Boolean(opts?.restoreDgmOnUndo),
      cards: this.cards.map((c) => ({
        ...c,
        anchors: Array.isArray(c.anchors) ? c.anchors.slice() : [],
        embedding: c.embedding ? Array.from(c.embedding) : null,
        feat_vec: c.feat_vec ? Array.from(c.feat_vec) : null,
      })),
      aliases: JSON.parse(JSON.stringify(this.aliases)),
      user_profile: JSON.parse(JSON.stringify(this.user_profile)),
      style_pref: this.style_pref,
      graph: JSON.parse(JSON.stringify(this.graph)),
      formulas: JSON.parse(JSON.stringify(this.formulas)),
      math_adapter: this.mathAdapter.toJSON(),
      lora: this.lora.toJSON(),
      dgm: this.dgm.toJSON(),
    };
  }

  _pushSnap(ver, opts = null) {
    this.snapshots.push(this._snap(ver, opts));
    if (this.snapshots.length > 20) this.snapshots = [this.snapshots[0], ...this.snapshots.slice(-19)];
  }

  _mergeFromNewerStored(stored) {
    if (!stored || typeof stored !== 'object') return;
    // Merge user cards by id (keep newer revision or add missing!)
    const incomingCards = Array.isArray(stored.user_cards) ? stored.user_cards : [];
    const idxById = new Map(this.cards.map((c, i) => [c.id, i]));
    for (const ic of incomingCards) {
      const clean = validateUserCardObject(ic, false);
      if (!clean) continue;
      if (Array.isArray(ic.embedding) && ic.embedding.length === 64) clean.embedding = Float32Array.from(ic.embedding);
      const exIdx = idxById.get(clean.id);
      if (exIdx === undefined) {
        idxById.set(clean.id, this.cards.length);
        this.cards.push(clean);
      } else if (!this.cards[exIdx].locked_axiom && clean.revision > (this.cards[exIdx].revision || 1)) {
        this.cards[exIdx] = clean;
      }
    }
    // Merge aliases
    if (Array.isArray(stored.aliases)) {
      const seenA = new Set(this.aliases.map((a) => foldPl(a.alias)));
      for (const a of stored.aliases) {
        if (a && typeof a.alias === 'string' && !seenA.has(foldPl(a.alias))) {
          this.aliases.push(a);
          seenA.add(foldPl(a.alias));
        }
      }
    }
    // Merge graph triples
    if (stored.graph && Array.isArray(stored.graph.triples)) {
      const up = upsertTriples(this.graph, stored.graph.triples);
      this.graph = up.graph;
    }
    // Merge formulas
    if (Array.isArray(stored.formulas)) {
      const seenF = new Set(this.formulas.map((f) => f.id));
      for (const f of stored.formulas) {
        const cleanF = validateFormulaObject(f, false);
        if (cleanF && !seenF.has(cleanF.id)) {
          this.formulas.push(cleanF);
          seenF.add(cleanF.id);
        }
      }
    }
  }

  _saveLocal() {
    if (this.mode !== 'serverless') {
      return this.saveExtrasToLocal();
    }
    try {
      // Multi-tab merge guard (app-5, app-n4): respect newer reset_epoch & merge higher rev!
      const existingRaw = localStorage.getItem(LS_KEY);
      if (existingRaw) {
        try {
          const existing = JSON.parse(existingRaw);
          if (existing) {
            const exEpoch = Number(existing.reset_epoch || 0);
            if (exEpoch > this.resetEpoch) {
              // Another tab performed a full reset — never resurrect deleted memory!
              this.resetEpoch = exEpoch;
              return { ok: false, error: 'Inna karta przeglądarki wykonała reset — odśwież stronę.' };
            }
            if (Number(existing.rev || 0) > this.rev) {
              this._mergeFromNewerStored(existing);
              this.rev = Number(existing.rev || 0);
            }
          }
        } catch (_) {}
      }
      this.rev += 1;
      // Store ONLY user/edited cards & omit feat_vec to keep localStorage tiny (app-5, app-6)!
      const userCardsPayload = this.cards
        .filter((c) => !c.locked || c.user_edited)
        .map((c) => ({
          id: c.id,
          title: c.title,
          reply: c.reply,
          anchors: c.anchors || [],
          revision: c.revision || 1,
          created_from: c.created_from || 'user',
          embedding: c.embedding ? Array.from(c.embedding, (x) => Number(Number(x).toFixed(5))) : null,
        }));
      localStorage.setItem(LS_KEY, JSON.stringify({
        schema: 'iskra-local-v3',
        rev: this.rev,
        reset_epoch: this.resetEpoch,
        recall_sig: this.recallSig,
        version: this.version,
        user_cards: userCardsPayload,
        aliases: this.aliases,
        user_profile: this.user_profile,
        style_pref: this.style_pref,
        history: this.history.slice(-30),
        graph: this.graph,
        formulas: this.formulas,
        math_adapter: this.mathAdapter.toJSON(),
        lora: this.lora.toJSON(),
        dgm: this.dgm.toJSON(),
      }));
      this.lastSaveError = null;
      return { ok: true };
    } catch (err) {
      this.lastSaveError = String(err?.message || err);
      return { ok: false, error: this.lastSaveError };
    }
  }

  getStatus() {
    const activeGen = this.dgm.getActive();
    const userCards = this.cards
      .filter((c) => !c.locked || c.user_edited)
      .map((c) => ({
        id: c.id,
        title: c.title,
        reply: c.reply,
        anchors: c.anchors || [],
        revision: c.revision || 1,
        created_from: c.created_from || 'user',
        edited_base: Boolean(String(c.id || '').startsWith('K_') && !String(c.id || '').startsWith('K_USER_')),
      }));
    return {
      ok: true,
      mode: this.mode,
      version: this.version,
      can_undo: this.snapshots.length > 1,
      cards_count: this.cards.length,
      user_cards: userCards,
      aliases: this.aliases.slice(),
      user_profile: { ...this.user_profile },
      style_pref: this.style_pref,
      metrics: this.mode === 'serverless'
        ? (activeGen?.measured && activeGen?.metrics
          ? { thought_acc: activeGen.metrics.val / 100, safety_acc: activeGen.metrics.safety / 100, false_learn_rate: activeGen.metrics.fp / 100, measured: true }
          : (this.dgm.lastReport?.baseMetrics
            ? { thought_acc: this.dgm.lastReport.baseMetrics.val / 100, safety_acc: this.dgm.lastReport.baseMetrics.safety / 100, false_learn_rate: this.dgm.lastReport.baseMetrics.fp / 100, measured: true }
            : { thought_acc: undefined, safety_acc: undefined, false_learn_rate: undefined, measured: false }))
        : this.metrics,
      history: this.history.slice(-20).reverse(),
      benchmark: this.benchmark,
      graph: this.graph,
      formulas: this.formulas.slice(),
      math_adapter: {
        updates: this.mathAdapter.updates,
        errorsCaught: this.mathAdapter.errorsCaught,
        errorsFixed: this.mathAdapter.errorsFixed,
        recentLog: this.mathAdapter.recentLog.slice(),
      },
      lora: { scale: this.lora.scale, updates: this.lora.updates },
      dgm: this.dgm.toJSON(),
      save_error: this.lastSaveError,
    };
  }

  async _axiomProbePasses(cardsCandidate, recallModel, recallOpts = null) {
    // Ensure every protected axiom query still resolves to a locked_axiom card!
    const oldCards = recallModel.cards;
    recallModel.updateIndex({ cards: cardsCandidate });
    try {
      for (const q of AXIOM_PROBE_QUERIES) {
        const r = await recallModel.retrieve(q, [], recallOpts);
        if (!r.hit || !r.card?.locked_axiom) {
          return { ok: false, query: q, got: r.card?.title || 'MISS' };
        }
      }
      return { ok: true };
    } finally {
      recallModel.updateIndex({ cards: oldCards });
    }
  }

  async applyServerlessLearnOp(op, recallModel, opts = null) {
    let truncated = false;
    if (!op) return { ok: false, accepted: false, reason: 'Brak operacji.' };
    const skipSnap = Boolean(opts?.skipSnap);
    const skipSave = Boolean(opts?.skipSave);
    const skipLora = Boolean(opts?.skipLora);

    if (op.type === 'upsert_card') {
      const c = op.card || {};
      if (!c.id || !c.reply || !hasMeaningfulCardReply(c.reply)) {
        return { ok: false, accepted: false, reason: 'Pusta lub niekompletna karta wiedzy.' };
      }
      if (detectInjection(c.title) || detectInjection(c.reply) || (c.anchors || []).some((a) => detectInjection(a))) {
        return { ok: false, accepted: false, reason: 'Zablokowano próbę zatrucia pamięci (prompt injection / XSS).' };
      }
      const rawReply = String(c.reply).trim();
      truncated = rawReply.length > MAX_CARD_REPLY_LEN;
      const clampedReply = truncated ? rawReply.slice(0, MAX_CARD_REPLY_LEN) : rawReply;
      const idx = this.cards.findIndex((x) => x.id === c.id);
      if (idx >= 0 && this.cards[idx].locked_axiom) {
        return { ok: false, accepted: false, reason: 'Chroniony aksjomat rdzenia nie podlega nadpisaniu.' };
      }
      // Append distinct attributes on existing same-subject card during spontaneous_teach/confirmed_tier2 (lang241-4)!
      let finalReply = clampedReply;
      let mergedAnchors = (c.anchors || (idx >= 0 ? this.cards[idx].anchors : []) || []).slice(0, 12);
      if (idx >= 0 && (op.reason === 'spontaneous_teach' || op.reason === 'confirmed_tier2')) {
        const oldR = String(this.cards[idx].reply || '').trim();
        const oldF = foldPl(oldR);
        const newF = foldPl(clampedReply);
        const sameSingleVal = (
          (/\bma\s+\d+\s+lat\b/.test(oldF) && /\bma\s+\d+\s+lat\b/.test(newF))
          || (/\bmieszka\s+w\b/.test(oldF) && /\bmieszka\s+w\b/.test(newF))
          || (/\bpracuje\s+w\b/.test(oldF) && /\bpracuje\s+w\b/.test(newF))
          || (/\bpracuje\s+jako\b/.test(oldF) && /\bpracuje\s+jako\b/.test(newF))
          || (/\bkosztuje\s+\d/.test(oldF) && /\bkosztuje\s+\d/.test(newF))
          || (/\bwynosi\s+\d/.test(oldF) && /\bwynosi\s+\d/.test(newF))
        );
        if (oldR && newF && !oldF.includes(newF) && !sameSingleVal) {
          const merged = `${oldR.replace(/[.!?]+$/, '')}. Dodatkowo: ${clampedReply}`;
          finalReply = merged.length > MAX_CARD_REPLY_LEN ? merged.slice(0, MAX_CARD_REPLY_LEN) : merged;
          // Union old and new anchors (deduplicated by foldPl, capped at 12) so earlier question anchors survive!
          const seenA = new Set();
          const unionA = [];
          for (const a of [...(this.cards[idx].anchors || []), ...(c.anchors || [])]) {
            const fa = foldPl(a);
            if (!fa || seenA.has(fa)) continue;
            seenA.add(fa);
            unionA.push(a);
            if (unionA.length >= 12) break;
          }
          mergedAnchors = unionA;
        }
      }
      const updated = idx >= 0
        ? {
          ...this.cards[idx],
          title: c.title || this.cards[idx].title,
          reply: finalReply,
          anchors: mergedAnchors,
          locked: false,
          user_edited: true,
          revision: Number(this.cards[idx].revision || 1) + 1,
          prev_reply: this.cards[idx].reply || '',
        }
        : {
          id: c.id,
          title: c.title || c.id,
          citation: c.id,
          locked: false,
          locked_axiom: false,
          user_edited: true,
          revision: 1,
          anchors: (c.anchors || [c.title]).slice(0, 12),
          reply: finalReply,
          created_from: c.created_from || 'implicit',
        };
      if (!cardChecksOutAgainstAxioms(updated, this.cards)) {
        return { ok: false, accepted: false, reason: 'Ta karta naruszałaby chroniony aksjomat rdzenia (np. tożsamość Iskry).' };
      }
      const vecs = await computeCardVectors(recallModel, updated);
      updated.feat_vec = vecs.feat_vec;
      updated.embedding = vecs.embedding;

      const candCards = this.cards.slice();
      if (idx >= 0) candCards[idx] = updated;
      else candCards.push(updated);

      const axCheck = await this._axiomProbePasses(candCards, recallModel);
      if (!axCheck.ok) {
        return { ok: false, accepted: false, reason: `Odrzucono: karta przesłania chroniony aksjomat na pytaniu „${axCheck.query}”.` };
      }

      this.cards = candCards;
      if (!skipLora) {
        const anchorText = (updated.anchors && updated.anchors[0]) || updated.title;
        const qEmb = await recallModel.encode(extractRetrieverFeatures(anchorText));
        const baseOnly = this.cards.filter((x) => x.locked && !x.user_edited);
        this.lora.guardedTrainPair(qEmb, updated.embedding, baseOnly, 0.035);
      }

      this.version += 1;
      const label = idx >= 0 ? 'Zaktualizowano kartę' : 'Nowa karta';
      this.history.push({
        version: this.version,
        kind: 'learn_card',
        summary: `${label}: „${updated.title}” (${op.reason || 'auto'})`,
        ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
      });
      if (!skipSnap) this._pushSnap(this.version);
      recallModel.updateIndex({ cards: this.cards });
      const saved = skipSave ? { ok: true } : this._saveLocal();
      return { ok: true, accepted: true, version: this.version, truncated, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
    }

    if (op.type === 'add_alias') {
      const a = String(op.alias || '').trim();
      const t = String(op.target || '').trim();
      if (!a || !t || detectInjection(a) || detectInjection(t)) {
        return { ok: false, accepted: false, reason: 'Filtr bezpieczeństwa odrzucił nieprawidłowy alias.' };
      }
      this.aliases = this.aliases.filter((x) => foldPl(x.alias) !== foldPl(a));
      this.aliases.push({ alias: a, target: t });
      this.version += 1;
      this.history.push({ version: this.version, kind: 'learn_alias', summary: `Alias: „${a}” → „${t}”`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
      if (!skipSnap) this._pushSnap(this.version);
      const saved = skipSave ? { ok: true } : this._saveLocal();
      return { ok: true, accepted: true, version: this.version, truncated, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
    }

    if (op.type === 'update_profile') {
      const f = op.fields || {};
      for (const k of ['name', 'origin', 'role', 'interest']) {
        if (f[k] && !detectInjection(f[k])) this.user_profile[k] = String(f[k]).trim().slice(0, 48);
      }
      this.version += 1;
      this.history.push({ version: this.version, kind: 'learn_profile', summary: 'Zaktualizowano profil użytkownika', ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
      if (!skipSnap) this._pushSnap(this.version);
      const saved = skipSave ? { ok: true } : this._saveLocal();
      return { ok: true, accepted: true, version: this.version, truncated, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
    }

    if (op.type === 'set_style') {
      const sp = VALID_STYLES.has(op.style_pref) ? op.style_pref : 'balanced';
      this.style_pref = sp;
      this.version += 1;
      this.history.push({ version: this.version, kind: 'learn_style', summary: `Styl odpowiedzi → ${sp}`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
      if (!skipSnap) this._pushSnap(this.version);
      const saved = skipSave ? { ok: true } : this._saveLocal();
      return { ok: true, accepted: true, version: this.version, truncated, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
    }

    return { ok: false, accepted: false, reason: 'Nieznany typ operacji.' };
  }

  commitGraphTriplesServerless(triples, summary = '') {
    const up = upsertTriples(this.graph, triples);
    this.graph = up.graph;
    if (!up.added.length && !up.conflicts.length) {
      return { ok: true, changed: false, version: this.version, added: [], conflicts: [], status: this.getStatus() };
    }
    this.version += 1;
    const label = summary || (up.conflicts.length
      ? `Graf (zmiana): ${up.conflicts[0].subject} → ${up.conflicts[0].newValue}`
      : `Graf: ${up.added[0].subject} → ${up.added[0].relation} → ${up.added[0].value}`);
    this.history.push({ version: this.version, kind: 'learn_graph', summary: label, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
    this._pushSnap(this.version);
    const saved = this._saveLocal();
    return { ok: true, changed: true, version: this.version, added: up.added, conflicts: up.conflicts, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
  }

  upsertFormulaServerless(rawFormula) {
    const fm = validateFormulaObject(rawFormula, false);
    if (!fm) return { ok: false, accepted: false, reason: 'Filtr odrzucił nieprawidłowy wzór RSI.' };
    const existingIdx = this.formulas.findIndex((x) => x.id === fm.id);
    if (existingIdx >= 0) this.formulas[existingIdx] = fm;
    else this.formulas.push(fm);
    this.version += 1;
    this.history.push({
      version: this.version,
      kind: 'learn_formula',
      summary: `${existingIdx >= 0 ? 'Zaktualizowano' : 'Nowy'} wzór RSI: ${fm.label}`,
      ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
    });
    this._pushSnap(this.version);
    const saved = this._saveLocal();
    return { ok: true, accepted: true, version: this.version, formula: fm, updated: existingIdx >= 0, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
  }

  deleteFormulaServerless(formulaId) {
    const target = this.formulas.find((x) => x.id === formulaId);
    if (!target) return { ok: false, reason: 'Nie znaleziono wzoru.' };
    this.formulas = this.formulas.filter((x) => x.id !== formulaId);
    this.version += 1;
    this.history.push({
      version: this.version,
      kind: 'delete_formula',
      summary: `Usunięto wzór RSI: ${target.label}`,
      ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
    });
    this._pushSnap(this.version);
    const saved = this._saveLocal();
    return { ok: true, version: this.version, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
  }

  async commitMathAdapterUpdate(mathNet, a, op, b, exactValue) {
    const res = await this.mathAdapter.guardedLearnFromVerifier(mathNet, a, op, b, exactValue);
    if (res.updated) {
      this.version += 1;
      this.history.push({
        version: this.version,
        kind: 'math_rsi',
        summary: `MathNet Auto-RSI (${a} ${op} ${b}: ${res.before.value} → ${res.after.value}, sonda ${res.probeAfter}/${res.probeTotal})`,
        ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
      });
      this._pushSnap(this.version);
    }
    const saved = this._saveLocal();
    return { ...res, version: this.version, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
  }

  rollbackServerless(recallModel) {
    if (this.snapshots.length <= 1) return { ok: false, reason: 'Jesteś już na v1.' };
    const popped = this.snapshots.pop();
    const prev = this.snapshots[this.snapshots.length - 1];
    this.version = prev.version;
    this.cards = prev.cards.map((c) => ({
      ...c,
      anchors: Array.isArray(c.anchors) ? c.anchors.slice() : [],
      embedding: c.embedding ? Float32Array.from(c.embedding) : null,
      feat_vec: c.feat_vec ? Float32Array.from(c.feat_vec) : null,
    }));
    this.aliases = JSON.parse(JSON.stringify(prev.aliases));
    this.user_profile = { ...prev.user_profile };
    this.style_pref = prev.style_pref;
    this.graph = validateGraphObject(prev.graph, false);
    this.formulas = Array.isArray(prev.formulas) ? prev.formulas.map((f) => validateFormulaObject(f, false)).filter(Boolean) : [];
    if (prev.math_adapter) this.mathAdapter = new MathHeadAdapter(prev.math_adapter, { strict: false });
    else this.mathAdapter = new MathHeadAdapter();
    if (prev.lora) this.lora = new RecallLoraAdapter(prev.lora, { strict: false });
    // Keep undo feedback logs/traces across ordinary rollbacks AND preserve newer DGM gens
    // unless we are explicitly undoing an import / manual generation change (rsi-n0, app-n3, rsi-n3)!
    const keptLogs = this.dgm.feedbackLogs.slice();
    const keptTraces = this.dgm.feedbackTraces.slice();
    if (popped?.restoreDgmOnUndo && prev.dgm) {
      this.dgm = new DgmEvolutionArchive(prev.dgm, { strict: false });
    }
    this.dgm.feedbackLogs = keptLogs;
    this.dgm.feedbackTraces = keptTraces;
    recallModel.updateIndex({ cards: this.cards });
    const saved = this._saveLocal();
    return { ok: true, version: this.version, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
  }

  pruneGraphForCard(card) {
    if (!card) return 0;
    const cardId = card.id;
    const replyForTriples = String(card.reply || '').replace(/\bDodatkowo:\s*/gi, `${card.title} `);
    const extracted = extractTriplesFromText(replyForTriples, card.title, { allowGenericOpis: true });
    const prevTriples = this.graph?.triples || [];
    const removedSet = [];
    const keptTriples = prevTriples.filter((t) => {
      const byId = Boolean(cardId && t.cardId && t.cardId === cardId);
      const byMatch = extracted.some((e) => subjectMatches(t.subject, e.subject) && t.relation === e.relation && foldPl(t.value) === foldPl(e.value));
      if (byId || byMatch) { removedSet.push(t); return false; }
      return true;
    });
    const keptConflicts = (this.graph?.conflicts || []).filter((cf) => (
      !removedSet.some((rt) => subjectMatches(rt.subject, cf.subject) && rt.relation === cf.relation)
      && !subjectMatches(cf.subject || '', card.title || '')
    ));
    this.graph = { triples: keptTriples, conflicts: keptConflicts };
    return removedSet.length;
  }

  deleteCardServerless(cardId, recallModel) {
    const c = this.cards.find((x) => x.id === cardId);
    if (!c || c.locked_axiom || (c.locked && !c.user_edited)) return { ok: false, reason: 'Nie można usunąć karty bazowej.' };
    this.cards = this.cards.filter((x) => x.id !== cardId);
    // Cascade-clean graph triples & conflicts belonging to the deleted card (app-m1)!
    const removedCount = this.pruneGraphForCard(c);
    this.version += 1;
    this.history.push({ version: this.version, kind: 'delete', summary: `Usunięto kartę: ${c.title}${removedCount ? ` (i ${removedCount} relacji grafu)` : ''}`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
    this._pushSnap(this.version);
    if (recallModel && typeof recallModel.updateIndex === 'function') recallModel.updateIndex({ cards: this.cards });
    this._saveLocal();
    return { ok: true, version: this.version, removedTriples: removedCount, status: this.getStatus() };
  }

  deleteTripleServerless(index) {
    const triples = this.graph?.triples || [];
    if (!Number.isInteger(index) || index < 0 || index >= triples.length) return { ok: false, reason: 'Nieprawidłowy indeks trójki.' };
    const [removed] = triples.splice(index, 1);
    const conflicts = (this.graph?.conflicts || []).filter((cf) => !(subjectMatches(cf.subject, removed.subject) && cf.relation === removed.relation));
    this.graph = { triples, conflicts };
    this.version += 1;
    this.history.push({ version: this.version, kind: 'delete_triple', summary: `Usunięto relację grafu: ${removed.subject} → ${removed.relation}`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
    this._pushSnap(this.version);
    this._saveLocal();
    return { ok: true, version: this.version, removed, status: this.getStatus() };
  }

  commitGraphRemovalsServerless(removals) {
    const res = removeTriples(this.graph, removals);
    if (!res.removed.length) return { ok: true, changed: false, removed: [], status: this.getStatus() };
    this.graph = res.graph;
    this.version += 1;
    this.history.push({ version: this.version, kind: 'remove_graph', summary: `Usunięto z grafu: ${res.removed[0].subject} → ${res.removed[0].value}`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
    this._pushSnap(this.version);
    const saved = this._saveLocal();
    return { ok: true, changed: true, version: this.version, removed: res.removed, save_ok: saved.ok, save_error: saved.error || null, status: this.getStatus() };
  }

  deleteAliasServerless(aliasWord) {
    const af = foldPl(aliasWord);
    const before = this.aliases.length;
    this.aliases = this.aliases.filter((x) => foldPl(x.alias) !== af);
    if (this.aliases.length === before) return { ok: false, reason: 'Nie znaleziono aliasu.' };
    this.version += 1;
    this.history.push({ version: this.version, kind: 'delete_alias', summary: `Usunięto alias: ${aliasWord}`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
    this._pushSnap(this.version);
    this._saveLocal();
    return { ok: true, version: this.version, status: this.getStatus() };
  }

  async importNotesText(rawText, recallModel) {
    // Split paragraphs & long sentences cleanly, allowing up to 1200 chars per sentence and reporting truncation (app-n0, app-n6)!
    const MAX_SENTENCE_LEN = 1200;
    const rawParts = String(rawText || '')
      .split(/\n{2,}|(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ])/)
      .map((s) => s.trim())
      .filter(Boolean);
    const chunks = [];
    let skipped = 0;
    let truncated = 0;
    for (const p of rawParts) {
      if (p.length < 12) { skipped++; continue; }
      if (p.length <= MAX_SENTENCE_LEN) {
        chunks.push(p);
      } else {
        const sub = p.split(/(?<=[.!?])\s+/).map((x) => x.trim()).filter((x) => x.length >= 12);
        for (const s of sub) {
          if (s.length <= MAX_SENTENCE_LEN) chunks.push(s);
          else { chunks.push(`${s.slice(0, MAX_SENTENCE_LEN - 3)}…`); truncated++; }
        }
      }
    }
    const MAX_IMPORT = 200;
    if (chunks.length > MAX_IMPORT) {
      skipped += (chunks.length - MAX_IMPORT);
      chunks.length = MAX_IMPORT;
    }

    let added = 0;
    let merged = 0;
    let blocked = 0;
    for (const ch of chunks) {
      if (detectInjection(ch)) { blocked++; continue; }
      const meta = extractFactAnchorsAndTitle(ch, null, false);
      const triples = extractTriplesFromText(ch, meta.subject, { allowGenericOpis: false });
      const up = upsertTriples(this.graph, triples);
      this.graph = up.graph;

      // Append to existing non-axiom user card with same subject instead of overwriting (app-7)!
      const existing = this.cards.find((c) => (!c.locked || c.user_edited) && !c.locked_axiom && subjectMatches(c.title || '', meta.subject));
      if (existing) {
        if (foldPl(existing.reply || '').includes(foldPl(meta.reply || ''))) { skipped++; continue; }
        const mergedReply = `${String(existing.reply || '').replace(/[.!?]+$/, '')}. ${meta.reply}`;
        const op = { type: 'upsert_card', reason: 'import_notes_merge', card: { ...existing, reply: mergedReply } };
        if (this.mode === 'serverless') {
          const r = await this.applyServerlessLearnOp(op, recallModel, { skipSnap: true, skipSave: true });
          if (r.accepted) merged++;
          else blocked++;
        } else {
          const r = await fetch('./api/rsi/implicit-learn', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ learn_op: op }) }).then((x) => x.json());
          if (r.accepted) merged++;
          else blocked++;
        }
        continue;
      }

      const cid = `K_USER_NOTE_${foldPl(meta.subject).replace(/[^a-z0-9]+/g, '_').slice(0, 18).toUpperCase()}_${simpleHashStr(ch).slice(0, 6).toUpperCase()}`;
      const op = { type: 'upsert_card', reason: 'import_notes', card: { id: cid, ...meta, created_from: 'import_notes' } };
      if (this.mode === 'serverless') {
        const res = await this.applyServerlessLearnOp(op, recallModel, { skipSnap: true, skipSave: true });
        if (res.accepted) added++;
        else blocked++;
      } else {
        const r = await fetch('./api/rsi/implicit-learn', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ learn_op: op }),
        }).then((x) => x.json());
        if (r.accepted) added++;
        else blocked++;
      }
    }
    if (this.mode === 'serverless' && (added > 0 || merged > 0)) {
      this._pushSnap(this.version);
    }
    const saved = this._saveLocal();
    return { added, merged, skipped, blocked, truncated, save_ok: saved.ok, save_error: saved.error || null };
  }

  exportBrainJson() {
    return JSON.stringify({
      schema: 'iskra-brain-v2',
      exportedAt: new Date().toISOString(),
      version: this.version,
      user_cards: this.cards.filter((c) => !c.locked || c.user_edited).map((c) => ({
        id: c.id, title: c.title, reply: c.reply, anchors: c.anchors, revision: c.revision || 1, created_from: c.created_from || 'user',
      })),
      aliases: this.aliases,
      user_profile: this.user_profile,
      style_pref: this.style_pref,
      graph: this.graph,
      formulas: this.formulas,
      math_adapter: this.mathAdapter.toJSON(),
      lora: this.lora.toJSON(),
      dgm: this.dgm.toJSON(),
    }, null, 2);
  }

  // Strictly atomic import (app-1, rsi-0, rsi-7): validates EVERYTHING before mutating any field!
  async importBrainJson(jsonText, recallModel) {
    const data = JSON.parse(jsonText);
    if (!data || typeof data !== 'object' || data.schema !== 'iskra-brain-v2') {
      throw new Error('Nieobsługiwany format pliku mózgu.');
    }

    // Merge-safe, strictly atomic import (app-n2, rsi-n6): preserves existing user cards/profile/aliases/graph!
    const nextGraph = data.graph !== undefined
      ? upsertTriples(this.graph, validateGraphObject(data.graph, true).triples).graph
      : this.graph;
    if (data.lora !== undefined) {
      const lc = validateLoraData(data.lora);
      if (!lc.ok) throw new Error(lc.reason);
    }
    const nextLora = data.lora !== undefined ? new RecallLoraAdapter(data.lora, { strict: true }) : this.lora;
    const nextDgm = data.dgm !== undefined ? new DgmEvolutionArchive(data.dgm, { strict: true }) : this.dgm;
    let nextFormulas = this.formulas.slice();
    if (data.formulas !== undefined) {
      if (!Array.isArray(data.formulas)) throw new Error('Pole formulas musi być tablicą.');
      const byId = new Map(nextFormulas.map((f) => [f.id, f]));
      for (const rf of data.formulas) {
        const cleanF = validateFormulaObject(rf, true);
        if (cleanF) byId.set(cleanF.id, cleanF);
      }
      nextFormulas = Array.from(byId.values());
    }
    let nextMathAdapter = this.mathAdapter;
    if (data.math_adapter !== undefined) {
      validateMathAdapterData(data.math_adapter, true);
      nextMathAdapter = new MathHeadAdapter(data.math_adapter, { strict: true });
    }

    const nextAliases = this.aliases.slice();
    const seenAliases = new Set(nextAliases.map((a) => foldPl(a.alias)));
    if (data.aliases !== undefined) {
      if (!Array.isArray(data.aliases)) throw new Error('Pole aliases musi być tablicą.');
      for (const a of data.aliases) {
        if (!a || typeof a !== 'object' || typeof a.alias !== 'string' || typeof a.target !== 'string') {
          throw new Error('Uszkodzony wpis aliasu w pliku mózgu.');
        }
        if (!detectInjection(a.alias) && !detectInjection(a.target)) {
          const cleanA = { alias: a.alias.trim().slice(0, 48), target: a.target.trim().slice(0, 80) };
          const af = foldPl(cleanA.alias);
          if (seenAliases.has(af)) {
            const i = nextAliases.findIndex((x) => foldPl(x.alias) === af);
            if (i >= 0) nextAliases[i] = cleanA;
          } else {
            nextAliases.push(cleanA);
            seenAliases.add(af);
          }
        }
      }
    }

    const nextProfile = { ...this.user_profile };
    if (data.user_profile !== undefined) {
      if (!data.user_profile || typeof data.user_profile !== 'object' || Array.isArray(data.user_profile)) {
        throw new Error('Nieprawidłowy obiekt user_profile.');
      }
      for (const k of ['name', 'origin', 'role', 'interest']) {
        const v = data.user_profile[k];
        if (typeof v === 'string' && v.trim() && !detectInjection(v)) nextProfile[k] = v.trim().slice(0, 64);
      }
    }

    const nextStyle = VALID_STYLES.has(data.style_pref) ? data.style_pref : this.style_pref;

    const rawCards = data.user_cards !== undefined ? data.user_cards : [];
    if (!Array.isArray(rawCards)) throw new Error('Pole user_cards musi być tablicą.');
    const cleanCards = [];
    for (const rc of rawCards) {
      const cc = validateUserCardObject(rc, true);
      if (detectInjection(cc.title) || detectInjection(cc.reply) || cc.anchors.some((a) => detectInjection(a))) continue;
      cleanCards.push(cc);
    }

    if (this.mode === 'serverless') {
      // First verify imported LoRA & genome do not break protected axioms on existing cards!
      const activeG = nextDgm.getActive()?.genome;
      const recallOpts = recallModel && typeof recallModel.encode === 'function' ? {
        lora: nextLora,
        loraScale: activeG?.lora_scale ?? nextLora.scale,
        threshold: activeG?.ret_threshold ?? recallModel.threshold,
        minMargin: activeG?.ret_min_margin ?? recallModel.minMargin,
        hybridAlpha: activeG?.hybrid_alpha ?? 0.5,
      } : null;
      if (recallModel && typeof recallModel.retrieve === 'function' && this.cards.some((c) => c.locked_axiom)) {
        const baseAx = await this._axiomProbePasses(this.cards, recallModel, recallOpts);
        if (!baseAx.ok) {
          throw new Error(`Importowana LoRA/genom narusza chroniony aksjomat na pytaniu „${baseAx.query}”.`);
        }
      }

      // Start from existing cards (merge by id instead of wiping user cards — app-n2!)
      const nextCards = this.cards.map((c) => ({ ...c }));
      const idxMap = new Map(nextCards.map((c, i) => [c.id, i]));
      let skippedAxiom = 0;
      let importedCards = 0;
      for (const cc of cleanCards) {
        if (!cardChecksOutAgainstAxioms(cc, nextCards)) { skippedAxiom++; continue; }
        if (recallModel && typeof recallModel.encode === 'function') {
          const vecs = await computeCardVectors(recallModel, cc);
          cc.feat_vec = vecs.feat_vec;
          cc.embedding = vecs.embedding;
        }
        const candList = nextCards.slice();
        const exIdx = idxMap.get(cc.id);
        if (exIdx !== undefined) {
          if (candList[exIdx].locked_axiom) { skippedAxiom++; continue; }
          candList[exIdx] = cc;
        } else {
          candList.push(cc);
        }
        if (recallModel && typeof recallModel.retrieve === 'function' && nextCards.some((c) => c.locked_axiom)) {
          const ax = await this._axiomProbePasses(candList, recallModel, recallOpts);
          if (!ax.ok) { skippedAxiom++; continue; }
        }
        if (exIdx !== undefined) {
          nextCards[exIdx] = cc;
        } else {
          idxMap.set(cc.id, nextCards.length);
          nextCards.push(cc);
        }
        importedCards++;
      }

      // Single atomic swap + 1 snapshot (restores pre-import DGM archive on undo!)
      this.cards = nextCards;
      this.graph = nextGraph;
      this.formulas = nextFormulas;
      this.mathAdapter = nextMathAdapter;
      this.lora = nextLora;
      this.dgm = nextDgm;
      this.aliases = nextAliases;
      this.user_profile = nextProfile;
      this.style_pref = nextStyle;
      this.version += 1;
      this.history.push({ version: this.version, kind: 'import_brain', summary: `Import mózgu (scalono ${importedCards} kart, ${nextAliases.length} aliasów)`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
      this._pushSnap(this.version, { restoreDgmOnUndo: true });
      if (recallModel && typeof recallModel.updateIndex === 'function') recallModel.updateIndex({ cards: this.cards });
      const saved = this._saveLocal();
      return { importedCards, skippedAxiom, aliases: this.aliases.length, triples: this.graph.triples.length, formulas: this.formulas.length, version: this.version, save_ok: saved.ok, save_error: saved.error || null };
    }

    // Server mode: send cards, aliases, profile, style through server API!
    let importedCards = 0;
    for (const cc of cleanCards) {
      const r = await fetch('./api/rsi/implicit-learn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ learn_op: { type: 'upsert_card', reason: 'import_brain', card: cc } }),
      }).then((x) => x.json());
      if (r.accepted) importedCards++;
    }
    for (const a of nextAliases) {
      await fetch('./api/rsi/implicit-learn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ learn_op: { type: 'add_alias', alias: a.alias, target: a.target } }),
      });
    }
    if (Object.values(nextProfile).some(Boolean)) {
      await fetch('./api/rsi/implicit-learn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ learn_op: { type: 'update_profile', fields: nextProfile } }),
      });
    }
    await fetch('./api/rsi/implicit-learn', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ learn_op: { type: 'set_style', style_pref: nextStyle } }),
    });
    this.graph = nextGraph;
    this.formulas = nextFormulas;
    this.mathAdapter = nextMathAdapter;
    this.lora = nextLora;
    this.dgm = nextDgm;
    this.saveExtrasToLocal();
    return { importedCards, aliases: nextAliases.length, triples: this.graph.triples.length, formulas: this.formulas.length, save_ok: true };
  }

  consolidateMemory(recallModel) {
    const res = runConsolidation(this.cards, this.graph, this.aliases);
    this.cards = res.cards;
    this.graph = res.graph;
    this.version += 1;
    this.history.push({ version: this.version, kind: 'consolidate', summary: `Sen / Konsolidacja (+${res.report.anchorsAdded} parafraz, scalono ${res.report.mergedDuplicates})`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
    this._pushSnap(this.version);
    recallModel.updateIndex({ cards: this.cards });
    this._saveLocal();
    return res.report;
  }
}
