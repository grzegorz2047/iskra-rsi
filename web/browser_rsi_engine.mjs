// Poziom 1 + tryb 100% serverless (GitHub Pages!) oraz automatyczna detekcja lokalnego server.py.
import { foldPl, detectInjection, hasMeaningfulContent, extractFactAnchorsAndTitle } from './text_utils.mjs';
import { extractRetrieverFeatures } from './retriever.mjs';
import { createEmptyGraph, extractTriplesFromText, upsertTriples } from './knowledge_graph.mjs';
import { RecallLoraAdapter, DgmEvolutionArchive, runConsolidation } from './lora_and_dgm.mjs?v=6';

const LS_KEY = 'iskra_rsi_state_v2';

function l2NormVec(v) {
  let sq = 0;
  for (let i = 0; i < v.length; i++) sq += v[i] * v[i];
  const n = Math.sqrt(sq);
  if (n < 1e-6) return v;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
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

export class HybridRsiStore {
  constructor() {
    this.mode = 'serverless'; // 'server' | 'serverless'
    this.version = 1;
    this.cards = [];
    this.aliases = [];
    this.user_profile = { name: null, origin: null, role: null, interest: null };
    this.style_pref = 'balanced';
    this.history = [];
    this.snapshots = [];
    this.graph = createEmptyGraph();
    this.lora = new RecallLoraAdapter();
    this.dgm = new DgmEvolutionArchive();
    this.benchmark = {};
    this.metrics = { thought_acc: 0.988, safety_acc: 1.0, false_learn_rate: 0.002 };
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

  async initServerless(baseIndexData, benchData) {
    this.benchmark = benchData?.methods || {};
    const savedRaw = (() => {
      try { return localStorage.getItem(LS_KEY); } catch (_) { return null; }
    })();
    if (savedRaw) {
      try {
        const d = JSON.parse(savedRaw);
        this.version = Number(d.version || 1);
        this.cards = Array.isArray(d.cards) && d.cards.length ? d.cards : (baseIndexData.cards || []);
        this.aliases = Array.isArray(d.aliases) ? d.aliases : [];
        this.user_profile = d.user_profile || { name: null, origin: null, role: null, interest: null };
        this.style_pref = d.style_pref || 'balanced';
        this.history = Array.isArray(d.history) ? d.history : [];
        this.graph = d.graph || createEmptyGraph();
        this.lora = new RecallLoraAdapter(d.lora || null);
        this.dgm = new DgmEvolutionArchive(d.dgm || null);
        this.snapshots = [this._snap(this.version)];
        return this.getStatus();
      } catch (_) {}
    }
    this.version = 1;
    this.cards = (baseIndexData.cards || []).map((c) => ({ ...c }));
    this.aliases = [];
    this.user_profile = { name: null, origin: null, role: null, interest: null };
    this.style_pref = 'balanced';
    this.graph = createEmptyGraph();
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
      if (d.graph) this.graph = d.graph;
      if (d.lora) this.lora = new RecallLoraAdapter(d.lora);
      if (d.dgm) this.dgm = new DgmEvolutionArchive(d.dgm);
    } catch (_) {}
  }

  saveExtrasToLocal() {
    try {
      localStorage.setItem(LS_KEY + '_extras', JSON.stringify({
        graph: this.graph,
        lora: this.lora.toJSON(),
        dgm: this.dgm.toJSON(),
      }));
    } catch (_) {}
  }

  _snap(ver) {
    return {
      version: ver,
      cards: JSON.parse(JSON.stringify(this.cards.map((c) => ({
        ...c,
        embedding: c.embedding ? Array.from(c.embedding) : null,
        feat_vec: c.feat_vec ? Array.from(c.feat_vec) : null,
      })))),
      aliases: JSON.parse(JSON.stringify(this.aliases)),
      user_profile: JSON.parse(JSON.stringify(this.user_profile)),
      style_pref: this.style_pref,
      graph: JSON.parse(JSON.stringify(this.graph)),
    };
  }

  _saveLocal() {
    if (this.mode !== 'serverless') {
      this.saveExtrasToLocal();
      return;
    }
    try {
      localStorage.setItem(LS_KEY, JSON.stringify({
        version: this.version,
        cards: this.cards.map((c) => ({
          ...c,
          embedding: c.embedding ? Array.from(c.embedding, (x) => Number(Number(x).toFixed(5))) : null,
          feat_vec: c.feat_vec ? Array.from(c.feat_vec, (x) => Number(Number(x).toFixed(5))) : null,
        })),
        aliases: this.aliases,
        user_profile: this.user_profile,
        style_pref: this.style_pref,
        history: this.history.slice(-30),
        graph: this.graph,
        lora: this.lora.toJSON(),
        dgm: this.dgm.toJSON(),
      }));
    } catch (_) {}
  }

  getStatus() {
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
      metrics: this.metrics,
      history: this.history.slice(-20).reverse(),
      benchmark: this.benchmark,
      graph: this.graph,
      lora: { scale: this.lora.scale, updates: this.lora.updates },
      dgm: this.dgm.toJSON(),
    };
  }

  async applyServerlessLearnOp(op, recallModel) {
    if (!op) return { ok: false, accepted: false, reason: 'Brak operacji.' };
    if (op.type === 'upsert_card') {
      const c = op.card || {};
      if (!c.id || !c.reply || !hasMeaningfulContent(c.reply)) {
        return { ok: false, accepted: false, reason: 'Pusta lub niekompletna karta wiedzy.' };
      }
      if (detectInjection(c.title) || detectInjection(c.reply) || (c.anchors || []).some((a) => detectInjection(a))) {
        return { ok: false, accepted: false, reason: 'Zablokowano próbę zatrucia pamięci (prompt injection / XSS).' };
      }
      const idx = this.cards.findIndex((x) => x.id === c.id);
      if (idx >= 0 && this.cards[idx].locked_axiom) {
        return { ok: false, accepted: false, reason: 'Chroniony aksjomat rdzenia nie podlega nadpisaniu.' };
      }
      const updated = idx >= 0
        ? {
          ...this.cards[idx],
          title: c.title || this.cards[idx].title,
          reply: c.reply,
          anchors: (c.anchors || this.cards[idx].anchors || []).slice(0, 12),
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
          reply: c.reply,
          created_from: c.created_from || 'implicit',
        };
      const vecs = await computeCardVectors(recallModel, updated);
      updated.feat_vec = vecs.feat_vec;
      updated.embedding = vecs.embedding;
      if (idx >= 0) this.cards[idx] = updated;
      else this.cards.push(updated);

      // Train browser LoRA gently on first anchor -> card embedding (guarded!)
      const anchorText = (updated.anchors && updated.anchors[0]) || updated.title;
      const qEmb = await recallModel.encode(extractRetrieverFeatures(anchorText));
      const baseOnly = this.cards.filter((x) => x.locked && !x.user_edited);
      this.lora.guardedTrainPair(qEmb, updated.embedding, baseOnly, 0.035);

      this.version += 1;
      const label = idx >= 0 ? 'Zaktualizowano kartę' : 'Nowa karta';
      this.history.push({
        version: this.version,
        kind: 'learn_card',
        summary: `${label}: „${updated.title}” (${op.reason || 'auto'})`,
        ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
      });
      this.snapshots.push(this._snap(this.version));
      if (this.snapshots.length > 20) this.snapshots = [this.snapshots[0], ...this.snapshots.slice(-19)];
      recallModel.updateIndex({ cards: this.cards });
      this._saveLocal();
      return { ok: true, accepted: true, version: this.version, status: this.getStatus() };
    }

    if (op.type === 'add_alias') {
      const a = String(op.alias || '').trim();
      const t = String(op.target || '').trim();
      if (!a || !t || detectInjection(a) || detectInjection(t)) {
        return { ok: false, accepted: false, reason: 'Bramka DGM odrzuciła nieprawidłowy alias.' };
      }
      this.aliases = this.aliases.filter((x) => foldPl(x.alias) !== foldPl(a));
      this.aliases.push({ alias: a, target: t });
      this.version += 1;
      this.history.push({ version: this.version, kind: 'learn_alias', summary: `Alias: „${a}” → „${t}”`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
      this.snapshots.push(this._snap(this.version));
      this._saveLocal();
      return { ok: true, accepted: true, version: this.version, status: this.getStatus() };
    }

    if (op.type === 'update_profile') {
      const f = op.fields || {};
      for (const k of ['name', 'origin', 'role', 'interest']) {
        if (f[k] && !detectInjection(f[k])) this.user_profile[k] = String(f[k]).trim().slice(0, 48);
      }
      this.version += 1;
      this.history.push({ version: this.version, kind: 'learn_profile', summary: 'Zaktualizowano profil użytkownika', ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
      this.snapshots.push(this._snap(this.version));
      this._saveLocal();
      return { ok: true, accepted: true, version: this.version, status: this.getStatus() };
    }

    if (op.type === 'set_style') {
      this.style_pref = op.style_pref || 'balanced';
      this.version += 1;
      this.history.push({ version: this.version, kind: 'learn_style', summary: `Styl odpowiedzi → ${this.style_pref}`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
      this.snapshots.push(this._snap(this.version));
      this._saveLocal();
      return { ok: true, accepted: true, version: this.version, status: this.getStatus() };
    }

    return { ok: false, accepted: false, reason: 'Nieznany typ operacji.' };
  }

  rollbackServerless(recallModel) {
    if (this.snapshots.length <= 1) return { ok: false, reason: 'Jesteś już na v1.' };
    this.snapshots.pop();
    const prev = this.snapshots[this.snapshots.length - 1];
    this.version = prev.version;
    this.cards = prev.cards.map((c) => ({
      ...c,
      embedding: c.embedding ? Float32Array.from(c.embedding) : null,
      feat_vec: c.feat_vec ? Float32Array.from(c.feat_vec) : null,
    }));
    this.aliases = prev.aliases.slice();
    this.user_profile = { ...prev.user_profile };
    this.style_pref = prev.style_pref;
    this.graph = prev.graph || createEmptyGraph();
    recallModel.updateIndex({ cards: this.cards });
    this._saveLocal();
    return { ok: true, version: this.version, status: this.getStatus() };
  }

  deleteCardServerless(cardId, recallModel) {
    const c = this.cards.find((x) => x.id === cardId);
    if (!c || c.locked_axiom || (c.locked && !c.user_edited)) return { ok: false, reason: 'Nie można usunąć karty bazowej.' };
    this.cards = this.cards.filter((x) => x.id !== cardId);
    this.version += 1;
    this.history.push({ version: this.version, kind: 'delete', summary: `Usunięto kartę: ${c.title}`, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
    recallModel.updateIndex({ cards: this.cards });
    this._saveLocal();
    return { ok: true, version: this.version, status: this.getStatus() };
  }

  deleteAliasServerless(aliasWord) {
    const af = foldPl(aliasWord);
    this.aliases = this.aliases.filter((x) => foldPl(x.alias) !== af);
    this.version += 1;
    this._saveLocal();
    return { ok: true, version: this.version, status: this.getStatus() };
  }

  async importNotesText(rawText, recallModel) {
    const chunks = String(rawText || '')
      .split(/\n{2,}|(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ])/)
      .map((s) => s.trim())
      .filter((s) => s.length >= 12 && s.length <= 280);
    let added = 0;
    let blocked = 0;
    for (const ch of chunks.slice(0, 20)) {
      if (detectInjection(ch)) { blocked++; continue; }
      const meta = extractFactAnchorsAndTitle(ch, null);
      const cid = `K_USER_NOTE_${foldPl(meta.subject).replace(/[^a-z0-9]+/g, '_').slice(0, 20).toUpperCase()}_${(added + 1)}`;
      const triples = extractTriplesFromText(ch, meta.subject);
      const up = upsertTriples(this.graph, triples);
      this.graph = up.graph;
      if (this.mode === 'serverless') {
        const res = await this.applyServerlessLearnOp({ type: 'upsert_card', reason: 'import_notes', card: { id: cid, ...meta, created_from: 'import_notes' } }, recallModel);
        if (res.accepted) added++;
      } else {
        const r = await fetch('./api/rsi/implicit-learn', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ learn_op: { type: 'upsert_card', reason: 'import_notes', card: { id: cid, ...meta, created_from: 'import_notes' } } }),
        }).then((x) => x.json());
        if (r.accepted) added++;
      }
    }
    this._saveLocal();
    return { added, blocked };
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
      lora: this.lora.toJSON(),
      dgm: this.dgm.toJSON(),
    }, null, 2);
  }

  async importBrainJson(jsonText, recallModel) {
    const data = JSON.parse(jsonText);
    if (data.schema !== 'iskra-brain-v2') throw new Error('Nieobsługiwany format pliku mózgu.');
    if (data.graph) this.graph = data.graph;
    if (data.lora) this.lora = new RecallLoraAdapter(data.lora);
    if (data.dgm) this.dgm = new DgmEvolutionArchive(data.dgm);
    if (data.user_profile) this.user_profile = { ...this.user_profile, ...data.user_profile };
    if (data.style_pref) this.style_pref = data.style_pref;
    if (Array.isArray(data.aliases)) this.aliases = data.aliases.filter((a) => !detectInjection(a.alias) && !detectInjection(a.target));
    let importedCards = 0;
    for (const c of (data.user_cards || [])) {
      if (this.mode === 'serverless') {
        const r = await this.applyServerlessLearnOp({ type: 'upsert_card', reason: 'import_brain', card: c }, recallModel);
        if (r.accepted) importedCards++;
      } else {
        const r = await fetch('./api/rsi/implicit-learn', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ learn_op: { type: 'upsert_card', reason: 'import_brain', card: c } }),
        }).then((x) => x.json());
        if (r.accepted) importedCards++;
      }
    }
    this._saveLocal();
    return { importedCards, aliases: this.aliases.length, triples: (this.graph.triples || []).length };
  }

  consolidateMemory(recallModel) {
    const res = runConsolidation(this.cards, this.graph, this.aliases);
    this.cards = res.cards;
    this.graph = res.graph;
    recallModel.updateIndex({ cards: this.cards });
    this._saveLocal();
    return res.report;
  }
}
