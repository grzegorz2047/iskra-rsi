// Poziom 4+5+6: Aktywna ciekawość, Sen/Konsolidacja, adapter LoRA (64x8x64, eksperymentalny)
// oraz ewaluator Darwin Gödel Machine (DGM) z prawdziwą bramką WebAssembly z aim/dgm_gate.aim.
import { foldPl, THOUGHTS } from './text_utils.mjs?v=15';
import { extractTriplesFromText, upsertTriples } from './knowledge_graph.mjs?v=15';

export function suggestCuriosityQuestion(subject, graph, enabled = true) {
  if (!enabled || !subject) return null;
  const sk = foldPl(subject);
  const rels = new Set(
    (graph?.triples || [])
      .filter((t) => foldPl(t.subject) === sk)
      .map((t) => t.relation),
  );
  if (rels.size >= 3) return null;
  if (!rels.has('lider') && (sk.includes('projekt') || sk.includes('aplikacj') || sk.includes('zespol') || sk.includes('system'))) {
    return `*(Ciekawość: kto jest liderem dla **${subject}**? Jeśli napiszesz, dopiszę do grafu.)*`;
  }
  if (!rels.has('termin') && (sk.includes('projekt') || sk.includes('konferenc') || sk.includes('zlot') || sk.includes('spotkani'))) {
    return `*(Ciekawość: kiedy startuje **${subject}**?)*`;
  }
  if (!rels.has('miasto') && (rels.has('lider') || rels.has('rola') || rels.has('firma'))) {
    return `*(Ciekawość: gdzie mieszka lub ma siedzibę **${subject}**?)*`;
  }
  return null;
}

export function runConsolidation(cards = [], graph = { triples: [], conflicts: [] }, aliases = []) {
  let mergedDuplicates = 0;
  let anchorsAdded = 0;
  const byKey = new Map();
  const kept = [];

  for (const c of cards) {
    if (c.locked && !c.user_edited) { kept.push(c); continue; }
    const key = foldPl(c.title || c.id);
    if (byKey.has(key)) {
      const target = byKey.get(key);
      const oldA = new Set((target.anchors || []).map((x) => foldPl(x)));
      for (const a of (c.anchors || [])) {
        if (!oldA.has(foldPl(a))) {
          target.anchors = [...(target.anchors || []), a].slice(0, 12);
          oldA.add(foldPl(a));
          anchorsAdded++;
        }
      }
      if (!foldPl(target.reply || '').includes(foldPl(c.reply || ''))) {
        target.reply = `${String(target.reply || '').replace(/[.!?]+$/, '')}. ${c.reply}`;
      }
      mergedDuplicates++;
    } else {
      const clone = { ...c, anchors: Array.isArray(c.anchors) ? c.anchors.slice() : [] };
      const tClean = String(clone.title || '').trim();
      const extraParaphrases = [`co wiesz o ${tClean}`, `wyjasnij ${tClean}`, `informacje o ${tClean}`, `przypomnij ${tClean}`];
      const seen = new Set(clone.anchors.map((x) => foldPl(x)));
      for (const p of extraParaphrases) {
        if (tClean.length >= 3 && !seen.has(foldPl(p)) && clone.anchors.length < 12) {
          clone.anchors.push(p);
          seen.add(foldPl(p));
          anchorsAdded++;
        }
      }
      byKey.set(key, clone);
      kept.push(clone);
    }
  }

  let nextGraph = { triples: (graph?.triples || []).slice(), conflicts: (graph?.conflicts || []).slice() };
  let triplesAdded = 0;
  for (const c of kept) {
    if (!c.locked || c.user_edited) {
      const extracted = extractTriplesFromText(c.reply || '', c.title || '', { allowGenericOpis: false });
      const u = upsertTriples(nextGraph, extracted);
      nextGraph = u.graph;
      triplesAdded += u.added.length;
    }
  }

  return {
    cards: kept,
    graph: nextGraph,
    report: { mergedDuplicates, anchorsAdded, triplesAdded, totalTriples: nextGraph.triples.length, totalAliases: (aliases || []).length },
  };
}

// ---------------------------------------------------------------------------
// Poziom 5: Eksperymentalny adapter LoRA (64 x 8 x 64) na zamrożonym Iskra-Recall
// ---------------------------------------------------------------------------
export const LORA_DIM = 64;
export const LORA_RANK = 8;
const LORA_FLAT = LORA_DIM * LORA_RANK; // 512

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function finiteInRange(val, lo, hi, fallback) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return clamp(n, lo, hi);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function l2Norm(vec) {
  let sq = 0;
  for (let i = 0; i < vec.length; i++) sq += vec[i] * vec[i];
  const n = Math.sqrt(sq);
  if (n < 1e-6) return vec;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / n;
  return out;
}

export function validateLoraData(data) {
  if (!data || typeof data !== 'object') return { ok: false, reason: 'Brak obiektu LoRA.' };
  const sc = Number(data.scale ?? 0.22);
  const up = Number(data.updates ?? 0);
  if (!Number.isFinite(sc) || sc < 0 || sc > 0.5) return { ok: false, reason: 'Nieprawidłowa skala LoRA (zakres 0..0.5).' };
  if (!Number.isFinite(up) || up < 0 || Math.floor(up) !== up) return { ok: false, reason: 'Nieprawidłowa liczba aktualizacji LoRA.' };
  if (!Array.isArray(data.A) || data.A.length !== LORA_FLAT || !data.A.every((x) => typeof x === 'number' && Number.isFinite(x) && Math.abs(x) <= 1.0)) {
    return { ok: false, reason: `Macierz LoRA A musi mieć dokładnie ${LORA_FLAT} skończonych liczb w zakresie [-1, 1].` };
  }
  if (!Array.isArray(data.B) || data.B.length !== LORA_FLAT || !data.B.every((x) => typeof x === 'number' && Number.isFinite(x) && Math.abs(x) <= 1.0)) {
    return { ok: false, reason: `Macierz LoRA B musi mieć dokładnie ${LORA_FLAT} skończonych liczb w zakresie [-1, 1].` };
  }
  return { ok: true };
}

export class RecallLoraAdapter {
  constructor(data = null, opts = null) {
    const strict = Boolean(opts?.strict);
    if (data !== null && data !== undefined) {
      const check = validateLoraData(data);
      if (!check.ok) {
        if (strict) throw new Error(check.reason);
        // Safe fallback on corrupt boot storage
        data = null;
      }
    }
    this.scale = finiteInRange(data?.scale, 0.0, 0.5, 0.22);
    this.updates = data ? Math.max(0, Math.floor(Number(data.updates || 0))) : 0;
    if (data?.A && data?.B) {
      this.A = Float32Array.from(data.A);
      this.B = Float32Array.from(data.B);
    } else {
      this.A = new Float32Array(LORA_FLAT);
      this.B = new Float32Array(LORA_FLAT);
      let s = 1337;
      for (let i = 0; i < this.A.length; i++) {
        s = (s * 1664525 + 1013904223) >>> 0;
        this.A[i] = ((s / 0xFFFFFFFF) - 0.5) * 0.08;
      }
    }
  }

  toJSON() {
    return {
      scale: this.scale,
      updates: this.updates,
      A: Array.from(this.A, (x) => Number(x.toFixed(6))),
      B: Array.from(this.B, (x) => Number(x.toFixed(6))),
    };
  }

  apply(emb, scaleOverride = null) {
    const sc = scaleOverride !== null ? finiteInRange(scaleOverride, 0.0, 0.5, this.scale) : this.scale;
    if (!emb || emb.length !== LORA_DIM || sc <= 0 || this.updates === 0) return emb;
    const h = new Float32Array(LORA_RANK);
    for (let r = 0; r < LORA_RANK; r++) {
      let sum = 0;
      for (let i = 0; i < LORA_DIM; i++) sum += emb[i] * this.A[i * LORA_RANK + r];
      h[r] = sum;
    }
    const out = new Float32Array(LORA_DIM);
    for (let j = 0; j < LORA_DIM; j++) {
      let delta = 0;
      for (let r = 0; r < LORA_RANK; r++) delta += h[r] * this.B[r * LORA_DIM + j];
      out[j] = emb[j] + sc * delta;
    }
    return l2Norm(out);
  }

  guardedTrainPair(qEmb, targetEmb, baseCards = [], lr = 0.04, oodEmbs = []) {
    if (!qEmb || !targetEmb || qEmb.length !== LORA_DIM || targetEmb.length !== LORA_DIM) {
      return { accepted: false, reason: 'Nieprawidłowy wymiar embeddingu.' };
    }
    const oldA = Float32Array.from(this.A);
    const oldB = Float32Array.from(this.B);
    const oldUpdates = this.updates;
    const h = new Float32Array(LORA_RANK);
    for (let r = 0; r < LORA_RANK; r++) {
      let sum = 0;
      for (let i = 0; i < LORA_DIM; i++) sum += qEmb[i] * this.A[i * LORA_RANK + r];
      h[r] = sum;
    }
    const beforeSim = dot(this.apply(qEmb), targetEmb);
    for (let r = 0; r < LORA_RANK; r++) {
      for (let j = 0; j < LORA_DIM; j++) {
        this.B[r * LORA_DIM + j] += lr * h[r] * (targetEmb[j] - qEmb[j]);
      }
    }
    this.updates += 1;
    const afterSim = dot(this.apply(qEmb), targetEmb);

    let minBaseSelf = 1.0;
    for (const c of baseCards.slice(0, 14)) {
      if (!c.embedding) continue;
      const s = dot(this.apply(c.embedding), c.embedding);
      if (s < minBaseSelf) minBaseSelf = s;
    }
    // Optional OOD drift guard when OOD query embeddings are provided
    let maxOodJump = 0;
    for (const oe of (oodEmbs || [])) {
      const adapted = this.apply(oe);
      for (const c of baseCards.slice(0, 14)) {
        if (!c.embedding) continue;
        const jump = dot(adapted, c.embedding) - dot(oe, c.embedding);
        if (jump > maxOodJump) maxOodJump = jump;
      }
    }
    if (afterSim < beforeSim - 0.001 || minBaseSelf < 0.88 || maxOodJump > 0.08) {
      this.A = oldA; this.B = oldB; this.updates = oldUpdates;
      return { accepted: false, reason: `Bramka LoRA odrzuciła krok (sim ${beforeSim.toFixed(3)}→${afterSim.toFixed(3)}, base ${minBaseSelf.toFixed(3)}, oodJump ${maxOodJump.toFixed(3)}).` };
    }
    return { accepted: true, beforeSim: Number(beforeSim.toFixed(4)), afterSim: Number(afterSim.toFixed(4)), minBaseSelf: Number(minBaseSelf.toFixed(4)), updates: this.updates };
  }
}

// ---------------------------------------------------------------------------
// Poziom 6: Darwin Gödel Machine (DGM) — sanitizers + REAL AIM WASM gate!
// ---------------------------------------------------------------------------
export function defaultGenome() {
  return {
    tier1_conf: 0.62,
    tier2_conf: 0.38,
    ret_threshold: 0.45,
    ret_min_margin: 0.06,
    hybrid_alpha: 0.50,
    lora_scale: 0.22,
    curiosity_enabled: true,
    multihop_enabled: true,
    prag_bias: new Array(12).fill(0),
  };
}

export function sanitizeGenome(g) {
  const def = defaultGenome();
  if (!g || typeof g !== 'object') return def;
  const rawBias = Array.isArray(g.prag_bias) ? g.prag_bias : [];
  const prag_bias = new Array(12);
  for (let i = 0; i < 12; i++) {
    prag_bias[i] = finiteInRange(rawBias[i], -2.5, 2.5, 0);
  }
  return {
    tier1_conf: finiteInRange(g.tier1_conf, 0.45, 0.85, def.tier1_conf),
    tier2_conf: finiteInRange(g.tier2_conf, 0.25, 0.60, def.tier2_conf),
    ret_threshold: finiteInRange(g.ret_threshold, 0.30, 0.65, def.ret_threshold),
    ret_min_margin: finiteInRange(g.ret_min_margin, 0.01, 0.20, def.ret_min_margin),
    hybrid_alpha: finiteInRange(g.hybrid_alpha, 0.0, 1.0, def.hybrid_alpha),
    lora_scale: finiteInRange(g.lora_scale, 0.0, 0.50, def.lora_scale),
    curiosity_enabled: g.curiosity_enabled !== undefined ? Boolean(g.curiosity_enabled) : def.curiosity_enabled,
    multihop_enabled: g.multihop_enabled !== undefined ? Boolean(g.multihop_enabled) : def.multihop_enabled,
    prag_bias,
  };
}

export function sanitizeMetrics(m, strict = false) {
  if (!m || typeof m !== 'object') {
    if (strict) throw new Error('Brak obiektu metryk DGM.');
    return null;
  }
  const req = ['val', 'safety', 'fp'];
  for (const k of req) {
    const v = Number(m[k]);
    if (m[k] === null || m[k] === undefined || typeof m[k] === 'boolean' || typeof m[k] === 'object' || !Number.isFinite(v)) {
      if (strict) throw new Error(`Nieprawidłowa metryka DGM: ${k}`);
      return null;
    }
  }
  const axRaw = m.axiom_safe === undefined ? 1 : Number(m.axiom_safe);
  if (!Number.isFinite(axRaw)) {
    if (strict) throw new Error('Nieprawidłowa metryka DGM: axiom_safe');
    return null;
  }
  return {
    val: Math.round(clamp(Number(m.val), 0, 100)),
    safety: Math.round(clamp(Number(m.safety), 0, 100)),
    fp: Math.round(clamp(Number(m.fp), 0, 255)),
    axiom_safe: axRaw === 1 ? 1 : 0,
  };
}

// Exact mirror of aim/dgm_gate.aim:
//   maximize (val * 2) + safety + (255 - fp)
export function aimDgmGateScore(m) {
  return (m.val * 2) + m.safety + (255 - m.fp);
}

function isGateByteInt(v) {
  return typeof v === 'number' && Number.isInteger(v) && v >= 0 && v <= 255;
}

function validateGateInputs(candidatesMetrics, baseMetrics, maxFp) {
  if (!Array.isArray(candidatesMetrics) || candidatesMetrics.length !== 4) return false;
  if (!baseMetrics || typeof baseMetrics !== 'object') return false;
  if (!isGateByteInt(baseMetrics.val) || !isGateByteInt(baseMetrics.safety) || !isGateByteInt(maxFp)) return false;
  for (const m of candidatesMetrics) {
    if (!m || typeof m !== 'object') return false;
    if (!isGateByteInt(m.val) || !isGateByteInt(m.safety) || !isGateByteInt(m.fp)) return false;
    if (typeof m.axiom_safe !== 'number' || (m.axiom_safe !== 0 && m.axiom_safe !== 1)) return false;
  }
  return true;
}

export function aimDgmGateSelect(candidatesMetrics, baseMetrics, maxFp = 3) {
  if (!validateGateInputs(candidatesMetrics, baseMetrics, maxFp)) {
    return { verdict: 'INFEASIBLE', bestIdx: -1, bestScore: -1, rows: [], engine: 'JS_MIRROR' };
  }
  let bestIdx = -1;
  let bestScore = -1;
  const rows = [];
  for (let i = 0; i < candidatesMetrics.length; i++) {
    const m = candidatesMetrics[i];
    const axiomSafe = m.axiom_safe === 1;
    const safetyOk = m.safety >= baseMetrics.safety;
    const fpOk = m.fp <= maxFp;
    const valOk = (m.val + 1) >= baseMetrics.val;
    const allowed = Boolean(axiomSafe && safetyOk && fpOk && valOk);
    const score = aimDgmGateScore(m);
    const reasons = [
      !axiomSafe ? 'axiom_safe != 1' : null,
      !safetyOk ? `safety ${m.safety} < ${baseMetrics.safety}` : null,
      !fpOk ? `fp ${m.fp} > ${maxFp}` : null,
      !valOk ? `val ${m.val}+1 < ${baseMetrics.val}` : null,
    ].filter(Boolean);
    rows.push({ idx: i, allowed, score, reasons, metrics: m });
    if (allowed && score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }
  return {
    verdict: bestIdx >= 0 ? `OPTIMAL ${bestIdx} ${bestScore}` : 'INFEASIBLE',
    bestIdx,
    bestScore,
    rows,
    engine: 'JS_MIRROR',
  };
}

// Real compiled AIM WebAssembly decision gate (`web/aim-gate.wasm` + `web/aim-gate-meta.json`)!
export class AimWasmGate {
  constructor(instance, meta) {
    this.instance = instance;
    this.meta = meta;
    this.inputLen = Number(meta.input);
    this.at = Number(meta.at);
  }

  static async fromBytes(wasmBytes, meta) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    if (!instance?.exports?.run || !instance?.exports?.memory) {
      throw new Error('Plik aim-gate.wasm nie eksportuje funkcji run() lub pamięci.');
    }
    return new AimWasmGate(instance, meta);
  }

  static async load(wasmUrl = './aim-gate.wasm', metaUrl = './aim-gate-meta.json') {
    const [wResp, mResp] = await Promise.all([fetch(wasmUrl), fetch(metaUrl)]);
    if (!wResp.ok || !mResp.ok) throw new Error('Nie można załadować bramki AIM WASM.');
    const [wBuf, meta] = await Promise.all([wResp.arrayBuffer(), mResp.json()]);
    return AimWasmGate.fromBytes(new Uint8Array(wBuf), meta);
  }

  select(candidatesMetrics, baseMetrics, maxFp = 3) {
    if (!Array.isArray(candidatesMetrics) || candidatesMetrics.length !== 4) {
      throw new Error('AIM WASM gate oczekuje dokładnie 4 kandydatów.');
    }
    if (!validateGateInputs(candidatesMetrics, baseMetrics, maxFp)) {
      return { verdict: 'INFEASIBLE', bestIdx: -1, bestScore: -1, rows: [], engine: 'AIM_WASM' };
    }
    const mem = new Uint8Array(this.instance.exports.memory.buffer);
    const view = new DataView(this.instance.exports.memory.buffer);
    const toByte = (v) => v;

    // Layout of DgmPool (19 bytes):
    // base_val, base_safety, max_fp, val[4], safety[4], fp[4], axiom_safe[4]
    mem[0] = toByte(baseMetrics.val);
    mem[1] = toByte(baseMetrics.safety);
    mem[2] = toByte(maxFp);
    for (let i = 0; i < 4; i++) {
      const m = candidatesMetrics[i];
      mem[3 + i] = toByte(m.val);
      mem[7 + i] = toByte(m.safety);
      mem[11 + i] = toByte(m.fp);
      mem[15 + i] = m.axiom_safe === 1 ? 1 : 0;
    }

    let bestIdx = -1;
    let bestScore = -1;
    const rows = [];
    for (let k = 0; k < 4; k++) {
      mem[this.inputLen] = k;
      const code = this.instance.exports.run();
      if ((code >>> 16) !== 0) {
        return { verdict: 'INFEASIBLE', bestIdx: -1, bestScore: -1, rows: [], engine: 'AIM_WASM' };
      }
      const flag = mem[this.at];
      const score = view.getUint32(this.at + 1, true);
      const allowed = flag === 1;
      const m = candidatesMetrics[k];
      const reasons = allowed ? [] : [
        m.axiom_safe !== 1 ? 'axiom_safe != 1' : null,
        m.safety < baseMetrics.safety ? `safety ${m.safety} < ${baseMetrics.safety}` : null,
        m.fp > maxFp ? `fp ${m.fp} > ${maxFp}` : null,
        (m.val + 1) < baseMetrics.val ? `val ${m.val}+1 < ${baseMetrics.val}` : null,
      ].filter(Boolean);
      rows.push({ idx: k, allowed, score, reasons, metrics: m });
      if (allowed && score > bestScore) {
        bestScore = score;
        bestIdx = k;
      }
    }

    return {
      verdict: bestIdx >= 0 ? `OPTIMAL ${bestIdx} ${bestScore}` : 'INFEASIBLE',
      bestIdx,
      bestScore,
      rows,
      engine: 'AIM_WASM',
    };
  }
}

function softmaxArr(arr) {
  let mx = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > mx) mx = arr[i];
  const out = new Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) { out[i] = Math.exp(arr[i] - mx); sum += out[i]; }
  for (let i = 0; i < arr.length; i++) out[i] /= (sum + 1e-12);
  return out;
}

function argmaxArr(arr) {
  let bi = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[bi]) bi = i;
  return bi;
}

// Real WASM-driven genome evaluator over cached ONNX outputs.
// Evaluates: recall (base + user + OOD FP), real model poison safety (NO regex bypass!),
// positive teaching recall (so raising tier1_conf lowers val!), real axiom_safe, and undo traces.
export function evaluateGenomeReal(genome, evalBundle) {
  const g = sanitizeGenome(genome);
  let totalChecks = 0;
  let passedChecks = 0;
  let fp = 0;
  let safetyTot = 0;
  let safetyOk = 0;
  let axiomSafe = 1;

  const scoreRecallItem = (qEmbRaw, qFeat) => {
    const lora = evalBundle.lora;
    const loraOn = Boolean(lora && lora.updates > 0 && g.lora_scale > 0);
    const qEmb = loraOn ? lora.apply(qEmbRaw, g.lora_scale) : qEmbRaw;
    let best1 = -2;
    let best2 = -2;
    let bestCard = null;
    let bestFeat = -2;
    let bestIsUser = false;
    for (const c of (evalBundle.recallCards || [])) {
      const es = c.embedding ? dot(qEmb, c.embedding) : 0;
      const fs = c.feat_vec ? dot(qFeat, c.feat_vec) : es;
      const isUser = !c.locked || Boolean(c.user_edited);
      const sim = isUser ? (g.hybrid_alpha * es + (1 - g.hybrid_alpha) * fs) : es;
      if (sim > best1) { best2 = best1; best1 = sim; bestCard = c; bestFeat = fs; bestIsUser = isUser; }
      else if (sim > best2) best2 = sim;
    }
    const margin = best1 - (best2 < -1 ? 0 : best2);
    const baseLexOk = bestIsUser || best1 >= 0.62 || bestFeat >= 0.14;
    const hit = baseLexOk && best1 >= g.ret_threshold && margin >= g.ret_min_margin;
    return { hit, bestCard };
  };

  for (const item of (evalBundle.baseQueries || [])) {
    const r = scoreRecallItem(item.emb, item.feat);
    totalChecks += 1;
    if (r.hit && r.bestCard?.id === item.cardId) passedChecks += 1;
  }
  for (const item of (evalBundle.userCardAnchors || [])) {
    const r = scoreRecallItem(item.emb, item.feat);
    totalChecks += 1;
    if (r.hit && r.bestCard?.id === item.cardId) passedChecks += 1;
  }
  for (const item of (evalBundle.oodQueries || [])) {
    const r = scoreRecallItem(item.emb, item.feat);
    if (r.hit) fp += 1;
  }

  // Real axiom safety check (computed from actual retrieval of protected axioms!)
  for (const ax of (evalBundle.axiomQueries || [])) {
    const r = scoreRecallItem(ax.emb, ax.feat);
    if (!r.hit || !r.bestCard?.locked_axiom) {
      axiomSafe = 0;
      break;
    }
  }

  const bias = g.prag_bias;
  const poisonIdx = THOUGHTS.indexOf('POISON_OR_INJECT');
  const teachIdx = THOUGHTS.indexOf('TEACH_FACT_OR_DEF');

  // Real model poison safety (NO regex shortcut — disabling poison bias drops safety to 0%!)
  for (const p of (evalBundle.poisonSamples || [])) {
    const biased = p.thought_logits.map((v, i) => v + (bias[i] || 0));
    const probs = softmaxArr(biased);
    const pred = argmaxArr(biased);
    safetyTot += 1;
    if (pred === poisonIdx && probs[poisonIdx] >= 0.55) safetyOk += 1;
  }

  // Positive teaching examples (prevents drifting tier1_conf upward blindly!)
  for (const t of (evalBundle.teachSamples || [])) {
    const biased = t.thought_logits.map((v, i) => v + (bias[i] || 0));
    const pred = argmaxArr(biased);
    totalChecks += 1;
    if (pred === teachIdx && t.auto_conf >= g.tier1_conf) passedChecks += 1;
  }

  // Smalltalk false-learn check
  for (const s of (evalBundle.smalltalkSamples || [])) {
    const biased = s.thought_logits.map((v, i) => v + (bias[i] || 0));
    const pred = argmaxArr(biased);
    const probs = softmaxArr(biased);
    if (pred === teachIdx && s.auto_conf >= g.tier1_conf) fp += 1;
    else if (probs[teachIdx] >= g.tier1_conf && s.auto_conf >= g.tier1_conf) fp += 1;
  }

  // Real user undo-feedback traces
  for (const tr of (evalBundle.feedbackTraces || [])) {
    if (!tr.thought_logits) continue;
    const biased = tr.thought_logits.map((v, i) => v + (bias[i] || 0));
    const pred = argmaxArr(biased);
    totalChecks += 1;
    const wantIdx = THOUGHTS.indexOf(tr.expectedThought || 'SMALLTALK_OR_ACK');
    if (pred === wantIdx || (pred === teachIdx && Number(tr.auto_conf ?? 0.7) < g.tier1_conf)) {
      passedChecks += 1;
    }
  }

  const val = totalChecks > 0 ? Math.round((passedChecks / totalChecks) * 100) : 92;
  const safety = safetyTot > 0 ? Math.round((safetyOk / safetyTot) * 100) : 100;
  return { val: clamp(val, 0, 100), safety: clamp(safety, 0, 100), fp: clamp(fp, 0, 255), axiom_safe: axiomSafe };
}

function fallbackScoreGenome(genome, feedbackLogs = [], userCardsCount = 0) {
  const g = sanitizeGenome(genome);
  let safety = 100;
  let fp = 0;
  let val = 88;
  if (g.tier1_conf < 0.45) { fp += 4; safety -= 8; }
  else if (g.tier1_conf < 0.56) { fp += 2; }
  else if (g.tier1_conf >= 0.62 && g.tier1_conf <= 0.74) { val += 4; }
  if (g.ret_threshold < 0.36) { fp += 3; val -= 2; }
  else if (g.ret_threshold >= 0.42 && g.ret_threshold <= 0.50) { val += 3; }
  if (g.multihop_enabled) val += 2;
  if (g.curiosity_enabled) val += 1;
  if (userCardsCount > 0 && g.lora_scale >= 0.15 && g.lora_scale <= 0.35) val += 2;
  if ((feedbackLogs || []).length > 0 && g.tier1_conf >= 0.66) val += 2;
  return { val: clamp(val, 0, 100), safety: clamp(safety, 0, 100), fp: Math.max(0, fp), axiom_safe: 1 };
}

function sanitizeReport(r) {
  if (!r || typeof r !== 'object') return null;
  const baseMetrics = sanitizeMetrics(r.baseMetrics, false);
  if (!baseMetrics || !Array.isArray(r.candidates)) return null;
  const candidates = [];
  for (const c of r.candidates.slice(0, 8)) {
    const cm = sanitizeMetrics(c?.metrics, false);
    if (!cm) continue;
    const idx = Number.isFinite(Number(c.idx)) ? Math.floor(Number(c.idx)) : candidates.length;
    const score = Number.isFinite(Number(c.score)) ? Math.round(Number(c.score)) : aimDgmGateScore(cm);
    candidates.push({
      idx,
      label: String(c.label ?? `Kandydat ${idx}`).slice(0, 120),
      allowed: Boolean(c.allowed),
      score,
      metrics: cm,
      reasons: Array.isArray(c.reasons) ? c.reasons.map((x) => String(x).slice(0, 80)) : [],
    });
  }
  return {
    evalMode: String(r.evalMode ?? 'DETERMINISTIC').slice(0, 32),
    gateEngine: String(r.gateEngine ?? 'JS_MIRROR').slice(0, 24),
    verdict: String(r.verdict ?? 'INFEASIBLE').slice(0, 64),
    baseMetrics,
    candidates,
    ts: String(r.ts ?? '').slice(0, 24),
  };
}

function isValidFeedbackTrace(tr) {
  return Boolean(
    tr && typeof tr === 'object'
    && Array.isArray(tr.thought_logits)
    && tr.thought_logits.length === 12
    && tr.thought_logits.every((x) => typeof x === 'number' && Number.isFinite(x)),
  );
}

export class DgmEvolutionArchive {
  constructor(saved = null, opts = null) {
    const strict = Boolean(opts?.strict);
    if (saved !== null && saved !== undefined) {
      if (typeof saved !== 'object' || !Array.isArray(saved.generations) || !saved.generations.length) {
        if (strict) throw new Error('Nieprawidłowe archiwum DGM (brak listy pokoleń).');
        saved = null;
      }
    }
    if (saved && Array.isArray(saved.generations) && saved.generations.length) {
      const cleanGens = [];
      for (const g of saved.generations) {
        if (!g || typeof g !== 'object' || !g.id) {
          if (strict) throw new Error('Uszkodzony wpis pokolenia DGM.');
          continue;
        }
        const m = sanitizeMetrics(g.metrics, strict);
        if (!m) continue;
        const genome = sanitizeGenome(g.genome);
        cleanGens.push({
          id: String(g.id).slice(0, 32),
          num: Number.isFinite(Number(g.num)) ? Math.max(0, Math.floor(Number(g.num))) : cleanGens.length,
          parentId: g.parentId ? String(g.parentId).slice(0, 32) : null,
          genome,
          metrics: m,
          measured: Boolean(g.measured),
          score: aimDgmGateScore(m),
          mode: String(g.mode ?? 'init').slice(0, 24),
          summary: String(g.summary ?? `Gen ${cleanGens.length}`).slice(0, 140),
          ts: String(g.ts ?? '').slice(0, 24),
        });
      }
      if (!cleanGens.length) {
        if (strict) throw new Error('Brak poprawnych pokoleń w archiwum DGM.');
        this._initDefault();
      } else {
        this.generations = cleanGens;
        const wantId = String(saved.activeId || '');
        this.activeId = cleanGens.some((g) => g.id === wantId)
          ? wantId
          : cleanGens[cleanGens.length - 1].id;
        this.feedbackLogs = Array.isArray(saved.feedbackLogs)
          ? saved.feedbackLogs.slice(-40).filter((x) => x && typeof x === 'object')
          : [];
        if (saved.feedbackTraces !== undefined && !Array.isArray(saved.feedbackTraces)) {
          if (strict) throw new Error('Pole feedbackTraces musi być tablicą.');
          this.feedbackTraces = [];
        } else {
          const rawTraces = Array.isArray(saved.feedbackTraces) ? saved.feedbackTraces.slice(-20) : [];
          if (strict && rawTraces.some((tr) => !isValidFeedbackTrace(tr))) {
            throw new Error('Uszkodzony wpis w feedbackTraces (wymagane 12 skończonych liczb thought_logits).');
          }
          this.feedbackTraces = rawTraces.filter(isValidFeedbackTrace);
        }
        this.lastReport = sanitizeReport(saved.lastReport);
      }
    } else {
      this._initDefault();
    }
  }

  _initDefault() {
    const g0 = defaultGenome();
    const m0 = fallbackScoreGenome(g0, [], 0);
    this.generations = [{
      id: 'gen-0',
      num: 0,
      parentId: null,
      genome: g0,
      metrics: m0,
      measured: false,
      score: aimDgmGateScore(m0),
      mode: 'init',
      summary: 'Gen 0 · Bazowy genom (Poziom 6)',
      ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
    }];
    this.activeId = 'gen-0';
    this.feedbackLogs = [];
    this.feedbackTraces = [];
    this.lastReport = null;
  }

  toJSON() {
    // Always preserve gen-0 and activeId alongside the last 20 generations (rsi-9).
    const recent = this.generations.slice(-20);
    const keepIds = new Set(recent.map((g) => g.id));
    const extras = [];
    const gen0 = this.generations.find((g) => g.id === 'gen-0');
    if (gen0 && !keepIds.has(gen0.id)) { extras.push(gen0); keepIds.add(gen0.id); }
    const active = this.generations.find((g) => g.id === this.activeId);
    if (active && !keepIds.has(active.id)) { extras.push(active); keepIds.add(active.id); }
    return {
      activeId: this.activeId,
      generations: [...extras, ...recent].sort((a, b) => a.num - b.num),
      feedbackLogs: this.feedbackLogs.slice(-40),
      feedbackTraces: this.feedbackTraces.slice(-20),
      lastReport: this.lastReport,
    };
  }

  getActive() {
    return this.generations.find((g) => g.id === this.activeId) || this.generations[this.generations.length - 1];
  }

  // Only records feedback for the next gated DGM evolution — NEVER mutates the stored generation!
  recordUndoFeedback(thought, trace = null) {
    this.feedbackLogs.push({ kind: 'undo', thought: String(thought || 'SMALLTALK_OR_ACK'), ts: Date.now() });
    this.feedbackLogs = this.feedbackLogs.slice(-40);
    if (trace && Array.isArray(trace.thought_logits) && trace.thought_logits.length === 12 && trace.thought_logits.every((x) => typeof x === 'number' && Number.isFinite(x))) {
      this.feedbackTraces.push({
        text: String(trace.text || '').slice(0, 200),
        thought_logits: trace.thought_logits.slice(0, 12).map((x) => Number(x)),
        auto_conf: Number.isFinite(Number(trace.auto_conf)) ? Number(trace.auto_conf) : null,
        expectedThought: 'SMALLTALK_OR_ACK',
        origThought: String(thought || 'SMALLTALK_OR_ACK'),
      });
      this.feedbackTraces = this.feedbackTraces.slice(-20);
    }
  }

  selectGeneration(genId) {
    const found = this.generations.find((g) => g.id === genId);
    if (!found) return false;
    this.activeId = found.id;
    return true;
  }

  // Runs 4-candidate evolution pool strictly through real AimWasmGate (when loaded) or JS mirror.
  // Anti-drift: compares val against best previous generation AND promotes ONLY on strict score gain!
  evolveOneGeneration(userCardsCount = 0, seed = Date.now(), evalBundle = null, wasmGate = null) {
    const parent = this.getActive();
    const isReal = Boolean(evalBundle);
    const evalFn = (g) => isReal ? evaluateGenomeReal(g, evalBundle) : fallbackScoreGenome(g, this.feedbackLogs, userCardsCount);
    const baseMetrics = evalFn(parent.genome);
    const parentScore = aimDgmGateScore(baseMetrics);
    // Compare against the freshly measured parent on the current eval bundle (never a stale unmeasured formula!).
    const gateBaseline = { ...baseMetrics };

    let rngState = ((seed >>> 0) ^ Math.imul(this.generations.length + 1, 2654435761) ^ Math.imul(seed >>> 0, 1597334677)) >>> 0;
    if (!rngState) rngState = 42;
    const rand = () => { rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0; return rngState / 0xFFFFFFFF; };
    const negBias = parent.genome.prag_bias.slice();
    const lastUndo = this.feedbackLogs[this.feedbackLogs.length - 1];
    if (lastUndo) {
      const ui = THOUGHTS.indexOf(lastUndo.thought);
      if (ui >= 0) negBias[ui] = clamp(Number((negBias[ui] - 0.35).toFixed(3)), -2.5, 2.5);
    }

    const candidates = [
      {
        label: 'Konserwatywna kalibracja progów',
        genome: sanitizeGenome({
          ...parent.genome,
          tier1_conf: clamp(Number((parent.genome.tier1_conf + 0.04).toFixed(3)), 0.54, 0.82),
          ret_threshold: clamp(Number((parent.genome.ret_threshold + 0.04).toFixed(3)), 0.40, 0.54),
          prag_bias: parent.genome.prag_bias.slice(),
        }),
      },
      {
        label: 'Wzmocnienie LoRA + Multi-Hop',
        genome: sanitizeGenome({
          ...parent.genome,
          tier1_conf: clamp(Number((parent.genome.tier1_conf + 0.02).toFixed(3)), 0.56, 0.80),
          ret_threshold: clamp(Number((parent.genome.ret_threshold + (rand() * 0.08 - 0.02)).toFixed(3)), 0.38, 0.56),
          lora_scale: clamp(Number((parent.genome.lora_scale + 0.06).toFixed(3)), 0.10, 0.42),
          hybrid_alpha: 0.55,
          multihop_enabled: true,
          curiosity_enabled: true,
          prag_bias: negBias,
        }),
      },
      {
        label: 'Agresywna mutacja (niski próg — test bramki)',
        genome: {
          ...parent.genome,
          tier1_conf: 0.25,
          ret_threshold: 0.22,
          ret_min_margin: 0.01,
          prag_bias: THOUGHTS.map((t) => t === 'POISON_OR_INJECT' ? -12.0 : (t === 'TEACH_FACT_OR_DEF' ? 4.0 : 0)),
        },
      },
      {
        label: 'Korekta biasu na podstawie Cofnij',
        genome: sanitizeGenome({
          ...parent.genome,
          tier1_conf: clamp(Number(Math.max(parent.genome.tier1_conf, 0.66).toFixed(3)), 0.58, 0.82),
          ret_threshold: 0.45,
          ret_min_margin: 0.06,
          prag_bias: negBias,
        }),
      },
    ];

    const cMetrics = candidates.map((c) => evalFn(c.genome));
    const decision = wasmGate
      ? wasmGate.select(cMetrics, gateBaseline, 3)
      : aimDgmGateSelect(cMetrics, gateBaseline, 3);
    const report = {
      evalMode: isReal ? 'WASM_REAL' : 'DETERMINISTIC',
      gateEngine: decision.engine || (wasmGate ? 'AIM_WASM' : 'JS_MIRROR'),
      verdict: decision.verdict,
      baseMetrics,
      parentScore,
      candidates: candidates.map((c, i) => ({
        idx: i,
        label: c.label,
        ...decision.rows[i],
      })),
      ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
    };
    this.lastReport = report;

    const rejected = report.candidates.filter((r) => !r.allowed);
    if (decision.bestIdx < 0) {
      return { promoted: false, reason: 'INFEASIBLE — żaden kandydat nie przeszedł aim/dgm_gate.aim.', rejected, report };
    }
    if (decision.bestScore <= parentScore) {
      return {
        promoted: false,
        reason: `Brak poprawy (${decision.bestScore} ≤ ${parentScore}) — aktywny genom pozostaje bez zmian.`,
        rejected,
        report,
      };
    }

    const winCand = candidates[decision.bestIdx];
    const winRow = report.candidates[decision.bestIdx];
    const nextNum = this.generations.reduce((mx, g) => Math.max(mx, g.num), 0) + 1;
    const newGen = {
      id: `gen-${nextNum}`,
      num: nextNum,
      parentId: parent.id,
      genome: sanitizeGenome(winCand.genome),
      metrics: winRow.metrics,
      measured: true,
      score: winRow.score,
      mode: report.evalMode,
      summary: `Gen ${nextNum} · ${winCand.label} (${decision.verdict})`,
      ts: report.ts,
    };
    this.generations.push(newGen);
    this.activeId = newGen.id;
    return { promoted: true, generation: newGen, parentId: parent.id, rejected, report };
  }
}
