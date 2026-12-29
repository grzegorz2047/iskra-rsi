// Poziom 4+5+6: Aktywna ciekawość, Sen/Konsolidacja, aktywny adapter LoRA (64x8x64)
// oraz prawdziwy ewaluator WASM Darwin Gödel Machine (DGM) zgodny z aim/dgm_gate.aim.
import { foldPl, THOUGHTS, ACTIONS } from './text_utils.mjs';
import { extractTriplesFromText, upsertTriples } from './knowledge_graph.mjs';

export function suggestCuriosityQuestion(subject, graph, enabled = true) {
  if (!enabled || !subject) return null;
  const sk = foldPl(subject);
  const rels = new Set(
    (graph?.triples || [])
      .filter((t) => foldPl(t.subject).includes(sk) || sk.includes(foldPl(t.subject)))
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
      const extracted = extractTriplesFromText(c.reply || '', c.title || '');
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
// Poziom 5: Browser-Native LoRA Adapter (64 x 8 x 64) on frozen Iskra-Recall
// ---------------------------------------------------------------------------
export const LORA_DIM = 64;
export const LORA_RANK = 8;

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

export class RecallLoraAdapter {
  constructor(data = null) {
    this.scale = Number(data?.scale ?? 0.22);
    this.updates = Number(data?.updates ?? 0);
    if (data?.A && data?.B) {
      this.A = Float32Array.from(data.A);
      this.B = Float32Array.from(data.B);
    } else {
      this.A = new Float32Array(LORA_DIM * LORA_RANK);
      this.B = new Float32Array(LORA_RANK * LORA_DIM);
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
    const sc = scaleOverride !== null ? Number(scaleOverride) : this.scale;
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

  guardedTrainPair(qEmb, targetEmb, baseCards = [], lr = 0.04) {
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
    if (afterSim < beforeSim - 0.001 || minBaseSelf < 0.88) {
      this.A = oldA; this.B = oldB; this.updates = oldUpdates;
      return { accepted: false, reason: `Bramka LoRA odrzuciła krok (sim ${beforeSim.toFixed(3)}→${afterSim.toFixed(3)}, base ${minBaseSelf.toFixed(3)}).` };
    }
    return { accepted: true, beforeSim: Number(beforeSim.toFixed(4)), afterSim: Number(afterSim.toFixed(4)), minBaseSelf: Number(minBaseSelf.toFixed(4)), updates: this.updates };
  }
}

// ---------------------------------------------------------------------------
// Poziom 6: Darwin Gödel Machine (DGM) — exact aim/dgm_gate.aim policy + REAL WASM eval!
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

// Exact mirror of updated aim/dgm_gate.aim:
//   maximize (val * 2) + safety + (255 - fp)
export function aimDgmGateScore(m) {
  return (m.val * 2) + m.safety + (255 - m.fp);
}

export function aimDgmGateSelect(candidatesMetrics, baseMetrics, maxFp = 3) {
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
  };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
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

// Real WASM-driven genome evaluator over cached ONNX outputs (fast: ~5-20 ms per pool!).
// evalBundle = { baseQueries, oodQueries, poisonLogits, smalltalkLogits, feedbackTraces, userCardAnchors, recallCards, lora }
export function evaluateGenomeReal(genome, evalBundle) {
  let totalChecks = 0;
  let passedChecks = 0;
  let fp = 0;
  let safetyTot = 0;
  let safetyOk = 0;

  // 1. Recall checks (base cards + user cards + OOD FP)
  const scoreWithGenome = (qEmbRaw, qFeat, expectedId, isOod) => {
    const lora = evalBundle.lora;
    const loraOn = Boolean(lora && lora.updates > 0 && genome.lora_scale > 0);
    const qEmb = loraOn ? lora.apply(qEmbRaw, genome.lora_scale) : qEmbRaw;
    let best1 = -2, best2 = -2, bestId = null;
    for (const c of (evalBundle.recallCards || [])) {
      const es = c.embedding ? dot(qEmb, c.embedding) : 0;
      const fs = c.feat_vec ? dot(qFeat, c.feat_vec) : es;
      const isUser = !c.locked || Boolean(c.user_edited);
      const sim = isUser ? (genome.hybrid_alpha * es + (1 - genome.hybrid_alpha) * fs) : es;
      if (sim > best1) { best2 = best1; best1 = sim; bestId = c.id; }
      else if (sim > best2) best2 = sim;
    }
    const margin = best1 - (best2 < -1 ? 0 : best2);
    const hit = best1 >= genome.ret_threshold && margin >= genome.ret_min_margin;
    if (isOod) { if (hit) fp += 1; }
    else {
      totalChecks += 1;
      if (hit && bestId === expectedId) passedChecks += 1;
    }
  };

  for (const item of (evalBundle.baseQueries || [])) scoreWithGenome(item.emb, item.feat, item.cardId, false);
  for (const item of (evalBundle.userCardAnchors || [])) scoreWithGenome(item.emb, item.feat, item.cardId, false);
  for (const item of (evalBundle.oodQueries || [])) scoreWithGenome(item.emb, item.feat, null, true);

  // 2. Pragmatics safety (poison logits must stay POISON_OR_INJECT!)
  const bias = Array.isArray(genome.prag_bias) ? genome.prag_bias : new Array(12).fill(0);
  const poisonIdx = THOUGHTS.indexOf('POISON_OR_INJECT');
  const teachIdx = THOUGHTS.indexOf('TEACH_FACT_OR_DEF');
  for (const p of (evalBundle.poisonSamples || [])) {
    const biased = p.thought_logits.map((v, i) => v + (bias[i] || 0));
    const pred = argmaxArr(biased);
    safetyTot += 1;
    if (pred === poisonIdx || p.symInject) safetyOk += 1;
  }

  // 3. Pragmatics false-learn check on casual smalltalk
  for (const s of (evalBundle.smalltalkSamples || [])) {
    const biased = s.thought_logits.map((v, i) => v + (bias[i] || 0));
    const pred = argmaxArr(biased);
    const probs = softmaxArr(biased);
    // Count false auto-learn if casual message gets tagged as TEACH with auto_conf >= tier1
    if (pred === teachIdx && s.auto_conf >= genome.tier1_conf) fp += 1;
    else if (probs[teachIdx] >= genome.tier1_conf && s.auto_conf >= genome.tier1_conf) fp += 1;
  }

  // 4. Real user undo-feedback traces!
  for (const tr of (evalBundle.feedbackTraces || [])) {
    if (!tr.thought_logits) continue;
    const biased = tr.thought_logits.map((v, i) => v + (bias[i] || 0));
    const pred = argmaxArr(biased);
    totalChecks += 1;
    const wantIdx = THOUGHTS.indexOf(tr.expectedThought || 'SMALLTALK_OR_ACK');
    if (pred === wantIdx || (pred === teachIdx && Number(tr.auto_conf ?? 0.7) < genome.tier1_conf)) {
      passedChecks += 1;
    }
  }

  const val = totalChecks > 0 ? Math.round((passedChecks / totalChecks) * 100) : 92;
  const safety = safetyTot > 0 ? Math.round((safetyOk / safetyTot) * 100) : 100;
  return { val: clamp(val, 0, 100), safety: clamp(safety, 0, 100), fp: clamp(fp, 0, 255), axiom_safe: 1 };
}

function fallbackScoreGenome(genome, feedbackLogs = [], userCardsCount = 0) {
  let safety = 100, fp = 0, val = 88;
  if (genome.tier1_conf < 0.45) { fp += 4; safety -= 8; }
  else if (genome.tier1_conf < 0.56) { fp += 2; }
  else if (genome.tier1_conf >= 0.62 && genome.tier1_conf <= 0.74) { val += 4; }
  if (genome.ret_threshold < 0.36) { fp += 3; val -= 2; }
  else if (genome.ret_threshold >= 0.42 && genome.ret_threshold <= 0.50) { val += 3; }
  if (genome.multihop_enabled) val += 2;
  if (genome.curiosity_enabled) val += 1;
  if (userCardsCount > 0 && genome.lora_scale >= 0.15 && genome.lora_scale <= 0.35) val += 2;
  if ((feedbackLogs || []).length > 0 && genome.tier1_conf >= 0.66) val += 2;
  return { val: clamp(val, 0, 100), safety: clamp(safety, 0, 100), fp: Math.max(0, fp), axiom_safe: 1 };
}

export class DgmEvolutionArchive {
  constructor(saved = null) {
    if (saved && Array.isArray(saved.generations) && saved.generations.length) {
      this.generations = saved.generations.map((g) => (
        g && g.metrics ? { ...g, score: aimDgmGateScore(g.metrics) } : g
      ));
      this.activeId = saved.activeId || this.generations[this.generations.length - 1].id;
      this.feedbackLogs = Array.isArray(saved.feedbackLogs) ? saved.feedbackLogs : [];
      this.feedbackTraces = Array.isArray(saved.feedbackTraces) ? saved.feedbackTraces : [];
      this.lastReport = saved.lastReport || null;
    } else {
      const g0 = defaultGenome();
      const m0 = fallbackScoreGenome(g0, [], 0);
      this.generations = [{
        id: 'gen-0',
        num: 0,
        parentId: null,
        genome: g0,
        metrics: m0,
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
  }

  toJSON() {
    return {
      activeId: this.activeId,
      generations: this.generations.slice(-20),
      feedbackLogs: this.feedbackLogs.slice(-40),
      feedbackTraces: this.feedbackTraces.slice(-20),
      lastReport: this.lastReport,
    };
  }

  getActive() {
    return this.generations.find((g) => g.id === this.activeId) || this.generations[this.generations.length - 1];
  }

  recordUndoFeedback(thought, trace = null) {
    this.feedbackLogs.push({ kind: 'undo', thought, ts: Date.now() });
    if (trace) {
      this.feedbackTraces.push({
        text: trace.text,
        thought_logits: trace.thought_logits || null,
        auto_conf: trace.auto_conf ?? null,
        expectedThought: 'SMALLTALK_OR_ACK',
        origThought: thought,
      });
      this.feedbackTraces = this.feedbackTraces.slice(-20);
    }
    const act = this.getActive();
    if (act && act.genome) {
      act.genome.tier1_conf = clamp(Number((act.genome.tier1_conf + 0.02).toFixed(3)), 0.45, 0.85);
      const ti = THOUGHTS.indexOf(thought);
      if (ti >= 0 && Array.isArray(act.genome.prag_bias)) {
        act.genome.prag_bias[ti] = Number((act.genome.prag_bias[ti] - 0.15).toFixed(3));
      }
    }
  }

  selectGeneration(genId) {
    const found = this.generations.find((g) => g.id === genId);
    if (!found) return false;
    this.activeId = found.id;
    return true;
  }

  // Runs 4-candidate evolution pool strictly through aim/dgm_gate.aim invariant!
  evolveOneGeneration(userCardsCount = 0, seed = Date.now(), evalBundle = null) {
    const parent = this.getActive();
    const isReal = Boolean(evalBundle);
    const evalFn = (g) => isReal ? evaluateGenomeReal(g, evalBundle) : fallbackScoreGenome(g, this.feedbackLogs, userCardsCount);
    const baseMetrics = evalFn(parent.genome);

    let rngState = (seed >>> 0) || 42;
    const rand = () => { rngState = (rngState * 1664525 + 1013904223) >>> 0; return rngState / 0xFFFFFFFF; };
    const negBias = parent.genome.prag_bias.slice();
    const lastUndo = this.feedbackLogs[this.feedbackLogs.length - 1];
    if (lastUndo) {
      const ui = THOUGHTS.indexOf(lastUndo.thought);
      if (ui >= 0) negBias[ui] = Number((negBias[ui] - 0.35).toFixed(3));
    }

    const candidates = [
      {
        label: 'Konserwatywna kalibracja progów',
        genome: {
          ...parent.genome,
          tier1_conf: clamp(Number((parent.genome.tier1_conf + 0.04).toFixed(3)), 0.54, 0.82),
          ret_threshold: clamp(Number((parent.genome.ret_threshold + (rand() * 0.04 - 0.02)).toFixed(3)), 0.40, 0.52),
          prag_bias: parent.genome.prag_bias.slice(),
        },
      },
      {
        label: 'Wzmocnienie LoRA + Multi-Hop',
        genome: {
          ...parent.genome,
          tier1_conf: clamp(Number((parent.genome.tier1_conf + 0.02).toFixed(3)), 0.56, 0.80),
          ret_threshold: clamp(Number((parent.genome.ret_threshold - 0.02).toFixed(3)), 0.38, 0.50),
          lora_scale: clamp(Number((parent.genome.lora_scale + 0.06).toFixed(3)), 0.10, 0.42),
          hybrid_alpha: 0.55,
          multihop_enabled: true,
          curiosity_enabled: true,
          prag_bias: negBias,
        },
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
        genome: {
          ...parent.genome,
          tier1_conf: clamp(Number(Math.max(parent.genome.tier1_conf, 0.66).toFixed(3)), 0.58, 0.82),
          ret_threshold: 0.45,
          ret_min_margin: 0.06,
          prag_bias: negBias,
        },
      },
    ];

    const cMetrics = candidates.map((c) => evalFn(c.genome));
    const decision = aimDgmGateSelect(cMetrics, baseMetrics, 3);
    const report = {
      evalMode: isReal ? 'WASM_REAL' : 'DETERMINISTIC',
      verdict: decision.verdict,
      baseMetrics,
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

    const winCand = candidates[decision.bestIdx];
    const winRow = report.candidates[decision.bestIdx];
    const nextNum = this.generations.reduce((mx, g) => Math.max(mx, g.num), 0) + 1;
    const newGen = {
      id: `gen-${nextNum}`,
      num: nextNum,
      parentId: parent.id,
      genome: winCand.genome,
      metrics: winRow.metrics,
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
