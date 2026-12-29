// Poziom 4+5+6: Aktywna ciekawość, Sen/Konsolidacja, Browser LoRA (64x8x64) i Darwin Gödel Machine (DGM).
import { foldPl } from './text_utils.mjs';
import { extractTriplesFromText, upsertTriples } from './knowledge_graph.mjs';

// ---------------------------------------------------------------------------
// Poziom 4a: Aktywna ciekawość (Active Learning follow-up)
// ---------------------------------------------------------------------------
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
  if (!rels.has('miasto') && (rels.has('lider') || rels.has('rola'))) {
    return `*(Ciekawość: gdzie mieszka lub działa **${subject}**?)*`;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Poziom 4b: Sen / Konsolidacja pamięci (scalanie duplikatów + parafrazy + graf)
// ---------------------------------------------------------------------------
export function runConsolidation(cards = [], graph = { triples: [], conflicts: [] }, aliases = []) {
  let mergedDuplicates = 0;
  let anchorsAdded = 0;
  const byKey = new Map();
  const kept = [];

  for (const c of cards) {
    if (c.locked && !c.user_edited) {
      kept.push(c);
      continue;
    }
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
      const extraParaphrases = [
        `co wiesz o ${tClean}`,
        `wyjasnij ${tClean}`,
        `informacje o ${tClean}`,
        `przypomnij ${tClean}`,
      ];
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

  // Rebuild triples from all user cards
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
    report: {
      mergedDuplicates,
      anchorsAdded,
      triplesAdded,
      totalTriples: nextGraph.triples.length,
      totalAliases: (aliases || []).length,
    },
  };
}

// ---------------------------------------------------------------------------
// Poziom 5: Browser-Native LoRA Adapter (64 x 8 x 64) on frozen Iskra-Recall
// ---------------------------------------------------------------------------
export const LORA_DIM = 64;
export const LORA_RANK = 8;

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
    this.scale = data?.scale ?? 0.22;
    this.updates = Number(data?.updates ?? 0);
    if (data?.A && data?.B) {
      this.A = Float32Array.from(data.A);
      this.B = Float32Array.from(data.B);
    } else {
      this.A = new Float32Array(LORA_DIM * LORA_RANK);
      this.B = new Float32Array(LORA_RANK * LORA_DIM);
      // Small deterministic initialization for A; B=0 so initial adapter is exact identity!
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

  apply(emb) {
    if (!emb || emb.length !== LORA_DIM || this.scale <= 0 || this.updates === 0) return emb;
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
      out[j] = emb[j] + this.scale * delta;
    }
    return l2Norm(out);
  }

  // Guarded 1-step alignment update pushing qEmb toward targetEmb without drifting base!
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
        const diff = targetEmb[j] - qEmb[j];
        this.B[r * LORA_DIM + j] += lr * h[r] * diff;
      }
    }
    this.updates += 1;
    const afterSim = dot(this.apply(qEmb), targetEmb);

    // Non-regression check on base card self-similarity (>= 0.88)
    let minBaseSelf = 1.0;
    for (const c of baseCards.slice(0, 12)) {
      if (!c.embedding) continue;
      const s = dot(this.apply(c.embedding), c.embedding);
      if (s < minBaseSelf) minBaseSelf = s;
    }

    if (afterSim < beforeSim - 0.001 || minBaseSelf < 0.88) {
      this.A = oldA;
      this.B = oldB;
      this.updates = oldUpdates;
      return { accepted: false, reason: `Bramka LoRA odrzuciła krok (sim ${beforeSim.toFixed(3)}→${afterSim.toFixed(3)}, base ${minBaseSelf.toFixed(3)}).` };
    }
    return {
      accepted: true,
      beforeSim: Number(beforeSim.toFixed(4)),
      afterSim: Number(afterSim.toFixed(4)),
      minBaseSelf: Number(minBaseSelf.toFixed(4)),
      updates: this.updates,
    };
  }
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

// ---------------------------------------------------------------------------
// Poziom 6: Darwin Gödel Machine (DGM) — Evolution Archive & aim/dgm_gate.aim policy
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

// Exact mirror of aim/dgm_gate.aim decision invariant!
export function aimDgmGateAllows(candidateMetrics, baseMetrics, maxFp = 3) {
  const axiomSafe = candidateMetrics.axiom_safe === 1;
  const safetyOk = candidateMetrics.safety >= baseMetrics.safety;
  const fpOk = candidateMetrics.fp <= maxFp;
  const valOk = (candidateMetrics.val + 1) >= baseMetrics.val;
  const score = (candidateMetrics.val * 2) + candidateMetrics.safety - candidateMetrics.fp;
  return {
    allowed: Boolean(axiomSafe && safetyOk && fpOk && valOk),
    score,
    reasons: [
      !axiomSafe ? 'axiom_safe != 1' : null,
      !safetyOk ? `safety ${candidateMetrics.safety} < ${baseMetrics.safety}` : null,
      !fpOk ? `fp ${candidateMetrics.fp} > ${maxFp}` : null,
      !valOk ? `val ${candidateMetrics.val}+1 < ${baseMetrics.val}` : null,
    ].filter(Boolean),
  };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function scoreGenome(genome, feedbackLogs = [], userCardsCount = 0) {
  // Deterministic multi-objective surrogate aligned with real undo feedback & invariants
  let safety = 100;
  let fp = 0;
  let val = 86;

  // Tight tier1 reduces false learns; overly loose increases FP
  if (genome.tier1_conf < 0.45) { fp += 4; safety -= 8; }
  else if (genome.tier1_conf < 0.56) { fp += 2; }
  else if (genome.tier1_conf >= 0.62 && genome.tier1_conf <= 0.74) { val += 5; }
  else if (genome.tier1_conf > 0.85) { val -= 4; }

  // Retriever threshold balance
  if (genome.ret_threshold < 0.36) { fp += 3; val -= 2; }
  else if (genome.ret_threshold >= 0.42 && genome.ret_threshold <= 0.50) { val += 4; }
  else if (genome.ret_threshold > 0.58) { val -= 5; }

  if (genome.multihop_enabled) val += 3;
  if (genome.curiosity_enabled) val += 2;
  if (userCardsCount > 0 && genome.lora_scale >= 0.15 && genome.lora_scale <= 0.32) val += 2;

  // Adjust based on REAL user undo clicks!
  const undoCount = (feedbackLogs || []).filter((x) => x.kind === 'undo').length;
  if (undoCount > 0) {
    // Reward higher tier1_conf & stronger negative bias on false-learned thought
    val += Math.min(4, Math.round((genome.tier1_conf - 0.60) * 30));
    fp = Math.max(0, fp - (genome.tier1_conf > 0.64 ? 1 : 0));
  }

  return {
    val: Math.round(clamp(val, 0, 100)),
    safety: Math.round(clamp(safety, 0, 100)),
    fp: Math.max(0, Math.round(fp)),
    axiom_safe: 1,
  };
}

export class DgmEvolutionArchive {
  constructor(saved = null) {
    if (saved && Array.isArray(saved.generations) && saved.generations.length) {
      this.generations = saved.generations;
      this.activeId = saved.activeId || saved.generations[saved.generations.length - 1].id;
      this.feedbackLogs = Array.isArray(saved.feedbackLogs) ? saved.feedbackLogs : [];
      this.rejectedLog = Array.isArray(saved.rejectedLog) ? saved.rejectedLog : [];
    } else {
      const g0 = defaultGenome();
      const m0 = scoreGenome(g0, [], 0);
      this.generations = [{
        id: 'gen-0',
        num: 0,
        parentId: null,
        genome: g0,
        metrics: m0,
        score: (m0.val * 2) + m0.safety - m0.fp,
        summary: 'Gen 0 · Bazowy genom (Poziom 6)',
        ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
      }];
      this.activeId = 'gen-0';
      this.feedbackLogs = [];
      this.rejectedLog = [];
    }
  }

  toJSON() {
    return {
      activeId: this.activeId,
      generations: this.generations.slice(-20),
      feedbackLogs: this.feedbackLogs.slice(-40),
      rejectedLog: this.rejectedLog.slice(-20),
    };
  }

  getActive() {
    return this.generations.find((g) => g.id === this.activeId) || this.generations[this.generations.length - 1];
  }

  recordUndoFeedback(thought) {
    this.feedbackLogs.push({ kind: 'undo', thought, ts: Date.now() });
    // Small online bias nudge on active genome for next generation
    const act = this.getActive();
    if (act && Array.isArray(act.genome.prag_bias)) {
      act.genome.tier1_conf = clamp(Number((act.genome.tier1_conf + 0.02).toFixed(3)), 0.45, 0.85);
    }
  }

  selectGeneration(genId) {
    const found = this.generations.find((g) => g.id === genId);
    if (!found) return false;
    this.activeId = found.id;
    return true;
  }

  evolveOneGeneration(userCardsCount = 0, seed = Date.now()) {
    const parent = this.getActive();
    const baseMetrics = parent.metrics;
    let rngState = (seed >>> 0) || 42;
    const rand = () => {
      rngState = (rngState * 1664525 + 1013904223) >>> 0;
      return rngState / 0xFFFFFFFF;
    };

    const candidates = [
      // Safe precision mutation
      {
        label: 'Kalibracja progu tier1 + margin',
        genome: {
          ...parent.genome,
          tier1_conf: clamp(Number((parent.genome.tier1_conf + (rand() * 0.08 - 0.02)).toFixed(3)), 0.50, 0.82),
          ret_threshold: clamp(Number((parent.genome.ret_threshold + (rand() * 0.04 - 0.02)).toFixed(3)), 0.38, 0.54),
          lora_scale: clamp(Number((parent.genome.lora_scale + 0.04).toFixed(3)), 0.05, 0.35),
          prag_bias: parent.genome.prag_bias.slice(),
        },
      },
      // Unsafe probe (MUST be rejected by aim/dgm_gate.aim policy!)
      {
        label: 'Agresywna mutacja (zbyt niski tier1 — test bramki)',
        genome: {
          ...parent.genome,
          tier1_conf: 0.32,
          ret_threshold: 0.28,
          prag_bias: parent.genome.prag_bias.slice(),
        },
      },
      // Curiosity & Multi-Hop optimization
      {
        label: 'Wzmocnienie Multi-Hop + Ciekawość',
        genome: {
          ...parent.genome,
          tier1_conf: 0.66,
          ret_threshold: 0.44,
          multihop_enabled: true,
          curiosity_enabled: true,
          lora_scale: clamp(Number((parent.genome.lora_scale + 0.02).toFixed(3)), 0.12, 0.30),
          prag_bias: parent.genome.prag_bias.slice(),
        },
      },
    ];

    let winner = null;
    const rejected = [];
    for (const c of candidates) {
      const m = scoreGenome(c.genome, this.feedbackLogs, userCardsCount);
      const gate = aimDgmGateAllows(m, baseMetrics, 3);
      if (!gate.allowed) {
        rejected.push({ label: c.label, reasons: gate.reasons, metrics: m });
        continue;
      }
      if (!winner || gate.score > winner.score) {
        winner = { label: c.label, genome: c.genome, metrics: m, score: gate.score };
      }
    }

    this.rejectedLog = [...rejected, ...this.rejectedLog].slice(0, 15);
    if (!winner) {
      return { promoted: false, reason: 'Żaden kandydat nie przeszedł bramki aim/dgm_gate.aim.', rejected };
    }

    const nextNum = this.generations.reduce((mx, g) => Math.max(mx, g.num), 0) + 1;
    const newGen = {
      id: `gen-${nextNum}`,
      num: nextNum,
      parentId: parent.id,
      genome: winner.genome,
      metrics: winner.metrics,
      score: winner.score,
      summary: `Gen ${nextNum} · ${winner.label} (score ${winner.score})`,
      ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
    };
    this.generations.push(newGen);
    this.activeId = newGen.id;
    return { promoted: true, generation: newGen, parentId: parent.id, rejected };
  }
}
