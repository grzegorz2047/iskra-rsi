// Bit-exact ES port of retriever_model.py (Iskra-Recall: chat_recall.onnx + alias expansion).
import * as ort from './vendor/ort.wasm.min.mjs';
import { foldPl, fnv1a32 } from './text_utils.mjs?v=15';

export const RET_DIM = 512;
export const EMB_DIM = 64;
export const DEFAULT_RET_THRESHOLD = 0.45;
export const DEFAULT_RET_MIN_MARGIN = 0.06;

const RET_STOPWORDS = new Set([
  'co', 'to', 'jest', 'za', 'jak', 'czy', 'gdzie', 'kiedy', 'kto', 'sie',
  'w', 'we', 'na', 'do', 'z', 'ze', 'o', 'i', 'a', 'dla', 'ten', 'ta', 'te',
  'ty', 'tu', 'tam', 'mi', 'ci', 'u', 'od', 'po', 'bez', 'ale', 'nie',
  'jaki', 'jaka', 'jakie', 'ktory', 'ktora', 'ktore', 'prosze', 'tutaj',
  'teraz', 'dzis', 'dzisiaj', 'kiedys', 'mozna', 'byles', 'byl', 'byla', 'bylo',
  'masz', 'mozesz', 'potrafisz', 'czym', 'kim', 'wiesz', 'opowiedz', 'powiedz',
]);

function addH(vec, key, weight) {
  const h = fnv1a32(key);
  const bucket = h & 511;
  const sign = ((h >>> 9) & 1) === 0 ? 1.0 : -1.0;
  vec[bucket] = Math.fround(vec[bucket] + Math.fround(sign * weight));
}

function l2NormalizeVec(vec) {
  let sq = 0.0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    sq = Math.fround(sq + Math.fround(v * v));
  }
  const nrm = Math.sqrt(sq);
  if (nrm < 1e-6) return vec;
  const inv = Math.fround(1.0 / nrm);
  for (let i = 0; i < vec.length; i++) {
    vec[i] = Math.fround(vec[i] * inv);
  }
  return vec;
}

export function extractRetrieverFeatures(text) {
  const vec = new Float32Array(RET_DIM);
  const folded = foldPl(text || '');
  const tokens = folded ? folded.split(' ') : [];
  for (const t of tokens) {
    const isS = RET_STOPWORDS.has(t);
    const cw = isS ? 0.25 : 1.0;
    const ww = isS ? 0.45 : 2.4;
    const padded = ` ${t} `;
    const n = padded.length;
    for (let i = 0; i < Math.max(0, n - 2); i++) {
      addH(vec, 'c3:' + padded.slice(i, i + 3), cw);
    }
    for (let i = 0; i < Math.max(0, n - 3); i++) {
      addH(vec, 'c4:' + padded.slice(i, i + 4), cw);
    }
    addH(vec, 'w:' + t, ww);
  }
  for (let i = 0; i < Math.max(0, tokens.length - 1); i++) {
    const t1 = tokens[i];
    const t2 = tokens[i + 1];
    const bw = (RET_STOPWORDS.has(t1) && RET_STOPWORDS.has(t2)) ? 1.4 : 1.8;
    addH(vec, 'b:' + t1 + '_' + t2, bw);
  }
  return l2NormalizeVec(vec);
}

export function expandWithAliases(text, aliases) {
  const raw = String(text ?? '');
  if (!Array.isArray(aliases) || !aliases.length) return { expanded: raw, aliasUsed: null };
  const folded = foldPl(raw);
  if (!folded) return { expanded: raw, aliasUsed: null };
  const sorted = aliases
    .filter((a) => a && a.alias && a.target)
    .slice()
    .sort((a, b) => foldPl(b.alias).length - foldPl(a.alias).length);
  let padded = ` ${folded} `;
  const used = [];
  for (const a of sorted) {
    const af = foldPl(a.alias);
    const tf = foldPl(a.target);
    if (!af || !tf || af === tf) continue;
    const needle = ` ${af} `;
    if (padded.includes(needle)) {
      padded = padded.split(needle).join(` ${tf} `);
      used.push(`${a.alias}→${a.target}`);
    }
  }
  if (!used.length) return { expanded: raw, aliasUsed: null };
  return { expanded: padded.trim(), aliasUsed: used.slice(0, 3).join(', ') };
}

function dot(a, b) {
  let s = 0.0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function scoreCards(qEmb, qFeat, qFold, cards, threshold, minMargin, hybridAlpha = 0.5) {
  if (!cards || !cards.length) {
    return { hit: false, card: null, best_card: null, top1: 0, top2: 0, margin: 0, exact: false, is_user: false, locked_axiom: false, scores: [] };
  }
  const qShortOk = qFold.length >= 2;
  const ha = Math.max(0.0, Math.min(1.0, Number(hybridAlpha ?? 0.5)));
  const arr = [];
  for (let i = 0; i < cards.length; i++) {
    const c = cards[i];
    const embSim = c.embedding ? dot(qEmb, c.embedding) : 0;
    const featSim = c.feat_vec ? dot(qFeat, c.feat_vec) : embSim;
    const isUser = !c.locked || Boolean(c.user_edited);
    const isAxiom = Boolean(c.locked_axiom);
    let exact = false;
    let axiomExact = false;
    if (qShortOk && (isUser || isAxiom) && Array.isArray(c.anchors)) {
      for (const a of c.anchors) {
        const af = foldPl(a);
        if (af && af === qFold) {
          exact = true;
          if (isAxiom) axiomExact = true;
          break;
        }
      }
    }
    const sim = exact
      ? Math.max(isAxiom ? 0.99 : 0.95, ha * embSim + (1 - ha) * featSim)
      : (isUser ? ha * embSim + (1 - ha) * featSim : embSim);
    arr.push({ sim, idx: i, exact, axiomExact, featSim, isUser });
  }
  arr.sort((a, b) => (b.axiomExact ? 1 : 0) - (a.axiomExact ? 1 : 0) || (b.exact ? 1 : 0) - (a.exact ? 1 : 0) || (b.sim - a.sim));
  const top1 = arr[0].sim;
  const idx1 = arr[0].idx;
  const ex1 = arr[0].exact;
  const feat1 = arr[0].featSim;
  const isUser1 = arr[0].isUser;
  const top2 = arr.length > 1 ? arr[1].sim : 0;
  const margin = top1 - top2;
  const baseLexOk = ex1 || isUser1 || top1 >= 0.62 || feat1 >= 0.14;
  const hit = Boolean(ex1 || (baseLexOk && top1 >= threshold && (margin >= minMargin || cards.length === 1)));
  const card = hit ? cards[idx1] : null;
  return {
    hit,
    card,
    best_card: cards[idx1],
    top1,
    top2,
    margin,
    exact: ex1,
    is_user: Boolean(hit && (!cards[idx1].locked || cards[idx1].user_edited)),
    locked_axiom: Boolean(hit && cards[idx1].locked_axiom),
    scores: arr.slice(0, 4).map((x) => ({
      id: cards[x.idx].id,
      title: cards[x.idx].title,
      score: Number(x.sim.toFixed(4)),
      exact: x.exact,
      locked: Boolean(cards[x.idx].locked),
    })),
  };
}

export class IskraRecall {
  constructor(session, indexData) {
    this.session = session;
    this.threshold = indexData?.threshold ?? DEFAULT_RET_THRESHOLD;
    this.minMargin = indexData?.min_margin ?? DEFAULT_RET_MIN_MARGIN;
    this.cards = (indexData?.cards || []).map((c) => ({
      ...c,
      embedding: c.embedding ? Float32Array.from(c.embedding) : null,
      feat_vec: c.feat_vec ? Float32Array.from(c.feat_vec) : null,
    }));
  }

  static async load(modelUrl, indexUrl) {
    const [modelResp, idxResp] = await Promise.all([fetch(modelUrl), fetch(indexUrl)]);
    if (!modelResp.ok) throw new Error(`Nie można pobrać ${modelUrl} (${modelResp.status})`);
    if (!idxResp.ok) throw new Error(`Nie można pobrać ${indexUrl} (${idxResp.status})`);
    const [buf, idxData] = await Promise.all([modelResp.arrayBuffer(), idxResp.json()]);
    const sess = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'] });
    return new IskraRecall(sess, idxData);
  }

  updateIndex(indexData) {
    if (!indexData) return;
    this.threshold = indexData.threshold ?? this.threshold;
    this.minMargin = indexData.min_margin ?? this.minMargin;
    this.cards = (indexData.cards || []).map((c) => ({
      ...c,
      embedding: c.embedding ? Float32Array.from(c.embedding) : null,
      feat_vec: c.feat_vec ? Float32Array.from(c.feat_vec) : null,
    }));
  }

  async encode(featVec) {
    const t = new ort.Tensor('float32', featVec, [1, RET_DIM]);
    const out = await this.session.run({ features: t });
    const data = Float32Array.from(out.embedding.data);
    t.dispose();
    out.embedding.dispose();
    return data;
  }

  async retrieve(query, aliases = null, opts = null) {
    const threshold = opts?.threshold ?? this.threshold;
    const minMargin = opts?.minMargin ?? this.minMargin;
    const hybridAlpha = opts?.hybridAlpha ?? 0.5;
    const lora = opts?.lora || null;
    const loraScale = Number(opts?.loraScale ?? (lora?.scale ?? 0));

    const qFeat = extractRetrieverFeatures(query);
    const qEmbRaw = await this.encode(qFeat);
    const loraActive = Boolean(lora && lora.updates > 0 && loraScale > 0);
    const qEmb = loraActive ? lora.apply(qEmbRaw, loraScale) : qEmbRaw;

    const resRaw = loraActive ? scoreCards(qEmbRaw, qFeat, foldPl(query), this.cards, threshold, minMargin, hybridAlpha) : null;
    const resOrig = scoreCards(qEmb, qFeat, foldPl(query), this.cards, threshold, minMargin, hybridAlpha);
    resOrig.alias_used = null;
    resOrig.lora_applied = loraActive;
    resOrig.lora_delta = resRaw ? Number((resOrig.top1 - resRaw.top1).toFixed(4)) : 0;

    const { expanded, aliasUsed } = expandWithAliases(query, aliases);
    if (aliasUsed) {
      const eFeat = extractRetrieverFeatures(expanded);
      const eEmbRaw = await this.encode(eFeat);
      const eEmb = loraActive ? lora.apply(eEmbRaw, loraScale) : eEmbRaw;
      const resExp = scoreCards(eEmb, eFeat, foldPl(expanded), this.cards, threshold, minMargin, hybridAlpha);
      resExp.alias_used = aliasUsed;
      resExp.lora_applied = loraActive;
      resExp.lora_delta = resOrig.lora_delta;
      if ((resExp.hit && !resOrig.hit) || (resExp.top1 > resOrig.top1 + 0.02)) {
        return resExp;
      }
      resOrig.alias_used = aliasUsed;
    }
    return resOrig;
  }
}
