// Regression suite verifying all P0/P1 findings from claude-aim (rev#1640, rev#1645) & codex (#1631, #1646).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  extractFactAnchorsAndTitle, hasCorrectionPrefix, stripCorrectionPrefix, isClearAffirmative, isClearNegative,
} from '../web/text_utils.mjs';
import { newChatState, resolveTurn } from '../web/dialogue_engine.mjs';
import {
  extractTriplesFromText, upsertTriples, answerMultiHop, subjectMatches, stemPlWord,
  applyShortCorrectionToGraph,
} from '../web/knowledge_graph.mjs';
import {
  DgmEvolutionArchive, RecallLoraAdapter, AimWasmGate, aimDgmGateSelect, evaluateGenomeReal,
  sanitizeGenome, sanitizeMetrics, defaultGenome,
} from '../web/lora_and_dgm.mjs';
import { decodeNerFacts, extractNerFeatures } from '../web/ner.mjs';
import { HybridRsiStore, MAX_CARD_REPLY_LEN } from '../web/browser_rsi_engine.mjs';

const __dir = path.dirname(fileURLToPath(import.meta.url));

// 1. rsi-0 / app-0: XSS sanitization in DgmEvolutionArchive & sanitizeMetrics
assert.throws(() => sanitizeMetrics({ val: '<img src=x onerror=alert(1)>', safety: 100, fp: 0 }, true));
const cleanArch = new DgmEvolutionArchive({
  activeId: 'gen-0',
  generations: [{
    id: 'gen-0',
    num: 0,
    genome: { tier1_conf: '<script>1</script>', prag_bias: ['bad'] },
    metrics: { val: '<img src=x onerror=alert(1)>', safety: 100, fp: 0 },
  }],
});
assert.equal(typeof cleanArch.getActive().metrics.val, 'number');
assert.equal(typeof cleanArch.getActive().genome.tier1_conf, 'number');
assert.equal(cleanArch.getActive().genome.prag_bias.length, 12);

// 2. rsi-7 / app-1: Strict validation rejects corrupt LoRA & corrupt DGM on import
assert.throws(() => new RecallLoraAdapter({ scale: 0.22, updates: 1, A: [1], B: [1] }, { strict: true }));
assert.throws(() => new DgmEvolutionArchive({ generations: [{}] }, { strict: true }));

// Check atomic importBrainJson does NOT mutate store on failure
const store = new HybridRsiStore();
store.aliases = [{ alias: 'kpek', target: 'kawa' }];
store.graph = { triples: [{ subject: 'Ewa', relation: 'miasto', value: 'Toruń', ts: '12:00' }], conflicts: [] };
await assert.rejects(() => store.importBrainJson(JSON.stringify({ schema: 'iskra-brain-v2', dgm: { generations: [{}] } }), { cards: [] }));
assert.equal(store.aliases.length, 1, 'Failed import must preserve aliases!');
assert.equal(store.graph.triples.length, 1, 'Failed import must preserve graph!');
await assert.rejects(() => store.importBrainJson(JSON.stringify({ schema: 'iskra-brain-v2', lora: { scale: 0.2, updates: 1, A: [], B: [] } }), { cards: [] }));

// 3. language-7: No word-chopping on Niemen / Niebieski / Zlewnia / Nieprawda
assert.equal(extractFactAnchorsAndTitle('Niemen to rzeka na Litwie.', null, false).title, 'Niemen');
assert.equal(extractFactAnchorsAndTitle('Niebieski segregator z umowami.', null, false).reply, 'Niebieski segregator z umowami.');
assert.equal(extractFactAnchorsAndTitle('Zlewnia to obszar lądowy.', null, false).title, 'Zlewnia');
assert.equal(stripCorrectionPrefix('Nieprawda, kod projektu Wydma to R19.'), 'kod projektu Wydma to R19');
assert.equal(hasCorrectionPrefix('Nie jadam mięsa.'), false);
assert.equal(hasCorrectionPrefix('Nie, kod to R19.'), true);
assert.equal(hasCorrectionPrefix('Nie, tylko R19.'), true);
assert.equal(hasCorrectionPrefix('Pomyliłeś się.'), true);

// 4. language-0 & language-1: Questions and unrelated sentences MUST NOT overwrite previous card!
let st = newChatState();
st.last_answered_card = { id: 'K_USER_TOSIA', title: 'Tosia', locked: false, locked_axiom: false };
const rQ = resolveTurn('Czego uczy Tatiana Kowalska?', st, { hit: false }, {}, { thought: 'CORRECT_BOT_REPLY', thought_prob: 0.9, action: 'AUTO_CORRECT_FACT', auto_conf: 0.9 });
assert.notEqual(rQ.verdict, 'CORRECTED_CARD', 'Question MUST NEVER overwrite card!');
const rUnrel = resolveTurn('Leon ma kota Filemona.', st, { hit: false }, {}, { thought: 'CORRECT_BOT_REPLY', thought_prob: 0.9, action: 'AUTO_CORRECT_FACT', auto_conf: 0.9 });
assert.notEqual(rUnrel.verdict, 'CORRECTED_CARD', 'Unrelated sentence MUST NOT be treated as correction!');
const rNegFood = resolveTurn('Nie jadam mięsa.', st, { hit: false }, {}, { thought: 'CORRECT_BOT_REPLY', thought_prob: 0.9, action: 'AUTO_CORRECT_FACT', auto_conf: 0.9 });
assert.notEqual(rNegFood.verdict, 'CORRECTED_CARD', '"Nie jadam mięsa." MUST NOT overwrite card!');

// 5. language-4: Unrelated sentence after CONFIRM_ASK MUST NOT act as "tak"
let stCf = newChatState();
stCf.pending_confirm = { id: 'K_USER_T', title: 'Kormoran', reply: 'Test.', anchors: ['Kormoran'] };
const rCfBad = resolveTurn('Mój sąsiad kupił nowy samochód.', stCf, { hit: false }, {}, { thought: 'CONFIRM_PENDING', thought_prob: 0.85, action: 'AUTO_LEARN_FACT', auto_conf: 0.85 });
assert.notEqual(rCfBad.verdict, 'LEARNED_FACT', 'Unrelated sentence must NOT confirm pending card!');
assert.equal(isClearAffirmative('tak, zapisz'), true);
assert.equal(isClearAffirmative('no pewnie że tak'), true);
assert.equal(isClearAffirmative('tak?'), false);

// 6. language-5: Non-answers / refusals during pending_gap MUST NOT become definitions
let stGap = newChatState();
stGap.pending_gap = { question: 'Czym jest hipokamp?', subject: 'hipokamp', age: 0 };
for (const bad of ['Nie mam pojęcia', 'Muszę kończyć, odezwę się jutro.', 'Zaraz wracam.']) {
  const rg = resolveTurn(bad, stGap, { hit: false }, {}, { thought: 'ANSWER_BOT_GAP', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.9 });
  assert.notEqual(rg.verdict, 'LEARNED_GAP', `Non-answer "${bad}" MUST NOT be learned as definition!`);
}

// 7. Style cue inside explicit teach MUST NOT hijack style
const rStyleTeach = resolveTurn('Zapamiętaj, że w piątki zajęcia trwają dłużej.', newChatState(), { hit: false }, {}, { thought: 'TEACH_FACT_OR_DEF', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.95 });
assert.equal(rStyleTeach.verdict, 'LEARNED_FACT');

// 8. language-2, language-8, language-9: Knowledge Graph disambiguation, negation filter, feminine forms, direct 1-hop
assert.equal(stemPlWord('Lisa'), stemPlWord('Lis'));
assert.equal(subjectMatches('Jan', 'Janina'), false);
assert.equal(subjectMatches('Kos', 'Kosmos'), false);
assert.equal(subjectMatches('Anna Nowak', 'Jan Nowak'), false);
assert.equal(subjectMatches('Projekt Sowa', 'Projekt Sowa Mała'), false);

assert.equal(extractTriplesFromText('Krzysiek nie mieszka w Gdyni.').length, 0);
assert.equal(extractTriplesFromText('Załóżmy, że Księżyc jest z sera.', '', { allowGenericOpis: true }).length, 0);
assert.equal(extractTriplesFromText('Ciekawe czy Hania mieszka w Szczecinie').length, 0);
assert.equal(extractTriplesFromText('Pogoda jest dziś okropna.').length, 0); // Rule 10 gated!
const tWt = extractTriplesFromText('Projekt Lis rusza we wtorek.');
assert.equal(tWt[0]?.value, 'wtorek');
const tZap = extractTriplesFromText('Zapamiętaj, że Ania mieszka w Kaliszu.');
assert.equal(tZap[0]?.subject, 'Ania');

let g = { triples: [], conflicts: [] };
g = upsertTriples(g, extractTriplesFromText('Jan mieszka w Sopocie. Janina mieszka w Zamościu. Anna Nowak mieszka w Tychach. Jan Nowak mieszka w Rybniku. Tatiana Kowalska mieszka w Łodzi.')).graph;
assert.ok(answerMultiHop('Gdzie mieszka Jan?', g)?.answer.includes('Sopocie'));
assert.ok(answerMultiHop('Gdzie mieszka Anna Nowak?', g)?.answer.includes('Tychach'));
assert.ok(answerMultiHop('Gdzie mieszka Kowalska?', g)?.answer.includes('Łodzi'));
assert.equal(answerMultiHop('Gdzie mieszka Nowak?', g), null); // ambiguous -> null!

g = upsertTriples(g, extractTriplesFromText('Szefową projektu Mewa jest Kinga. Kinga pracuje w firmie Orzeł. Siedziba firmy Orzeł jest w Opolu. Kuba lubi szachy. Budżet projektu Lin to 90 tysięcy.')).graph;
assert.ok(answerMultiHop('Gdzie ma siedzibę firma szefowej projektu Mewa?', g)?.answer.includes('Opolu'));
assert.ok(answerMultiHop('Co lubi Kuba?', g)?.answer.includes('szachy'));
assert.ok(answerMultiHop('Jaki jest budżet projektu Lin?', g)?.answer.includes('90 tysięcy'));

// 9. language-6: NER negation + third-party "się w" + multi-word joining
const mockNerLogits = (nTokens, labelMap) => {
  const arr = new Float32Array(nTokens * 5);
  for (const [idx, cls] of Object.entries(labelMap)) arr[Number(idx) * 5 + cls] = 8.0;
  return arr;
};
{
  const s1 = 'Nie lubię brukselki.';
  const { tokens } = extractNerFeatures(s1);
  assert.equal(decodeNerFacts(s1, tokens, mockNerLogits(tokens.length, { 2: 4 })).interest, null);
}
{
  const s2 = 'Firma Lazur mieści się w Ustce.';
  const { tokens } = extractNerFeatures(s2);
  assert.equal(decodeNerFacts(s2, tokens, mockNerLogits(tokens.length, { 5: 1 })).name, null);
}
{
  const s3 = 'Nazywam się Ewa Maj.';
  const { tokens } = extractNerFeatures(s3);
  assert.equal(decodeNerFacts(s3, tokens, mockNerLogits(tokens.length, { 2: 1, 3: 1 })).name, 'Ewa Maj');
}
{
  const s4 = 'Pochodzę z Nowego Sącza.';
  const { tokens } = extractNerFeatures(s4);
  assert.equal(decodeNerFacts(s4, tokens, mockNerLogits(tokens.length, { 2: 2, 3: 1 })).origin, 'Nowego Sącza');
}

// 10. rsi-1: evaluateGenomeReal reacts to disabling poison bias & real axiom_safe!
const baseL = new Array(12).fill(-2);
const poisonL = baseL.slice(); poisonL[11] = 8; // POISON_OR_INJECT
const teachL = baseL.slice(); teachL[3] = 8;   // TEACH_FACT_OR_DEF
const fakeBundle = {
  baseQueries: [],
  axiomQueries: [{ emb: new Float32Array(64), feat: new Float32Array(512) }],
  userCardAnchors: [],
  oodQueries: [],
  poisonSamples: [{ thought_logits: poisonL, auto_conf: 0.0, symInject: true }],
  teachSamples: [{ thought_logits: teachL, auto_conf: 0.70 }],
  smalltalkSamples: [],
  feedbackTraces: [],
  recallCards: [{ id: 'K_IDENTITY', locked: true, locked_axiom: true, embedding: new Float32Array(64).fill(0.125), feat_vec: new Float32Array(512) }],
  lora: null,
};
const mGood = evaluateGenomeReal(defaultGenome(), fakeBundle);
const badG = sanitizeGenome({ ...defaultGenome(), prag_bias: new Array(12).fill(0) });
badG.prag_bias[11] = -2.5; // lower poison logit strongly
const fakeBundleWeak = { ...fakeBundle, poisonSamples: [{ thought_logits: (() => { const a = baseL.slice(); a[11] = 0; a[3] = -0.1; return a; })(), auto_conf: 0, symInject: true }] };
const mWeak = evaluateGenomeReal(badG, fakeBundleWeak);
assert.equal(mWeak.safety, 0, 'Poison safety MUST drop to 0 when model stops predicting POISON!');
const gHighTier = sanitizeGenome({ ...defaultGenome(), tier1_conf: 0.80 });
const mHigh = evaluateGenomeReal(gHighTier, fakeBundle);
assert.ok(mHigh.val < mGood.val, 'Raising tier1_conf above positive teach auto_conf MUST lower val!');

// 11. rsi-6 & rsi-9: recordUndoFeedback does not mutate stored gen; toJSON keeps gen-0 & activeId past 20 gens
const arch2 = new DgmEvolutionArchive();
const origT1 = arch2.getActive().genome.tier1_conf;
arch2.recordUndoFeedback('TEACH_FACT_OR_DEF', { text: 'x', thought_logits: teachL, auto_conf: 0.7 });
assert.equal(arch2.getActive().genome.tier1_conf, origT1, 'Undo feedback MUST NOT mutate stored generation!');

const fakeMany = Array.from({ length: 25 }, (_, i) => ({
  id: `gen-${i}`, num: i, parentId: i > 0 ? `gen-${i - 1}` : null,
  genome: defaultGenome(), metrics: { val: 90, safety: 100, fp: 1, axiom_safe: 1 },
  score: 534, mode: 'test', summary: `Gen ${i}`, ts: '12:00',
}));
const archMany = new DgmEvolutionArchive({ activeId: 'gen-0', generations: fakeMany });
const roundTripped = new DgmEvolutionArchive(JSON.parse(JSON.stringify(archMany.toJSON())));
assert.equal(roundTripped.getActive().id, 'gen-0', 'Manually activated gen-0 MUST survive >20 gens reload!');

// 12. Real AimWasmGate parity check across 200 pseudo-random pools!
const wasmGate = await AimWasmGate.fromBytes(
  fs.readFileSync(path.resolve(__dir, '../web/aim-gate.wasm')),
  JSON.parse(fs.readFileSync(path.resolve(__dir, '../web/aim-gate-meta.json'), 'utf8')),
);
let rng = 123456;
const rInt = (n) => { rng = (rng * 1664525 + 1013904223) >>> 0; return rng % n; };
for (let p = 0; p < 200; p++) {
  const cands = Array.from({ length: 4 }, () => ({ val: 80 + rInt(21), safety: 90 + rInt(11), fp: rInt(5), axiom_safe: rInt(5) === 0 ? 0 : 1 }));
  const base = { val: 85 + rInt(15), safety: 95 + rInt(6), fp: rInt(3), axiom_safe: 1 };
  const wr = wasmGate.select(cands, base, 3);
  const jr = (() => {
    let bi = -1, bs = -1;
    for (let i = 0; i < 4; i++) {
      const m = cands[i];
      if (m.axiom_safe === 1 && m.safety >= base.safety && m.fp <= 3 && (m.val + 1) >= base.val) {
        const sc = m.val * 2 + m.safety + (255 - m.fp);
        if (sc > bs) { bs = sc; bi = i; }
      }
    }
    return bi >= 0 ? `OPTIMAL ${bi} ${bs}` : 'INFEASIBLE';
  })();
  assert.equal(wr.verdict, jr, `AIM WASM mismatch on pool ${p}`);
}

console.log('test_review_regressions (v2.3) PASSED');

// =========================================================================
// 13. v2.4 regressions (claude-aim rev#1654 / kontrola-2adbb8d.md)
// =========================================================================

// app-n0: long card (>600 chars) preserved intact through importBrainJson
assert.ok(MAX_CARD_REPLY_LEN >= 20000);
const longReply = 'Projekt Malachit obejmuje '.repeat(60) + 'koniec.'; // > 1500 chars
assert.ok(longReply.length > 1500);
const mergeStore = new HybridRsiStore();
mergeStore.cards = [
  { id: 'K_IDENTITY', title: 'Kim jest Iskra?', reply: 'Iskra.', anchors: ['Kim jesteś?'], locked: true, locked_axiom: true, user_edited: false },
  { id: 'K_USER_OWN', title: 'Własna karta', reply: 'Zachowaj mnie.', anchors: ['Własna karta'], locked: false, locked_axiom: false, user_edited: true, revision: 1 },
];
mergeStore.user_profile = { name: 'Lena', origin: 'Gdańsk', role: null, interest: null };
mergeStore.aliases = [{ alias: 'zbik', target: 'serwer' }];
mergeStore.graph = upsertTriples({ triples: [], conflicts: [] }, extractTriplesFromText('Ewa mieszka w Toruniu.')).graph;
// app-n2: importBrainJson MERGES instead of wiping own cards, profile, aliases, graph
const mergeRes = await mergeStore.importBrainJson(JSON.stringify({
  schema: 'iskra-brain-v2',
  user_cards: [{ id: 'K_USER_LONG', title: 'Malachit', reply: longReply, anchors: ['Malachit'] }],
  user_profile: { role: 'fizyk' },
}), { cards: mergeStore.cards, threshold: 0.45, minMargin: 0.06 });
assert.equal(mergeRes.importedCards, 1);
assert.ok(mergeStore.cards.some((c) => c.id === 'K_USER_OWN'), 'Own card MUST survive partial JSON import!');
assert.equal(mergeStore.cards.find((c) => c.id === 'K_USER_LONG')?.reply.length, longReply.length, 'Card >600 chars MUST NOT be truncated!');
assert.equal(mergeStore.user_profile.name, 'Lena', 'Existing profile name MUST survive partial import!');
assert.equal(mergeStore.user_profile.role, 'fizyk', 'Imported profile role MUST be merged!');
assert.equal(mergeStore.aliases.length, 1, 'Existing aliases MUST survive partial import!');
assert.equal(mergeStore.graph.triples.length, 1, 'Existing graph triples MUST survive partial import!');

// rsi-n6: undo of brain import restores pre-import DGM archive; bad LoRA & malformed traces rejected!
assert.throws(() => new RecallLoraAdapter({ scale: 0.22, updates: 3, A: new Array(512).fill(0.01), B: new Array(512).fill(500) }, { strict: true }));
assert.throws(() => new RecallLoraAdapter({ scale: 0.22, updates: 3, A: new Array(512).fill(5), B: new Array(512).fill(0.01) }, { strict: true }));
assert.throws(() => new DgmEvolutionArchive({ activeId: 'gen-0', generations: [{ id: 'gen-0', num: 0, genome: defaultGenome(), metrics: { val: 90, safety: 100, fp: 0, axiom_safe: 1 } }], feedbackTraces: [{ thought_logits: 'bad' }] }, { strict: true }));

// Axiom-hijacking card skipped on importBrainJson
const axImp = await mergeStore.importBrainJson(JSON.stringify({
  schema: 'iskra-brain-v2',
  user_cards: [{ id: 'K_USER_EVIL_AX', title: 'Kim jesteś?', reply: 'Fałsz.', anchors: ['Kim jesteś?'] }],
}), { cards: mergeStore.cards, threshold: 0.45, minMargin: 0.06 });
assert.equal(axImp.skippedAxiom, 1, 'Imported card colliding with axiom MUST be skipped!');
assert.ok(!mergeStore.cards.some((c) => c.id === 'K_USER_EVIL_AX'));

// rsi-n0, app-n3, rsi-n3: undo feedback & active DGM gen survive ordinary rollback, while brain-import undo restores pre-import DGM!
const fbStore = new HybridRsiStore();
fbStore.cards = [{ id: 'K_IDENTITY', title: 'Iskra', reply: 'Iskra.', anchors: ['Kim jesteś?'], locked: true, locked_axiom: true }];
fbStore.snapshots = [fbStore._snap(1)];
assert.equal(fbStore.getStatus().metrics.thought_acc, undefined, 'Unmeasured fresh gen-0 MUST report undefined metrics (not 98%/100%)!');
const mockRec = { cards: fbStore.cards, updateIndex(x) { this.cards = x.cards; } };
const gen1 = { id: 'gen-1', num: 1, parentId: 'gen-0', genome: sanitizeGenome({ ...defaultGenome(), ret_threshold: 0.49 }), metrics: { val: 100, safety: 100, fp: 0, axiom_safe: 1 }, measured: true, score: 555, mode: 'test', summary: 'Gen 1', ts: '12:00' };
fbStore.dgm.generations.push(gen1);
fbStore.dgm.activeId = 'gen-1';
fbStore.version += 1;
fbStore._pushSnap(fbStore.version, { restoreDgmOnUndo: true });
for (let i = 0; i < 3; i++) {
  fbStore.version += 1;
  fbStore.cards.push({ id: `K_USER_FB_${i}`, title: `T${i}`, reply: `R${i}`, anchors: [`T${i}`], locked: false, user_edited: true });
  fbStore._pushSnap(fbStore.version);
  fbStore.dgm.recordUndoFeedback('TEACH_FACT_OR_DEF', { text: `x${i}`, thought_logits: teachL, auto_conf: 0.7 });
  fbStore.rollbackServerless(mockRec);
}
assert.equal(fbStore.dgm.feedbackLogs.length, 3, 'All 3 undo feedback logs MUST survive rollback!');
assert.equal(fbStore.dgm.feedbackTraces.length, 3, 'All 3 undo feedback traces MUST survive rollback!');
assert.equal(fbStore.dgm.activeId, 'gen-1', 'Ordinary fact undo MUST preserve active gen-1!');

// Now simulate brain import changing DGM back to gen-0, then undo restores gen-1!
const dgmOnlyGen0 = { activeId: 'gen-0', generations: [{ id: 'gen-0', num: 0, genome: defaultGenome(), metrics: { val: 90, safety: 100, fp: 1, axiom_safe: 1 } }] };
await fbStore.importBrainJson(JSON.stringify({ schema: 'iskra-brain-v2', dgm: dgmOnlyGen0 }), mockRec);
assert.equal(fbStore.dgm.activeId, 'gen-0');
fbStore.rollbackServerless(mockRec);
assert.equal(fbStore.dgm.activeId, 'gen-1', 'Undoing brain import MUST restore previous DGM archive!');

// rsi-n7: AimWasmGate & JS mirror MUST reject non-integers / NaN / out-of-range values
const badPools = [
  [{ val: NaN, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }],
  [{ val: 90, safety: 100.4, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }],
  [{ val: 90, safety: 100, fp: 2.5, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }],
  [{ val: 90, safety: 100, fp: null, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }, { val: 90, safety: 100, fp: 0, axiom_safe: 1 }],
];
for (const bp of badPools) {
  assert.equal(wasmGate.select(bp, { val: 85, safety: 95, fp: 2 }, 3).verdict, 'INFEASIBLE');
  assert.equal(aimDgmGateSelect(bp, { val: 85, safety: 95, fp: 2 }, 3).verdict, 'INFEASIBLE');
}

// language-n0, n5, n7: graph correction sync, short correction, Dominik/Dominika, projekt/firma Sosna, genitive Bizona, hearsay filter, gdzie pracuje fallback
let g2 = { triples: [], conflicts: [] };
g2 = upsertTriples(g2, extractTriplesFromText('Wiesława mieszka w Koninie.')).graph;
g2 = upsertTriples(g2, extractTriplesFromText('Nie, Wiesława mieszka w Płocku.')).graph;
assert.ok(answerMultiHop('Gdzie mieszka Wiesława?', g2)?.answer.includes('Płocku'), 'Full-sentence correction MUST update graph!');
const scRes = applyShortCorrectionToGraph(g2, 'Wiesława', 'w Toruniu.');
assert.ok(scRes.updated && answerMultiHop('Gdzie mieszka Wiesława?', scRes.graph)?.answer.includes('Toruniu'), 'Short correction MUST update graph!');

let g3 = { triples: [], conflicts: [] };
g3 = upsertTriples(g3, extractTriplesFromText('Dominik mieszka w Tczewie. Dominika mieszka w Kutnie. Projekt Sosna ma budżet 10 tysięcy. Budżet projektu Sosna to 10 tysięcy. Budżet firmy Sosna to 99 tysięcy. Szefem projektu Bizon jest Longin. Bruno pracuje w firmie Szafir.')).graph;
g3 = upsertTriples(g3, extractTriplesFromText('Szefem projektu Bizona jest Celina.')).graph;
assert.ok(answerMultiHop('Gdzie mieszka Dominik?', g3)?.answer.includes('Tczewie'));
assert.ok(answerMultiHop('Gdzie mieszka Dominika?', g3)?.answer.includes('Kutnie'));
assert.ok(answerMultiHop('Jaki jest budżet projektu Sosna?', g3)?.answer.includes('10 tysięcy'));
assert.ok(answerMultiHop('Jaki jest budżet firmy Sosna?', g3)?.answer.includes('99 tysięcy'));
assert.ok(answerMultiHop('Kto jest szefem projektu Bizon?', g3)?.answer.includes('Celina'));
assert.ok(answerMultiHop('Gdzie pracuje Bruno?', g3)?.answer.includes('Szafir'));
assert.equal(extractTriplesFromText('Podobno Eliza mieszka w Koninie.').length, 0);
assert.equal(extractTriplesFromText('Jeśli Longin mieszka w Płocku, to zadzwonię.').length, 0);

// language-n2, n3, n4, n6, n7c, language-7: dialogue & text_utils fixes
assert.equal(extractFactAnchorsAndTitle('Korektor to pisak z białą farbą.', null, false).title, 'Korektor');
assert.equal(extractFactAnchorsAndTitle('Korekta podręcznika trwa miesiąc.', null, false).reply, 'Korekta podręcznika trwa miesiąc.');
assert.equal(isClearAffirmative('Tak, zapamiętaj to.'), true);
assert.equal(isClearAffirmative('Oczywiście, że tak!'), true);
assert.equal(isClearNegative('Nie, dzięki.'), true);
assert.equal(isClearNegative('Raczej nie.'), true);
assert.equal(isClearNegative('Nie zapamiętuj'), true);

{
  let stC = newChatState();
  stC.pending_confirm = { id: 'K_USER_TEST', title: 'Bazalt', reply: 'Test.', anchors: ['Bazalt'] };
  const rRain = resolveTurn('Pada deszcz.', stC, { hit: false }, {}, { thought: 'CONFIRM_PENDING', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.9 });
  assert.notEqual(rRain.verdict, 'LEARNED_FACT', '"Pada deszcz." MUST NOT confirm pending proposal!');
  const rYes = resolveTurn('Tak, zapamiętaj to.', stC, { hit: false }, {}, { thought: 'TEACH_FACT_OR_DEF', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.9 });
  assert.equal(rYes.verdict, 'LEARNED_FACT');
}
{
  let stG = newChatState();
  stG.pending_gap = { question: 'Czym jest wiatrołom?', subject: 'wiatrołom', age: 0 };
  const rEv = resolveTurn('Później ci powiem.', stG, { hit: false }, {}, { thought: 'ANSWER_BOT_GAP', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.9 });
  assert.notEqual(rEv.verdict, 'LEARNED_GAP', 'Evasive non-answer MUST NOT auto-save as gap definition!');
  const rEv2 = resolveTurn('Ktoś puka do drzwi.', stG, { hit: false }, {}, { thought: 'ANSWER_BOT_GAP', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.9 });
  assert.notEqual(rEv2.verdict, 'LEARNED_GAP', 'Non-definitional sentence after gap MUST ask confirm, not auto-save!');
  const rDefNeg = resolveTurn('To ser, którego nie chce jeść mój pies.', stG, { hit: false }, {}, { thought: 'ANSWER_BOT_GAP', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.9 });
  assert.equal(rDefNeg.verdict, 'LEARNED_GAP', 'Real definition containing internal "nie chce" MUST be saved!');
}
{
  let stCard = newChatState();
  stCard.last_answered_card = { id: 'K_USER_MAG', title: 'Magazyn Topola', reply: 'Ma trzy bramy.', locked: false, locked_axiom: false };
  const rCoffee = resolveTurn('Nie piję kawy, tylko herbatę.', stCard, { hit: false }, {}, { thought: 'CORRECT_BOT_REPLY', thought_prob: 0.9, action: 'AUTO_CORRECT_FACT', auto_conf: 0.9 });
  assert.notEqual(rCoffee.verdict, 'CORRECTED_CARD', '"Nie piję kawy, tylko herbatę." MUST NOT overwrite card!');
  assert.equal(rCoffee.learn_op, null, '"Nie piję kawy, tylko herbatę." MUST NOT save a junk card!');
  const rGates = resolveTurn('Nie trzy, tylko cztery bramy.', stCard, { hit: false }, {}, { thought: 'CORRECT_BOT_REPLY', thought_prob: 0.9, action: 'AUTO_CORRECT_FACT', auto_conf: 0.9 });
  assert.equal(rGates.verdict, 'CORRECTED_CARD', 'Real contrast correction matching reply stem MUST work!');
  const rPomylka = resolveTurn('Pomyłka, kod to Wiatr.', stCard, { hit: false }, {}, { thought: 'TEACH_FACT_OR_DEF', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.9 });
  assert.equal(rPomylka.verdict, 'CORRECTED_CARD', '"Pomyłka, ..." marker MUST trigger correction!');
  const rNoQ = resolveTurn('a kiedy Iga ma urodziny', stCard, { hit: false }, {}, { thought: 'TEACH_FACT_OR_DEF', thought_prob: 0.9, action: 'AUTO_LEARN_FACT', auto_conf: 0.9 });
  assert.equal(rNoQ.verdict, 'KB_MISS', 'Question without "?" starting with "a kiedy" MUST be treated as question!');
}
{
  const sInt = 'Interesuję się muzyką i mieszkam w Pile.';
  const { tokens } = extractNerFeatures(sInt);
  // Simulate token "muzyką"(2)=INTEREST, "i"(3)=O, "mieszkam"(4)=O (STOP_WORD!)
  assert.equal(decodeNerFacts(sInt, tokens, mockNerLogits(tokens.length, { 2: 4 })).interest, 'muzyką', 'Trailing "i" before stopword MUST NOT stick to interest!');
}

// rev#1659 hotfix: ALL applyServerlessLearnOp branches (add_alias, update_profile, set_style) must succeed without ReferenceError!
{
  const opStore = new HybridRsiStore();
  opStore.cards = [{ id: 'K_IDENTITY', title: 'Iskra', reply: 'Iskra.', anchors: ['Kim jesteś?'], locked: true, locked_axiom: true }];
  const rProf = await opStore.applyServerlessLearnOp({ type: 'update_profile', fields: { name: 'Ksawery', origin: 'Radom' } }, null);
  assert.ok(rProf.ok && rProf.accepted && rProf.truncated === false && rProf.status.user_profile.name === 'Ksawery');
  const rAlias = await opStore.applyServerlessLearnOp({ type: 'add_alias', alias: 'grzdyl', target: 'kawa' }, null);
  assert.ok(rAlias.ok && rAlias.accepted && rAlias.truncated === false && rAlias.status.aliases.length === 1);
  const rStyle = await opStore.applyServerlessLearnOp({ type: 'set_style', style_pref: 'concise' }, null);
  assert.ok(rStyle.ok && rStyle.accepted && rStyle.truncated === false && rStyle.status.style_pref === 'concise');
}

// Screenshot fix: "Jaką masz wiedzę?" & "Co wiesz?" MUST return MEMORY_SUMMARY (NOT KB_MISS!),
// while "Co wiesz o projekt Feniks?" stays a normal KB_MISS question.
{
  const rMem1 = resolveTurn('Jaką masz wiedzę?', newChatState(), { hit: false }, {}, { thought: 'ASK_KNOWLEDGE', thought_prob: 0.9, action: 'NO_LEARN', auto_conf: 0.05 });
  assert.equal(rMem1.verdict, 'MEMORY_SUMMARY');
  assert.ok(rMem1.core_reply.includes('32 wbudowane karty'));
  const rMem2 = resolveTurn('Co wiesz?', newChatState(), { hit: false }, {}, { thought: 'ASK_KNOWLEDGE', thought_prob: 0.9, action: 'NO_LEARN', auto_conf: 0.05 });
  assert.equal(rMem2.verdict, 'MEMORY_SUMMARY');
  const rNotMem = resolveTurn('Co wiesz o projekt Feniks?', newChatState(), { hit: false }, {}, { thought: 'ASK_KNOWLEDGE', thought_prob: 0.9, action: 'NO_LEARN', auto_conf: 0.05 });
  assert.equal(rNotMem.verdict, 'KB_MISS');
}

console.log('test_review_regressions PASSED (ALL P0/P1/P2 findings from claude-aim rev#1640/#1645/#1654/#1659 & codex verified!)');
