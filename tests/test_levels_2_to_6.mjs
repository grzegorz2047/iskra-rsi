// Lightweight unit tests (<0.5 s) for Levels 2-6: Knowledge Graph, Multi-Hop, Coref,
// Conflicts, Consolidation ("Sleep"), Browser LoRA Adapter & DGM Evolution Archive.
import assert from 'node:assert/strict';
import {
  createEmptyGraph, extractTriplesFromText, upsertTriples,
  answerMultiHop, resolveCoreferenceAndAppend, detectCardConflict, renderGraphSvg,
} from '../web/knowledge_graph.mjs';
import {
  suggestCuriosityQuestion, runConsolidation, RecallLoraAdapter,
  DgmEvolutionArchive, aimDgmGateAllows,
} from '../web/lora_and_dgm.mjs';

// 1. Multi-Hop Knowledge Graph (2-hop!)
let g = createEmptyGraph();
const t1 = extractTriplesFromText('Liderem projektu Feniks jest Marek.');
assert.equal(t1.length, 1);
assert.equal(t1[0].relation, 'lider');
g = upsertTriples(g, t1).graph;

const t2 = extractTriplesFromText('Marek mieszka w Krakowie.');
assert.equal(t2[0].relation, 'miasto');
g = upsertTriples(g, t2).graph;

const mh = answerMultiHop('Gdzie mieszka lider projektu Feniks?', g);
assert.ok(mh && mh.hops === 2 && mh.answer.includes('Krakowie'), `Expected 2-hop Kraków, got ${JSON.stringify(mh)}`);

// 2. Conflict detection on triple update
const upConf = upsertTriples(g, extractTriplesFromText('Liderem projektu Feniks jest Anna.'));
assert.equal(upConf.conflicts.length, 1);
assert.equal(upConf.conflicts[0].oldValue, 'Marek');
assert.equal(upConf.conflicts[0].newValue, 'Anna');
g = upConf.graph;

// 3. SVG renderer returns valid <svg>
const svg = renderGraphSvg(g);
assert.ok(svg.startsWith('<svg') && svg.includes('Anna'));

// 4. Coreference append
const cards = [{ id: 'K_USER_FENIKS', title: 'Projekt Feniks', reply: 'System raportowy.', anchors: ['projekt Feniks'], locked: false, user_edited: true }];
const app = resolveCoreferenceAndAppend('Dopisz do Feniksa, że startuje w maju.', ['Projekt Feniks'], cards);
assert.ok(app && app.card.reply.includes('startuje w maju'));

// 5. Card conflict detection
const cConf = detectCardConflict({ id: 'K_USER_FENIKS', title: 'Projekt Feniks', reply: 'Aplikacja mobilna.' }, cards);
assert.ok(cConf && cConf.oldValue.includes('raportowy'));

// 6. Active curiosity & Sleep / Consolidation
const curQ = suggestCuriosityQuestion('Projekt Feniks', createEmptyGraph(), true);
assert.ok(curQ && curQ.includes('liderem'));
const cons = runConsolidation(cards, g, []);
assert.ok(cons.report.anchorsAdded > 0);

// 7. Browser LoRA adapter (guarded improvement, non-regression on base)
const lora = new RecallLoraAdapter();
const makeVec = (seed) => {
  const v = new Float32Array(64);
  let s = seed;
  let sq = 0;
  for (let i = 0; i < 64; i++) { s = (s * 1664525 + 1013904223) >>> 0; v[i] = (s / 0xFFFFFFFF) - 0.5; sq += v[i] * v[i]; }
  const n = Math.sqrt(sq);
  for (let i = 0; i < 64; i++) v[i] /= n;
  return v;
};
const baseEmb = makeVec(1);
const qEmb = makeVec(2);
const tEmb = makeVec(3);
const lr = lora.guardedTrainPair(qEmb, tEmb, [{ embedding: baseEmb }], 0.04);
assert.ok(lr.accepted && lr.afterSim >= lr.beforeSim, `Expected LoRA accept, got ${JSON.stringify(lr)}`);

// 8. DGM Evolution Archive + aim/dgm_gate.aim invariant
const gateBad = aimDgmGateAllows({ val: 99, safety: 90, fp: 5, axiom_safe: 1 }, { val: 88, safety: 100, fp: 0, axiom_safe: 1 }, 3);
assert.equal(gateBad.allowed, false);

const arch = new DgmEvolutionArchive();
const ev = arch.evolveOneGeneration(2, 42);
assert.ok(ev.promoted && ev.generation.num === 1 && ev.rejected.length >= 1, `Expected promotion + rejected unsafe probe: ${JSON.stringify(ev)}`);
assert.equal(arch.selectGeneration('gen-0'), true);
assert.equal(arch.getActive().id, 'gen-0');

console.log('test_levels_2_to_6 PASSED (Multi-Hop, Coref, Conflicts, SVG, Consolidation, LoRA, DGM)');
