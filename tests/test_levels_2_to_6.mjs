// Unit tests (<0.5 s) for Levels 2-6: 2/3-Hop Knowledge Graph, Polish inflection,
// Coref, Conflicts, SVG, Consolidation ("Sleep"), Browser LoRA Adapter & aim/dgm_gate.aim DGM Archive.
import assert from 'node:assert/strict';
import {
  createEmptyGraph, stemPlWord, extractTriplesFromText, upsertTriples,
  answerMultiHop, resolveCoreferenceAndAppend, detectCardConflict, renderGraphSvg,
} from '../web/knowledge_graph.mjs';
import {
  suggestCuriosityQuestion, runConsolidation, RecallLoraAdapter,
  DgmEvolutionArchive, aimDgmGateSelect,
} from '../web/lora_and_dgm.mjs';

// 0. Polish inflection stemming (general suffix rules, no entity lists)
assert.equal(stemPlWord('Feniksa'), stemPlWord('Feniks'));
assert.equal(stemPlWord('Krakowie'), stemPlWord('Krakowa'));

// 1. 2-Hop & 3-Hop Knowledge Graph + multi-sentence extraction!
let g = createEmptyGraph();
const multi = extractTriplesFromText(
  'Liderem projektu Feniks jest Marek. Marek pracuje w firmie Nova. Siedziba firmy Nova jest w Gdańsku.',
);
assert.equal(multi.length, 3, `Expected 3 triples from multi-sentence, got ${JSON.stringify(multi)}`);
g = upsertTriples(g, multi).graph;

const mh3 = answerMultiHop('Gdzie ma siedzibę firma lidera projektu Feniks?', g);
assert.ok(mh3 && mh3.hops === 3 && mh3.answer.includes('Gdańsku'), `Expected 3-hop Gdańsku, got ${JSON.stringify(mh3)}`);

const mh2f = answerMultiHop('W jakiej firmie pracuje lider Feniksa?', g);
assert.ok(mh2f && mh2f.hops === 2 && mh2f.answer.includes('Nova'), `Expected 2-hop Nova, got ${JSON.stringify(mh2f)}`);

// 2. Conflict detection on triple update
const upConf = upsertTriples(g, extractTriplesFromText('Liderem projektu Feniks jest Anna.'));
assert.equal(upConf.conflicts.length, 1);
assert.equal(upConf.conflicts[0].oldValue, 'Marek');
assert.equal(upConf.conflicts[0].newValue, 'Anna');
g = upConf.graph;

// 3. SVG renderer returns valid <svg>
const svg = renderGraphSvg(g);
assert.ok(svg.startsWith('<svg') && svg.includes('Anna'));

// 4. Coreference append with inflection ("Feniksa")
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

// 7. Browser LoRA adapter (guarded improvement + scale override)
const lora = new RecallLoraAdapter();
const makeVec = (seed) => {
  const v = new Float32Array(64);
  let s = seed, sq = 0;
  for (let i = 0; i < 64; i++) { s = (s * 1664525 + 1013904223) >>> 0; v[i] = (s / 0xFFFFFFFF) - 0.5; sq += v[i] * v[i]; }
  const n = Math.sqrt(sq);
  for (let i = 0; i < 64; i++) v[i] /= n;
  return v;
};
const baseEmb = makeVec(1);
const qEmb = makeVec(2);
const tEmb = makeVec(3);
const lr = lora.guardedTrainPair(qEmb, tEmb, [{ embedding: baseEmb }], 0.04);
assert.ok(lr.accepted && lr.afterSim >= lr.beforeSim);
const zeroScaled = lora.apply(qEmb, 0.0);
assert.equal(zeroScaled[0], qEmb[0]);

// 8. Updated aim/dgm_gate.aim invariant (255 - fp natural scale + REAL AimWasmGate + anti-drift!)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { AimWasmGate } from '../web/lora_and_dgm.mjs';

const __dir = path.dirname(fileURLToPath(import.meta.url));
const gate = aimDgmGateSelect([
  { val: 95, safety: 100, fp: 3, axiom_safe: 1 },
  { val: 95, safety: 100, fp: 2, axiom_safe: 1 },
  { val: 95, safety: 100, fp: 0, axiom_safe: 1 },
  { val: 99, safety: 90, fp: 0, axiom_safe: 1 },
], { val: 90, safety: 100, fp: 1, axiom_safe: 1 }, 3);
assert.equal(gate.verdict, 'OPTIMAL 2 545');

// Real compiled AIM WASM gate matches JS mirror identically!
const wasmPath = path.resolve(__dir, '../web/aim-gate.wasm');
const metaPath = path.resolve(__dir, '../web/aim-gate-meta.json');
assert.ok(fs.existsSync(wasmPath) && fs.existsSync(metaPath), 'Expected compiled web/aim-gate.wasm & meta');
const wasmGate = await AimWasmGate.fromBytes(fs.readFileSync(wasmPath), JSON.parse(fs.readFileSync(metaPath, 'utf8')));
const wasmRes = wasmGate.select([
  { val: 95, safety: 100, fp: 3, axiom_safe: 1 },
  { val: 95, safety: 100, fp: 2, axiom_safe: 1 },
  { val: 95, safety: 100, fp: 0, axiom_safe: 1 },
  { val: 99, safety: 90, fp: 0, axiom_safe: 1 },
], { val: 90, safety: 100, fp: 1, axiom_safe: 1 }, 3);
assert.equal(wasmRes.engine, 'AIM_WASM');
assert.equal(wasmRes.verdict, 'OPTIMAL 2 545');

// Anti-drift: fallbackScoreGenome ties on fresh archive (no strict gain) -> MUST NOT promote!
const arch = new DgmEvolutionArchive();
const evTie = arch.evolveOneGeneration(2, 42, null, wasmGate);
assert.equal(evTie.promoted, false, 'Anti-drift: equal score must NOT promote!');
assert.equal(evTie.report.gateEngine, 'AIM_WASM');
assert.equal(evTie.report.candidates.length, 4);
assert.ok(evTie.rejected.length >= 1);

console.log('test_levels_2_to_6 PASSED (3-Hop, Inflection, Coref, Conflicts, SVG, Consolidation, LoRA, AIM-WASM-DGM)');
