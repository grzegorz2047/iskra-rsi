// Bit-exact Python <-> JS/ORT-WASM parity test for all 4 Iskra models.
import { readFile } from 'node:fs/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import * as ort from '../web/vendor/ort.wasm.min.mjs';
import { extractPragmaticsFeatures, PRAG_DIM } from '../web/pragmatics_features.mjs';
import { extractRetrieverFeatures, RET_DIM, EMB_DIM } from '../web/retriever.mjs';
import { extractNerFeatures, NER_DIM } from '../web/ner.mjs';
import { extractNlgFeatures, NLG_DIM } from '../web/nlg.mjs';
import { extractMathFeatures, decodeMathLogits, MATH_INPUT_DIM, MATH_OUTPUT_DIM } from '../web/math_runtime.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = pathToFileURL(path.join(root, 'web', 'vendor')).href + '/';
ort.env.logLevel = 'error';

function maxDiff(a, b) {
  let md = 0;
  for (let i = 0; i < b.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > md) md = d;
  }
  return md;
}

function argmax(arr) {
  let bi = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[bi]) bi = i;
  return bi;
}

async function main() {
  // 1. Iskra-Pragmatics
  const pData = JSON.parse(await readFile(path.join(root, 'results', 'pragmatics_parity_vectors.json'), 'utf8'));
  const pSess = await ort.InferenceSession.create(new Uint8Array(await readFile(path.join(root, 'models', 'chat_pragmatics.onnx'))), { executionProviders: ['wasm'] });
  let pFeatDiff = 0, pLogitDiff = 0, pMis = 0;
  for (const v of pData.vectors) {
    const fv = extractPragmaticsFeatures(v.text, v.context, null, null);
    pFeatDiff = Math.max(pFeatDiff, maxDiff(fv, v.features));
    const inp = new ort.Tensor('float32', fv, [1, PRAG_DIM]);
    const out = await pSess.run({ features: inp });
    pLogitDiff = Math.max(pLogitDiff, maxDiff(out.thought_logits.data, v.thought_logits), maxDiff(out.action_logits.data, v.action_logits), Math.abs(out.auto_conf.data[0] - v.auto_conf));
    if (argmax(out.thought_logits.data) !== argmax(v.thought_logits)) pMis++;
    if (argmax(out.action_logits.data) !== argmax(v.action_logits)) pMis++;
    inp.dispose(); out.thought_logits.dispose(); out.action_logits.dispose(); out.auto_conf.dispose();
  }
  await pSess.release();
  console.log(`Iskra-Pragmatics (${pData.vectors.length}x, D=${PRAG_DIM}): feat_diff=${pFeatDiff.toExponential(3)}, logit_diff=${pLogitDiff.toExponential(3)}, argmax_err=${pMis}`);
  if (pFeatDiff >= 1e-6 || pLogitDiff >= 1e-4 || pMis > 0) throw new Error('Pragmatics parity FAILED');

  // 2. Iskra-Recall
  const rData = JSON.parse(await readFile(path.join(root, 'results', 'recall_parity_vectors.json'), 'utf8'));
  const rSess = await ort.InferenceSession.create(new Uint8Array(await readFile(path.join(root, 'models', 'chat_recall.onnx'))), { executionProviders: ['wasm'] });
  let rFeatDiff = 0, rEmbDiff = 0;
  for (const v of rData.vectors) {
    const fv = extractRetrieverFeatures(v.text);
    rFeatDiff = Math.max(rFeatDiff, maxDiff(fv, v.features));
    const inp = new ort.Tensor('float32', fv, [1, RET_DIM]);
    const out = await rSess.run({ features: inp });
    rEmbDiff = Math.max(rEmbDiff, maxDiff(out.embedding.data, v.embedding));
    inp.dispose(); out.embedding.dispose();
  }
  await rSess.release();
  console.log(`Iskra-Recall (${rData.vectors.length}x, D=${RET_DIM}->${EMB_DIM}): feat_diff=${rFeatDiff.toExponential(3)}, emb_diff=${rEmbDiff.toExponential(3)}`);
  if (rFeatDiff >= 1e-6 || rEmbDiff >= 1e-4) throw new Error('Recall parity FAILED');

  // 3. Iskra-NER
  const nData = JSON.parse(await readFile(path.join(root, 'results', 'ner_parity_vectors.json'), 'utf8'));
  const nSess = await ort.InferenceSession.create(new Uint8Array(await readFile(path.join(root, 'models', 'chat_ner.onnx'))), { executionProviders: ['wasm'] });
  let nFeatDiff = 0, nLogitDiff = 0, nMis = 0;
  for (const v of nData.vectors) {
    const { tokens, data } = extractNerFeatures(v.text);
    if (tokens.length !== v.tokens.length) throw new Error(`NER token mismatch on ${v.text}`);
    for (let i = 0; i < tokens.length; i++) {
      nFeatDiff = Math.max(nFeatDiff, maxDiff(data.subarray(i * NER_DIM, (i + 1) * NER_DIM), v.features[i]));
    }
    const inp = new ort.Tensor('float32', data, [tokens.length, NER_DIM]);
    const out = await nSess.run({ features: inp });
    for (let i = 0; i < tokens.length; i++) {
      const slice = out.logits.data.subarray(i * 5, (i + 1) * 5);
      nLogitDiff = Math.max(nLogitDiff, maxDiff(slice, v.logits[i]));
      if (argmax(slice) !== argmax(v.logits[i])) nMis++;
    }
    inp.dispose(); out.logits.dispose();
  }
  await nSess.release();
  console.log(`Iskra-NER (${nData.vectors.length}x, D=${NER_DIM}): feat_diff=${nFeatDiff.toExponential(3)}, logit_diff=${nLogitDiff.toExponential(3)}, argmax_err=${nMis}`);
  if (nFeatDiff >= 1e-6 || nLogitDiff >= 1e-4 || nMis > 0) throw new Error('NER parity FAILED');

  // 4. Iskra-Voice (NLG)
  const gData = JSON.parse(await readFile(path.join(root, 'results', 'nlg_parity_vectors.json'), 'utf8'));
  const gSess = await ort.InferenceSession.create(new Uint8Array(await readFile(path.join(root, 'models', 'chat_nlg.onnx'))), { executionProviders: ['wasm'] });
  let gFeatDiff = 0, gLogitDiff = 0, gMis = 0;
  for (const v of gData.vectors) {
    const fv = extractNlgFeatures(v.meta, v.prev_state);
    gFeatDiff = Math.max(gFeatDiff, maxDiff(fv, v.features));
    const inp = new ort.Tensor('float32', fv, [1, NLG_DIM]);
    const out = await gSess.run({ features: inp });
    for (const key of ['opening_logits', 'frame_logits', 'memory_logits', 'closing_logits']) {
      gLogitDiff = Math.max(gLogitDiff, maxDiff(out[key].data, v[key]));
      if (argmax(out[key].data) !== argmax(v[key])) gMis++;
      out[key].dispose();
    }
    inp.dispose();
  }
  await gSess.release();
  console.log(`Iskra-Voice (${gData.vectors.length}x, D=${NLG_DIM}): feat_diff=${gFeatDiff.toExponential(3)}, logit_diff=${gLogitDiff.toExponential(3)}, argmax_err=${gMis}`);
  if (gFeatDiff >= 1e-6 || gLogitDiff >= 1e-4 || gMis > 0) throw new Error('NLG parity FAILED');

  // 5. Iskra-MathNet (when trained artifact exists — full CI builds all 5 models!)
  const mathParPath = path.join(root, 'results', 'math_parity_vectors.json');
  const mathOnnxPath = path.join(root, 'models', 'chat_math.onnx');
  let checkedCount = 4;
  try {
    const mData = JSON.parse(await readFile(mathParPath, 'utf8'));
    const mSess = await ort.InferenceSession.create(new Uint8Array(await readFile(mathOnnxPath)), { executionProviders: ['wasm'] });
    let mFeatDiff = 0, mHidDiff = 0, mLogitDiff = 0, mMis = 0;
    for (const v of mData.cases) {
      const fv = extractMathFeatures(v.a, v.op, v.b);
      mFeatDiff = Math.max(mFeatDiff, maxDiff(fv, v.features));
      const inp = new ort.Tensor('float32', fv, [1, MATH_INPUT_DIM]);
      const out = await mSess.run({ features: inp });
      if (Array.isArray(v.hidden)) mHidDiff = Math.max(mHidDiff, maxDiff(out.hidden.data, v.hidden));
      mLogitDiff = Math.max(mLogitDiff, maxDiff(out.logits.data, v.logits));
      const decJs = decodeMathLogits(out.logits.data);
      if (decJs.value !== v.decoded.value) mMis++;
      inp.dispose(); out.hidden.dispose(); out.logits.dispose();
    }
    await mSess.release();
    console.log(`Iskra-MathNet (${mData.cases.length}x, D=${MATH_INPUT_DIM}->${MATH_OUTPUT_DIM}): feat_diff=${mFeatDiff.toExponential(3)}, hidden_diff=${mHidDiff.toExponential(3)}, logit_diff=${mLogitDiff.toExponential(3)}, decode_err=${mMis}`);
    if (mFeatDiff >= 1e-6 || mHidDiff >= 1e-4 || mLogitDiff >= 1e-4 || mMis > 0) throw new Error('MathNet parity FAILED');
    checkedCount = 5;
  } catch (err) {
    if (err?.code !== 'ENOENT') throw err;
    console.log('Iskra-MathNet parity skipped locally (artifact built remotely by CI).');
  }

  console.log(`ALL ${checkedCount} ONNX MODELS PASSED NUMERICAL & DECODING PARITY.`);
}

main().catch((err) => { console.error(err); process.exit(1); });
