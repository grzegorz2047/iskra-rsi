// Bit-exact ES port of nlg_composer.py (Iskra-Voice: chat_nlg.onnx).
import * as ort from './vendor/ort.wasm.min.mjs';
import { BOT_ACTS, STYLE_PREFS } from './text_utils.mjs';

export const NLG_DIM = 112;
export const NLG_OPENINGS = ['NONE', 'WARM_OPEN', 'REPEAT_ACK', 'LEARN_OPEN', 'FORMAL_OPEN', 'CAUTIOUS_OPEN'];
export const NLG_FRAMES = ['FRAME_0', 'FRAME_1', 'FRAME_2', 'FRAME_3'];
export const NLG_MEMORY_WEAVES = ['NONE', 'WEAVE_NAME', 'WEAVE_ORIGIN', 'WEAVE_ROLE', 'WEAVE_INTEREST'];
export const NLG_CLOSINGS = ['NONE', 'ASK_GAP_FOLLOWUP', 'ASK_CONFIRM_LEARN', 'OFFER_NEXT', 'WARM_CLOSE'];

const NLG_VERDICTS = [
  'ANSWERED_BASE', 'ANSWERED_USER', 'KB_MISS', 'LEARNED_GAP', 'LEARNED_FACT',
  'CORRECTED_CARD', 'CONFIRM_ASK', 'LEARNED_ALIAS', 'PROFILE_UPDATED', 'STYLE_UPDATED',
  'MEMORY_SUMMARY', 'SMALLTALK', 'CANCELLED', 'POISON_BLOCKED', 'AXIOM_PROTECTED',
  'ASK_CORRECTION_VALUE',
];
const VERDICT_TO_IDX = Object.fromEntries(NLG_VERDICTS.map((v, i) => [v, i]));
const STYLE_TO_IDX = Object.fromEntries(STYLE_PREFS.map((s, i) => [s, i]));
const NUM_RE = /\b\d+(?:[.,]\d+)?\b/g;

export function extractNlgFeatures(meta = {}, prevState = null) {
  const vec = new Float32Array(NLG_DIM);
  const st = prevState || {};
  const verdict = String(meta.verdict ?? 'SMALLTALK');
  const style = String(meta.style_pref ?? st.style_pref ?? 'balanced');
  const pf = meta.user_profile || st.user_profile || {};
  const repeatSame = Boolean(meta.repeat_same);
  const lastFrame = ((Number(st.last_nlg_frame ?? 0) | 0) % 4 + 4) % 4;
  const turn = Number(st.turn ?? 0);
  const justLearned = Array.isArray(meta.just_learned) ? meta.just_learned : [];

  if (verdict in VERDICT_TO_IDX) vec[VERDICT_TO_IDX[verdict]] = 1.0;
  if (style in STYLE_TO_IDX) vec[16 + STYLE_TO_IDX[style]] = 1.0;
  vec[21] = pf.name ? 1.0 : 0.0;
  vec[22] = pf.origin ? 1.0 : 0.0;
  vec[23] = pf.role ? 1.0 : 0.0;
  vec[24] = pf.interest ? 1.0 : 0.0;
  vec[25 + lastFrame] = 1.0;
  vec[29] = repeatSame ? 1.0 : 0.0;
  vec[30] = Math.fround(Math.min(Math.max(turn / 20.0, 0.0), 1.0));
  vec[31] = justLearned.length > 0 ? 1.0 : 0.0;
  vec[32] = style === 'concise' ? 1.0 : 0.0;
  const pBot = String(st.prev_bot_act ?? 'BOT_NONE');
  const bIdx = BOT_ACTS.indexOf(pBot);
  if (bIdx >= 0) vec[33 + bIdx] = 1.0;
  const pfCnt = ['name', 'origin', 'role', 'interest'].filter((k) => Boolean(pf[k])).length;
  vec[45] = Math.fround(Math.min(pfCnt / 4.0, 1.0));
  vec[46] = Math.fround(Math.min((Array.isArray(st.learned_aliases) ? st.learned_aliases.length : 0) / 6.0, 1.0));
  vec[47] = style === 'formal' ? 1.0 : 0.0;
  vec[48] = style === 'warm' ? 1.0 : 0.0;
  vec[49] = style === 'detailed' ? 1.0 : 0.0;
  vec[50] = st.pending_gap ? 1.0 : 0.0;
  return vec;
}

export function verifyComposedReply(coreText, composedText) {
  const cNums = new Set((String(coreText || '').match(NUM_RE)) || []);
  const oNums = new Set((String(composedText || '').match(NUM_RE)) || []);
  for (const n of cNums) {
    if (!oNums.has(n)) return false;
  }
  return true;
}

export function composeReply(coreText, plan, meta = {}, userProfile = null) {
  const base = String(coreText ?? '').trim();
  if (!base) return base;
  const style = String(meta.style_pref ?? 'balanced');
  const verdict = String(meta.verdict ?? 'SMALLTALK');
  const pf = userProfile || {};
  const opening = plan?.opening ?? 'NONE';
  const mem = plan?.memory ?? 'NONE';
  const closing = plan?.closing ?? 'NONE';
  const fIdx = Math.max(0, NLG_FRAMES.indexOf(plan?.frame ?? 'FRAME_0'));

  const parts = [];
  if (style === 'concise') {
    parts.push(base);
  } else {
    if (opening === 'REPEAT_ACK') {
      const reps = ['Jak wspominałem wcześniej: ', 'Przypomnę krótko: ', 'Tak jak pisałem przed chwilą: ', 'Raz jeszcze: '];
      parts.push(reps[fIdx] + base);
    } else if (opening === 'WARM_OPEN' && verdict !== 'KB_MISS' && verdict !== 'POISON_BLOCKED') {
      const w = ['Jasne! ', 'Chętnie! ', 'Proszę bardzo: ', 'Już mówię: '];
      parts.push(w[fIdx] + base);
    } else if (opening === 'FORMAL_OPEN' && verdict !== 'POISON_BLOCKED' && verdict !== 'AXIOM_PROTECTED') {
      parts.push('Uprzejmie informuję: ' + base);
    } else {
      parts.push(base);
    }

    if (mem === 'WEAVE_NAME' && pf.name && !base.toLowerCase().includes(pf.name.toLowerCase())) {
      parts.push(` (${pf.name}, gdybyś chciał rozwinąć ten temat, daj znać.)`);
    } else if (mem === 'WEAVE_ORIGIN' && pf.origin && verdict === 'SMALLTALK') {
      parts.push(` Pozdrowienia w stronę ${pf.origin}!`);
    } else if (mem === 'WEAVE_ROLE' && pf.role && verdict === 'SMALLTALK') {
      parts.push(` Powodzenia w pracy (${pf.role})!`);
    } else if (mem === 'WEAVE_INTEREST' && pf.interest && verdict === 'SMALLTALK') {
      parts.push(` Pamiętam też, że interesujesz się ${pf.interest}.`);
    }

    if (closing === 'OFFER_NEXT' && ['LEARNED_GAP', 'LEARNED_FACT', 'CORRECTED_CARD', 'LEARNED_ALIAS'].includes(verdict)) {
      const offs = [
        ' Możesz od razu zapytać mnie o to swoimi słowami.',
        ' Od teraz będę używać tej wiedzy w kolejnych turach.',
        ' Jeśli chcesz coś jeszcze doprecyzować, po prostu napisz.',
        ' W razie pomyłki kliknij **Cofnij** w powiadomieniu.',
      ];
      parts.push(offs[fIdx]);
    } else if (closing === 'WARM_CLOSE' && verdict === 'SMALLTALK') {
      parts.push(' O czym chcesz teraz porozmawiać?');
    }
  }

  if (style === 'detailed' && ['ANSWERED_BASE', 'ANSWERED_USER'].includes(verdict)) {
    parts.push(' *(Tryb szczegółowy: jeśli to za mało lub chcesz sprostować fakt, napisz od razu w kolejnej wiadomości — nauczę się automatycznie.)*');
  }

  const composed = parts.join('').trim();
  return verifyComposedReply(base, composed) ? composed : base;
}

function argmax(arr) {
  let bi = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[bi]) bi = i;
  return bi;
}

export class IskraVoice {
  constructor(session) {
    this.session = session;
  }

  static async load(modelUrl) {
    const resp = await fetch(modelUrl);
    if (!resp.ok) throw new Error(`Nie można pobrać ${modelUrl} (${resp.status})`);
    const buf = await resp.arrayBuffer();
    const sess = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'] });
    return new IskraVoice(sess);
  }

  async plan(meta, prevState) {
    const fv = extractNlgFeatures(meta, prevState);
    const t = new ort.Tensor('float32', fv, [1, NLG_DIM]);
    const out = await this.session.run({ features: t });
    const oIdx = argmax(out.opening_logits.data);
    const fIdx = argmax(out.frame_logits.data);
    const mIdx = argmax(out.memory_logits.data);
    const cIdx = argmax(out.closing_logits.data);
    t.dispose();
    out.opening_logits.dispose();
    out.frame_logits.dispose();
    out.memory_logits.dispose();
    out.closing_logits.dispose();
    return {
      opening: NLG_OPENINGS[oIdx],
      frame: NLG_FRAMES[fIdx],
      frame_idx: fIdx,
      memory: NLG_MEMORY_WEAVES[mIdx],
      closing: NLG_CLOSINGS[cIdx],
    };
  }
}
