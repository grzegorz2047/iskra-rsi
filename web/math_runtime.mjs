// Hybrid Math Runtime for Iskra Chat-RSI v2.8:
// 1. Safe deterministic recursive-descent math parser & evaluator (zero eval/Function).
// 2. Polish verbal & symbolic math detector (blocks dates, ranges, phones, IPs, codes, 3-Hop, injection).
// 3. Learned RSI formulas, rates & unit converters (forward & inverse linear + unit conversion).
// 4. Research-mode ONNX client for Iskra-MathNet (chat_math.onnx) + MathHeadAdapter
//    with normalized SGD, 16-case sanity probe gate & 180-pair wide non-regression guard.
import { foldPl, detectInjection, hasExplicitTeachMarker } from './text_utils.mjs?v=18';

export const MATH_INPUT_DIM = 43;
export const MATH_HIDDEN2 = 96;
export const MATH_OUTPUT_DIM = 42;
const MAX_EXPR_LEN = 160;
const MAX_TOKENS = 64;
const MAX_DEPTH = 16;
const MAX_EXP = 1000;

const OP_TO_IDX = { '+': 0, '-': 1, '*': 2 };
const HEAD_SLICES = [
  [0, 10],
  [10, 20],
  [20, 30],
  [30, 40],
  [40, 42],
];

// 16 verified arithmetic sanity probes (a, op, b, exact) guarding online MathHeadAdapter updates.
export const MATH_SANITY_PROBES = [
  [2, '+', 2, 4],
  [5, '+', 3, 8],
  [9, '+', 8, 17],
  [14, '+', 25, 39],
  [45, '+', 37, 82],
  [80, '+', 19, 99],
  [9, '-', 4, 5],
  [20, '-', 7, 13],
  [50, '-', 18, 32],
  [15, '-', 28, -13],
  [81, '-', 81, 0],
  [3, '*', 4, 12],
  [7, '*', 8, 56],
  [9, '*', 9, 81],
  [10, '*', 12, 120],
  [0, '*', 57, 0],
];

export function formatPlNumber(n) {
  if (!Number.isFinite(n)) return String(n);
  if (Object.is(n, -0) || n === 0) return '0';
  if (Number.isSafeInteger(n)) return String(n);
  const rounded = Number(n.toPrecision(15));
  const s = String(rounded);
  return s.replace('.', ',');
}

const PL_DIACRITIC_MAP = {
  ą: 'a', ć: 'c', ę: 'e', ł: 'l', ń: 'n', ó: 'o', ś: 's', ź: 'z', ż: 'z',
  Ą: 'a', Ć: 'c', Ę: 'e', Ł: 'l', Ń: 'n', Ó: 'o', Ś: 's', Ź: 'z', Ż: 'z',
};

// Deterministic 180-pair wide non-regression guard (60 per op) for MathHeadAdapter (net-1).
function buildWideGuardPairs() {
  const pairs = [];
  let s = 20261229 >>> 0;
  const nextInt = (max) => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s % max;
  };
  const ops = ['+', '-', '*'];
  for (const op of ops) {
    const seen = new Set();
    let tries = 0;
    while (seen.size < 60 && tries < 2000) {
      tries++;
      const a = nextInt(100);
      const b = nextInt(100);
      const key = `${a}${op}${b}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const exact = op === '+' ? a + b : (op === '-' ? a - b : a * b);
      pairs.push([a, op, b, exact]);
    }
  }
  return pairs;
}

export const WIDE_GUARD_PAIRS = buildWideGuardPairs();

function isUnsafeInt(v) {
  return Number.isInteger(v) && Math.abs(v) > Number.MAX_SAFE_INTEGER;
}

function collapseSpacedThousands(s) {
  return String(s ?? '').replace(/(?<!\d)(\d{1,3}(?: \d{3})+)(?!\d)/g, (m) => m.replaceAll(' ', ''));
}

function foldPlKeepMath(text) {
  // Convert Unicode superscripts BEFORE NFKC (kalk-9: NFKC turns '3²' into '32'!)
  const pre = String(text ?? '')
    .replace(/²/g, '^2')
    .replace(/³/g, '^3');
  let s = pre.normalize('NFKC').replace(/[\u200b-\u200f\u202a-\u202e\ufeff\u00ad]+/g, '');
  let out = '';
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    out += PL_DIACRITIC_MAP[ch] ?? ch;
  }
  return out.toLowerCase().replace(/\s+/g, ' ').trim();
}

function parsePlNumToken(raw) {
  const s = String(raw ?? '').trim().replace(/\s+/g, '').replace(',', '.');
  const v = Number(s);
  return Number.isFinite(v) ? v : null;
}

// ---------------------------------------------------------------------------
// 1. Safe recursive-descent math parser & evaluator (zero eval / Function)
// ---------------------------------------------------------------------------
function tokenizeMath(rawExpr, opts = null) {
  const allowColonDiv = opts?.allowColonDiv !== false;
  let expr = String(rawExpr ?? '')
    .trim()
    .replace(/²/g, '^2')
    .replace(/³/g, '^3')
    .replace(/[−–—]/g, '-')
    .replace(/[×·⋅]/g, '*')
    .replace(/÷/g, '/');
  if (allowColonDiv) expr = expr.replace(/:/g, '/');
  expr = collapseSpacedThousands(expr)
    .replace(/\*\*/g, '^')
    .replace(/√\s*\(/g, 'sqrt(')
    .replace(/√\s*([0-9]+(?:[.,][0-9]+)?)/g, 'sqrt($1)')
    .replace(/π/g, 'pi')
    .replace(/(\d),(\d)/g, '$1.$2');

  if (!expr) return { ok: false, error: 'Puste wyrażenie.' };
  if (expr.length > MAX_EXPR_LEN) return { ok: false, error: `Wyrażenie jest za długie (maks. ${MAX_EXPR_LEN} znaków).` };

  const tokens = [];
  let i = 0;
  while (i < expr.length) {
    const ch = expr[i];
    if (/\s/.test(ch)) { i++; continue; }
    if (/[0-9.]/.test(ch)) {
      let j = i;
      let dots = 0;
      while (j < expr.length && /[0-9.]/.test(expr[j])) {
        if (expr[j] === '.') dots++;
        j++;
      }
      if (dots > 1) return { ok: false, error: 'Nieprawidłowy format liczby.' };
      const numStr = expr.slice(i, j);
      const val = Number(numStr);
      if (!Number.isFinite(val)) return { ok: false, error: 'Liczba poza zakresem.' };
      tokens.push({ t: 'num', v: val, raw: numStr });
      i = j;
      continue;
    }
    if (/[a-zA-Z]/.test(ch)) {
      let j = i;
      while (j < expr.length && /[a-zA-Z]/.test(expr[j])) j++;
      const name = expr.slice(i, j).toLowerCase();
      if (name === 'pi') {
        tokens.push({ t: 'num', v: Math.PI, raw: 'pi' });
      } else if (name === 'sqrt' || name === 'abs' || name === 'round' || name === 'floor' || name === 'ceil') {
        tokens.push({ t: 'fn', v: name });
      } else if (name === 'z' || name === 'of') {
        tokens.push({ t: 'of', v: 'z' });
      } else {
        return { ok: false, error: `Nieznany symbol: ${name}` };
      }
      i = j;
      continue;
    }
    if ('+-*/^()%'.includes(ch)) {
      tokens.push({ t: 'sym', v: ch });
      i++;
      continue;
    }
    return { ok: false, error: `Nieobsługiwany znak: ${ch}` };
  }
  if (tokens.length > MAX_TOKENS) return { ok: false, error: `Zbyt złożone wyrażenie (maks. ${MAX_TOKENS} tokenów).` };
  return { ok: true, tokens, normalized: expr };
}

function detectSimpleBinaryOp(tokens) {
  if (tokens.length !== 3) return null;
  const [t0, t1, t2] = tokens;
  if (t0.t !== 'num' || t1.t !== 'sym' || t2.t !== 'num') return null;
  if (t1.v !== '+' && t1.v !== '-' && t1.v !== '*') return null;
  if (!Number.isInteger(t0.v) || !Number.isInteger(t2.v)) return null;
  if (t0.v < 0 || t0.v > 99 || t2.v < 0 || t2.v > 99) return null;
  if (t0.raw === 'pi' || t2.raw === 'pi') return null;
  return { a: t0.v, op: t1.v, b: t2.v };
}

export function evaluateMathExpr(rawExpr, opts = null) {
  const tk = tokenizeMath(rawExpr, opts);
  if (!tk.ok) return { ok: false, error: tk.error };
  const tokens = tk.tokens;
  const steps = [];
  let pos = 0;
  let approximate = tokens.some((t) => t.t === 'num' && t.raw !== 'pi' && !t.raw.includes('.') && !Number.isSafeInteger(t.v));

  const peek = () => tokens[pos] || null;
  const next = () => tokens[pos++] || null;

  // Depth increments ONLY on explicit nesting: '(', function call, unary +/-, and '^' (kalk-6).
  function parseExpr(depth) {
    if (depth > MAX_DEPTH) throw new Error('Zbyt głębokie zagnieżdżenie nawiasów.');
    let left = parseTerm(depth);
    while (peek()?.t === 'sym' && (peek().v === '+' || peek().v === '-')) {
      const op = next().v;
      // Check "X + P%" / "X - P%" (excluding "X + P% z Y", handled inside parsePrimary!)
      if (
        tokens[pos]?.t === 'num'
        && tokens[pos + 1]?.t === 'sym' && tokens[pos + 1].v === '%'
        && tokens[pos + 2]?.t !== 'of'
      ) {
        const pct = next().v;
        next(); // %
        const delta = left * (pct / 100);
        const res = op === '+' ? left + delta : left - delta;
        if (isUnsafeInt(left) || isUnsafeInt(res)) approximate = true;
        steps.push(`${formatPlNumber(pct)}% z ${formatPlNumber(left)} = ${formatPlNumber(delta)} → ${formatPlNumber(res)}`);
        left = res;
        continue;
      }
      const right = parseTerm(depth);
      const prev = left;
      left = op === '+' ? left + right : left - right;
      if (isUnsafeInt(prev) || isUnsafeInt(right) || isUnsafeInt(left)) approximate = true;
      steps.push(`${formatPlNumber(prev)} ${op} ${formatPlNumber(right)} = ${formatPlNumber(left)}`);
    }
    return left;
  }

  function parseTerm(depth) {
    if (depth > MAX_DEPTH) throw new Error('Zbyt głębokie zagnieżdżenie.');
    let left = parseUnary(depth);
    while (peek()?.t === 'sym' && (peek().v === '*' || peek().v === '/')) {
      const op = next().v;
      const right = parseUnary(depth);
      if (op === '/' && Math.abs(right) < 1e-300) {
        throw new Error('Nie można dzielić przez zero.');
      }
      const prev = left;
      left = op === '*' ? left * right : left / right;
      if (isUnsafeInt(prev) || isUnsafeInt(right) || isUnsafeInt(left)) approximate = true;
      steps.push(`${formatPlNumber(prev)} ${op === '*' ? '×' : '÷'} ${formatPlNumber(right)} = ${formatPlNumber(left)}`);
    }
    return left;
  }

  // Standard mathematical precedence: -2^2 === -(2^2) === -4, (-2)^2 === 4, 2^-3 === 0.125!
  function parseUnary(depth) {
    if (depth > MAX_DEPTH) throw new Error('Zbyt głębokie zagnieżdżenie.');
    if (peek()?.t === 'sym' && peek().v === '+') {
      next();
      return parseUnary(depth + 1);
    }
    if (peek()?.t === 'sym' && peek().v === '-') {
      next();
      return -parseUnary(depth + 1);
    }
    return parsePower(depth);
  }

  function parsePower(depth) {
    if (depth > MAX_DEPTH) throw new Error('Zbyt głębokie zagnieżdżenie.');
    let base = parsePrimary(depth);
    if (peek()?.t === 'sym' && peek().v === '^') {
      next();
      const exp = parseUnary(depth + 1); // right-associative, allows 2^-3
      if (Math.abs(exp) > MAX_EXP) throw new Error(`Wykładnik poza bezpiecznym zakresem (|exp| ≤ ${MAX_EXP}).`);
      if (base < 0 && !Number.isInteger(exp)) throw new Error('Pierwiastek parzysty z liczby ujemnej nie jest liczbą rzeczywistą.');
      const res = Math.pow(base, exp);
      if (!Number.isFinite(res)) throw new Error('Wynik wykroczył poza zakres liczb skończonych.');
      if (isUnsafeInt(base) || isUnsafeInt(res)) approximate = true;
      steps.push(`${formatPlNumber(base)}^${formatPlNumber(exp)} = ${formatPlNumber(res)}`);
      base = res;
    }
    return base;
  }

  function parsePrimary(depth) {
    if (depth > MAX_DEPTH) throw new Error('Zbyt głębokie zagnieżdżenie.');
    const cur = peek();
    if (!cur) throw new Error('Nieoczekiwany koniec wyrażenia.');
    if (cur.t === 'num') {
      next();
      let val = cur.v;
      // Handle "P% z <factor>" at primary precedence so "10% z 200+50" === 70 (kalk-8)!
      if (peek()?.t === 'sym' && peek().v === '%') {
        if (tokens[pos + 1]?.t === 'of') {
          next(); // %
          next(); // z
          const base = parsePower(depth + 1);
          const res = (val / 100) * base;
          if (isUnsafeInt(base) || isUnsafeInt(res)) approximate = true;
          steps.push(`${formatPlNumber(val)}% × ${formatPlNumber(base)} = ${formatPlNumber(res)}`);
          return res;
        }
        next();
        val = val / 100;
        steps.push(`${formatPlNumber(cur.v)}% = ${formatPlNumber(val)}`);
      }
      return val;
    }
    if (cur.t === 'fn') {
      const fnName = next().v;
      if (peek()?.t !== 'sym' || peek().v !== '(') {
        throw new Error(`Funkcja ${fnName} wymaga nawiasów, np. ${fnName}(144).`);
      }
      next(); // (
      const arg = parseExpr(depth + 1);
      if (peek()?.t !== 'sym' || peek().v !== ')') {
        throw new Error(`Brak zamykającego nawiasu dla ${fnName}(...).`);
      }
      next(); // )
      let res;
      if (fnName === 'sqrt') {
        if (arg < 0) throw new Error('Pierwiastek kwadratowy z liczby ujemnej nie jest liczbą rzeczywistą.');
        res = Math.sqrt(arg);
      } else if (fnName === 'abs') res = Math.abs(arg);
      else if (fnName === 'round') res = Math.round(arg);
      else if (fnName === 'floor') res = Math.floor(arg);
      else res = Math.ceil(arg);
      steps.push(`${fnName}(${formatPlNumber(arg)}) = ${formatPlNumber(res)}`);
      return res;
    }
    if (cur.t === 'sym' && cur.v === '(') {
      next();
      const val = parseExpr(depth + 1);
      if (peek()?.t !== 'sym' || peek().v !== ')') {
        throw new Error('Brak zamykającego nawiasu.');
      }
      next();
      return val;
    }
    throw new Error(`Nieoczekiwany token: ${cur.v}`);
  }

  try {
    const value = parseExpr(0);
    if (pos !== tokens.length) {
      return { ok: false, error: `Nieoczekiwany fragment wyrażenia: ${tokens[pos].v}` };
    }
    if (!Number.isFinite(value)) {
      return { ok: false, error: 'Wynik nie jest liczbą skończoną.' };
    }
    if (isUnsafeInt(value)) approximate = true;
    const cleanVal = (value === 0 || Object.is(value, -0))
      ? 0
      : (Number.isSafeInteger(value) ? value : Number(value.toPrecision(15)));
    return {
      ok: true,
      expr: tk.normalized,
      value: cleanVal,
      approximate,
      formatted: `${approximate ? '≈ ' : ''}${formatPlNumber(cleanVal)}`,
      steps: steps.slice(0, 6),
      binaryOp: detectSimpleBinaryOp(tokens),
    };
  } catch (err) {
    return { ok: false, error: String(err?.message || err) };
  }
}

// ---------------------------------------------------------------------------
// 2. Polish verbal & symbolic math detector
// ---------------------------------------------------------------------------
const PL_UNITS = {
  zero: 0, zera: 0,
  jeden: 1, jedna: 1, jedno: 1, jednego: 1,
  dwa: 2, dwie: 2, dwoch: 2, dwu: 2,
  trzy: 3, trzech: 3,
  cztery: 4, czterech: 4,
  piec: 5, pieciu: 5,
  szesc: 6, szesciu: 6,
  siedem: 7, siedmiu: 7,
  osiem: 8, osmiu: 8,
  dziewiec: 9, dziewieciu: 9,
  dziesiec: 10, dziesieciu: 10,
  jedenascie: 11, jedenastu: 11,
  dwanascie: 12, dwunastu: 12,
  trzynascie: 13, trzynastu: 13,
  czternascie: 14, czternastu: 14,
  pietnascie: 15, pietnastu: 15,
  szesnascie: 16, szesnastu: 16,
  siedemnascie: 17, siedemnastu: 17,
  osiemnascie: 18, osiemnastu: 18,
  dziewietnascie: 19, dziewietnastu: 19,
};
const PL_TENS = {
  dwadziescia: 20, dwudziestu: 20,
  trzydziesci: 30, trzydziestu: 30,
  czterdziesci: 40, czterdziestu: 40,
  piecdziesiat: 50, piecdziesieciu: 50,
  szescdziesiat: 60, szescdziesieciu: 60,
  siedemdziesiat: 70, siedemdziesieciu: 70,
  osiemdziesiat: 80, osiemdziesieciu: 80,
  dziewiecdziesiat: 90, dziewiecdziesieciu: 90,
};
const PL_HUNDREDS = {
  sto: 100, stu: 100,
  dwiescie: 200, dwustu: 200,
  trzysta: 300, trzystu: 300,
  czterysta: 400, czterystu: 400,
  piecset: 500, pieciuset: 500,
  szescset: 600, szesciuset: 600,
  siedemset: 700, siedmiuset: 700,
  osiemset: 800, osmiuset: 800,
  dziewiecset: 900, dziewieciuset: 900,
};
const PL_SPECIAL_NUM = {
  pol: 0.5, polowy: 0.5,
  poltora: 1.5, poltorej: 1.5,
  tysiac: 1000, tysiaca: 1000, tysiace: 1000, tysiecy: 1000,
};

function convertPolishNumberWords(folded) {
  const toks = folded.split(/\s+/).filter(Boolean);
  const isThousand = (w) => w === 'tysiac' || w === 'tysiaca' || w === 'tysiace' || w === 'tysiecy';
  const out = [];
  let i = 0;
  while (i < toks.length) {
    const w = toks[i];
    if (w === 'pol' || w === 'polowy' || w === 'poltora' || w === 'poltorej') {
      out.push(String(PL_SPECIAL_NUM[w]));
      i++;
      continue;
    }
    if (isThousand(w) || (w in PL_HUNDREDS) || (w in PL_TENS) || (w in PL_UNITS)) {
      let total = 0;
      let group = 0;
      let consumed = false;
      if (i < toks.length && (toks[i] in PL_HUNDREDS)) { group += PL_HUNDREDS[toks[i]]; i++; consumed = true; }
      if (i < toks.length && (toks[i] in PL_TENS)) { group += PL_TENS[toks[i]]; i++; consumed = true; }
      if (i < toks.length && (toks[i] in PL_UNITS)) {
        if (!consumed || group >= 20) {
          group += PL_UNITS[toks[i]];
          i++;
          consumed = true;
        }
      }
      if (i < toks.length && isThousand(toks[i])) {
        total += (consumed ? group : 1) * 1000;
        group = 0;
        i++;
        let subConsumed = false;
        if (i < toks.length && (toks[i] in PL_HUNDREDS)) { group += PL_HUNDREDS[toks[i]]; i++; subConsumed = true; }
        if (i < toks.length && (toks[i] in PL_TENS)) { group += PL_TENS[toks[i]]; i++; subConsumed = true; }
        if (i < toks.length && (toks[i] in PL_UNITS) && (!subConsumed || group >= 20)) {
          group += PL_UNITS[toks[i]];
          i++;
        }
      }
      out.push(String(total + group));
      continue;
    }
    out.push(w);
    i++;
  }
  return out.join(' ');
}

export function normalizePolishMathText(rawText) {
  let s = collapseSpacedThousands(foldPlKeepMath(String(rawText ?? '')));
  // Strip leading conversational question wrappers repeatedly (kalk-11)
  const leadRx = /^(?:(?:ej|hej|iskra|iskro|prosze|powiedz(?:\s+mi)?|oblicz|policz|wylicz|sprawdz|ile(?:\s+to)?(?:\s+(?:jest|wynosi|bedzie|rowna\s+sie))?|jaki\s+(?:jest|bedzie)\s+wynik(?:\s+dzialania)?|wynik(?:\s+dzialania)?|co\s+da|co\s+wyjdzie(?:\s+z)?|to|jest|wynosi|bedzie|rowna\s+sie)[,:\s]+)/i;
  for (let pass = 0; pass < 4; pass++) {
    const nextS = s.replace(leadRx, '');
    if (nextS === s) break;
    s = nextS;
  }
  s = s.replace(/[?!.=]+$/g, '').trim();

  // Convert verbal number words before operator replacements
  s = convertPolishNumberWords(s);

  // Polish operators & functions
  s = s.replace(/\bpolow[ay]\s+z\s+/g, '0.5 * ');
  s = s.replace(/\bpierwiastek(?:\s+kwadratowy)?\s+z\s+(\([^)]+\)|[^\s)]+(?:\s*[\^]\s*\d+)?)/g, 'sqrt($1)');
  s = s.replace(/\bwartosc\s+bezwzgledna\s+z\s+(\([^)]+\)|[^\s)]+)/g, 'abs($1)');
  s = s.replace(/\bdo\s+kwadratu\b/g, '^ 2');
  s = s.replace(/\bdo\s+szescianu\b/g, '^ 3');
  s = s.replace(/\bdo\s+potegi\s+/g, '^ ');
  s = s.replace(/\bpomnoz\s+([0-9.,()]+)\s+przez\s+([0-9.,()]+)/g, '$1 * $2');
  s = s.replace(/\bpodziel\s+([0-9.,()]+)\s+przez\s+([0-9.,()]+)/g, '$1 / $2');
  s = s.replace(/\bpodzielic\s+przez\b/g, '/');
  s = s.replace(/\bdodac\b|\bplus\b/g, '+');
  s = s.replace(/\bodjac\b|\bminus\b/g, '-');
  s = s.replace(/\brazy\b|\bmnozone\s+przez\b/g, '*');
  s = s.replace(/\bprocent(?:\s+ze|\s+z)?\b/g, '% z');
  s = s.replace(/\s*%\s*ze?\s+/g, '% z ');
  s = s.replace(/[×·⋅]/g, '*').replace(/[÷]/g, '/').replace(/[−–—]/g, '-');
  s = s.replace(/(\d),(\d)/g, '$1.$2');
  // Replace standalone Polish "x" multiplication between numbers
  s = s.replace(/(\d)\s*x\s*(\d)/g, '$1 * $2');
  // Clean accidental trailing "z" without operand or double "z z"
  s = s.replace(/%\s+z\s+z\s+/g, '% z ');
  s = s.replace(/%\s+z\s*$/g, '%');
  return s.trim();
}

export function detectMathToolCall(rawText) {
  const raw = String(rawText ?? '').trim();
  if (!raw || raw.length > 200 || detectInjection(raw)) return null;
  const f = foldPl(raw);

  // Exclude 3-Hop, dates, IPs, version tags, and obvious non-math prose
  if (/\b(?:3-hop|hop|wersja|wersji|ip|adres|rok|roku|urodz|telefon|numer|pesel|kod)\b/.test(f)) return null;
  if (/^\d{1,2}[./-]\d{1,2}[./-]\d{2,4}$/.test(raw)) return null;
  if (/\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b/.test(raw)) return null;
  if (/\bv\d+\.\d+\b/i.test(raw)) return null;

  const hasMathCueWord = /\b(?:policz|oblicz|wylicz|ile\s+to|dodac|plus|odjac|minus|razy|pomnoz|polow[aye]|podziel|podzielic|pierwiastek|procent|kwadratu|szescianu|potegi)\b/.test(f);
  const hasMathOpSym = /[+\-*/^%×÷√²³−–—:]|\b(?:sqrt|abs|round|floor|ceil)\s*\(/i.test(raw);
  if (!hasMathCueWord && !hasMathOpSym) return null;

  // Slash command shortcut: /calc 2+2
  const slash = raw.match(/^(?:\/(?:calc|licz|mat)|kalkulator\s*:)\s*(.{1,160})$/i);
  const isExplicitOrCued = Boolean(slash || hasMathCueWord);

  // Strict bare-input guards when user did NOT give a math cue word or slash command (kalk-1).
  if (!isExplicitOrCued) {
    const bare = raw.replace(/[?!.,;:]+$/g, '').trim();
    if (/:/.test(bare)) return null; // never parse times like "21:30" or "ratio 16:9" without cue
    if (/^\d{1,2}-\d{1,2}-\d{4}$/.test(bare) || /\b\d{1,2}-\d{1,2}-\d{4}\b/.test(bare)) return null;
    if (/^[+-]?\d+(?:[.,]\d+)?%?$/.test(bare)) return null; // bare number or "15%"
    if (/^\d+(?:-\d+){2,}$/.test(bare) || /^\d+(?:\/\d+){2,}$/.test(bare)) return null; // phones, dates
    if (/^\+?\d{1,3}(?:[\s-]\d{2,4}){2,}$/.test(bare)) return null; // phone numbers like "+48 600 700 800"
    if (/^\d{2}-\d{3}$/.test(bare)) return null; // Polish postal codes "00-950", "40-001", "62-200"
    if (/^(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}$/.test(bare)) return null; // year ranges "1939-1945"
    if (/^24\/7$/.test(bare)) return null;
    const unspacedSlash = bare.match(/^(\d+(?:[.,]\d+)?)\/(\d+(?:[.,]\d+)?)$/);
    if (unspacedSlash) {
      const a = Number(unspacedSlash[1].replace(',', '.'));
      const b = Number(unspacedSlash[2].replace(',', '.'));
      if (Number.isFinite(a) && Number.isFinite(b) && a >= 0 && b > 0 && a <= b) return null; // ratings/scores like "0/10", "7/7", "8,5/10", "9/10.", "10/10!"
    }
    const unspacedRange = bare.match(/^(\d+)-(\d+)$/);
    if (unspacedRange && Number(unspacedRange[1]) < Number(unspacedRange[2])) return null; // "7-22", "10-15"
    if (/[+\-*/^]$|^[*/^]/.test(bare)) return null; // trailing/leading binary op
    // Reject alphanumeric model/code tokens like "MiG-29", "Su-27", "COVID-19"
    if (/[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]\s*-\s*\d|\d\s*-\s*[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]/.test(bare)) return null;
  }

  const candidate = slash ? slash[1].trim() : normalizePolishMathText(raw);
  if (!candidate) return null;

  // Reject sentences with leftover unrelated natural-language words ("Mam 2 koty i 3 psy")
  const checkClean = candidate
    .replace(/\b(?:sqrt|abs|round|floor|ceil|pi|z|of)\b/g, '')
    .replace(/[0-9.+\-*/^()%×÷√²³:\s]/g, '');
  if (checkClean.length > 0) return null;

  // Reject bare trailing/leading binary operators in candidate
  if (!slash && (/[+\-*/^]$/.test(candidate.trim()) || /^[*/^]/.test(candidate.trim()))) return null;

  // Require at least one operator/function/percent or explicit slash command
  if (!slash && !/[+\-*/^%():]|\b(?:sqrt|abs|round|floor|ceil)\b/.test(candidate)) return null;
  // Require at least one digit (or pi)
  if (!/\d|\bpi\b/.test(candidate)) return null;

  return {
    tool: 'calculator',
    trigger: slash ? 'explicit' : 'auto',
    args: { expr: candidate, allowColonDiv: isExplicitOrCued },
  };
}

// ---------------------------------------------------------------------------
// 3. Learned RSI formulas, rates & unit converters
// ---------------------------------------------------------------------------
function makeFormulaId(kind, outName) {
  const slug = foldPl(outName || kind).replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 28).toUpperCase();
  return `F_${kind.toUpperCase()}_${slug || 'VAL'}`;
}

export function validateFormulaObject(f, strict = false) {
  if (!f || typeof f !== 'object') {
    if (strict) throw new Error('Uszkodzony wpis wzoru RSI.');
    return null;
  }
  const kind = f.kind;
  if (kind !== 'linear' && kind !== 'unit' && kind !== 'rate') {
    if (strict) throw new Error('Nieznany typ wzoru RSI.');
    return null;
  }
  const label = String(f.label || '').trim().slice(0, 100);
  const factor = Number(f.factor);
  const offset = Number(f.offset || 0);
  if (!label || !Number.isFinite(factor) || !Number.isFinite(offset) || Math.abs(factor) > 1e9 || Math.abs(offset) > 1e9) {
    if (strict) throw new Error('Nieprawidłowe parametry liczbowe wzoru RSI.');
    return null;
  }
  if (detectInjection(label) || detectInjection(String(f.outName || '')) || detectInjection(String(f.inName || ''))) {
    if (strict) throw new Error('Wzór RSI odrzucony przez filtr bezpieczeństwa.');
    return null;
  }
  if (foldPl(f.outName || '') === 'iskra') return null;
  if (kind === 'unit' && Math.abs(factor) < 1e-12) return null;
  return {
    id: String(f.id || makeFormulaId(kind, f.outName || label)).slice(0, 64),
    kind,
    outName: String(f.outName || '').trim().slice(0, 40),
    inName: String(f.inName || '').trim().slice(0, 40),
    factor,
    offset,
    unit: String(f.unit || '').trim().slice(0, 16),
    label,
  };
}

const KNOWN_UNITS = new Set([
  'zł', 'euro', 'usd', 'gbp', 'chf', 'korona',
  'km', 'mil', 'm', 'cm', 'mm', 'cal', 'stopa', 'jard',
  'kg', 'g', 'mg', 'tona', 'funt', 'uncja',
  'litr', 'ml', 'galon',
  'm2', 'ha', 'akr',
  'godzin', 'min', 'sek', 'dni', 'tydzień', 'miesięcy',
  'karton', 'butelka', 'paczka', 'szt',
]);

const FINANCE_OR_MATH_WORDS = /\b(?:brutto|netto|cena|koszt|podatek|vat|rabat|marza|prowizja|zysk|kwota|stawka|wynagrodzenie|pensja|temperatura|fahrenheit|celsjusz|kelwin|kelvin|pole|obwod|objetosc|srednia|predkosc|dystans|wynik|suma|roznica|wzor|rata|hurtow\w*|detaliczn\w*|napiwek|rachunek|dawka|waga)\b/;

// Build a general Polish stem regex handling common consonant alternations (g->dz, k->c, ch->sz, e.g. waga->wadze).
function polishStemRegex(word) {
  const w = foldPl(word);
  if (!w) return null;
  if (w.length < 4) return new RegExp(`(?<![a-z0-9])${escapeRegExp(w)}[a-z]*`);
  const base = w.slice(0, Math.min(6, w.length));
  const alts = [escapeRegExp(base)];
  if (w.endsWith('ga') || w.endsWith('g')) {
    const stem = w.replace(/ga?$/, '');
    if (stem.length >= 2) alts.push(`${escapeRegExp(stem)}dz`);
  } else if (w.endsWith('ka') || w.endsWith('k')) {
    const stem = w.replace(/ka?$/, '');
    if (stem.length >= 2) alts.push(`${escapeRegExp(stem)}c`);
  } else if (w.endsWith('cha') || w.endsWith('ch')) {
    const stem = w.replace(/cha?$/, '');
    if (stem.length >= 2) alts.push(`${escapeRegExp(stem)}sz`);
  }
  return new RegExp(`(?<![a-z0-9])(?:${alts.join('|')})[a-z]*`);
}

function normUnitWord(w) {
  const f = foldPl(w).replace(/[.,;!?]+$/g, '').trim();
  if (f === 'zl' || f === 'zlotych' || f === 'zlote' || f === 'zlotego' || f === 'pln') return 'zł';
  if (f === 'eur' || f === 'euro') return 'euro';
  if (f === 'usd' || f === 'dolar' || f === 'dolary' || f === 'dolarow' || f === 'dolara') return 'usd';
  if (f === 'gbp' || f === 'funt brytyjski' || f === 'szterling') return 'gbp';
  if (f === 'chf' || f === 'frank' || f === 'franki' || f === 'frankow') return 'chf';
  if (f === 'czk' || f === 'korona' || f === 'koron' || f === 'korony' || f === 'korone') return 'korona';
  if (f === 'km' || f === 'kilometr' || f === 'kilometry' || f === 'kilometrow' || f === 'kilometra') return 'km';
  if (f === 'm' || f === 'metr' || f === 'metry' || f === 'metrow' || f === 'metra') return 'm';
  if (f === 'mil' || f === 'mila' || f === 'mile' || f === 'mili') return 'mil';
  if (f === 'cm' || f === 'centymetr' || f === 'centymetry' || f === 'centymetrow' || f === 'centymetra') return 'cm';
  if (f === 'mm' || f === 'milimetr' || f === 'milimetry' || f === 'milimetrow') return 'mm';
  if (f === 'cal' || f === 'cale' || f === 'cali' || f === 'cala') return 'cal';
  if (f === 'stopa' || f === 'stopy' || f === 'stop' || f === 'ft') return 'stopa';
  if (f === 'jard' || f === 'jardy' || f === 'jardow' || f === 'yd') return 'jard';
  if (f === 'kg' || f === 'kilogram' || f === 'kilogramy' || f === 'kilogramow') return 'kg';
  if (f === 'g' || f === 'gram' || f === 'gramy' || f === 'gramow') return 'g';
  if (f === 'mg' || f === 'miligram' || f === 'miligramy' || f === 'miligramow') return 'mg';
  if (f === 't' || f === 'tona' || f === 'tony' || f === 'ton' || f === 'tone') return 'tona';
  if (f === 'funt' || f === 'funty' || f === 'funtow' || f === 'lb' || f === 'lbs') return 'funt';
  if (f === 'uncja' || f === 'uncje' || f === 'uncji' || f === 'oz') return 'uncja';
  if (f === 'l' || f === 'litr' || f === 'litry' || f === 'litrow' || f === 'litra') return 'litr';
  if (f === 'ml' || f === 'mililitr' || f === 'mililitry' || f === 'mililitrow') return 'ml';
  if (f === 'galon' || f === 'galony' || f === 'galonow') return 'galon';
  if (f === 'ha' || f === 'hektar' || f === 'hektary' || f === 'hektarow') return 'ha';
  if (f === 'akr' || f === 'akry' || f === 'akrow') return 'akr';
  if (f === 'godz' || f === 'godzin' || f === 'godzina' || f === 'godzine' || f === 'godziny' || f === 'h') return 'godzin';
  if (f === 'min' || f === 'minut' || f === 'minuta' || f === 'minuty') return 'min';
  if (f === 'sek' || f === 'sekund' || f === 'sekunda' || f === 'sekundy' || f === 's') return 'sek';
  if (f === 'dni' || f === 'dzien' || f === 'dnia') return 'dni';
  if (f === 'tydzien' || f === 'tygodnie' || f === 'tygodni' || f === 'tyg') return 'tydzień';
  if (f === 'mies' || f === 'miesiac' || f === 'miesiace' || f === 'miesiecy') return 'miesięcy';
  if (f === 'karton' || f === 'kartony' || f === 'kartonow' || f === 'kartonie') return 'karton';
  if (f === 'butelka' || f === 'butelki' || f === 'butelek' || f === 'butelce') return 'butelka';
  if (f === 'paczka' || f === 'paczki' || f === 'paczek' || f === 'paczce') return 'paczka';
  if (f === 'szt' || f === 'sztuk' || f === 'sztuka' || f === 'sztuki') return 'szt';
  return f;
}

function unitMatchesQuery(queryUnit, targetUnit) {
  if (!queryUnit || !targetUnit) return false;
  if (queryUnit === targetUnit) return true;
  const qf = foldPl(queryUnit);
  const tf = foldPl(targetUnit);
  if (qf === tf) return true;
  if (qf.length >= 3 && tf.length >= 3) {
    const qStem = qf.slice(0, Math.min(4, qf.length));
    const tStem = tf.slice(0, Math.min(4, tf.length));
    if (qf.startsWith(tStem) || tf.startsWith(qStem)) return true;
  }
  return false;
}

function escapeRegExp(s) {
  return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function stripFormulaTeachPrefix(raw) {
  return String(raw ?? '')
    .trim()
    .replace(/^(?:nie|nieprawda|zle|źle|poprawka|korekta|popraw\s+wzor|popraw\s+wzór)[,:\s—-]+/i, '')
    .replace(/^(?:zapamietaj|zapamiętaj|pamietaj|pamiętaj|zapisz|zanotuj|ucz\s+sie|ucz\s+się)(?:\s+wzor|\s+wzór|\s+regule|\s+regułę)?(?:\s*,\s*|\s+)(?:ze|że)?\s*/i, '')
    .replace(/[.!]+$/, '')
    .trim();
}

export function extractMathFormula(rawText) {
  const raw = String(rawText ?? '').trim();
  if (!raw || raw.includes('?') || detectInjection(raw)) return null;
  const hadTeachPrefix = hasExplicitTeachMarker(raw);
  const cleaned = stripFormulaTeachPrefix(raw);
  const f = collapseSpacedThousands(foldPlKeepMath(cleaned)).replace(/[.,;:!?]+$/g, '').trim();
  if (!f || /\b(?:gdyby|moze|chyba|podobno|zalozmy|ciekawe|jesli|jezeli|prawdopodobnie|nie)\b/.test(f)) return null;

  // 1) Rate: "Moja stawka godzinowa to 120 zł" / "Stawka dzienna to 900 zł"
  const mRate = f.match(/^(?:moja\s+)?stawka\s+(godzinowa|dzienna|miesieczna)\s+(?:to|jest|wynosi|=)\s*([0-9]+(?:[.,][0-9]+)?)(?:\s*([a-z]{1,6}))?$/);
  if (mRate) {
    const period = mRate[1];
    const factor = parsePlNumToken(mRate[2]);
    const unit = normUnitWord(mRate[3] || 'zł');
    const inName = period === 'godzinowa' ? 'godzin' : (period === 'dzienna' ? 'dni' : 'miesięcy');
    if (factor !== null && factor > 0) {
      return validateFormulaObject({
        id: makeFormulaId('rate', period),
        kind: 'rate',
        outName: `stawka ${period}`,
        inName,
        factor,
        offset: 0,
        unit,
        label: `stawka ${period} = ${formatPlNumber(factor)} ${unit} / ${inName === 'godzin' ? 'h' : (inName === 'dni' ? 'dzień' : 'mies.')}`,
      });
    }
  }

  // 2) Unit conversion: "1 mila to 1,609 km", "1 euro to 4,30 zł" (real units only — kalk-2!)
  const mUnit = f.match(/^1\s+([a-z]{1,14})\s+(?:to|jest|wynosi|=|rowna\s+sie)\s*([0-9]+(?:[.,][0-9]+)?)\s*([a-z]{1,14})$/);
  if (mUnit) {
    const inName = normUnitWord(mUnit[1]);
    const factor = parsePlNumToken(mUnit[2]);
    const outName = normUnitWord(mUnit[3]);
    if (
      factor !== null && factor > 0 && inName !== outName
      && (KNOWN_UNITS.has(inName) || KNOWN_UNITS.has(outName))
      && !/\b(?:osob|osoby|ludzi|graczy|miejsc|uczniow|studentow|sal|sali)\b/.test(`${mUnit[1]} ${mUnit[3]}`)
    ) {
      return validateFormulaObject({
        id: makeFormulaId('unit', `${inName}_${outName}`),
        kind: 'unit',
        inName,
        outName,
        factor,
        offset: 0,
        unit: outName,
        label: `1 ${inName} = ${formatPlNumber(factor)} ${outName}`,
      });
    }
  }

  // 3) Linear / percent / affine formula:
  //    Require spaces around symbol operators so "MiG-29", "Su-27", "COVID-19", "węgiel-14" NEVER match (kalk-2)!
  const mLin = f.match(/^(?:cena\s+|wartosc\s+|wzor\s+na\s+)?([a-z][a-z\s]{1,24}?)\s+(?:to|jest|=|liczy\s+sie\s+jako|wynosi)\s+(?:cena\s+|wartosc\s+|temperatura\s+)?([a-z]{2,18}(?:\s+[a-z]{2,18})?)(?:\s+(\*|razy|pomnozone\s+przez|\/|podzielone\s+przez)\s+([0-9]+(?:[.,][0-9]+)?))?(?:\s+(plus|\+|minus|-)\s+([0-9]+(?:[.,][0-9]+)?)(%)?)?$/);
  if (mLin) {
    const outName = mLin[1].trim();
    const inName = mLin[2].trim();
    const mulOp = mLin[3] || '';
    const mulRaw = mLin[4];
    const addOp = mLin[5] || '';
    const addRaw = mLin[6];
    const isPct = Boolean(mLin[7]);

    if (!mulRaw && !addRaw) return null;
    if (outName === 'iskra' || inName === 'iskra') return null;

    // Restrict bare +/- formulas without teach marker, mul or % to finance/math vocabulary (test full `f` before stripping `cena ` — rev#1713!).
    const isBareAddSub = !mulRaw && !isPct && !hadTeachPrefix;
    if (isBareAddSub && !FINANCE_OR_MATH_WORDS.test(f)) return null;

    let factor = 1;
    let offset = 0;
    if (mulRaw) {
      const mVal = parsePlNumToken(mulRaw);
      if (mVal === null) return null;
      if (mulOp === '/' || mulOp.includes('podzielone')) {
        if (Math.abs(mVal) < 1e-12) return null;
        factor = 1 / mVal;
      } else {
        factor = mVal;
      }
    }
    if (addRaw) {
      const aVal = parsePlNumToken(addRaw);
      if (aVal === null) return null;
      const signed = (addOp === 'minus' || addOp === '-') ? -aVal : aVal;
      if (isPct) {
        factor = factor * (1 + signed / 100);
      } else {
        offset = signed;
      }
    }
    const labelParts = [`${outName} = ${inName}`];
    if (Math.abs(factor - 1) > 1e-12) labelParts.push(`× ${formatPlNumber(factor)}`);
    if (Math.abs(offset) > 1e-12) labelParts.push(`${offset > 0 ? '+' : '−'} ${formatPlNumber(Math.abs(offset))}`);
    return validateFormulaObject({
      id: makeFormulaId('linear', outName),
      kind: 'linear',
      outName,
      inName,
      factor,
      offset,
      unit: '',
      label: labelParts.join(' '),
    });
  }

  return null;
}

export function matchLearnedFormulaQuery(rawText, formulas = []) {
  if (!Array.isArray(formulas) || !formulas.length) return null;
  const raw = String(rawText ?? '').trim();
  if (!raw || detectInjection(raw) || hasExplicitTeachMarker(raw)) return null;

  // Normalize Unicode minus & "minus <digit>" BEFORE extracting numbers (kalk-13),
  // and collapse Polish thousands spaces ("1 000" -> "1000") (kalk-7)!
  const f = collapseSpacedThousands(
    foldPlKeepMath(raw)
      .replace(/[−–—]/g, '-')
      .replace(/\bminus\s+(?=\d)/g, '-'),
  )
    .replace(/[?!.]+$/g, '')
    .trim();

  // Require an explicit question or calculation cue (kalk-4: prevents stealing declarative facts like "wynosi 6500 zł"!).
  const hasQueryCue = raw.includes('?')
    || /\b(?:ile|oblicz|policz|wylicz|przelicz|jaka|jaki|jakie|sprawdz|podaj|pokaz|zarobie|zarobek|wyplata|kosztuje|dla|przy)\b/.test(f);
  if (!hasQueryCue) return null;

  // Extract all independent numbers in query; refuse to guess when > 1 number!
  const allNums = Array.from(f.matchAll(/-?[0-9]+(?:[.,][0-9]+)?/g));
  if (!allNums.length) return null;
  const x = parsePlNumToken(allNums[0][0]);
  if (x === null) return null;

  const isMultiNumber = allNums.length > 1;
  const ambiguousFor = (fm) => ({
    tool: 'calculator',
    trigger: 'learned_formula',
    ambiguous: true,
    formula: fm,
    args: { expr: '' },
    message: `W pytaniu podałeś kilka liczb — dla wzoru **${fm.label}** podaj proszę jedną wartość lub zapisz pełne działanie wprost (np. \`2 * 8 * 120\`), żebym nie zgadywał.`,
  });

  // Check rate queries: "ile zarobie za 6 godzin" (kalk-4: dropped bare "za [0-9]")
  if (/\b(?:zarobie|zarobek|wyplata|kosztuje\s+praca|stawk\w*)\b/.test(f)) {
    for (const fm of formulas) {
      if (fm.kind !== 'rate') continue;
      const periodHit = (fm.inName === 'godzin' && /\b(?:godz|godzin|godziny|h)\b/.test(f))
        || (fm.inName === 'dni' && /\b(?:dni|dzien|dnia)\b/.test(f))
        || (fm.inName === 'miesięcy' && /\b(?:mies|miesiac|miesiace|miesiecy)\b/.test(f));
      if (periodHit) {
        if (isMultiNumber) return ambiguousFor(fm);
        const val = Number((x * fm.factor).toPrecision(15));
        return {
          tool: 'calculator',
          trigger: 'learned_formula',
          formula: fm,
          args: { expr: `${formatPlNumber(x)} * ${formatPlNumber(fm.factor)}` },
          value: val,
          formatted: `${formatPlNumber(val)}${fm.unit ? ' ' + fm.unit : ''}`,
          steps: [`Wzór RSI: ${fm.label}`, `${formatPlNumber(x)} × ${formatPlNumber(fm.factor)} = ${formatPlNumber(val)}${fm.unit ? ' ' + fm.unit : ''}`],
          binaryOp: (Number.isInteger(x) && Number.isInteger(fm.factor) && x >= 0 && x <= 99 && fm.factor >= 0 && fm.factor <= 99)
            ? { a: x, op: '*', b: fm.factor }
            : null,
        };
      }
    }
  }

  // Check unit conversions (forward AND reverse, including "ile to (jest) N X [w/na Y]" — kalk-14!)
  const mConv = f.match(/(?:przelicz|ile\s+([a-z]{1,14})\s+(?:to|ma|wynosi)|ile\s+to(?:\s+jest)?)\s+(-?[0-9]+(?:[.,][0-9]+)?)\s*([a-z]{1,14})(?:\s+(?:na|w|do)\s+([a-z]{1,14}))?/);
  if (mConv) {
    const numConv = parsePlNumToken(mConv[2]);
    const fromU = normUnitWord(mConv[3]);
    const toU = normUnitWord(mConv[4] || mConv[1] || '');
    if (numConv !== null) {
      for (const fm of formulas) {
        if (fm.kind !== 'unit') continue;
        if (unitMatchesQuery(fromU, fm.inName) && (!toU || unitMatchesQuery(toU, fm.outName))) {
          if (isMultiNumber) return ambiguousFor(fm);
          const val = Number((numConv * fm.factor).toPrecision(15));
          return {
            tool: 'calculator',
            trigger: 'learned_formula',
            formula: fm,
            args: { expr: `${formatPlNumber(numConv)} * ${formatPlNumber(fm.factor)}` },
            value: val,
            formatted: `${formatPlNumber(val)} ${fm.outName}`,
            steps: [`Przelicznik RSI: ${fm.label}`, `${formatPlNumber(numConv)} ${fm.inName} × ${formatPlNumber(fm.factor)} = ${formatPlNumber(val)} ${fm.outName}`],
            binaryOp: null,
          };
        }
        if (unitMatchesQuery(fromU, fm.outName) && (!toU || unitMatchesQuery(toU, fm.inName))) {
          if (isMultiNumber) return ambiguousFor(fm);
          const val = Number((numConv / fm.factor).toPrecision(15));
          return {
            tool: 'calculator',
            trigger: 'learned_formula',
            formula: fm,
            args: { expr: `${formatPlNumber(numConv)} / ${formatPlNumber(fm.factor)}` },
            value: val,
            formatted: `${formatPlNumber(val)} ${fm.inName}`,
            steps: [`Przelicznik RSI (odwrotny): ${fm.label}`, `${formatPlNumber(numConv)} ${fm.outName} ÷ ${formatPlNumber(fm.factor)} = ${formatPlNumber(val)} ${fm.inName}`],
            binaryOp: null,
          };
        }
      }
    }
  }

  // Check linear/affine formulas (longest outName first, whole-word match, forward AND inverse — kalk-3/4!)
  const linearFormulas = formulas
    .filter((fm) => fm.kind === 'linear')
    .slice()
    .sort((a, b) => (b.outName || '').length - (a.outName || '').length);

  for (const fm of linearFormulas) {
    const outKey = foldPl(fm.outName);
    const inKey = foldPl(fm.inName);
    if (!outKey) continue;
    const outMatch = new RegExp(`(?<![a-z0-9])${escapeRegExp(outKey)}(?![a-z0-9])`).exec(f);
    const inRx = polishStemRegex(inKey);
    const inMatch = inRx ? inRx.exec(f) : null;
    const outRx = polishStemRegex(outKey);
    const outAnyMatch = outMatch || (outRx ? outRx.exec(f) : null);

    // Inverse query detection:
    //  - "Ile netto to 246 brutto?" / "246 brutto ile to netto?"
    //  - "Cena brutto to 492, jaka jest netto?" / "Przy jakiej wadze dawka to 900?" (rev#1713!)
    if (inMatch && outAnyMatch && inMatch.index !== outAnyMatch.index) {
      const ileIdx = f.search(/\bile\b/);
      const numStart = allNums[0].index;
      const numEnd = numStart + allNums[0][0].length;
      const outAfterNum = outAnyMatch.index >= numEnd && (outAnyMatch.index - numEnd) <= 6;
      const outBeforeNum = outAnyMatch.index < numStart && (numStart - (outAnyMatch.index + outAnyMatch[0].length)) <= 12;
      const inAfterIle = ileIdx >= 0 && inMatch.index > ileIdx && (outAnyMatch.index < ileIdx || inMatch.index < outAnyMatch.index);
      const qWordAsk = /\b(?:jaka|jaki|jakie|jakiej|podaj|oblicz|policz|wylicz)\b/.test(f);
      const inNearAsk = qWordAsk && Math.abs(inMatch.index - numStart) > 4 && (outBeforeNum || outAfterNum);
      const askingIn = inAfterIle || outAfterNum || inNearAsk;
      if (askingIn && Math.abs(fm.factor) > 1e-12) {
        if (isMultiNumber) return ambiguousFor(fm);
        const val = Number(((x - fm.offset) / fm.factor).toPrecision(15));
        const exprStr = Math.abs(fm.offset) > 1e-12
          ? `(${formatPlNumber(x)} ${fm.offset > 0 ? '-' : '+'} ${formatPlNumber(Math.abs(fm.offset))}) / ${formatPlNumber(fm.factor)}`
          : `${formatPlNumber(x)} / ${formatPlNumber(fm.factor)}`;
        return {
          tool: 'calculator',
          trigger: 'learned_formula',
          formula: fm,
          inverse: true,
          args: { expr: exprStr },
          value: val,
          formatted: formatPlNumber(val),
          steps: [`Wzór RSI (odwrotny): ${fm.label}`, `${exprStr} = ${formatPlNumber(val)}`],
          binaryOp: null,
        };
      }
    }

    if (outMatch) {
      if (isMultiNumber) return ambiguousFor(fm);
      const val = Number((x * fm.factor + fm.offset).toPrecision(15));
      const exprStr = Math.abs(fm.offset) > 1e-12
        ? `${formatPlNumber(x)} * ${formatPlNumber(fm.factor)} ${fm.offset > 0 ? '+' : '-'} ${formatPlNumber(Math.abs(fm.offset))}`
        : `${formatPlNumber(x)} * ${formatPlNumber(fm.factor)}`;
      return {
        tool: 'calculator',
        trigger: 'learned_formula',
        formula: fm,
        args: { expr: exprStr },
        value: val,
        formatted: formatPlNumber(val),
        steps: [`Wzór RSI: ${fm.label}`, `${exprStr} = ${formatPlNumber(val)}`],
        binaryOp: null,
      };
    }
  }

  return null;
}

// ---------------------------------------------------------------------------
// 4. Iskra-MathNet ONNX client + MathHeadAdapter (guarded online RSI)
// ---------------------------------------------------------------------------
export function extractMathFeatures(a, op, b) {
  if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || a > 99 || b < 0 || b > 99) {
    throw new Error(`Operands out of MathNet domain [0..99]: ${a}, ${b}`);
  }
  if (!(op in OP_TO_IDX)) throw new Error(`Unsupported MathNet op: ${op}`);
  const v = new Float32Array(MATH_INPUT_DIM);
  v[Math.floor(a / 10)] = 1.0;
  v[10 + (a % 10)] = 1.0;
  v[20 + Math.floor(b / 10)] = 1.0;
  v[30 + (b % 10)] = 1.0;
  v[40 + OP_TO_IDX[op]] = 1.0;
  return v;
}

export function encodeMathTargets(val) {
  const sign = val < 0 ? 1 : 0;
  const mag = Math.abs(Math.trunc(val));
  return [
    Math.floor(mag / 1000) % 10,
    Math.floor(mag / 100) % 10,
    Math.floor(mag / 10) % 10,
    mag % 10,
    sign,
  ];
}

function softmaxSlice(arr, start, end) {
  let mx = -Infinity;
  for (let i = start; i < end; i++) if (arr[i] > mx) mx = arr[i];
  const out = new Array(end - start);
  let sum = 0;
  for (let i = start; i < end; i++) {
    const e = Math.exp(arr[i] - mx);
    out[i - start] = e;
    sum += e;
  }
  const inv = 1 / (sum + 1e-12);
  for (let i = 0; i < out.length; i++) out[i] *= inv;
  return out;
}

export function decodeMathLogits(logits) {
  if (!logits || logits.length !== MATH_OUTPUT_DIM) {
    throw new Error(`Expected ${MATH_OUTPUT_DIM} logits`);
  }
  const preds = [];
  let conf = 1.0;
  for (const [start, end] of HEAD_SLICES) {
    const p = softmaxSlice(logits, start, end);
    let bi = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[bi]) bi = i;
    preds.push(bi);
    conf *= p[bi];
  }
  const [d3, d2, d1, d0, sign] = preds;
  const mag = d3 * 1000 + d2 * 100 + d1 * 10 + d0;
  const value = (sign === 1 && mag !== 0) ? -mag : mag;
  return { value, digits: [d3, d2, d1, d0], sign, confidence: Number(conf.toFixed(6)) };
}

export function validateMathAdapterData(raw, strict = false) {
  if (!raw || typeof raw !== 'object') {
    if (strict) throw new Error('Nieprawidłowe dane MathHeadAdapter.');
    return null;
  }
  const updates = Number.isFinite(Number(raw.updates)) ? Math.max(0, Math.floor(Number(raw.updates))) : 0;
  const errorsCaught = Number.isFinite(Number(raw.errorsCaught)) ? Math.max(0, Math.floor(Number(raw.errorsCaught))) : 0;
  const errorsFixed = Number.isFinite(Number(raw.errorsFixed)) ? Math.max(0, Math.floor(Number(raw.errorsFixed))) : 0;
  const recentLog = Array.isArray(raw.recentLog)
    ? raw.recentLog.slice(-12).map((e) => String(e).slice(0, 120))
    : [];
  let dW = null;
  let db = null;
  if (raw.dW !== undefined && raw.dW !== null) {
    if (!Array.isArray(raw.dW) || raw.dW.length !== MATH_HIDDEN2 * MATH_OUTPUT_DIM) {
      if (strict) throw new Error('Nieprawidłowy rozmiar dW w MathHeadAdapter.');
    } else {
      const ok = raw.dW.every((v) => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) <= 1.0);
      if (!ok) {
        if (strict) throw new Error('Wartości dW w MathHeadAdapter poza zakresem [-1, 1].');
      } else {
        dW = Float32Array.from(raw.dW);
      }
    }
  }
  if (raw.db !== undefined && raw.db !== null) {
    if (!Array.isArray(raw.db) || raw.db.length !== MATH_OUTPUT_DIM) {
      if (strict) throw new Error('Nieprawidłowy rozmiar db w MathHeadAdapter.');
    } else {
      const ok = raw.db.every((v) => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) <= 1.0);
      if (!ok) {
        if (strict) throw new Error('Wartości db w MathHeadAdapter poza zakresem [-1, 1].');
      } else {
        db = Float32Array.from(raw.db);
      }
    }
  }
  return { dW, db, updates, errorsCaught, errorsFixed, recentLog };
}

export class MathHeadAdapter {
  constructor(data = null, opts = null) {
    this.dW = new Float32Array(MATH_HIDDEN2 * MATH_OUTPUT_DIM);
    this.db = new Float32Array(MATH_OUTPUT_DIM);
    this.updates = 0;
    this.errorsCaught = 0;
    this.errorsFixed = 0;
    this.recentLog = [];
    if (data) {
      const clean = validateMathAdapterData(data, Boolean(opts?.strict));
      if (clean) {
        if (clean.dW) this.dW.set(clean.dW);
        if (clean.db) this.db.set(clean.db);
        this.updates = clean.updates;
        this.errorsCaught = clean.errorsCaught;
        this.errorsFixed = clean.errorsFixed;
        this.recentLog = clean.recentLog.slice();
      }
    }
  }

  clone() {
    const c = new MathHeadAdapter();
    c.dW.set(this.dW);
    c.db.set(this.db);
    c.updates = this.updates;
    c.errorsCaught = this.errorsCaught;
    c.errorsFixed = this.errorsFixed;
    c.recentLog = this.recentLog.slice();
    return c;
  }

  applyLogits(hidden, baseLogits) {
    const out = new Float32Array(MATH_OUTPUT_DIM);
    for (let j = 0; j < MATH_OUTPUT_DIM; j++) {
      let acc = baseLogits[j] + this.db[j];
      for (let i = 0; i < MATH_HIDDEN2; i++) {
        acc += hidden[i] * this.dW[i * MATH_OUTPUT_DIM + j];
      }
      out[j] = acc;
    }
    return out;
  }

  async _ensureProbeCache(mathNet) {
    if (mathNet._probeCache) return mathNet._probeCache;
    const cache = [];
    for (const [a, op, b, exact] of MATH_SANITY_PROBES) {
      const fwd = await mathNet.forward(a, op, b);
      cache.push({ a, op, b, exact, hidden: fwd.hidden, baseLogits: fwd.logits });
    }
    mathNet._probeCache = cache;
    return cache;
  }

  async _ensureWideCache(mathNet) {
    if (mathNet._wideCache) return mathNet._wideCache;
    const cache = [];
    for (const [a, op, b, exact] of WIDE_GUARD_PAIRS) {
      const fwd = await mathNet.forward(a, op, b);
      cache.push({ a, op, b, exact, hidden: fwd.hidden, baseLogits: fwd.logits });
    }
    mathNet._wideCache = cache;
    return cache;
  }

  _probeMask(cache, dW, db) {
    const mask = new Array(cache.length);
    let hits = 0;
    for (let p = 0; p < cache.length; p++) {
      const pr = cache[p];
      const logits = new Float32Array(MATH_OUTPUT_DIM);
      for (let j = 0; j < MATH_OUTPUT_DIM; j++) {
        let acc = pr.baseLogits[j] + db[j];
        for (let i = 0; i < MATH_HIDDEN2; i++) acc += pr.hidden[i] * dW[i * MATH_OUTPUT_DIM + j];
        logits[j] = acc;
      }
      const ok = decodeMathLogits(logits).value === pr.exact;
      mask[p] = ok;
      if (ok) hits++;
    }
    return { mask, hits };
  }

  _quantize4(arr) {
    const out = new Float32Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = Number(arr[i].toFixed(4));
    return out;
  }

  async guardedLearnFromVerifier(mathNet, a, op, b, exactValue) {
    const fwd = await mathNet.forward(a, op, b);
    const cache = await this._ensureProbeCache(mathNet);
    const wideCache = await this._ensureWideCache(mathNet);
    const beforeLogits = this.applyLogits(fwd.hidden, fwd.logits);
    const beforeDec = decodeMathLogits(beforeLogits);
    const beforeP = this._probeMask(cache, this.dW, this.db);
    const beforeWide = this._probeMask(wideCache, this.dW, this.db);
    if (beforeDec.value === exactValue) {
      return {
        updated: false, alreadyCorrect: true, before: beforeDec, after: beforeDec,
        probeBefore: beforeP.hits, probeAfter: beforeP.hits, probeTotal: cache.length,
        wideBefore: beforeWide.hits, wideAfter: beforeWide.hits, wideTotal: wideCache.length,
      };
    }

    const probeBefore = beforeP.hits;
    const wideBefore = beforeWide.hits;
    const targets = encodeMathTargets(exactValue);
    const candDW = new Float32Array(this.dW);
    const candDb = new Float32Array(this.db);
    // Normalized SGD step prevents logit explosion when hidden norms reach ~58 (net-1)!
    let hNormSq = 0;
    for (let i = 0; i < MATH_HIDDEN2; i++) hNormSq += fwd.hidden[i] * fwd.hidden[i];
    const stepLr = 0.22 / (1 + hNormSq);
    const clampVal = 0.85;

    let stepsUsed = 0;
    let afterDec = beforeDec;
    for (let step = 0; step < 250; step++) {
      stepsUsed = step + 1;
      const curLogits = new Float32Array(MATH_OUTPUT_DIM);
      for (let j = 0; j < MATH_OUTPUT_DIM; j++) {
        let acc = fwd.logits[j] + candDb[j];
        for (let i = 0; i < MATH_HIDDEN2; i++) acc += fwd.hidden[i] * candDW[i * MATH_OUTPUT_DIM + j];
        curLogits[j] = acc;
      }
      afterDec = decodeMathLogits(curLogits);
      if (afterDec.value === exactValue) break;

      const dlogits = new Float32Array(MATH_OUTPUT_DIM);
      for (let hIdx = 0; hIdx < HEAD_SLICES.length; hIdx++) {
        const [hs, he] = HEAD_SLICES[hIdx];
        const probs = softmaxSlice(curLogits, hs, he);
        for (let k = 0; k < probs.length; k++) {
          dlogits[hs + k] = probs[k] - (k === targets[hIdx] ? 1.0 : 0.0);
        }
      }
      for (let j = 0; j < MATH_OUTPUT_DIM; j++) {
        const gj = dlogits[j];
        if (Math.abs(gj) < 1e-6) continue;
        let nb = candDb[j] - stepLr * gj;
        if (nb > clampVal) nb = clampVal;
        else if (nb < -clampVal) nb = -clampVal;
        candDb[j] = nb;
        for (let i = 0; i < MATH_HIDDEN2; i++) {
          const hi = fwd.hidden[i];
          if (hi === 0) continue;
          const idx = i * MATH_OUTPUT_DIM + j;
          let nw = candDW[idx] - stepLr * hi * gj;
          if (nw > clampVal) nw = clampVal;
          else if (nw < -clampVal) nw = -clampVal;
          candDW[idx] = nw;
        }
      }
    }

    // Evaluate per-probe non-regression mask AND 180-pair wide guard on quantized (toFixed(4)) weights!
    const qDW = this._quantize4(candDW);
    const qDb = this._quantize4(candDb);
    const finalLogits = new Float32Array(MATH_OUTPUT_DIM);
    for (let j = 0; j < MATH_OUTPUT_DIM; j++) {
      let acc = fwd.logits[j] + qDb[j];
      for (let i = 0; i < MATH_HIDDEN2; i++) acc += fwd.hidden[i] * qDW[i * MATH_OUTPUT_DIM + j];
      finalLogits[j] = acc;
    }
    afterDec = decodeMathLogits(finalLogits);
    const afterP = this._probeMask(cache, qDW, qDb);
    const afterWide = this._probeMask(wideCache, qDW, qDb);
    const probeAfter = afterP.hits;
    const wideAfter = afterWide.hits;
    const noProbeLost = beforeP.mask.every((wasOk, idx) => !wasOk || afterP.mask[idx]);
    const wideOk = wideAfter >= wideBefore;
    const accepted = (afterDec.value === exactValue) && noProbeLost && wideOk;

    this.errorsCaught += 1;
    if (accepted) {
      this.dW.set(qDW);
      this.db.set(qDb);
      this.updates += 1;
      this.errorsFixed += 1;
      this.recentLog.push(`${a} ${op} ${b}: ${beforeDec.value} → ${afterDec.value} (lokalna korekta, sonda ${probeAfter}/${cache.length}, 180-p: ${wideBefore}→${wideAfter})`);
      this.recentLog = this.recentLog.slice(-12);
    } else {
      const reason = !noProbeLost
        ? 'utrata sondy'
        : (!wideOk ? `spadek na teście 180 par (${wideBefore}→${wideAfter})` : 'nie trafił po zaokrągleniu');
      this.recentLog.push(`${a} ${op} ${b}: ODRZUCONO (${reason}, sonda ${probeBefore}→${probeAfter}/${cache.length})`);
      this.recentLog = this.recentLog.slice(-12);
    }

    return {
      updated: accepted,
      accepted,
      alreadyCorrect: false,
      steps: stepsUsed,
      before: beforeDec,
      after: afterDec,
      probeBefore,
      probeAfter,
      probeTotal: cache.length,
      wideBefore,
      wideAfter,
      wideTotal: wideCache.length,
      noProbeLost,
      wideOk,
    };
  }

  toJSON() {
    const out = {
      updates: this.updates,
      errorsCaught: this.errorsCaught,
      errorsFixed: this.errorsFixed,
      recentLog: this.recentLog.slice(-12),
    };
    if (this.updates > 0) {
      out.dW = Array.from(this.dW, (x) => Number(x.toFixed(4)));
      out.db = Array.from(this.db, (x) => Number(x.toFixed(4)));
    }
    return out;
  }
}

export class IskraMathNet {
  constructor(session, ortLib) {
    this.session = session;
    this.ort = ortLib;
    this._probeCache = null;
  }

  static async load(modelUrl, ortLib = null) {
    const ortMod = ortLib || await import('./vendor/ort.wasm.min.mjs');
    const resp = await fetch(modelUrl);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${modelUrl}`);
    const buf = await resp.arrayBuffer();
    const session = await ortMod.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'] });
    return new IskraMathNet(session, ortMod);
  }

  async forward(a, op, b) {
    const fv = extractMathFeatures(a, op, b);
    const inp = new this.ort.Tensor('float32', fv, [1, MATH_INPUT_DIM]);
    const out = await this.session.run({ features: inp });
    const hidden = Float32Array.from(out.hidden.data);
    const logits = Float32Array.from(out.logits.data);
    inp.dispose();
    out.hidden.dispose();
    out.logits.dispose();
    return { hidden, logits };
  }

  async predict(a, op, b, adapter = null) {
    const fwd = await this.forward(a, op, b);
    const logits = adapter ? adapter.applyLogits(fwd.hidden, fwd.logits) : fwd.logits;
    const dec = decodeMathLogits(logits);
    return { ...dec, hidden: fwd.hidden, baseLogits: fwd.logits, adapted: Boolean(adapter && adapter.updates > 0) };
  }
}
