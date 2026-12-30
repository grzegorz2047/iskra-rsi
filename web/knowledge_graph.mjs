// Poziom 2+3: Graf Wiedzy (trójki), Multi-Hop Solver 1/2/3-Hop, fleksja polska,
// koreferencja, wykrywanie sprzeczności i wizualizacja SVG.
import { foldPl, stripExplicitTeachPrefix, hasCorrectionPrefix, stripCorrectionPrefix } from './text_utils.mjs?v=16';

export function createEmptyGraph() {
  return { triples: [], conflicts: [] };
}

function cleanVal(v) {
  return String(v ?? '').trim().replace(/^["'„”«»\s]+|["'„”«».,;!\?\s]+$/g, '');
}

// General Polish suffix stemmer for inflection-robust entity matching (no hardcoded entity lists!).
// Handles 4-letter genitives like Lisa->Lis, Sowy->Sow without conflating Jan/Janina or Kos/Kosmos.
export function stemPlWord(rawWord) {
  const w = foldPl(rawWord);
  if (w.length <= 3) return w;
  if (w.length === 4) {
    if (/[auye]$/.test(w)) return w.slice(0, 3);
    return w;
  }
  for (const sx of ['ami', 'ach', 'ego', 'emu', 'owi', 'iem', 'iom', 'owej', 'ych', 'ich', 'ej', 'ie', 'em', 'om', 'ow', 'a', 'u', 'y', 'i', 'e']) {
    if (w.endsWith(sx) && w.length - sx.length >= 4) {
      return w.slice(0, w.length - sx.length);
    }
  }
  return w;
}

const GENERIC_TYPE_WORDS = new Set([
  'projekt', 'projektu', 'projektem', 'projektowi', 'projekcie',
  'aplikacja', 'aplikacji', 'aplikacje',
  'firma', 'firmy', 'firmie', 'firme',
  'zespol', 'zespolu', 'zespole', 'zespolem',
  'system', 'systemu', 'modul', 'modulu',
]);

function normSubj(s) {
  const c = cleanVal(s);
  return c
    .replace(/^(?:projektu|projektem|projektowi|projekcie|projekt)\s+/i, 'projekt ')
    .replace(/^(?:aplikacji|aplikacją|aplikację|aplikacja)\s+/i, 'aplikacja ')
    .replace(/^(?:firmy|firmą|firmę|firmie|firma)\s+/i, 'firma ')
    .replace(/^(?:zespołu|zespole|zespołem|zespolu|zespol)\s+/i, 'zespół ')
    .trim();
}

function coreStems(s) {
  const f = foldPl(s)
    .replace(/\b(?:lidera|liderem|liderowi|liderze|liderka|liderki|liderke)\b/g, 'lider')
    .replace(/\b(?:szefa|szefem|szefowa|szefowej|szefowe)\b/g, 'szef')
    .replace(/\b(?:siedzibe|siedziby|siedziba)\b/g, 'siedziba')
    .trim();
  if (!f) return [];
  const raw = f.split(/\s+/).filter(Boolean);
  const filtered = raw.filter((w) => !GENERIC_TYPE_WORDS.has(w));
  const use = filtered.length ? filtered : raw;
  return use.map(stemPlWord);
}

function subjKey(s) {
  return coreStems(s).join(' ');
}

// Strict exact equality of core stems (prevents Jan/Janina, Kos/Kosmos, Anna Nowak/Jan Nowak, Sowa/Sowa Mała!).
export function subjectMatches(a, b) {
  const ka = coreStems(a);
  const kb = coreStems(b);
  if (!ka.length || !kb.length) return false;
  if (ka.length !== kb.length) return false;
  for (let i = 0; i < ka.length; i++) {
    if (ka[i] !== kb[i]) return false;
  }
  return true;
}

function differsByA(a, b) {
  const typeRx = /^(projekt|aplikacja|firma|zespol|system|modul)\w*\s/;
  if (typeRx.test(`${foldPl(normSubj(a))} `) || typeRx.test(`${foldPl(normSubj(b))} `)) return false;
  const x = foldPl(a);
  const y = foldPl(b);
  return x !== y && (`${x}a` === y || `${y}a` === x);
}

function typeClash(a, b) {
  const getType = (s) => (foldPl(normSubj(s)).match(/^(projekt|aplikacja|firma|zespol|system|modul)\w*\s/) || [])[1];
  const x = getType(a);
  const y = getType(b);
  return Boolean(x && y && x !== y);
}

function splitClauses(rawText) {
  const s = String(rawText ?? '').trim();
  if (!s) return [];
  return s
    .split(/(?<=[.!?])\s+|\s*;\s*|\s*,\s*(?=(?:który|ktora|która|ktory|teraz\s+(?:mieszka|pracuje)|obecnie\s+(?:mieszka|pracuje)|a\s+lider|a\s+liderk|a\s+szef|a\s+siedzib|a\s+jej|a\s+jego))/i)
    .map((x) => x.trim().replace(/[.!?]+$/, ''))
    .filter((x) => x.length >= 5);
}

const LEADER_ROLE_NOM = '(?:liderem|liderk[aą]|szefem|szefow[aą]|kierownikiem|kierowniczk[aą]|prezesem|prezesk[aą]|twórcą|tworca|twórczynią|tworczynia|autorem|autork[aą]|właścicielem|wlascicielem|właścicielk[aą]|wlascicielk[aą]|opiekunem|opiekunk[aą]|trenerem|trenerk[aą])';
const LEADER_ROLE_GEN = '(?:lidera|liderki|szefa|szefowej|kierownika|kierowniczki|prezesa|prezeski|twórcy|tworcy|twórczyni|tworczyni|autora|autorki|właściciela|wlasciciela|właścicielki|wlascicielki|opiekuna|opiekunki|trenera|trenerki)';
const LEADER_ROLE_ANY = '(?:lider|liderk[aąi]|szef|szefow[aą]|szefowej|kierownik|kierowniczk[aąi]|prezes|prezesk[aąi]|twórca|tworca|twórczyni|tworczyni|autor|autork[aąi]|właściciel|wlasciciel|właścicielk[aąi]|wlascicielk[aąi]|opiekun|opiekunk[aąi]|trener|trenerk[aąi])';

function extractClauseTriple(clause, fallbackSubject = '', opts = null) {
  let raw = String(clause ?? '').trim().replace(/[.!?]+$/, '');
  if (!raw || raw.includes('?')) return null;

  // Strip explicit teach prefix ("Zapamiętaj, że ...") so it never pollutes the subject!
  raw = stripExplicitTeachPrefix(raw).trim();
  if (!raw) return null;

  // Strip correction prefix BEFORE negation check so "Nie, Wiesława mieszka w Płocku." updates the graph!
  if (hasCorrectionPrefix(raw)) raw = stripCorrectionPrefix(raw).trim();
  if (!raw) return null;

  // Strip leading temporal update markers ("teraz", "obecnie", "już") for updates like "teraz mieszka w Płocku" (lang241-13)
  raw = raw.replace(/^(?:teraz|obecnie|juz|już)\s+/i, '').trim();
  if (!raw) return null;

  // Reject negations, indirect questions, hearsay, conditionals, and hypotheticals in the graph!
  const fc = foldPl(raw);
  if (/\b(?:nie|czy|moze|gdyby|zalozmy|chyba|ciekawe|wyobraz|podobno|prawdopodobnie|powiedzmy|jesli|jezeli|niby|slyszalem|slyszalam)\b/.test(fc)) return null;

  const make = (subject, relation, value) => {
    const s = normSubj(subject || fallbackSubject);
    const v = cleanVal(value);
    if (!s || !v || foldPl(s).length < 2 || foldPl(v).length < 2) return null;
    if (subjKey(s) === subjKey(v)) return null;
    const tr = { subject: s, relation, value: v, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) };
    if (opts?.cardId) tr.cardId = String(opts.cardId).slice(0, 80);
    return tr;
  };

  // 1. Leadership (masculine + feminine): "Liderem projektu Feniks jest Marek" / "Szefową projektu Mewa jest Kinga"
  let m = raw.match(new RegExp(`^${LEADER_ROLE_NOM}\\s+(.{2,44}?)\\s+(?:jest|został|zostal|została|zostala|to)\\s+(.{2,44})$`, 'i'));
  if (m) return make(m[1], 'lider', m[2]);

  // 2. Company / affiliation
  m = raw.match(/^(.{2,44}?)\s+(?:pracuje\s+w\s+firmie|działa\s+w\s+firmie|dziala\s+w\s+firmie|jest\s+z\s+firmy|należy\s+do\s+firmy|nalezy\s+do\s+firmy|zatrudnion[ya]\s+jest\s+w\s+firmie)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'firma', normSubj(`firma ${m[2]}`));

  // 3a. Move / relocation ("przeprowadziła się do Płocka") -> miasto (lang241-13)
  m = raw.match(/^(?:(.{2,44}?)\s+)?przeprowadzi[łl]a?\s+si[ęe]\s+do\s+(.{2,40})$/i);
  if (m) return make(m[1] || fallbackSubject, 'miasto', m[2]);

  // 3b. Subjectless temporal update ("mieszka w Płocku" / "pracuje w Łodzi") using fallbackSubject (lang241-13)
  m = raw.match(/^mieszka\s+w\s+(.{2,40})$/i);
  if (m && fallbackSubject) return make(fallbackSubject, 'miasto', m[1]);
  m = raw.match(/^pracuje\s+w\s+(.{2,40})$/i);
  if (m && fallbackSubject) return make(fallbackSubject, 'miejsce_pracy', m[1]);

  // 3c. HQ / City ("miasto") vs Workplace ("miejsce_pracy") split (lang241-13)!
  m = raw.match(/^(?:siedziba|biuro|centrala)\s+(.{2,44}?)\s+(?:jest\s+w|znajduje\s+się\s+w|znajduje\s+sie\s+w|mieści\s+się\s+w|miesci\s+sie\s+w|leży\s+w|lezy\s+w|to)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'miasto', m[2]);
  m = raw.match(/^(.{2,44}?)\s+pracuje\s+w\s+(.{2,40})$/i);
  if (m) return make(m[1], 'miejsce_pracy', m[2]);
  m = raw.match(/^(.{2,44}?)\s+(?:mieszka\s+w|znajduje\s+się\s+w|znajduje\s+sie\s+w|mieści\s+się\s+w|miesci\s+sie\s+w|ma\s+siedzibę\s+w|ma\s+siedzibe\s+w|pochodzi\s+z)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'miasto', m[2]);

  // 4. Technology
  m = raw.match(/^(.{2,44}?)\s+(?:używa|uzywa|korzysta\s+z|działa\s+na|dziala\s+na|napisan[yae]\s+(?:jest\s+)?w)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'technologia', m[2]);

  // 5. Budget
  m = raw.match(/^bud[żz]et\s+(.{2,44}?)\s+(?:to|wynosi|jest)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'budzet', m[2]);

  // 6. Schedule / date (fixes "rusza we wtorek" -> "wtorek", AND noun-form "termin projektu Topola to 3 maja" — rev#1713!)
  m = raw.match(/^termin\s+(.{2,44}?)\s+(?:to|jest|wynosi)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'termin', m[2]);
  m = raw.match(/^(.{2,44}?)\s+(?:startuje|rusza|odbywa\s+się|odbywa\s+sie|zaczyna\s+się|zaczyna\s+sie|kończy\s+się|konczy\s+sie|ma\s+termin)\s+(?:(?:we|w|na|o|dnia)\s+)?(.{2,40})$/i);
  if (m) return make(m[1], 'termin', m[2]);

  // 7. Likes / interests
  m = raw.match(/^(.{2,44}?)\s+(?:lubi|uwielbia|kocha|interesuje\s+się|interesuje\s+sie|pasjonuje\s+się|pasjonuje\s+sie)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'lubi', m[2]);

  // 8. Role
  m = raw.match(/^(.{2,44}?)\s+(?:pracuje\s+jako|jest\s+z\s+zawodu)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'rola', m[2]);

  // 9. Membership
  m = raw.match(/^(.{2,44}?)\s+(?:należy\s+do|nalezy\s+do|jest\s+częścią|jest\s+czescia)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'nalezy_do', m[2]);

  // 10. Generic definition "X to Y" / "X jest Y" ONLY when card learning was accepted!
  if (opts?.allowGenericOpis) {
    m = raw.match(/^(.{2,44}?)\s+(?:to|jest|—|-|:)\s+(.{2,100})$/i);
    if (m && !['to', 'ona', 'on', 'ono'].includes(foldPl(m[1]))) {
      return make(m[1], 'opis', m[2]);
    }
  }
  return null;
}

export function extractTriplesFromText(rawText, fallbackSubject = '', opts = null) {
  const triples = [];
  let prevSubj = fallbackSubject;
  for (const cl of splitClauses(rawText)) {
    const t = extractClauseTriple(cl, prevSubj, opts);
    if (t) {
      triples.push(t);
      prevSubj = t.subject;
    } else {
      const mMoveSubj = cl.match(/^([A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]{1,28})\s+przeprowadzi[łl]a?\s+si[ęe](?:\s|$)/i);
      if (mMoveSubj) prevSubj = mMoveSubj[1];
    }
  }
  return triples;
}

export function extractTripleRemovals(rawText, fallbackSubject = '') {
  const removals = [];
  for (const cl of splitClauses(rawText)) {
    const raw = stripExplicitTeachPrefix(cl).trim();
    if (!raw || raw.includes('?')) continue;
    let m = raw.match(/^(.{2,44}?)\s+(?:już|juz)?\s*nie\s+mieszka(?:\s+już|\s+juz)?\s+w\s+(.{2,40})$/i);
    if (m) { removals.push({ subject: normSubj(m[1]), relation: 'miasto', value: cleanVal(m[2]) }); continue; }
    m = raw.match(/^(.{2,44}?)\s+wyprowadzi[łl]a?\s+si[ęe]\s+z\s+(.{2,40})$/i);
    if (m) { removals.push({ subject: normSubj(m[1]), relation: 'miasto', value: cleanVal(m[2]) }); continue; }
    m = raw.match(/^(.{2,44}?)\s+(?:już|juz)?\s*nie\s+pracuje(?:\s+już|\s+juz)?\s+w(?:\s+firmie)?\s+(.{2,40})$/i);
    if (m) {
      removals.push({ subject: normSubj(m[1]), relation: 'miejsce_pracy', value: cleanVal(m[2]) });
      removals.push({ subject: normSubj(m[1]), relation: 'firma', value: normSubj(`firma ${m[2]}`) });
      continue;
    }
    m = raw.match(/^(?:już|juz)\s+nie\s+mieszka\s+w\s+(.{2,40})$/i);
    if (m && fallbackSubject) { removals.push({ subject: normSubj(fallbackSubject), relation: 'miasto', value: cleanVal(m[1]) }); continue; }
  }
  return removals;
}

export function removeTriples(graph, removals) {
  const g = graph ? { triples: (graph.triples || []).slice(), conflicts: (graph.conflicts || []).slice() } : createEmptyGraph();
  if (!Array.isArray(removals) || !removals.length) return { graph: g, removed: [] };
  const removed = [];
  g.triples = g.triples.filter((t) => {
    const hit = removals.some((r) => (
      subjectMatches(t.subject, r.subject)
      && (!r.relation || t.relation === r.relation)
      && (!r.value || subjKey(t.value) === subjKey(r.value))
    ));
    if (hit) { removed.push(t); return false; }
    return true;
  });
  return { graph: g, removed };
}

export function upsertTriples(graph, newTriples) {
  const g = graph ? { triples: (graph.triples || []).slice(), conflicts: (graph.conflicts || []).slice() } : createEmptyGraph();
  const added = [];
  const conflicts = [];
  for (const t of newTriples || []) {
    const idx = g.triples.findIndex((x) => subjectMatches(x.subject, t.subject) && !differsByA(x.subject, t.subject) && !typeClash(x.subject, t.subject) && x.relation === t.relation);
    if (idx >= 0) {
      const prev = g.triples[idx];
      if (subjKey(prev.value) !== subjKey(t.value)) {
        const conf = {
          subject: prev.subject,
          relation: t.relation,
          oldValue: prev.value,
          newValue: t.value,
          ts: t.ts || new Date().toLocaleTimeString('pl-PL', { hour12: false }),
        };
        g.conflicts.unshift(conf);
        g.conflicts = g.conflicts.slice(0, 20);
        g.triples[idx] = { ...prev, value: t.value, ts: conf.ts, ...(t.cardId ? { cardId: t.cardId } : {}) };
        conflicts.push(conf);
      }
    } else {
      g.triples.push(t);
      added.push(t);
    }
  }
  return { graph: g, added, conflicts };
}

function findTriplesFor(graph, subjectQuery, relation = null) {
  const all = (graph?.triples || []).filter((t) => !relation || t.relation === relation);
  const same = all.filter((t) => foldPl(t.subject) === foldPl(normSubj(subjectQuery)));
  if (same.length) return same;
  const exact = all.filter((t) => subjectMatches(t.subject, subjectQuery) && !typeClash(t.subject, subjectQuery));
  if (exact.length) return exact;

  // Unique-partial fallback for queries like "Kowalska" -> "Tatiana Kowalska",
  // rejected if ambiguous (e.g. "Nowak" matching both "Anna Nowak" and "Jan Nowak"!).
  const qStems = coreStems(subjectQuery);
  if (!qStems.length) return [];
  const partials = all.filter((t) => {
    const ts = coreStems(t.subject);
    return qStems.every((qs) => ts.includes(qs));
  });
  const uniqueSubjs = new Set(partials.map((t) => subjKey(t.subject)));
  return uniqueSubjs.size === 1 ? partials : [];
}

function followChain(graph, startSubject, relChain) {
  const steps = [];
  let cur = startSubject;
  for (const rel of relChain) {
    const hit = findTriplesFor(graph, cur, rel)[0];
    if (!hit) return { complete: false, steps, missingRel: rel, missingSubj: cur };
    steps.push(hit);
    cur = hit.value;
  }
  return { complete: true, steps, answer: cur };
}

function formatChainPath(steps, missing = null) {
  if (!steps.length) return '';
  let path = steps[0].subject;
  for (const s of steps) path += ` → ${s.relation} → ${s.value}`;
  if (missing) path += ` → ${missing}: ?`;
  return path;
}

// 1-hop, 2-hop & 3-hop Multi-Hop reasoning over the Polish knowledge graph!
export function answerMultiHop(query, graph, activeTopics = []) {
  if (!graph || !Array.isArray(graph.triples) || !graph.triples.length) return null;
  const raw = String(query ?? '').trim();
  const f = foldPl(raw);

  const toTripleRef = (t) => ({ subject: t.subject, relation: t.relation, value: t.value });

  // 3-hop: "Gdzie ma siedzibę firma lidera/liderki/szefowej projektu Feniks?"
  let m = raw.match(new RegExp(`(?:gdzie\\s+(?:ma\\s+siedzibę|ma\\s+siedzibe|jest|znajduje\\s+się|znajduje\\s+sie|mieści\\s+się|miesci\\s+sie))\\s+firma\\s+${LEADER_ROLE_GEN}\\s+(.+?)[?!.]*$`, 'i'));
  if (m) {
    const ch = followChain(graph, m[1], ['lider', 'firma', 'miasto']);
    if (ch.complete) {
      return { answer: `**${ch.answer}** — połączyłem 3 fakty: ${formatChainPath(ch.steps)}.`, path: formatChainPath(ch.steps), hops: 3, subject: ch.steps[0].subject, triple: toTripleRef(ch.steps[ch.steps.length - 1]) };
    }
    if (ch.steps.length) {
      return { answer: `Mam część ścieżki (${formatChainPath(ch.steps, ch.missingRel)}), ale brakuje jeszcze relacji **${ch.missingRel}** dla **${ch.missingSubj}**. Dopisz ją, a połączę wszystkie 3 kroki!`, path: formatChainPath(ch.steps, ch.missingRel), hops: ch.steps.length, subject: ch.missingSubj, triple: toTripleRef(ch.steps[ch.steps.length - 1]) };
    }
  }

  // 2-hop: "W jakiej firmie pracuje lider/liderka/szefowa projektu Feniks?"
  m = raw.match(new RegExp(`(?:w\\s+jakiej\\s+firmie\\s+(?:pracuje|działa|dziala)|dla\\s+jakiej\\s+firmy\\s+pracuje)\\s+${LEADER_ROLE_ANY}\\s+(.+?)[?!.]*$`, 'i'));
  if (m) {
    const ch = followChain(graph, m[1], ['lider', 'firma']);
    if (ch.complete) {
      return { answer: `**${ch.answer}** — ścieżka: ${formatChainPath(ch.steps)}.`, path: formatChainPath(ch.steps), hops: 2, subject: ch.steps[0].subject, triple: toTripleRef(ch.steps[ch.steps.length - 1]) };
    }
  }

  // 2-hop: "Gdzie mieszka lider/liderka/szefowa projektu Feniks?"
  m = raw.match(new RegExp(`(?:gdzie\\s+(?:mieszka|pracuje|znajduje\\s+się|znajduje\\s+sie|pochodzi)|z\\s+jakiego\\s+miasta\\s+jest)\\s+${LEADER_ROLE_ANY}\\s+(.+?)[?!.]*$`, 'i'));
  if (m) {
    const targetRel = /gdzie\s+pracuje/i.test(raw) ? 'miejsce_pracy' : 'miasto';
    let ch = followChain(graph, m[1], ['lider', targetRel]);
    if (!ch.complete && targetRel === 'miejsce_pracy') ch = followChain(graph, m[1], ['lider', 'firma']);
    if (ch.complete) {
      return { answer: `**${ch.answer}** — połączyłem 2 fakty: ${formatChainPath(ch.steps)}.`, path: formatChainPath(ch.steps), hops: 2, subject: ch.steps[0].subject, triple: toTripleRef(ch.steps[ch.steps.length - 1]) };
    }
    if (ch.steps.length === 1) {
      return { answer: `Wiem, że liderem **${ch.steps[0].subject}** jest **${ch.steps[0].value}**, ale nie znam jeszcze miasta dla **${ch.steps[0].value}**. Napisz np. *„${ch.steps[0].value} mieszka w …”*, a połączę kropki!`, path: formatChainPath(ch.steps, targetRel), hops: 1, subject: ch.steps[0].value, triple: toTripleRef(ch.steps[0]) };
    }
  }

  // 2-hop: "Co lubi lider/szefowa projektu Feniks?"
  m = raw.match(new RegExp(`(?:co\\s+lubi|czym\\s+interesuje\\s+się|czym\\s+interesuje\\s+sie)\\s+${LEADER_ROLE_ANY}\\s+(.+?)[?!.]*$`, 'i'));
  if (m) {
    const ch = followChain(graph, m[1], ['lider', 'lubi']);
    if (ch.complete) {
      return { answer: `**${ch.answer}** — ścieżka: ${formatChainPath(ch.steps)}.`, path: formatChainPath(ch.steps), hops: 2, subject: ch.steps[0].subject, triple: toTripleRef(ch.steps[ch.steps.length - 1]) };
    }
  }

  // 1-hop pronoun coreference: "A gdzie on mieszka?" / "Kiedy to startuje?"
  const pronTarget = activeTopics && activeTopics.length ? activeTopics[activeTopics.length - 1] : '';
  if (pronTarget && /\b(?:on|ona|ono|jego|jej|tego|to)\b/.test(f)) {
    if (f.includes('gdzie') && f.includes('pracuje')) {
      const h = findTriplesFor(graph, pronTarget, 'miejsce_pracy')[0] || findTriplesFor(graph, pronTarget, 'firma')[0];
      if (h) return { answer: `**${h.subject}** pracuje w: **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject, triple: toTripleRef(h) };
    }
    if (f.includes('gdzie') && (f.includes('mieszka') || f.includes('jest') || f.includes('siedzib'))) {
      const h = findTriplesFor(graph, pronTarget, 'miasto')[0];
      if (h) return { answer: `**${h.subject}** — miasto: **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject, triple: toTripleRef(h) };
    }
    if (f.includes('kiedy') && (f.includes('startuje') || f.includes('rusza') || f.includes('odbywa'))) {
      const h = findTriplesFor(graph, pronTarget, 'termin')[0];
      if (h) return { answer: `**${h.subject}** — termin: **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject, triple: toTripleRef(h) };
    }
    if (f.includes('kto') && (f.includes('lider') || f.includes('szef') || f.includes('autor'))) {
      const h = findTriplesFor(graph, pronTarget, 'lider')[0];
      if (h) return { answer: `Liderem **${h.subject}** jest **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject, triple: toTripleRef(h) };
    }
  }

  // Direct 1-hop queries (miasto vs miejsce_pracy split — lang241-13!)
  const directRules = [
    { rel: 'lider', rx: new RegExp(`(?:kto\\s+jest\\s+${LEADER_ROLE_NOM})\\s+(.+?)[?!.]*$`, 'i'), fmt: (h) => `Liderem **${h.subject}** jest **${h.value}**.` },
    { rel: 'miejsce_pracy', rx: /(?:gdzie\s+pracuje|w\s+jakim\s+mie[śs]cie\s+pracuje)\s+(.+?)[?!.]*$/i, fmt: (h) => `**${h.subject}** pracuje w: **${h.value}**.` },
    { rel: 'miasto', rx: /(?:gdzie\s+(?:jest|le[żz]y|znajduje\s+si[ęe]|mie[śs]ci\s+si[ęe])\s+(?:siedzib[aą]|biuro|centrala))\s+(.+?)[?!.]*$/i, fmt: (h) => `Siedziba **${h.subject}**: **${h.value}**.` },
    { rel: 'miasto', rx: /(?:gdzie\s+(?:mieszka|znajduje\s+się|znajduje\s+sie|ma\s+siedzibę|ma\s+siedzibe)|w\s+jakim\s+mieście\s+(?:mieszka|ma\s+siedzibę|jest|leży)|w\s+jakim\s+miescie\s+(?:mieszka|ma\s+siedzibe|jest|lezy))\s+(.+?)[?!.]*$/i, fmt: (h) => `**${h.subject}** → **${h.value}**.` },
    { rel: 'termin', rx: /(?:jaki\s+jest\s+termin|kiedy\s+(?:startuje|rusza|odbywa\s+się|odbywa\s+sie|zaczyna\s+się|zaczyna\s+sie))\s+(.+?)[?!.]*$/i, fmt: (h) => `**${h.subject}** — termin: **${h.value}**.` },
    { rel: 'technologia', rx: /(?:z\s+jakiej\s+technologii\s+korzysta|jakiej\s+technologii\s+używa|jakiej\s+technologii\s+uzywa|w\s+czym\s+jest\s+napisan[ya])\s+(.+?)[?!.]*$/i, fmt: (h) => `**${h.subject}** używa: **${h.value}**.` },
    { rel: 'firma', rx: /(?:w\s+jakiej\s+firmie\s+(?:pracuje|działa|dziala)|dla\s+jakiej\s+firmy\s+pracuje)\s+(.+?)[?!.]*$/i, fmt: (h) => `**${h.subject}** pracuje w: **${h.value}**.` },
    { rel: 'budzet', rx: /(?:jaki\s+jest\s+bud[żz]et|ile\s+wynosi\s+bud[żz]et)\s+(.+?)[?!.]*$/i, fmt: (h) => `Budżet **${h.subject}**: **${h.value}**.` },
    { rel: 'lubi', rx: /(?:co\s+lubi|czym\s+interesuje\s+się|czym\s+interesuje\s+sie|co\s+uwielbia)\s+(.+?)[?!.]*$/i, fmt: (h) => `**${h.subject}** lubi: **${h.value}**.` },
    { rel: 'rola', rx: /(?:jako\s+kto\s+pracuje|jaki\s+zaw[óo]d\s+ma|kim\s+z\s+zawodu\s+jest)\s+(.+?)[?!.]*$/i, fmt: (h) => `**${h.subject}** — rola: **${h.value}**.` },
    { rel: 'nalezy_do', rx: /(?:do\s+czego\s+nale[żz]y|czego\s+cz[ęe][śs]ci[ąa]\s+jest)\s+(.+?)[?!.]*$/i, fmt: (h) => `**${h.subject}** należy do: **${h.value}**.` },
  ];
  for (const dr of directRules) {
    m = raw.match(dr.rx);
    if (m) {
      let h = findTriplesFor(graph, m[1], dr.rel)[0];
      if (h) return { answer: dr.fmt(h), path: formatChainPath([h]), hops: 1, subject: h.subject, triple: toTripleRef(h) };
      if (dr.rel === 'miejsce_pracy') {
        h = findTriplesFor(graph, m[1], 'firma')[0];
        if (h) return { answer: `**${h.subject}** pracuje w: **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject, triple: toTripleRef(h) };
      }
    }
  }
  return null;
}

export function applyShortCorrectionToGraph(graph, subjectOrTriple, newReply) {
  if (!graph || !Array.isArray(graph.triples) || !graph.triples.length || !subjectOrTriple) {
    return { graph, updated: false, conflicts: [] };
  }
  const tripleRef = (typeof subjectOrTriple === 'object' && subjectOrTriple.subject)
    ? subjectOrTriple
    : null;
  const subjectTitle = tripleRef ? tripleRef.subject : String(subjectOrTriple || '');
  let clean = cleanVal(newReply);
  if (hasCorrectionPrefix(clean)) clean = cleanVal(stripCorrectionPrefix(clean));
  if (!clean || clean.length < 2) return { graph, updated: false, conflicts: [] };

  // Handle "nie X tylko Y" / "Y, nie X" contrast syntax (lang241-2/3)
  const mContrast1 = clean.match(/^nie\s+.{1,36}?\s+(?:tylko|ale|lecz)\s+(.{2,44})$/i);
  const mContrast2 = clean.match(/^(.{2,44}?)\s*,\s*nie\s+.{1,36}$/i);
  if (mContrast1) clean = cleanVal(mContrast1[1]);
  else if (mContrast2) clean = cleanVal(mContrast2[1]);
  // Strip leading "to " so "nie, to Ryszard" / "źle, to Iga" yield "Ryszard" / "Iga" (rev#1713!)
  clean = cleanVal(clean.replace(/^to\s+/i, ''));

  // Reject pure vocatives / conversational fillers ("Iskro", "Kolego", "Słuchaj", "Dzięki")
  if (/\b(?:iskro|iskra|kolego|przyjacielu|sluchaj|dzieki|dziekuje|spokojnie|sorry|przepraszam)\b/.test(foldPl(clean)) && !/^(?:w|we|z|ze)\s+[A-ZĄĆĘŁŃÓŚŹŻ]/.test(clean)) {
    return { graph, updated: false, conflicts: [] };
  }

  const matches = findTriplesFor(graph, subjectTitle, tripleRef?.relation || null);
  if (!matches.length) return { graph, updated: false, conflicts: [] };

  let target = null;
  let newVal = clean;
  // Require capitalized place name after "w/we/z/ze" for miasto (rejects "w domu", "w ogóle", "w porządku"!)
  const placeMatch = clean.match(/^(?:w|we|z|ze)\s+([A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]+(?:\s+[A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]+)?)$/);
  if (placeMatch) {
    target = (tripleRef && (tripleRef.relation === 'miasto' || tripleRef.relation === 'miejsce_pracy' || tripleRef.relation === 'firma'))
      ? matches[0]
      : (matches.find((t) => t.relation === 'miasto') || matches.find((t) => t.relation === 'miejsce_pracy') || null);
    if (target) newVal = cleanVal(placeMatch[1]);
  }
  // Allow lowercase workplace nouns after "w/we" for miejsce_pracy/firma (e.g. "nie, w cukierni" — rev#1713!)
  if (!target && tripleRef && (tripleRef.relation === 'miejsce_pracy' || tripleRef.relation === 'firma')) {
    const wpMatch = clean.match(/^(?:w|we)\s+([A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]{3,36}(?:\s+[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]{2,36})?)$/);
    if (wpMatch && !/^(?:domu|ogole|porzadku|sumie|zasadzie|razie|koncu)$/.test(foldPl(wpMatch[1]))) {
      target = matches[0];
      newVal = cleanVal(wpMatch[1]);
    }
  }
  // Pure number + optional currency/unit for budzet
  if (!target && /^\d+(?:[.,\s]\d+)*(?:\s*(?:zl|zł|pln|eur|euro|usd|tys\.?|mln|mld|k))?$/i.test(clean)) {
    target = matches.find((t) => t.relation === 'budzet') || null;
  }
  if (!target && tripleRef) {
    // Location (miasto) MUST be capitalized proper name — never lowercase "w domu", "w ogóle", "na razie"!
    if (tripleRef.relation === 'miasto') {
      if (/^[A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]+(?:\s+[A-ZĄĆĘŁŃÓŚŹŻ][A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]+)?$/.test(clean)) {
        target = matches[0];
      }
    } else if (tripleRef.relation === 'miejsce_pracy' || tripleRef.relation === 'firma') {
      if (clean.split(/\s+/).length <= 3 && !/^(?:domu|ogole|porzadku|sumie|zasadzie|razie|koncu|to|ale|chyba|moze|nic|wszystko)$/i.test(foldPl(clean)) && !/^(?:w|we|na|do|po|od|za)\s+/.test(clean)) {
        target = matches[0];
      }
    } else if (clean.split(/\s+/).length <= 4 && !/^(?:to|ale|chyba|moze|nic|wszystko)$/i.test(foldPl(clean)) && !/^(?:w|we|na|do|po|od|za)\s+[a-ząćęłńóśźż]/.test(clean)) {
      target = matches[0];
    }
  } else if (!target && matches.length === 1 && /^\d/.test(clean)) {
    target = matches.find((t) => t.relation === 'termin') || null;
  }
  if (!target) return { graph, updated: false, conflicts: [] };
  const up = upsertTriples(graph, [{ subject: target.subject, relation: target.relation, value: newVal, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }), ...(target.cardId ? { cardId: target.cardId } : {}) }]);
  return { graph: up.graph, updated: up.conflicts.length > 0 || up.added.length > 0, conflicts: up.conflicts, targetTriple: { subject: target.subject, relation: target.relation, value: newVal } };
}

export function resolveCoreferenceAndAppend(rawText, activeTopics = [], cards = []) {
  const raw = String(rawText ?? '').trim();
  const mExplicit = raw.match(/^(?:dopisz|dodaj|uzupełnij|uzupelnij)\s+(?:do\s+)?(.{2,40}?)[,:\s]+(?:że|ze)\s+(.{2,160})$/i);
  const mImplicit = raw.match(/^(?:dopisz|dodaj|uzupełnij|uzupelnij)\s+(?:jeszcze|też|tez|do\s+tego)?[,:\s]+(?:że|ze)\s+(.{2,160})$/i);

  let targetTopic = '';
  let addition = '';
  if (mExplicit && !['jeszcze', 'tez', 'tego', 'niej', 'niego'].includes(foldPl(mExplicit[1]))) {
    targetTopic = cleanVal(mExplicit[1]);
    addition = cleanVal(mExplicit[2]);
  } else if (mImplicit && activeTopics.length) {
    targetTopic = activeTopics[activeTopics.length - 1];
    addition = cleanVal(mImplicit[1]);
  } else {
    return null;
  }

  const matchCard = (cards || []).find((c) => !c.locked_axiom && subjectMatches(c.title || '', targetTopic));
  if (!matchCard) return null;

  const oldReply = String(matchCard.reply || '').replace(/[.!?]+$/, '');
  const mergedReply = `${oldReply}. Dodatkowo: ${addition}.`;
  return {
    card: {
      id: matchCard.id,
      title: matchCard.title,
      reply: mergedReply,
      anchors: Array.isArray(matchCard.anchors) ? matchCard.anchors.slice(0, 12) : [matchCard.title],
      citation: matchCard.id,
      created_from: 'coref_append',
    },
    addition,
    targetTopic: matchCard.title,
  };
}

export function detectCardConflict(newCard, existingCards = []) {
  if (!newCard || !newCard.title) return null;
  const prev = existingCards.find((c) => c.id === newCard.id || (subjectMatches(c.title || '', newCard.title) && !c.locked_axiom));
  if (!prev) return null;
  if (foldPl(prev.reply || '') === foldPl(newCard.reply || '')) return null;
  return {
    subject: prev.title,
    relation: 'opis',
    oldValue: String(prev.reply || '').slice(0, 120),
    newValue: String(newCard.reply || '').slice(0, 120),
    ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }),
  };
}

function esc(s) {
  return String(s ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
}

export function renderGraphSvg(graph) {
  const triples = (graph?.triples || []).slice(-16);
  if (!triples.length) {
    return '<div class="muted">Graf jest pusty. Napisz np. <em>„Liderem projektu Feniks jest Marek. Marek pracuje w firmie Nova. Siedziba firmy Nova jest w Gdańsku.”</em></div>';
  }
  const nodeMap = new Map();
  for (const t of triples) {
    if (!nodeMap.has(t.subject)) nodeMap.set(t.subject, nodeMap.size);
    if (!nodeMap.has(t.value)) nodeMap.set(t.value, nodeMap.size);
  }
  const nodes = [...nodeMap.keys()];
  const W = 360;
  const H = 230;
  const cx = W / 2;
  const cy = H / 2;
  const rx = 122;
  const ry = 80;
  const pos = nodes.map((label, i) => {
    const ang = (2 * Math.PI * i) / Math.max(1, nodes.length) - Math.PI / 2;
    return { label, x: cx + rx * Math.cos(ang), y: cy + ry * Math.sin(ang) };
  });

  let edgesSvg = '';
  for (const t of triples) {
    const a = pos[nodeMap.get(t.subject)];
    const b = pos[nodeMap.get(t.value)];
    if (!a || !b) continue;
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2;
    edgesSvg += `<line x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" stroke="rgba(56,189,248,0.5)" stroke-width="1.4" />`;
    edgesSvg += `<text x="${mx.toFixed(1)}" y="${(my - 3).toFixed(1)}" fill="#94a3b8" font-size="8.5" text-anchor="middle">${esc(t.relation)}</text>`;
  }

  let nodesSvg = '';
  for (const p of pos) {
    const short = p.label.length > 15 ? p.label.slice(0, 14) + '…' : p.label;
    nodesSvg += `<g><rect x="${(p.x - 45).toFixed(1)}" y="${(p.y - 11).toFixed(1)}" width="90" height="22" rx="11" fill="#151923" stroke="rgba(129,140,248,0.7)" stroke-width="1.2" /><text x="${p.x.toFixed(1)}" y="${(p.y + 3).toFixed(1)}" fill="#eef1f7" font-size="9.5" text-anchor="middle">${esc(short)}</text></g>`;
  }

  return `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#0d1016;border-radius:10px;border:1px solid rgba(255,255,255,0.08)">${edgesSvg}${nodesSvg}</svg>`;
}
