// Poziom 2+3: Graf Wiedzy (trójki), Multi-Hop Solver 1/2/3-Hop, fleksja polska,
// koreferencja, wykrywanie sprzeczności i wizualizacja SVG.
import { foldPl } from './text_utils.mjs';

export function createEmptyGraph() {
  return { triples: [], conflicts: [] };
}

function cleanVal(v) {
  return String(v ?? '').trim().replace(/^["'„”«»\s]+|["'„”«».,;!\?\s]+$/g, '');
}

// General Polish suffix stemmer for inflection-robust entity matching (no hardcoded entity lists!).
export function stemPlWord(rawWord) {
  const w = foldPl(rawWord);
  if (w.length <= 4) return w;
  for (const sx of ['ami', 'ach', 'ego', 'emu', 'owi', 'iem', 'iom', 'owej', 'ych', 'ich', 'ej', 'ie', 'em', 'om', 'ow', 'a', 'u', 'y', 'i', 'e']) {
    if (w.endsWith(sx) && w.length - sx.length >= 4) {
      return w.slice(0, w.length - sx.length);
    }
  }
  return w;
}

function normSubj(s) {
  const c = cleanVal(s);
  return c
    .replace(/^(?:projektu|projektem|projektowi|projekcie|projekt)\s+/i, 'projekt ')
    .replace(/^(?:aplikacji|aplikacją|aplikację|aplikacja)\s+/i, 'aplikacja ')
    .replace(/^(?:firmy|firmą|firmę|firmie|firma)\s+/i, 'firma ')
    .replace(/^(?:zespołu|zespole|zespołem|zespolu|zespol)\s+/i, 'zespół ')
    .trim();
}

function subjKey(s) {
  const f = foldPl(s)
    .replace(/\b(?:projektu|projektem|projektowi|projekcie)\b/g, 'projekt')
    .replace(/\b(?:aplikacji|aplikacja|aplikacje)\b/g, 'aplikacja')
    .replace(/\b(?:firmy|firma|firmie|firme)\b/g, 'firma')
    .replace(/\b(?:zespolu|zespole|zespolem)\b/g, 'zespol')
    .replace(/\b(?:lidera|liderem|liderowi|liderze)\b/g, 'lider')
    .replace(/\b(?:siedzibe|siedziby|siedziba)\b/g, 'siedziba')
    .trim();
  if (!f) return '';
  return f.split(/\s+/).map(stemPlWord).join(' ');
}

function subjectMatches(a, b) {
  const ka = subjKey(a);
  const kb = subjKey(b);
  if (!ka || !kb) return false;
  if (ka === kb) return true;
  if (ka.includes(kb) || kb.includes(ka)) return true;
  const ta = ka.split(' ').filter((w) => w.length >= 4);
  const tb = kb.split(' ').filter((w) => w.length >= 4);
  if (!ta.length || !tb.length) return false;
  const lastA = ta[ta.length - 1];
  const lastB = tb[tb.length - 1];
  return lastA === lastB && ta.every((w) => tb.includes(w)) || tb.every((w) => ta.includes(w));
}

function splitClauses(rawText) {
  const s = String(rawText ?? '').trim();
  if (!s) return [];
  // Split on sentence punctuation, semicolons, or Polish relative/joining clauses (", który", "; ")
  return s
    .split(/(?<=[.!?])\s+|\s*;\s*|\s*,\s*(?=(?:który|ktora|która|ktory|a\s+lider|a\s+siedzib|a\s+jej|a\s+jego))/i)
    .map((x) => x.trim().replace(/[.!?]+$/, ''))
    .filter((x) => x.length >= 5);
}

function extractClauseTriple(clause, fallbackSubject = '') {
  const raw = String(clause ?? '').trim().replace(/[.!?]+$/, '');
  if (!raw || raw.includes('?')) return null;
  const make = (subject, relation, value) => {
    const s = normSubj(subject || fallbackSubject);
    const v = cleanVal(value);
    if (!s || !v || foldPl(s).length < 2 || foldPl(v).length < 2) return null;
    if (subjKey(s) === subjKey(v)) return null;
    return { subject: s, relation, value: v, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) };
  };

  // 1. Leadership: "Liderem projektu Feniks jest Marek"
  let m = raw.match(/^(?:liderem|szefem|twórcą|tworca|autorem|właścicielem|wlascicielem|opiekunem)\s+(.{2,44}?)\s+(?:jest|został|zostal|to)\s+(.{2,44})$/i);
  if (m) return make(m[1], 'lider', m[2]);

  // 2. Company / affiliation: "Marek pracuje w firmie Nova" / "Marek należy do firmy Nova"
  m = raw.match(/^(.{2,44}?)\s+(?:pracuje\s+w\s+firmie|działa\s+w\s+firmie|dziala\s+w\s+firmie|jest\s+z\s+firmy|należy\s+do\s+firmy|nalezy\s+do\s+firmy|zatrudniony\s+jest\s+w\s+firmie)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'firma', normSubj(`firma ${m[2]}`));

  // 3. HQ / City: "Siedziba firmy Nova jest w Gdańsku" / "Marek mieszka w Krakowie"
  m = raw.match(/^(?:siedziba|biuro|centrala)\s+(.{2,44}?)\s+(?:jest\s+w|znajduje\s+się\s+w|znajduje\s+sie\s+w|mieści\s+się\s+w|miesci\s+sie\s+w|leży\s+w|lezy\s+w|to)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'miasto', m[2]);
  m = raw.match(/^(.{2,44}?)\s+(?:mieszka\s+w|pracuje\s+w|znajduje\s+się\s+w|znajduje\s+sie\s+w|mieści\s+się\s+w|miesci\s+sie\s+w|ma\s+siedzibę\s+w|ma\s+siedzibe\s+w|pochodzi\s+z)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'miasto', m[2]);

  // 4. Technology: "Projekt Feniks używa Rust" / "Aplikacja X jest napisana w Pythonie"
  m = raw.match(/^(.{2,44}?)\s+(?:używa|uzywa|korzysta\s+z|działa\s+na|dziala\s+na|napisan[yae]\s+(?:jest\s+)?w)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'technologia', m[2]);

  // 5. Budget: "Budżet projektu Feniks to 500 tys."
  m = raw.match(/^budżet\s+(.{2,44}?)\s+(?:to|wynosi|jest)\s+(.{2,40})$/i) || raw.match(/^budzet\s+(.{2,44}?)\s+(?:to|wynosi|jest)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'budzet', m[2]);

  // 6. Schedule / date: "Projekt Feniks startuje w maju"
  m = raw.match(/^(.{2,44}?)\s+(?:startuje|rusza|odbywa\s+się|odbywa\s+sie|zaczyna\s+się|zaczyna\s+sie|kończy\s+się|konczy\s+sie|ma\s+termin)\s+(?:w|we|na|o|dnia)?\s*(.{2,40})$/i);
  if (m) return make(m[1], 'termin', m[2]);

  // 7. Likes / interests
  m = raw.match(/^(.{2,44}?)\s+(?:lubi|uwielbia|kocha|interesuje\s+się|interesuje\s+sie|pasjonuje\s+się|pasjonuje\s+się|pasjonuje\s+sie)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'lubi', m[2]);

  // 8. Role
  m = raw.match(/^(.{2,44}?)\s+(?:pracuje\s+jako|jest\s+z\s+zawodu)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'rola', m[2]);

  // 9. Membership
  m = raw.match(/^(.{2,44}?)\s+(?:należy\s+do|nalezy\s+do|jest\s+częścią|jest\s+czescia)\s+(.{2,40})$/i);
  if (m) return make(m[1], 'nalezy_do', m[2]);

  // 10. General definition "X to Y" / "X jest Y"
  m = raw.match(/^(.{2,44}?)\s+(?:to|jest|—|-|:)\s+(.{2,100})$/i);
  if (m && !['to', 'ona', 'on', 'ono'].includes(foldPl(m[1]))) {
    return make(m[1], 'opis', m[2]);
  }
  return null;
}

export function extractTriplesFromText(rawText, fallbackSubject = '') {
  const triples = [];
  let prevSubj = fallbackSubject;
  for (const cl of splitClauses(rawText)) {
    const t = extractClauseTriple(cl, prevSubj);
    if (t) {
      triples.push(t);
      prevSubj = t.subject;
    }
  }
  return triples;
}

export function upsertTriples(graph, newTriples) {
  const g = graph ? { triples: graph.triples.slice(), conflicts: graph.conflicts.slice() } : createEmptyGraph();
  const added = [];
  const conflicts = [];
  for (const t of newTriples || []) {
    const idx = g.triples.findIndex((x) => subjectMatches(x.subject, t.subject) && x.relation === t.relation);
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
        g.triples[idx] = { ...prev, value: t.value, ts: conf.ts };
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
  return (graph?.triples || []).filter((t) => {
    const match = subjectMatches(t.subject, subjectQuery);
    return match && (!relation || t.relation === relation);
  });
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

  // 3-hop: "Gdzie ma siedzibę firma lidera projektu Feniks?"
  let m = raw.match(/(?:gdzie\s+(?:ma\s+siedzibę|ma\s+siedzibe|jest|znajduje\s+się|znajduje\s+sie|mieści\s+się|miesci\s+sie))\s+firma\s+(?:lidera|szefa|twórcy|tworcy|autora|opiekuna)\s+(.+?)[?!.]*$/i);
  if (m) {
    const ch = followChain(graph, m[1], ['lider', 'firma', 'miasto']);
    if (ch.complete) {
      return {
        answer: `**${ch.answer}** — połączyłem 3 fakty: ${formatChainPath(ch.steps)}.`,
        path: formatChainPath(ch.steps),
        hops: 3,
        subject: ch.steps[0].subject,
      };
    }
    if (ch.steps.length) {
      return {
        answer: `Mam część ścieżki (${formatChainPath(ch.steps, ch.missingRel)}), ale brakuje jeszcze relacji **${ch.missingRel}** dla **${ch.missingSubj}**. Dopisz ją, a połączę wszystkie 3 kroki!`,
        path: formatChainPath(ch.steps, ch.missingRel),
        hops: ch.steps.length,
        subject: ch.missingSubj,
      };
    }
  }

  // 2-hop: "W jakiej firmie pracuje lider projektu Feniks?"
  m = raw.match(/(?:w\s+jakiej\s+firmie\s+(?:pracuje|działa|dziala)|dla\s+jakiej\s+firmy\s+pracuje)\s+(?:lider|szef|twórca|tworca|autor|opiekun)\s+(.+?)[?!.]*$/i);
  if (m) {
    const ch = followChain(graph, m[1], ['lider', 'firma']);
    if (ch.complete) {
      return { answer: `**${ch.answer}** — ścieżka: ${formatChainPath(ch.steps)}.`, path: formatChainPath(ch.steps), hops: 2, subject: ch.steps[0].subject };
    }
  }

  // 2-hop: "Gdzie mieszka lider projektu Feniks?"
  m = raw.match(/(?:gdzie\s+(?:mieszka|pracuje|znajduje\s+się|znajduje\s+sie|pochodzi)|z\s+jakiego\s+miasta\s+jest)\s+(?:lider|szef|twórca|tworca|autor|właściciel|wlasciciel|opiekun)\s+(.+?)[?!.]*$/i);
  if (m) {
    const ch = followChain(graph, m[1], ['lider', 'miasto']);
    if (ch.complete) {
      return { answer: `**${ch.answer}** — połączyłem 2 fakty: ${formatChainPath(ch.steps)}.`, path: formatChainPath(ch.steps), hops: 2, subject: ch.steps[0].subject };
    }
    if (ch.steps.length === 1) {
      return {
        answer: `Wiem, że liderem **${ch.steps[0].subject}** jest **${ch.steps[0].value}**, ale nie znam jeszcze miasta dla **${ch.steps[0].value}**. Napisz np. *„${ch.steps[0].value} mieszka w …”*, a połączę kropki!`,
        path: formatChainPath(ch.steps, 'miasto'),
        hops: 1,
        subject: ch.steps[0].value,
      };
    }
  }

  // 2-hop: "Co lubi lider projektu Feniks?"
  m = raw.match(/(?:co\s+lubi|czym\s+interesuje\s+się|czym\s+interesuje\s+sie)\s+(?:lider|szef|twórca|tworca|autor|opiekun)\s+(.+?)[?!.]*$/i);
  if (m) {
    const ch = followChain(graph, m[1], ['lider', 'lubi']);
    if (ch.complete) {
      return { answer: `**${ch.answer}** — ścieżka: ${formatChainPath(ch.steps)}.`, path: formatChainPath(ch.steps), hops: 2, subject: ch.steps[0].subject };
    }
  }

  // 1-hop pronoun coreference: "A gdzie on mieszka?" / "Kiedy to startuje?"
  const pronTarget = activeTopics && activeTopics.length ? activeTopics[activeTopics.length - 1] : '';
  if (pronTarget && /\b(?:on|ona|ono|jego|jej|tego|to)\b/.test(f)) {
    if (f.includes('gdzie') && (f.includes('mieszka') || f.includes('pracuje') || f.includes('jest') || f.includes('siedzib'))) {
      const h = findTriplesFor(graph, pronTarget, 'miasto')[0];
      if (h) return { answer: `**${h.subject}** — miasto: **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject };
    }
    if (f.includes('kiedy') && (f.includes('startuje') || f.includes('rusza') || f.includes('odbywa'))) {
      const h = findTriplesFor(graph, pronTarget, 'termin')[0];
      if (h) return { answer: `**${h.subject}** — termin: **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject };
    }
    if (f.includes('kto') && (f.includes('lider') || f.includes('szef') || f.includes('autor'))) {
      const h = findTriplesFor(graph, pronTarget, 'lider')[0];
      if (h) return { answer: `Liderem **${h.subject}** jest **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject };
    }
  }

  // Direct 1-hop queries
  m = raw.match(/(?:kto\s+jest\s+(?:liderem|szefem|twórcą|tworca|autorem|opiekunem))\s+(.+?)[?!.]*$/i);
  if (m) {
    const h = findTriplesFor(graph, m[1], 'lider')[0];
    if (h) return { answer: `Liderem **${h.subject}** jest **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject };
  }
  m = raw.match(/(?:gdzie\s+(?:mieszka|pracuje|znajduje\s+się|znajduje\s+sie|ma\s+siedzibę|ma\s+siedzibe))\s+(.+?)[?!.]*$/i);
  if (m) {
    const h = findTriplesFor(graph, m[1], 'miasto')[0];
    if (h) return { answer: `**${h.subject}** → **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject };
  }
  m = raw.match(/(?:kiedy\s+(?:startuje|rusza|odbywa\s+się|odbywa\s+sie|zaczyna\s+się|zaczyna\s+sie))\s+(.+?)[?!.]*$/i);
  if (m) {
    const h = findTriplesFor(graph, m[1], 'termin')[0];
    if (h) return { answer: `**${h.subject}** — termin: **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject };
  }
  m = raw.match(/(?:z\s+jakiej\s+technologii\s+korzysta|jakiej\s+technologii\s+używa|jakiej\s+technologii\s+uzywa|w\s+czym\s+jest\s+napisan[ya])\s+(.+?)[?!.]*$/i);
  if (m) {
    const h = findTriplesFor(graph, m[1], 'technologia')[0];
    if (h) return { answer: `**${h.subject}** używa: **${h.value}**.`, path: formatChainPath([h]), hops: 1, subject: h.subject };
  }
  return null;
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
