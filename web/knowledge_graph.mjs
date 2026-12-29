// Poziom 2+3: Graf Wiedzy (trójki), Multi-Hop Solver, koreferencja, wykrywanie sprzeczności i SVG.
import { foldPl } from './text_utils.mjs';

export function createEmptyGraph() {
  return { triples: [], conflicts: [] };
}

function cleanVal(v) {
  return String(v ?? '').trim().replace(/^["'„”«»\s]+|["'„”«».,;!\?\s]+$/g, '');
}

function normSubj(s) {
  const c = cleanVal(s);
  return c.replace(/^(?:projektu|projektem|projektowi|projekt)\s+/i, (m) => {
    const low = m.toLowerCase();
    return low.startsWith('projekt') ? 'projekt ' : m;
  }).replace(/^(?:aplikacji|aplikacją|aplikację)\s+/i, 'aplikacja ').trim();
}

function subjKey(s) {
  return foldPl(s)
    .replace(/\bprojektu\b/g, 'projekt')
    .replace(/\baplikacji\b/g, 'aplikacja')
    .replace(/\bzespolu\b/g, 'zespol')
    .replace(/\bfeniksa\b/g, 'feniks')
    .replace(/\bjaskolki\b/g, 'jaskolka')
    .replace(/\s+/g, ' ')
    .trim();
}

// Match natural Polish factual relations into (subject, relation, value) triples.
export function extractTriplesFromText(rawText, fallbackSubject = '') {
  const raw = String(rawText ?? '').trim().replace(/[.!?]+$/, '');
  if (!raw) return [];
  const triples = [];
  const add = (subject, relation, value) => {
    const s = normSubj(subject || fallbackSubject);
    const v = cleanVal(value);
    if (!s || !v || foldPl(s).length < 2 || foldPl(v).length < 2) return;
    if (foldPl(s) === foldPl(v)) return;
    triples.push({ subject: s, relation, value: v, ts: new Date().toLocaleTimeString('pl-PL', { hour12: false }) });
  };

  // 1. "Liderem projektu Feniks jest Marek" / "Szefem X jest Y"
  let m = raw.match(/^(?:liderem|szefem|twórcą|tworca|autorem|właścicielem|wlascicielem|opiekunem)\s+(.{2,44}?)\s+(?:jest|został|zostal|to)\s+(.{2,44})$/i);
  if (m) { add(m[1], 'lider', m[2]); return triples; }

  // 2. "Marek mieszka w Krakowie" / "X znajduje się w Y" / "X ma siedzibę w Y"
  m = raw.match(/^(.{2,44}?)\s+(?:mieszka\s+w|pracuje\s+w|znajduje\s+się\s+w|znajduje\s+sie\s+w|mieści\s+się\s+w|miesci\s+sie\s+w|ma\s+siedzibę\s+w|ma\s+siedzibe\s+w|pochodzi\s+z)\s+(.{2,40})$/i);
  if (m) { add(m[1], 'miasto', m[2]); return triples; }

  // 3. "Projekt Feniks startuje w maju" / "X odbywa się w czerwcu" / "X jest w piątek"
  m = raw.match(/^(.{2,44}?)\s+(?:startuje|rusza|odbywa\s+się|odbywa\s+sie|zaczyna\s+się|zaczyna\s+sie|kończy\s+się|konczy\s+sie|ma\s+termin)\s+(?:w|we|na|o|dnia)?\s*(.{2,40})$/i);
  if (m) { add(m[1], 'termin', m[2]); return triples; }

  // 4. "Marek lubi szachy" / "X interesuje się Y"
  m = raw.match(/^(.{2,44}?)\s+(?:lubi|uwielbia|kocha|interesuje\s+się|interesuje\s+sie|pasjonuje\s+się|pasjonuje\s+sie)\s+(.{2,40})$/i);
  if (m) { add(m[1], 'lubi', m[2]); return triples; }

  // 5. "Marek jest fizykiem" / "Marek pracuje jako architekt"
  m = raw.match(/^(.{2,44}?)\s+(?:pracuje\s+jako|jest\s+z\s+zawodu)\s+(.{2,40})$/i);
  if (m) { add(m[1], 'rola', m[2]); return triples; }

  // 6. "X należy do Y" / "X to część Y"
  m = raw.match(/^(.{2,44}?)\s+(?:należy\s+do|nalezy\s+do|jest\s+częścią|jest\s+czescia)\s+(.{2,40})$/i);
  if (m) { add(m[1], 'nalezy_do', m[2]); return triples; }

  // 7. General definition "X to Y" / "X jest Y" / "X — Y"
  m = raw.match(/^(.{2,44}?)\s+(?:to|jest|—|-|:)\s+(.{2,100})$/i);
  if (m && !['to', 'ona', 'on', 'ono'].includes(foldPl(m[1]))) {
    add(m[1], 'opis', m[2]);
  }
  return triples;
}

export function upsertTriples(graph, newTriples) {
  const g = graph ? { triples: graph.triples.slice(), conflicts: graph.conflicts.slice() } : createEmptyGraph();
  const added = [];
  const conflicts = [];
  for (const t of newTriples || []) {
    const sk = subjKey(t.subject);
    const idx = g.triples.findIndex((x) => subjKey(x.subject) === sk && x.relation === t.relation);
    if (idx >= 0) {
      const prev = g.triples[idx];
      if (foldPl(prev.value) !== foldPl(t.value)) {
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
  const qk = subjKey(subjectQuery);
  if (!qk) return [];
  return (graph?.triples || []).filter((t) => {
    const tk = subjKey(t.subject);
    const match = tk === qk || tk.includes(qk) || qk.includes(tk);
    return match && (!relation || t.relation === relation);
  });
}

// 1-hop & 2-hop Multi-Hop reasoning over the Polish knowledge graph!
export function answerMultiHop(query, graph, activeTopics = []) {
  if (!graph || !Array.isArray(graph.triples) || !graph.triples.length) return null;
  const raw = String(query ?? '').trim();
  const f = foldPl(raw);

  // 2-hop: "Gdzie mieszka lider projektu Feniks?" / "Gdzie pracuje lider X?"
  let m = raw.match(/(?:gdzie\s+(?:mieszka|pracuje|znajduje\s+się|znajduje\s+sie|pochodzi)|z\s+jakiego\s+miasta\s+jest)\s+(?:lider|szef|twórca|tworca|autor|właściciel|wlasciciel|opiekun)\s+(.+?)[?!.]*$/i);
  if (m) {
    const target = m[1];
    const hop1 = findTriplesFor(graph, target, 'lider')[0];
    if (hop1) {
      const hop2 = findTriplesFor(graph, hop1.value, 'miasto')[0];
      if (hop2) {
        return {
          answer: `**${hop2.value}** — połączyłem 2 fakty: ${hop1.subject} → lider: **${hop1.value}** → miasto: **${hop2.value}**.`,
          path: `${hop1.subject} → lider → ${hop1.value} → miasto → ${hop2.value}`,
          hops: 2,
          subject: hop1.subject,
        };
      }
      return {
        answer: `Wiem, że liderem **${hop1.subject}** jest **${hop1.value}**, ale nie znam jeszcze miasta dla **${hop1.value}**. Napisz np. *„${hop1.value} mieszka w …”*, a połączę kropki!`,
        path: `${hop1.subject} → lider → ${hop1.value} → miasto: ?`,
        hops: 1,
        subject: hop1.value,
      };
    }
  }

  // 2-hop: "Co lubi lider projektu Feniks?"
  m = raw.match(/(?:co\s+lubi|czym\s+interesuje\s+się|czym\s+interesuje\s+sie)\s+(?:lider|szef|twórca|tworca|autor|opiekun)\s+(.+?)[?!.]*$/i);
  if (m) {
    const hop1 = findTriplesFor(graph, m[1], 'lider')[0];
    if (hop1) {
      const hop2 = findTriplesFor(graph, hop1.value, 'lubi')[0];
      if (hop2) {
        return {
          answer: `**${hop2.value}** — ścieżka: ${hop1.subject} → lider: **${hop1.value}** → lubi: **${hop2.value}**.`,
          path: `${hop1.subject} → lider → ${hop1.value} → lubi → ${hop2.value}`,
          hops: 2,
          subject: hop1.subject,
        };
      }
    }
  }

  // 1-hop pronoun coreference: "A gdzie on mieszka?" / "Kiedy to startuje?"
  const pronTarget = activeTopics && activeTopics.length ? activeTopics[activeTopics.length - 1] : '';
  if (pronTarget && /\b(?:on|ona|ono|jego|jej|tego|to)\b/.test(f)) {
    if (f.includes('gdzie') && (f.includes('mieszka') || f.includes('pracuje') || f.includes('jest'))) {
      const h = findTriplesFor(graph, pronTarget, 'miasto')[0];
      if (h) return { answer: `**${h.subject}** — miasto: **${h.value}**.`, path: `${h.subject} → miasto → ${h.value}`, hops: 1, subject: h.subject };
    }
    if (f.includes('kiedy') && (f.includes('startuje') || f.includes('rusza') || f.includes('odbywa'))) {
      const h = findTriplesFor(graph, pronTarget, 'termin')[0];
      if (h) return { answer: `**${h.subject}** — termin: **${h.value}**.`, path: `${h.subject} → termin → ${h.value}`, hops: 1, subject: h.subject };
    }
    if (f.includes('kto') && (f.includes('lider') || f.includes('szef') || f.includes('autor'))) {
      const h = findTriplesFor(graph, pronTarget, 'lider')[0];
      if (h) return { answer: `Liderem **${h.subject}** jest **${h.value}**.`, path: `${h.subject} → lider → ${h.value}`, hops: 1, subject: h.subject };
    }
  }

  // Direct 1-hop queries
  m = raw.match(/(?:kto\s+jest\s+(?:liderem|szefem|twórcą|tworca|autorem|opiekunem))\s+(.+?)[?!.]*$/i);
  if (m) {
    const h = findTriplesFor(graph, m[1], 'lider')[0];
    if (h) return { answer: `Liderem **${h.subject}** jest **${h.value}**.`, path: `${h.subject} → lider → ${h.value}`, hops: 1, subject: h.subject };
  }
  m = raw.match(/(?:gdzie\s+(?:mieszka|pracuje|znajduje\s+się|znajduje\s+sie))\s+(.+?)[?!.]*$/i);
  if (m) {
    const h = findTriplesFor(graph, m[1], 'miasto')[0];
    if (h) return { answer: `**${h.subject}** → **${h.value}**.`, path: `${h.subject} → miasto → ${h.value}`, hops: 1, subject: h.subject };
  }
  m = raw.match(/(?:kiedy\s+(?:startuje|rusza|odbywa\s+się|odbywa\s+sie|zaczyna\s+się|zaczyna\s+sie))\s+(.+?)[?!.]*$/i);
  if (m) {
    const h = findTriplesFor(graph, m[1], 'termin')[0];
    if (h) return { answer: `**${h.subject}** — termin: **${h.value}**.`, path: `${h.subject} → termin → ${h.value}`, hops: 1, subject: h.subject };
  }
  return null;
}

// Coreference append: "Dopisz do Feniksa, że startuje w maju" / "Dopisz jeszcze, że ..."
export function resolveCoreferenceAndAppend(rawText, activeTopics = [], cards = []) {
  const raw = String(rawText ?? '').trim();
  const mExplicit = raw.match(/^(?:dopisz|dodaj|uzupełnij|uzupelnij)\s+(?:do\s+)?(.{2,40}?)[,:\s]+(?:że|ze)\s+(.{2,160})$/i);
  const mImplicit = raw.match(/^(?:dopisz|dodaj|uzupełnij|uzupelnij)\s+(?:jeszcze|też|tez|do\s+tego)?[,:\s]+(?:że|ze)\s+(.{2,160})$/i);

  let targetTopic = '';
  let addition = '';
  if (mExplicit && !['jeszcze', 'tez', 'też', 'tego', 'niej', 'niego'].includes(foldPl(mExplicit[1]))) {
    targetTopic = cleanVal(mExplicit[1]);
    addition = cleanVal(mExplicit[2]);
  } else if (mImplicit && activeTopics.length) {
    targetTopic = activeTopics[activeTopics.length - 1];
    addition = cleanVal(mImplicit[1]);
  } else {
    return null;
  }

  const tk = subjKey(targetTopic);
  const matchCard = (cards || []).find((c) => {
    if (c.locked_axiom) return false;
    const ck = subjKey(c.title || '');
    return ck === tk || ck.includes(tk) || tk.includes(ck);
  });
  if (!matchCard) return null;

  const oldReply = String(matchCard.reply || '').replace(/[.!?]+$/, '');
  const mergedReply = `${oldReply}. Dodatkowo: ${addition}.`;
  return {
    card: {
      id: matchCard.id,
      title: matchCard.title,
      reply: mergedReply,
      anchors: Array.isArray(matchCard.anchors) ? matchCard.anchors.slice(0, 10) : [matchCard.title],
      citation: matchCard.id,
      created_from: 'coref_append',
    },
    addition,
    targetTopic: matchCard.title,
  };
}

export function detectCardConflict(newCard, existingCards = []) {
  if (!newCard || !newCard.title) return null;
  const nk = subjKey(newCard.title);
  const prev = existingCards.find((c) => c.id === newCard.id || (subjKey(c.title || '') === nk && !c.locked_axiom));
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
  const triples = (graph?.triples || []).slice(-14);
  if (!triples.length) {
    return '<div class="muted">Graf jest pusty. Napisz np. <em>„Liderem projektu Feniks jest Marek”</em>, potem <em>„Marek mieszka w Krakowie”</em>.</div>';
  }
  const nodeMap = new Map();
  for (const t of triples) {
    if (!nodeMap.has(t.subject)) nodeMap.set(t.subject, nodeMap.size);
    if (!nodeMap.has(t.value)) nodeMap.set(t.value, nodeMap.size);
  }
  const nodes = [...nodeMap.keys()];
  const W = 340;
  const H = 220;
  const cx = W / 2;
  const cy = H / 2;
  const rx = 118;
  const ry = 76;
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
    edgesSvg += `<line x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" stroke="rgba(56,189,248,0.45)" stroke-width="1.4" />`;
    edgesSvg += `<text x="${mx.toFixed(1)}" y="${(my - 3).toFixed(1)}" fill="#94a3b8" font-size="9" text-anchor="middle">${esc(t.relation)}</text>`;
  }

  let nodesSvg = '';
  for (const p of pos) {
    const short = p.label.length > 15 ? p.label.slice(0, 14) + '…' : p.label;
    nodesSvg += `<g><rect x="${(p.x - 44).toFixed(1)}" y="${(p.y - 11).toFixed(1)}" width="88" height="22" rx="11" fill="#151923" stroke="rgba(129,140,248,0.65)" stroke-width="1.2" /><text x="${p.x.toFixed(1)}" y="${(p.y + 3).toFixed(1)}" fill="#eef1f7" font-size="9.5" text-anchor="middle">${esc(short)}</text></g>`;
  }

  return `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#0d1016;border-radius:10px;border:1px solid rgba(255,255,255,0.08)">${edgesSvg}${nodesSvg}</svg>`;
}
