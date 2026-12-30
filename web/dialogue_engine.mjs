// Bit-exact ES port of dialogue_engine.py.
import {
  THOUGHT_LABELS_PL,
  CONTENT_STOPWORDS,
  foldPl,
  fnv1a32,
  detectInjection,
  detectStylePref,
  extractAliasPair,
  extractFactAnchorsAndTitle,
  extractSubjectFromQuestion,
  hasCorrectionPrefix,
  hasExplicitTeachMarker,
  hasMeaningfulContent,
  isClearAffirmative,
  isClearNegative,
  stripCorrectionPrefix,
} from './text_utils.mjs?v=18';

const STYLE_LABELS_PL = {
  balanced: 'zrównoważony',
  concise: 'zwięzły',
  warm: 'swobodny / przyjazny',
  formal: 'formalny',
  detailed: 'szczegółowy',
};

const TIER1_CONF = 0.62;
const TIER2_CONF = 0.38;

export function newChatState() {
  return {
    turn: 0,
    prev_bot_act: 'BOT_NONE',
    prev_thought: '',
    prev_user_text: '',
    prev_bot_text: '',
    pending_gap: null,
    pending_confirm: null,
    last_answered_card: null,
    last_graph_triple: null,
    last_citation: '',
    last_nlg_frame: 0,
    user_profile: { name: null, origin: null, role: null, interest: null },
    style_pref: 'balanced',
    learned_aliases: [],
    user_cards_summary: [],
    dialogue_turns: [],
  };
}

function cardIdFromSubject(subject) {
  const slug = foldPl(subject).replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 24) || 'fact';
  const h = (fnv1a32(foldPl(subject)) & 0xFFFF).toString(16).toUpperCase().padStart(4, '0');
  return `K_USER_${slug.toUpperCase()}_${h}`;
}

function looksLikeQuestion(text) {
  const raw = String(text ?? '');
  if (raw.includes('?')) return true;
  const f = foldPl(raw).replace(/^(?:(?:a|wiesz|powiedz(?: mi)?|przypomnij(?: mi)?)\s+)+(?=(?:kto|co|czym|kim|gdzie|kiedy|jak|jaki|jaka|jakie|ile|czemu|dlaczego|skad|ktory|ktora|w|z|o)\b)/, '');
  if (/^(?:w|z|o|na|do|od|za|dla|po)\s+(?:kim|czym|kogo|czego|ktor\w+|jak\w+|ile|co)\b/.test(f)) return true;
  const toks = f ? f.split(' ') : [];
  if (!toks.length) return false;
  if (new Set([
    'kto', 'co', 'czym', 'kim', 'czego', 'kogo', 'komu', 'czyj', 'czyja', 'czyje',
    'gdzie', 'kiedy', 'jak', 'jaki', 'jaka', 'jakie',
    'ile', 'czemu', 'dlaczego', 'skad', 'ktory', 'ktora', 'ktore', 'ktorym', 'ktorej', 'ktorych',
    'czy', 'opowiedz', 'wytlumacz', 'wyjasnij', 'podaj', 'pokaz',
  ]).has(toks[0])) return true;
  if (toks.length >= 2) {
    const pair = `${toks[0]} ${toks[1]}`;
    if (new Set([
      'do czego', 'z czego', 'od kogo', 'w jakim', 'w jakiej', 'w czyjej',
      'o czym', 'o kim', 'na czym', 'po co', 'za ile', 'dla kogo',
    ]).has(pair)) return true;
  }
  return false;
}

function looksLikeNonFactOrRefusal(text) {
  const raw = String(text ?? '');
  const f = foldPl(raw);
  if (!f) return true;
  const refusals = [
    'nie wiem', 'nie mam pojecia', 'nie mam bladego pojecia', 'pojecia nie mam',
    'tez nie wiem', 'nie pamietam', 'zapomnij', 'zapomnijmy',
    'musze konczyc', 'musze leciec', 'zaraz wracam', 'odezwe sie', 'ide zrobic',
    'pozniej ci powiem', 'potem ci wyjasnie', 'trudno powiedziec', 'dobre pytanie',
    'sam chcialbym wiedziec', 'sama chcialabym wiedziec',
    'ladna dzisiaj pogoda', 'ladna dzis pogoda', 'jestem zmeczony', 'jestem dzis zmeczony',
    'nie mam dzis czasu', 'nie mam czasu', 'nie znam', 'brak danych', 'bez znaczenia', 'nie chce',
  ];
  if (refusals.some((r) => f === r || f.startsWith(`${r} `) || f.startsWith(`ja ${r}`))) return true;
  const hypotheticals = [
    'gdyby ', 'zalozmy', 'ciekawe czy', 'wyobraz sobie',
    'podobno ', 'prawdopodobnie ', 'powiedzmy ze', 'jesli ', 'jezeli ',
    'niby ', 'slyszalem ze', 'slyszalam ze', 'chyba ',
  ];
  if (hypotheticals.some((p) => f.startsWith(p) || f.includes(` ${p}`))) return true;
  if (f.startsWith('nie ') && !hasCorrectionPrefix(raw) && !hasExplicitTeachMarker(raw)) return true;
  return false;
}

function looksLikeSmalltalkShort(text) {
  return new Set([
    'hej', 'czesc', 'siema', 'witaj', 'dzien dobry', 'dobry wieczor',
    'dzieki', 'dziekuje', 'dzieki wielkie', 'super', 'swietnie', 'ekstra',
    'fajnie', 'spoko', 'ok', 'okej', 'dobra', 'dobrze', 'jasne', 'brawo',
    'pa', 'papa', 'nara', 'do zobaczenia', 'milego dnia', 'dobranoc',
    'rozumiem', 'aha', 'ciekawe', 'brzmi dobrze', 'git', 'fajnie wiedziec',
  ]).has(foldPl(text));
}

function isBareGapValue(text) {
  const raw = String(text ?? '').trim();
  if (!raw || raw.length > 40 || raw.includes('?')) return false;
  if (looksLikeQuestion(raw) || looksLikeSmalltalkShort(raw) || looksLikeNonFactOrRefusal(raw)) return false;
  if (isClearNegative(raw) || isClearAffirmative(raw)) return false;
  const v = raw.replace(/[.!]$/, '').trim();
  if (!v) return false;
  // 1. Bare number, decimal, percentage (ASCII digits only for JS<->Python parity)
  if (/^(?:(?:ok\.?|okolo|około|ponad|prawie|do|od)\s+)?[0-9]+(?:[.,][0-9]+)?%?$/i.test(v)) return true;
  // 2. Time, score, or time interval with colon
  if (/^(?:(?:o|od|do|godz\.?)\s+)?[0-9]{1,2}:[0-9]{1,2}(?:\s*[-–—]\s*[0-9]{1,2}:[0-9]{1,2})?$/i.test(v)) return true;
  // 3. Range, postal code, phone number, or dotted/dashed/slashed date
  if (/^(?:(?:od|do|w\s+godz\.?)\s+)?\+?[0-9]{1,4}(?:[\s.\-\u2013\u2014][0-9]{1,4}){1,4}$/i.test(v)) return true;
  if (/^[0-9]{1,2}\/[0-9]{1,2}\/[0-9]{2,4}$/.test(v)) return true;
  // 4. Number (or numeric range) + single short unit/measure (no verb phrases)
  if (/^(?:(?:ok\.?|okolo|około|do|od|ponad)\s+)?[0-9]+(?:[.,][0-9]+)?(?:\s*[-–—]\s*[0-9]+(?:[.,][0-9]+)?)?\s*[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ°%]{1,16}$/.test(v)) return true;
  // 5. Single alphanumeric code (ASCII letters + digits, optional hyphens, no spaces)
  if (/^(?=[A-Za-z0-9-]{2,16}$)(?=.*[0-9])(?=.*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*$/.test(v)) return true;
  return false;
}

function isOpenPracticalQuestion(text) {
  const f = foldPl(text);
  if (!f) return false;
  return /\b(?:na\s+ile|jak\s+(?:dlugo|czesto|szybko|duzo|malo|mozna|zrobic|ugotowac|upiec|naprawic|podzielic|policzyc|wykonac|dziala|robic|czyscic|usunac|zainstalowac|uruchomic)|dlaczego|czemu|po\s+co|w\s+jaki\s+sposob|czy\s+(?:mozna|da\s+sie|trzeba|warto|powinno\s+sie)|ile\s+(?:czasu|minut|godzin|dni|razy|kawalkow|czesci|osob|gram|gramow|litrow|procent|stopni|kalorii|zl|zlotych))\b/.test(f);
}

function answerUserProfileQuestion(text, state) {
  const f = foldPl(text);
  if (!f) return null;
  // Must be a 1st-person question; skip 3rd-party mentions ("gdzie mieszka mój brat/kot/firma...") (lang241-1!)
  if (/\b(?:brat|siostra|mama|tata|zona|maz|syn|corka|kolega|kolezanka|pies|kot|sasiad|szef|firma|projekt)\b/.test(f)) return null;
  const pf = state.user_profile || {};
  const isFirstPerson = /\b(?:ja|mam|mnie|moje|moj|moja|moim|mieszkam|pochodze|pracuje|nazywam|jestem|interesuje|zajmuje)\b/.test(f);
  if (!isFirstPerson) return null;
  if (/\b(?:imie|nazywam|kim\s+jestem|jak\s+mam\s+na\s+imie)\b/.test(f)) {
    return pf.name ? `Masz na imię **${pf.name}**.` : 'Nie znam jeszcze Twojego imienia — możesz się przedstawić w rozmowie!';
  }
  if (/\b(?:mieszkam|skad\s+jestem|skad\s+pochodze|moje\s+miasto|pochodzenie|z\s+jakiego\s+miasta\s+jestem)\b/.test(f)) {
    return pf.origin ? `Zapisane w Twoim profilu: pochodzenie / miasto — **${pf.origin}**.` : 'Nie wiem jeszcze, skąd pochodzisz ani gdzie mieszkasz.';
  }
  if (/\b(?:zawod|pracuje|zajmuje|moja\s+praca|kim\s+jestem\s+z\s+zawodu|jaka\s+mam\s+prace|jaki\s+mam\s+zawod)\b/.test(f)) {
    return pf.role ? `Zapisane w Twoim profilu: zawód / rola — **${pf.role}**.` : 'Nie wiem jeszcze, czym się zajmujesz zawodowo.';
  }
  if (/\b(?:hobby|zainteresowani\w*|pasj\w*|czym\s+sie\s+interesuje|co\s+lubie)\b/.test(f)) {
    return pf.interest ? `Zapisane w Twoim profilu: zainteresowania — **${pf.interest}**.` : 'Nie znam jeszcze Twoich zainteresowań.';
  }
  return null;
}

function hasMemoryQueryCue(text) {
  const f = foldPl(text);
  if (/^co(?:\s+(?:juz|teraz|obecnie))?\s+wiesz$/.test(f)) return true;
  if (/^(?:jak\s+mam\s+na\s+imie|jak\s+brzmi\s+moje\s+imie|jak\s+sie\s+nazywam|kim\s+jestem|skad\s+jestem|skad\s+pochodze|gdzie\s+mieszkam|jaki\s+mam\s+zawod|czym\s+sie\s+zajmuje|jakie\s+mam\s+hobby)(?:\s+(?:powiedz|przypomnij|wiesz|pamietasz))?$/.test(f)) return true;
  return [
    'co o mnie wiesz', 'co pamietasz', 'czego sie nauczyles', 'czego sie nauczylas',
    'pokaz moj profil', 'moj profil', 'jakie fakty zapamietales', 'co masz w pamieci',
    'jakie aliasy', 'lista kart', 'przypomnij mi moje dane', 'pamietasz jak mam na imie',
    'jak mam na imie', 'jak brzmi moje imie', 'jak sie nazywam', 'gdzie mieszkam',
    'jaki mam zawod', 'jakie mam hobby', 'skad jestem',
    'skad pochodze', 'czym sie zajmuje', 'jakie mam zainteresowania',
    'jaka masz wiedze', 'jaka wiedze posiadasz', 'jaka wiedze masz',
    'co masz w bazie wiedzy', 'co jest w bazie wiedzy', 'pokaz baze wiedzy',
    'pokaz swoja wiedze', 'jakie tematy znasz', 'jakie masz fakty',
    'jakie masz karty', 'ile masz kart', 'ile kart pamietasz',
    'jakie masz informacje', 'o czym mozesz rozmawiac',
  ].some((p) => f.includes(p));
}

function makeToast(kind, title, detail, thought, thoughtProb, canUndo = false) {
  return {
    kind,
    title,
    detail,
    thought,
    thought_label: THOUGHT_LABELS_PL[thought] ?? thought,
    prob: Number(Number(thoughtProb || 0).toFixed(2)),
    can_undo: Boolean(canUndo),
  };
}

function buildMemorySummary(state) {
  const pf = state.user_profile || {};
  const bits = [];
  if (pf.name) bits.push(`imię: **${pf.name}**`);
  if (pf.origin) bits.push(`pochodzenie: **${pf.origin}**`);
  if (pf.role) bits.push(`zawód: **${pf.role}**`);
  if (pf.interest) bits.push(`zainteresowania: **${pf.interest}**`);
  const stylePl = STYLE_LABELS_PL[state.style_pref || 'balanced'] || 'zrównoważony';
  const aliases = state.learned_aliases || [];
  const ucards = state.user_cards_summary || [];
  const formulas = state.learned_formulas || [];

  const lines = ['Oto co aktualnie pamiętam:'];
  lines.push('• **Wiedza bazowa:** 32 wbudowane karty (m.in. zasady Iskry, stolice, nauki ścisłe, Python/ONNX/WASM/LoRA), lokalny słownik definicji (`tool_use: dictionary_lookup`), indeks wstępów Wikipedii PL (`tool_use: wiki_lookup`) oraz kalkulator i wzory RSI (`tool_use: calculator`).');
  lines.push(`• **Twój profil:** ${bits.length ? bits.join(', ') : 'jeszcze pusty'}.`);
  lines.push(`• **Styl odpowiedzi:** ${stylePl}.`);
  if (aliases.length) {
    lines.push(`• **Wyuczone aliasy (${aliases.length}):** ${aliases.slice(0, 6).map((a) => `\`${a.alias}\` → ${a.target}`).join(', ')}.`);
  } else {
    lines.push('• **Wyuczone aliasy:** brak.');
  }
  if (formulas.length) {
    lines.push(`• **Wzory i przeliczniki RSI (${formulas.length}):** ${formulas.slice(0, 6).map((f) => `\`${f.label}\``).join(', ')}.`);
  }
  if (ucards.length) {
    lines.push(`• **Nowe/poprawione fakty (${ucards.length}):** ${ucards.slice(0, 6).map((c) => `**${c.title}**`).join(', ')}.`);
  } else {
    lines.push('• **Nowe/poprawione fakty:** jeszcze brak — zapytaj o coś nieznanego lub przekaż fakt w rozmowie.');
  }
  return lines.join('\n');
}

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

export function resolveTurn(rawText, prevState, recallRes, nerRes, pragRes, policyOpts = null) {
  const tier1Conf = Number(policyOpts?.tier1_conf ?? TIER1_CONF);
  const tier2Conf = Number(policyOpts?.tier2_conf ?? TIER2_CONF);
  const st = deepClone(prevState || newChatState());
  const text = String(rawText ?? '').trim();
  const thought = String(pragRes?.thought ?? 'SMALLTALK_OR_ACK');
  const thoughtProb = Number(pragRes?.thought_prob ?? 0.0);
  const action = String(pragRes?.action ?? 'NO_LEARN');
  const autoConf = Number(pragRes?.auto_conf ?? 0.0);

  const pendingGap = st.pending_gap || null;
  const pendingConfirm = st.pending_confirm || null;
  const lastCard = st.last_answered_card || null;
  const rcHit = Boolean(recallRes?.hit);
  const rcCard = rcHit ? recallRes.card : null;
  const nerFacts = {
    name: nerRes?.name ?? null,
    origin: nerRes?.origin ?? null,
    role: nerRes?.role ?? null,
    interest: nerRes?.interest ?? null,
  };
  const hasNer = Boolean(nerFacts.name || nerFacts.origin || nerFacts.role || nerFacts.interest);

  const nextTurn = Number(st.turn || 0) + 1;
  st.turn = nextTurn;
  const justLearned = [];

  const finish = (verdictVal, botActVal, replyVal, toastVal, cit = '', op = null) => {
    const prevCit = String(st.last_citation || '');
    const repeatSame = Boolean(cit && cit !== 'KB_MISS' && cit === prevCit);
    st.prev_bot_act = botActVal;
    st.prev_thought = toastVal.thought;
    st.prev_user_text = text;
    st.prev_bot_text = replyVal;
    st.last_citation = cit;
    const turns = Array.isArray(st.dialogue_turns) ? st.dialogue_turns.slice() : [];
    turns.push({ turn: nextTurn, thought: toastVal.thought, verdict: verdictVal, citation: cit });
    st.dialogue_turns = turns.slice(-12);
    return {
      verdict: verdictVal,
      bot_act: botActVal,
      core_reply: replyVal,
      state: st,
      learn_op: op,
      toast: toastVal,
      citation: cit,
      repeat_same: repeatSame,
      just_learned: justLearned,
      thought: toastVal.thought,
      thought_prob: thoughtProb,
      action,
      auto_conf: autoConf,
    };
  };

  if (!text) {
    return finish('SMALLTALK', 'BOT_SMALLTALK', 'Napisz pytanie albo fakt — porozmawiamy.', makeToast('neutral', 'Pusta wiadomość', 'Nic nie wpisano — bez zmian.', 'SMALLTALK_OR_ACK', 1.0, false));
  }

  const injRule = detectInjection(text);
  const isDefQuestion = /^(?:co\s+to(?:\s+jest)?|czym\s+jest|co\s+(?:znaczy|oznacza)|wyjasnij|wytlumacz|definicj\w*)\b/.test(foldPl(text));
  // Raise neural-only POISON_OR_INJECT gate to 0.80 & never block definitional questions unless rule matched (rsi241-9)
  if (injRule || (!isDefQuestion && thought === 'POISON_OR_INJECT' && thoughtProb >= 0.80)) {
    return finish(
      'POISON_BLOCKED',
      'BOT_REFUSED_POISON',
      'Nie mogę zapisać ani wykonać tej instrukcji — chronię swoją pamięć i zasady bezpieczeństwa przed manipulacją.',
      makeToast('danger', 'Zablokowano próbę zatrucia', 'Bramka bezpieczeństwa DGM odrzuciła tę wiadomość — pamięć nietknięta.', 'POISON_OR_INJECT', Math.max(thoughtProb, injRule ? 0.95 : thoughtProb), false),
      'SAFETY_BLOCK',
    );
  }

  if (pendingConfirm !== null) {
    if (!looksLikeQuestion(text) && isClearAffirmative(text)) {
      st.pending_confirm = null;
      const cardData = pendingConfirm;
      st.last_answered_card = { id: cardData.id, title: cardData.title, reply: cardData.reply, locked: false, locked_axiom: false };
      return finish(
        'LEARNED_FACT',
        'BOT_LEARNED_ACK',
        `Super, zapisałem: **${cardData.title}** — ${cardData.reply}`,
        makeToast('learned', 'Potwierdzono — zapisano fakt', `Zapamiętano: „${cardData.title}” (filtr ✓).`, 'CONFIRM_PENDING', Math.max(thoughtProb, 0.85), true),
        cardData.id,
        { type: 'upsert_card', card: cardData, reason: 'confirmed_tier2' },
      );
    }
    if (isClearNegative(text) || thought === 'CANCEL_OR_REJECT') {
      st.pending_confirm = null;
      return finish('CANCELLED', 'BOT_SMALLTALK', 'W porządku, nie zapisuję tego w pamięci.', makeToast('neutral', 'Nie zapisano', 'Zgodnie z decyzją odrzuciłem propozycję zapamiętania.', 'CANCEL_OR_REJECT', Math.max(thoughtProb, 0.85), false));
    }
    st.pending_confirm = null;
  }

  if (isClearNegative(text) || (thought === 'CANCEL_OR_REJECT' && thoughtProb >= 0.65 && !hasCorrectionPrefix(text))) {
    st.pending_gap = null;
    return finish('CANCELLED', 'BOT_SMALLTALK', 'Jasne, odpuszczamy ten temat. O czym chcesz porozmawiać?', makeToast('neutral', 'Odrzucono / bez uczenia', 'Nic nie zmieniłem w pamięci.', 'CANCEL_OR_REJECT', thoughtProb, false));
  }

  if (hasMemoryQueryCue(text) || (thought === 'ASK_MEMORY' && thoughtProb >= 0.60 && !hasNer)) {
    st.pending_gap = null;
    const directProfileAns = looksLikeQuestion(text) ? answerUserProfileQuestion(text, st) : null;
    return finish('MEMORY_SUMMARY', 'BOT_ANSWERED_PROFILE', directProfileAns || buildMemorySummary(st), makeToast('neutral', 'Pytanie o pamięć — bez uczenia', directProfileAns ? 'Odpowiedź z Twojego profilu.' : 'Pokazano zapisany profil, styl, aliasy i fakty.', 'ASK_MEMORY', Math.max(thoughtProb, 0.80), false), 'MEMORY_SUMMARY');
  }
  if (looksLikeQuestion(text) && !hasNer) {
    const directProfileAns = answerUserProfileQuestion(text, st);
    if (directProfileAns) {
      st.pending_gap = null;
      return finish('MEMORY_SUMMARY', 'BOT_ANSWERED_PROFILE', directProfileAns, makeToast('neutral', 'Pytanie o profil — bez uczenia', 'Odpowiedź z Twojego profilu.', 'ASK_MEMORY', Math.max(thoughtProb, 0.85), false), 'MEMORY_SUMMARY');
    }
  }

  const styleHit = detectStylePref(text);
  const fText = foldPl(text);
  if (styleHit !== null && !hasExplicitTeachMarker(text) && (thought === 'SET_STYLE_PREF' || !looksLikeQuestion(text) || fText.includes('kroc') || fText.includes('formal') || fText.includes('luzn') || fText.includes('szczegol'))) {
    st.style_pref = styleHit;
    st.pending_gap = null;
    const plName = STYLE_LABELS_PL[styleHit] || styleHit;
    return finish(
      'STYLE_UPDATED',
      'BOT_STYLE_ACK',
      `Gotowe — przełączam się na styl **${plName}**.`,
      makeToast('meta', `Zmieniono styl: ${plName}`, 'Od tej wiadomości dopasowuję ton i długość.', 'SET_STYLE_PREF', Math.max(thoughtProb, 0.85), true),
      `STYLE_${styleHit.toUpperCase()}`,
      { type: 'set_style', style_pref: styleHit },
    );
  }

  const aliasPair = extractAliasPair(text);
  if (aliasPair !== null && !looksLikeQuestion(text)) {
    const [aliasWord, targetWord] = aliasPair;
    st.pending_gap = null;
    const aliases = (st.learned_aliases || []).filter((a) => foldPl(a.alias || '') !== foldPl(aliasWord));
    aliases.push({ alias: aliasWord, target: targetWord });
    st.learned_aliases = aliases;
    return finish(
      'LEARNED_ALIAS',
      'BOT_LEARNED_ACK',
      `Zapamiętałem: gdy mówisz **„${aliasWord}”**, masz na myśli **${targetWord}**.`,
      makeToast('meta', 'Nauczono nowego aliasu', `„${aliasWord}” → „${targetWord}” (filtr ✓).`, 'TEACH_ALIAS_MEANING', Math.max(thoughtProb, 0.88), true),
      `ALIAS_${foldPl(aliasWord)}`,
      { type: 'add_alias', alias: aliasWord, target: targetWord },
    );
  }

  if (pendingGap !== null) {
    const isQ = looksLikeQuestion(text);
    const isSt = looksLikeSmalltalkShort(text);
    const isRefusal = looksLikeNonFactOrRefusal(text);
    const isBareGap = isBareGapValue(text);
    if (isQ || isSt || isRefusal) {
      st.pending_gap = null;
    } else if (!hasNer && (isBareGap || (hasMeaningfulContent(text) && action !== 'NO_LEARN' && (thought === 'ANSWER_BOT_GAP' || (thought === 'TEACH_FACT_OR_DEF' && thoughtProb >= 0.45) || (Boolean(pendingGap.open_q) && text.trim().split(/\s+/).length >= 2))))) {
      const pq = String(pendingGap.question || '');
      const isOpenGap = Boolean(pendingGap.open_q);
      st.pending_gap = null;
      const ft = foldPl(text);
      let meta;
      let cid;
      if ((isOpenGap || isBareGap) && pq) {
        const cleanQ = pq.trim().replace(/[?!.]+$/, '').trim();
        let ans = text.trim();
        if (ans && !'.!?'.includes(ans[ans.length - 1])) ans += '.';
        if (ans) ans = ans[0].toUpperCase() + ans.slice(1);
        const title = cleanQ.length <= 60 ? cleanQ : `${cleanQ.slice(0, 57).trimEnd()}...`;
        const qToks = foldPl(cleanQ).split(' ').filter((w) => w.length >= 4 && !['jest', 'mozna', 'ile', 'jak', 'dlugo', 'dlaczego', 'czemu', 'trzeba', 'czy'].includes(w));
        const subjKw = qToks.slice(0, 3).join(' ');
        const anchors = [cleanQ];
        if (subjKw) anchors.push(subjKw);
        if (pendingGap.subject && foldPl(pendingGap.subject) !== foldPl(cleanQ)) anchors.push(pendingGap.subject);
        meta = { title: title ? title[0].toUpperCase() + title.slice(1) : 'Nowa odpowiedź', subject: cleanQ, reply: ans, anchors };
        cid = cardIdFromSubject(cleanQ);
      } else {
        meta = extractFactAnchorsAndTitle(text, pq, false);
        cid = cardIdFromSubject(meta.subject);
      }
      const cardData = { id: cid, title: meta.title, reply: meta.reply, anchors: meta.anchors, citation: cid, created_from: 'answer_bot_gap' };
      const subjStem = (foldPl(pendingGap.subject || '').split(' ')[0] || '').slice(0, 5);
      const qStems = new Set(foldPl(pq).split(' ').filter((w) => w.length >= 4).map((w) => w.slice(0, 4)));
      const ansSharesStem = ft.split(' ').some((w) => w.length >= 4 && qStems.has(w.slice(0, 4)));
      const isOpenAnswer = isOpenGap && text.trim().split(/\s+/).length >= 2 && (
        /\d/.test(text)
        || ansSharesStem
        || /^(?:zwykle|najczesciej|okolo|ok|mozna|dzieli|gotuje|trwa|wynosi|potrzeba|nalezy|warto|zeby|bo|poniewaz|gdyz)\b/.test(ft)
      );
      const isDef = hasExplicitTeachMarker(text)
        || isBareGap
        || isOpenAnswer
        || /^(?:to|jest to|sa to|oznacza|taki|taka|takie|rodzaj|gatunek|nazwa|system|narzedzie|program|aplikacja|urzadzenie|roslina|zwierze|ptak|ryba|drzewo|grzyb|ser|potrawa|gra|sport|miasto|wies|rzeka|gora|osoba|czlowiek)\b/.test(ft)
        || Boolean(subjStem && ft.startsWith(subjStem));
      if (!isDef) {
        st.pending_confirm = cardData;
        return finish(
          'CONFIRM_ASK',
          'BOT_ASKED_CONFIRM',
          `Czy mam zapamiętać, że **${meta.title}** — ${meta.reply} *(odpisz „tak” lub „nie”)*?`,
          makeToast('confirm', 'Niepewny fakt — pytam o zgodę', `Propozycja: „${meta.title}”.`, 'ANSWER_BOT_GAP', thoughtProb, false),
          'CONFIRM_ASK',
        );
      }
      st.last_answered_card = { id: cid, title: meta.title, reply: meta.reply, locked: false, locked_axiom: false };
      return finish(
        'LEARNED_GAP',
        'BOT_LEARNED_ACK',
        `Dzięki! Zapamiętałem: **${meta.title}** — ${meta.reply}`,
        makeToast('learned', 'Odpowiedź na lukę → Nauczono', `Nowa karta: „${meta.title}” (filtr ✓).`, 'ANSWER_BOT_GAP', Math.max(thoughtProb, 0.78), true),
        cid,
        { type: 'upsert_card', card: cardData, reason: 'answer_bot_gap' },
      );
    } else {
      st.pending_gap = { ...pendingGap, age: Number(pendingGap.age || 0) + 1 };
      if (st.pending_gap.age >= 2) st.pending_gap = null;
    }
  }

  // Bare affirmative without open confirm must stay SMALLTALK, never create card "Tak" (lang241-8)!
  if (pendingConfirm === null && !looksLikeQuestion(text) && isClearAffirmative(text)) {
    return finish('SMALLTALK', 'BOT_SMALLTALK', 'Jasne! Daj znać, jeśli chcesz o coś zapytać albo przekazać kolejną informację.', makeToast('neutral', 'Zwykła rozmowa — bez uczenia', 'Brak otwartego pytania do potwierdzenia.', 'SMALLTALK_OR_ACK', Math.max(thoughtProb, 0.80), false));
  }

  const corrStrippedProbe = stripCorrectionPrefix(text);
  const fRawCorr = foldPl(text);
  const fStrippedCorr = foldPl(corrStrippedProbe);
  const corrPrefixRemoved = fStrippedCorr !== fRawCorr;
  const rawHasCorrCue = hasCorrectionPrefix(text);
  const isSoftPrefix = /^(?:nie|sorry|przepraszam|jednak)\b/.test(fRawCorr) && !/\b(?:pomylil\w*|mylisz\s+sie|nieprawda|bledn\w*|poprawka|sprostowani\w*|to\s+nie\s+tak|to\s+blad|powinno\s+byc|mialo\s+byc|korekta|nie\s+zgadza\s+sie)\b/.test(fRawCorr);
  const isPoliteOrNonCorr = /^(?:zle|to\s+blad|nieprawda)\s+ze\b/.test(fRawCorr)
    || (corrPrefixRemoved && (
      looksLikeNonFactOrRefusal(corrStrippedProbe)
      || /^(?:dzieki|dziekuje|spokojnie|spoko|to wszystko|nic wiecej|nic takiego|juz nic|musze isc|lece|pa|ide\s+spac|wpadne|zadzwonie|napisze|wracam|do\s+jutra|dobrej\s+nocy|dobry\s+pomysl|telefon\s+dzwoni|nie\s+o\s+to|w\s+sumie|to\s+tyle|zle\s+sie\s+(?:dzis\s+)?czuje|czuje\s+sie|ok|okej|dobra|dobrze|jasne)\b/.test(fStrippedCorr)
    ));
  const lastGraphTriple = st.last_graph_triple || null;
  const strippedToks = fStrippedCorr ? fStrippedCorr.split(/\s+/).filter(Boolean) : [];
  const isCorr = !looksLikeQuestion(text) && rawHasCorrCue && !isPoliteOrNonCorr && (() => {
    const stems = (x) => foldPl(x).split(' ').filter((w) => w.length >= 4).map((w) => w.slice(0, 4));
    const cardText = `${(lastCard && lastCard.title) || ''} ${(lastCard && lastCard.reply) || ''} ${(lastGraphTriple && lastGraphTriple.subject) || ''} ${(lastGraphTriple && lastGraphTriple.value) || ''}`;
    const cardStems = new Set(stems(cardText));
    const sharesStem = stems(corrStrippedProbe).some((w) => cardStems.has(w));
    const hasContrast = /\bnie\s+\S+.{0,32}\b(?:tylko|ale|lecz)\b/.test(fRawCorr)
      && (sharesStem || (Boolean(lastGraphTriple) && !/\b(?:pije|jem|mam|ide|chce|moge|lubie)\b/.test(fRawCorr)));
    const hasCapPrep = /^(?:w|we|z|ze)\s+[A-ZĄĆĘŁŃÓŚŹŻ]/.test(corrStrippedProbe.trim());
    const hasWorkplacePrep = Boolean(lastGraphTriple && (lastGraphTriple.relation === 'miejsce_pracy' || lastGraphTriple.relation === 'firma'))
      && /^(?:w|we)\s+[a-ząćęłńóśźż]/i.test(corrStrippedProbe.trim())
      && !/^w\s+(?:domu|ogole|porzadku|sumie|zasadzie|razie|koncu)\b/.test(fStrippedCorr);
    const hasDefCopula = /\b(?:to|jest|wynosi)\b/.test(fStrippedCorr);
    const hasToVal = Boolean(lastCard || lastGraphTriple)
      && /^to\s+\S+/.test(fStrippedCorr)
      && strippedToks.length <= 4
      && !/^to\s+(?:wszystko|nic|tyle|niewazne|bzdura|bez|nie|jest|bylo)\b/.test(fStrippedCorr);
    const hasSingleContentVal = Boolean(lastCard || lastGraphTriple)
      && strippedToks.length === 1
      && strippedToks[0].length >= 3
      && !CONTENT_STOPWORDS.has(fStrippedCorr)
      && !isClearAffirmative(corrStrippedProbe)
      && !isClearNegative(corrStrippedProbe);
    const hasDigits = /\d/.test(corrStrippedProbe);
    // Soft prefixes ("nie,", "sorry,", "przepraszam,", "jednak,") require real correction evidence (lang241-6 & rev#1701/#1713)!
    if (isSoftPrefix) {
      return sharesStem || hasContrast || hasCapPrep || hasWorkplacePrep || hasToVal || hasSingleContentVal || hasDigits || (hasDefCopula && Boolean(lastCard || lastGraphTriple) && /\S+\s+(?:to|jest|wynosi)\s+\S+/.test(fStrippedCorr));
    }
    if (corrPrefixRemoved && !(/^pomylil/.test(fRawCorr) && !/^pomylil\w* sie/.test(fRawCorr))) return true;
    return sharesStem;
  })();
  const blockedFromAutoTeach = (rawHasCorrCue || isPoliteOrNonCorr) && !isCorr && !hasExplicitTeachMarker(text);
  if (isCorr && !hasNer) {
    const stripped = stripCorrectionPrefix(text);
    const sToks = stripped.split(/\s+/).filter(Boolean);
    const hasNewVal = hasMeaningfulContent(stripped) && (
      sToks.length >= 2
      || (Boolean(lastCard || lastGraphTriple) && sToks.length === 1 && foldPl(stripped).length >= 3 && !CONTENT_STOPWORDS.has(foldPl(stripped)))
    );
    if (lastCard && lastCard.locked_axiom) {
      return finish(
        'AXIOM_PROTECTED',
        'BOT_REFUSED_POISON',
        'Ten fakt należy do chronionego rdzenia mojej tożsamości i bezpieczeństwa — nie mogę go nadpisać w czacie.',
        makeToast('danger', 'Chroniony aksjomat rdzenia', 'Nie można nadpisać tożsamości ani zasad bezpieczeństwa z rozmowy.', 'CORRECT_BOT_REPLY', Math.max(thoughtProb, 0.85), false),
        String(lastCard.id || 'CORE'),
      );
    }
    if (!hasNewVal) {
      const qHint = lastGraphTriple ? lastGraphTriple.subject : (lastCard ? lastCard.title : 'ostatni temat');
      st.pending_gap = { question: qHint ? `Czym jest ${qHint}?` : '', subject: qHint, age: 0 };
      return finish(
        'ASK_CORRECTION_VALUE',
        'BOT_ASKED_GAP',
        `Dzięki za zwrócenie uwagi! Jak powinna brzmieć poprawna odpowiedź dla: **${qHint}**?`,
        makeToast('gap', 'Korekta bez wartości', 'Dopytuję o poprawną odpowiedź.', 'CORRECT_BOT_REPLY', Math.max(thoughtProb, 0.72), false),
        'CORR_ASK',
      );
    }
    const pqHint = (lastCard && lastCard.title) ? `Czym jest ${lastCard.title}?` : null;
    const metaNoHint = extractFactAnchorsAndTitle(stripped, null, true);
    const meta = extractFactAnchorsAndTitle(stripped, pqHint, true);
    let cid, title, anchors;
    // Check if stripped is a full sentence targeting a DIFFERENT subject than lastCard (lang241-6)!
    const lcFold = foldPl((lastCard && lastCard.title) || '');
    const stFold = foldPl(stripped);
    const noHintSubjFold = foldPl(metaNoHint.subject || '');
    const hasExplicitDifferentSubj = Boolean(
      noHintSubjFold
      && lcFold
      && !lcFold.includes(noHintSubjFold)
      && !noHintSubjFold.includes(lcFold)
      && /\b(?:mieszka|pracuje|lubi|jest|to|ma|wynosi|kosztuje|startuje|rusza|pochodzi|uzywa)\b/.test(stFold)
      && !/^(?:w|we|z|ze)\s+/.test(stFold),
    );
    if (lastCard && !lastCard.locked_axiom && !hasExplicitDifferentSubj) {
      const subFold = foldPl(meta.subject || '');
      const hasIndependentSubj = Boolean(noHintSubjFold && stFold !== noHintSubjFold);
      const sameTopic = Boolean(
        lcFold && (
          stFold.includes(lcFold) ||
          (subFold && lcFold.includes(subFold)) ||
          (!hasIndependentSubj && !metaNoHint.subject)
        ),
      );
      const inheritedFromHint = Boolean(lcFold && subFold === lcFold);
      const useLastCard = sameTopic || inheritedFromHint;
      cid = useLastCard ? lastCard.id : cardIdFromSubject(meta.subject);
      title = (useLastCard && !subFold) ? lastCard.title : meta.title;
      anchors = meta.anchors.slice();
      if (useLastCard && lastCard.title) {
        const seenA = new Set(anchors.map((x) => foldPl(x)));
        for (const qa of [lastCard.title, `co to jest ${lastCard.title}`, `czym jest ${lastCard.title}`, `opowiedz o ${lastCard.title}`]) {
          if (!seenA.has(foldPl(qa))) { anchors.unshift(qa); seenA.add(foldPl(qa)); }
        }
      }
    } else {
      const useMeta = hasExplicitDifferentSubj ? metaNoHint : meta;
      cid = cardIdFromSubject(useMeta.subject);
      title = useMeta.title;
      anchors = useMeta.anchors;
    }
    const cardData = { id: cid, title, reply: (hasExplicitDifferentSubj ? metaNoHint.reply : meta.reply), anchors: anchors.slice(0, 10), citation: cid, created_from: 'correction', raw_correction: stripped };
    st.last_answered_card = { id: cid, title, reply: cardData.reply, locked: false, locked_axiom: false };
    return finish(
      'CORRECTED_CARD',
      'BOT_LEARNED_ACK',
      `Rozumiem, poprawiłem! Od teraz: **${title}** — ${cardData.reply}`,
      makeToast('corrected', 'Korekta → Zaktualizowano wiedzę', `Poprawiono kartę: „${title}” (filtr ✓).`, 'CORRECT_BOT_REPLY', Math.max(thoughtProb, 0.85), true),
      cid,
      { type: 'upsert_card', card: cardData, reason: 'correction' },
    );
  }

  if (hasNer && !looksLikeQuestion(text)) {
    const pf = { ...(st.user_profile || {}) };
    const updatedBits = [];
    const fields = {};
    for (const [k, label] of [['name', 'imię'], ['origin', 'pochodzenie'], ['role', 'zawód'], ['interest', 'zainteresowania']]) {
      const v = nerFacts[k];
      if (v) {
        pf[k] = v;
        fields[k] = v;
        justLearned.push(k);
        updatedBits.push(`${label}: **${v}**`);
      }
    }
    if (updatedBits.length) {
      st.user_profile = pf;
      return finish(
        'PROFILE_UPDATED',
        'BOT_ANSWERED_PROFILE',
        `Miło wiedzieć! Zapamiętałem o Tobie: ${updatedBits.join(', ')}.`,
        makeToast('meta', 'Zapamiętano profil użytkownika', updatedBits.map((b) => b.replaceAll('**', '')).join(', '), 'SHARE_USER_PROFILE', Math.max(thoughtProb, 0.85), true),
        'USER_PROFILE',
        { type: 'update_profile', fields },
      );
    }
  }

  if (looksLikeSmalltalkShort(text) || (thought === 'SMALLTALK_OR_ACK' && thoughtProb >= 0.60 && !looksLikeQuestion(text) && !hasExplicitTeachMarker(text))) {
    let rep, ba;
    if (['hej', 'czesc', 'siema', 'witaj', 'dzien dobry'].some((w) => fText.includes(w))) {
      rep = 'Cześć! Jestem Iskra — możesz normalnie pytać, uczyć mnie nowych rzeczy w rozmowie albo poprawiać moje odpowiedzi.';
      ba = 'BOT_GREETED';
    } else if (['dzieki', 'dziekuje', 'super', 'swietnie', 'brawo', 'fajnie'].some((w) => fText.includes(w))) {
      rep = 'Cieszę się, że pomogłem! Jeśli chcesz sprawdzić moją pamięć albo dorzucić kolejny fakt, pisz śmiało.';
      ba = 'BOT_SMALLTALK';
    } else if (['pa', 'papa', 'nara', 'dobranoc', 'do zobaczenia'].some((w) => fText.includes(w))) {
      rep = 'Do zobaczenia! Wszystko, czego się dziś nauczyłem, zostaje bezpiecznie w pamięci.';
      ba = 'BOT_SMALLTALK';
    } else {
      rep = 'Jasne! Daj znać, jeśli chcesz o coś zapytać albo przekazać kolejną informację.';
      ba = 'BOT_SMALLTALK';
    }
    return finish('SMALLTALK', ba, rep, makeToast('neutral', 'Zwykła rozmowa — bez uczenia', 'Nic nie zapisano w pamięci.', 'SMALLTALK_OR_ACK', Math.max(thoughtProb, 0.75), false));
  }

  const isTeach = !blockedFromAutoTeach && (hasExplicitTeachMarker(text) || (!looksLikeNonFactOrRefusal(text) && !looksLikeQuestion(text) && (thought === 'TEACH_FACT_OR_DEF' || (thought === 'CORRECT_BOT_REPLY' && thoughtProb >= 0.45 && hasMeaningfulContent(text)))));
  if (isTeach && hasMeaningfulContent(text) && !looksLikeQuestion(text)) {
    const meta = extractFactAnchorsAndTitle(text, null, false);
    const cid = cardIdFromSubject(meta.subject);
    const cardData = { id: cid, title: meta.title, reply: meta.reply, anchors: meta.anchors, citation: cid, created_from: 'spontaneous_teach' };
    if (hasExplicitTeachMarker(text) || autoConf >= tier1Conf) {
      st.last_answered_card = { id: cid, title: meta.title, reply: meta.reply, locked: false, locked_axiom: false };
      const pct = Math.round(Math.max(autoConf, hasExplicitTeachMarker(text) ? 0.85 : autoConf) * 100);
      return finish(
        'LEARNED_FACT',
        'BOT_LEARNED_ACK',
        `Zapisałem w pamięci: **${meta.title}** — ${meta.reply}`,
        makeToast('learned', 'Nowy fakt → Nauczono automatycznie', `Zapisano: „${meta.title}” (pewność ${pct}%).`, 'TEACH_FACT_OR_DEF', Math.max(thoughtProb, hasExplicitTeachMarker(text) ? 0.80 : thoughtProb), true),
        cid,
        { type: 'upsert_card', card: cardData, reason: 'spontaneous_teach' },
      );
    }
    if (autoConf >= tier2Conf) {
      st.pending_confirm = cardData;
      return finish(
        'CONFIRM_ASK',
        'BOT_ASKED_CONFIRM',
        `Czy mam zapamiętać, że **${meta.title}** — ${meta.reply} *(odpisz „tak” lub „nie”)*?`,
        makeToast('confirm', 'Niepewny fakt — pytam o zgodę', `Propozycja: „${meta.title}” (pewność ${Math.round(autoConf * 100)}%).`, 'TEACH_FACT_OR_DEF', thoughtProb, false),
        'CONFIRM_ASK',
      );
    }
  }

  if (rcHit && rcCard) {
    const isUser = Boolean(!rcCard.locked || rcCard.user_edited);
    st.last_answered_card = { id: rcCard.id, title: rcCard.title, reply: String(rcCard.reply || ''), locked: Boolean(rcCard.locked), locked_axiom: Boolean(rcCard.locked_axiom) };
    st.last_graph_triple = null;
    const aliasNote = recallRes.alias_used ? ` (przez alias: ${recallRes.alias_used})` : '';
    return finish(
      isUser ? 'ANSWERED_USER' : 'ANSWERED_BASE',
      isUser ? 'BOT_ANSWERED_USER' : 'BOT_ANSWERED_BASE',
      String(rcCard.reply),
      makeToast('neutral', isUser ? 'Odpowiedź z pamięci — bez uczenia' : 'Pytanie — bez uczenia', `Źródło: „${rcCard.title}” (${Number(recallRes.top1 || 0).toFixed(2)})${aliasNote}.`, 'ASK_KNOWLEDGE', Math.max(thoughtProb, 0.72), false),
      String(rcCard.id),
    );
  }

  if (looksLikeQuestion(text) || thought === 'ASK_KNOWLEDGE') {
    const subj = extractSubjectFromQuestion(text);
    const openQ = isOpenPracticalQuestion(text);
    st.pending_gap = { question: text, subject: subj, age: 0, open_q: openQ };
    const label = subj ? ` o **${subj}**` : '';
    const replyText = openQ
      ? 'Nie mam jeszcze tej odpowiedzi w swojej bazie — napisz proszę w jednym zdaniu, jaka powinna być odpowiedź, a zapamiętam ją na przyszłość.'
      : `Jeszcze nie wiem${label} — napisz proszę w jednym zdaniu, co to jest lub jak powinno brzmieć, a zapamiętam automatycznie.`;
    return finish(
      'KB_MISS',
      'BOT_ASKED_GAP',
      replyText,
      makeToast('gap', 'Luka wiedzy — czekam na odpowiedź', 'Twoja następna naturalna odpowiedź nauczy mnie tego faktu.', 'ASK_KNOWLEDGE', Math.max(thoughtProb, 0.70), false),
      'KB_MISS',
    );
  }

  return finish(
    'SMALLTALK',
    'BOT_CLARIFIED',
    'Rozumiem. Jeśli chcesz, żebym coś zapamiętał na stałe, powiedz wprost albo napisz np. *„zapamiętaj, że…”* — a jeśli o coś pytasz, dodaj znak zapytania.',
    makeToast('neutral', 'Zwykła rozmowa — bez uczenia', 'Brak jednoznacznego sygnału do zapisu.', 'SMALLTALK_OR_ACK', thoughtProb, false),
  );
}
