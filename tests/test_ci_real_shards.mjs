// CI verification against the REAL built Kaikki PL dictionary & Wikipedia PL shards.
// Usage: node tests/test_ci_real_shards.mjs --dict <dir> --wiki <dir>
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import {
  DictionaryTool,
  WikiTool,
  detectExplicitDictionaryToolCall,
  detectExplicitWikiToolCall,
  extractWikiCandidates,
  extractWikiCandidatesDetailed,
} from '../web/tools_runtime.mjs';

function argVal(flag) {
  const idx = process.argv.indexOf(flag);
  if (idx < 0 || !process.argv[idx + 1]) throw new Error(`Missing ${flag}`);
  return path.resolve(process.argv[idx + 1]);
}

const dictDir = argVal('--dict');
const wikiDir = argVal('--wiki');

const readJson = async (p) => JSON.parse(await readFile(p, 'utf8'));
const dict = new DictionaryTool({ baseUrl: dictDir, fetchJson: readJson });
const wiki = new WikiTool({ baseUrl: wikiDir, fetchJson: readJson });

// 1. Explicit dictionary lookup preserves diacritics & case (rev#1820)
const wazCall = detectExplicitDictionaryToolCall('sprawdź w słowniku słowo wąż');
assert.equal(wazCall?.args?.query, 'wąż');
const wazRes = await dict.lookup(wazCall.args.query, 'explicit');
assert.equal(wazRes.found, true);
assert.equal(wazRes.lemma, 'wąż', `expected wąż, got ${wazRes.lemma}`);

const radomCall = detectExplicitDictionaryToolCall('Sprawdź w słowniku Radom');
assert.equal(radomCall?.args?.query, 'Radom');
const radomRes = await dict.lookup(radomCall.args.query, 'explicit');
assert.equal(radomRes.found, true);
assert.equal(radomRes.lemma, 'Radom', `expected Radom, got ${radomRes.lemma}`);
assert.equal(radomRes.pos, 'nazwa wł.');

// 2. Colliding proper vs common & diacritic pairs survive in real Kaikki shards
const lodzProp = await dict.lookup('Łódź', 'explicit');
assert.equal(lodzProp.found, true);
assert.equal(lodzProp.lemma, 'Łódź');
assert.equal(lodzProp.pos, 'nazwa wł.');
const lodzComm = await dict.lookup('łódź', 'explicit');
assert.equal(lodzComm.found, true);
assert.equal(lodzComm.lemma, 'łódź');
assert.equal(lodzComm.pos, 'rzecz.');

const helProp = await dict.lookup('Hel', 'explicit');
assert.equal(helProp.found, true);
assert.equal(helProp.lemma, 'Hel');
assert.equal(helProp.pos, 'nazwa wł.');
const helComm = await dict.lookup('hel', 'explicit');
assert.equal(helComm.found, true);
assert.equal(helComm.lemma, 'hel');
assert.equal(helComm.pos, 'rzecz.');

const sadComm = await dict.lookup('sad', 'explicit');
assert.equal(sadComm.found, true);
assert.equal(sadComm.lemma, 'sad');
const sadCourt = await dict.lookup('sąd', 'explicit');
assert.equal(sadCourt.found, true);
assert.equal(sadCourt.lemma, 'sąd');

// 3. świat / Świecie disambiguation on real Kaikki + Wikipedia shards
const swiatRes = await dict.lookup('świecie', 'auto_gap_fallback');
assert.equal(swiatRes.found, true);
assert.equal(swiatRes.lemma, 'świat', `expected świat, got ${swiatRes.lemma}`);
const swiatDet = await extractWikiCandidatesDetailed('Co wiesz o świecie?', 'świecie', dict);
assert.ok(swiatDet.primary.includes('swiat'), `expected swiat in primary: ${JSON.stringify(swiatDet)}`);
assert.ok(!swiatDet.primary.includes('swiecie'), `swiecie must not be in primary: ${JSON.stringify(swiatDet)}`);

const swiecieCap = await extractWikiCandidates('Co wiesz o Świeciu?', 'Świeciu', dict);
const swiecieWiki = await wiki.lookupCandidates(swiecieCap, 'auto_gap_wiki');
assert.equal(swiecieWiki.found, true);
assert.equal(swiecieWiki.title, 'Świecie');

// 4. Proper noun lowercase geo query ("Gdzie leży radom?") & plural fallback ("Co jedzą ptaki?")
const radomGeoCands = await extractWikiCandidates('Gdzie leży radom?', 'radom', dict);
assert.ok(radomGeoCands.includes('radom'), `expected radom in ${JSON.stringify(radomGeoCands)}`);
const ptakiCands = await extractWikiCandidates('Co jedzą ptaki?', 'ptaki', dict);
assert.ok(ptakiCands.includes('ptaki'), `expected ptaki in ${JSON.stringify(ptakiCands)}`);

// 5. Hyphenated person name & standalone topic "godziny"
const curieCands = await extractWikiCandidates('Co wiesz o Marii Skłodowskiej-Curie?', 'Marii Skłodowskiej-Curie', dict);
const curieWiki = await wiki.lookupCandidates(curieCands, 'auto_gap_wiki');
assert.equal(curieWiki.found, true, `expected Curie article for ${JSON.stringify(curieCands)}`);

const expGodz = detectExplicitWikiToolCall('Sprawdź w Wikipedii godziny');
assert.ok(expGodz);
const godzWiki = await wiki.lookupCandidates(await extractWikiCandidates(expGodz.args.query, expGodz.args.query, dict), 'explicit');
assert.equal(godzWiki.found, true, 'explicit wiki lookup for godziny must hit an article');

console.log('test_ci_real_shards PASSED (real Kaikki + Wikipedia shards: wąż, Radom/radom, ptaki, Hel/hel, Łódź/łódź, sąd/sad, świat/Świecie, Skłodowska-Curie, godziny)');
