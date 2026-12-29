# -*- coding: utf-8 -*-
"""Build sharded offline Polish Wikipedia intro index (`a.json..z.json, _.json` + `manifest.json`).

Sources:
  --source seed : compact curated repo seed (~60 everyday/encyclopedic entries, zero network)
  --source hf   : remote CI download of HuggingFace `wikimedia/wikipedia` `20231101.pl` `0.parquet`
                  (CC BY-SA 4.0), selecting top N longest non-stub articles and overlaying seed.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import heapq
import json
import re
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from text_utils import fold_pl

HF_API_URL = "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.pl/train"
BUCKETS = [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["_"]

# Curated everyday + encyclopedic seed (guarantees crisp commonsense answers even on seed-only builds
# and enriches key Wikipedia entries like Pizza, Jajko, Niebo!).
CURATED_SEED: List[Dict[str, Any]] = [
    {
        "t": "Pizza",
        "s": "Tradycyjna włoska potrawa z cienkiego ciasta drożdżowego z sosem pomidorowym i serem. W praktyce okrągłą pizzę dzieli się zwykle na 6 lub 8 równych kawałków (rzadziej 4 lub 12). Geometrycznie n prostymi cięciami można podzielić płaskie koło na maksymalnie n(n+1)/2 + 1 części (np. 3 cięcia → 7, 4 cięcia → 11 części).",
        "aliases": ["pizzy", "pizze", "pizza włoska"],
    },
    {
        "t": "Jajko",
        "s": "Produkt spożywczy pochodzenia ptasiego (najczęściej kurze). Czas gotowania we wrzątku: na miękko 3–4 minuty, na półmiękko 5–6 minut, na twardo 8–10 minut (dla jajek średniego rozmiaru M).",
        "aliases": ["jajo", "jajka", "gotowanie jajka", "jajko na twardo", "jajko na miękko"],
    },
    {
        "t": "Niebo",
        "s": "Pozorna sklepiona kopuła atmosfery widziana z powierzchni Ziemi. W bezchmurny dzień jest niebieskie wskutek rozpraszania Rayleigha — krótkie fale światła niebieskiego rozpraszają się w powietrzu znacznie silniej niż czerwone.",
        "aliases": ["kolor nieba", "niebieskie niebo"],
    },
    {
        "t": "Tęcza",
        "s": "Zjawisko optyczne w atmosferze powstające wskutek załamania, odbicia wewnętrznego i rozszczepienia światła słonecznego w kroplach wody. Zwykle wyróżnia się 7 barw widma (czerwona, pomarańczowa, żółta, zielona, niebieska, indygo, fioletowa).",
        "aliases": ["kolory tęczy"],
    },
    {
        "t": "Układ Słoneczny",
        "s": "Układ planetarny złożony ze Słońca i krążących wokół niego 8 planet (Merkury, Wenus, Ziemia, Mars, Jowisz, Saturn, Uran, Neptun), planet karłowatych, księżyców, planetoid i komet.",
        "aliases": ["uklad sloneczny", "planety układu słonecznego"],
    },
    {
        "t": "Ziemia",
        "s": "Trzecia planeta od Słońca i jedyne znane miejsce z życiem. Średni promień wynosi ok. 6371 km, ok. 71% powierzchni pokrywają oceany, a pełny obieg wokół Słońca trwa 365,25 doby.",
        "aliases": ["planeta ziemia"],
    },
    {
        "t": "Słońce",
        "s": "Gwiazda centralna Układu Słonecznego (żółty karzeł typu G2V). Stanowi ok. 99,86% masy całego układu, a światło ze Słońca dociera do Ziemi w ok. 8 minut i 20 sekund.",
        "aliases": ["slonce", "gwiazda slonce"],
    },
    {
        "t": "Księżyc",
        "s": "Jedyny naturalny satelita Ziemi. Pełny obieg wokół Ziemi i cykl faz (nów, pierwsza kwadra, pełnia, ostatnia kwadra) trwa ok. 29,5 doby synodycznej.",
        "aliases": ["ksiezyc", "satelita ziemi"],
    },
    {
        "t": "Mars",
        "s": "Czwarta planeta od Słońca, nazywana Czerwoną Planetą z powodu tlenków żelaza na powierzchni. Ma dwa małe księżyce: Fobosa i Deimosa, a doba marsjańska trwa 24 h 37 min.",
        "aliases": ["czerwona planeta"],
    },
    {
        "t": "Polska",
        "s": "Państwo w Europie Środkowej między Bałtykiem a Karpatami i Sudetami. Stolicą jest Warszawa, językiem urzędowym polski, a walutą złoty (PLN). Powierzchnia wynosi ok. 312 696 km².",
        "aliases": ["rzeczpospolita polska"],
    },
    {
        "t": "Warszawa",
        "s": "Stolica i największe miasto Polski, położone nad Wisłą w województwie mazowieckim. Jest głównym ośrodkiem politycznym, naukowym i gospodarczym kraju.",
        "aliases": ["stolica polski"],
    },
    {
        "t": "Kraków",
        "s": "Drugie co do wielkości miasto w Polsce, dawna stolica kraju, położona nad Wisłą w Małopolsce. Znany z Wawelu, Rynku Głównego i Uniwersytetu Jagiellońskiego.",
        "aliases": ["krakow", "wawel"],
    },
    {
        "t": "Gdańsk",
        "s": "Miasto portowe w północnej Polsce nad Zatoką Gdańską, stolica województwa pomorskiego i część Trójmiasta. Znany ze Starego Miasta, Żurawia i historii Solidarności.",
        "aliases": ["gdansk", "trójmiasto"],
    },
    {
        "t": "Europa",
        "s": "Część świata położona na półkuli północnej, stanowiąca zachodni półwysep Eurazji. Liczy ok. 740 mln mieszkańców i obejmuje ponad 40 państw.",
        "aliases": ["kontynent europa"],
    },
    {
        "t": "Woda",
        "s": "Związek chemiczny o wzorze H₂O, niezbędny dla znanego życia. W warunkach normalnego ciśnienia zamarza w 0 °C, wrze w 100 °C, a maksymalną gęstość osiąga w ok. 4 °C.",
        "aliases": ["h2o", "woda wrzenie", "temperatura wrzenia wody"],
    },
    {
        "t": "Grawitacja",
        "s": "Powszechne oddziaływanie przyciągające pomiędzy masami. Na powierzchni Ziemi średnie przyspieszenie ziemskie wynosi ok. 9,81 m/s².",
        "aliases": ["przyciąganie ziemskie", "ciężkość"],
    },
    {
        "t": "DNA",
        "s": "Kwas deoksyrybonukleinowy — makrocząsteczka przechowująca informację genetyczną organizmów żywych w postaci podwójnej helisy zbudowanej z nukleotydów (A, T, C, G).",
        "aliases": ["kwas deoksyrybonukleinowy", "genom"],
    },
    {
        "t": "Fotosynteza",
        "s": "Proces biochemiczny zachodzący u roślin, glonów i sinic, w którym energia światła zamienia wodę i dwutlenek węgla w glukozę oraz tlen.",
        "aliases": ["fotosynteza roślin"],
    },
    {
        "t": "Człowiek",
        "s": "Gatunek ssaka z rodziny człowiekowatych (Homo sapiens), charakteryzujący się dwunożnością, rozwiniętym mózgiem, językiem symbolicznym i zdolnością tworzenia złożonej kultury oraz technologii.",
        "aliases": ["homo sapiens", "ludzie"],
    },
    {
        "t": "Mózg",
        "s": "Centralny narząd układu nerwowego człowieka i kręgowców, sterujący myśleniem, pamięcią, emocjami, ruchem i funkcjami życiowymi. U dorosłego człowieka zawiera ok. 86 mld neuronów.",
        "aliases": ["mozg", "układ nerwowy"],
    },
    {
        "t": "Serce",
        "s": "Mięśniowy narząd pompujący krew w układzie krążenia. Spoczynkowe tętno zdrowego dorosłego człowieka wynosi zwykle 60–100 uderzeń na minutę.",
        "aliases": ["tętno", "puls"],
    },
    {
        "t": "Internet",
        "s": "Globalna sieć połączonych sieci komputerowych korzystających ze stosu protokołów TCP/IP, umożliwiająca wymianę danych, pocztę elektroniczną i dostęp do stron WWW.",
        "aliases": ["sieć internet", "www"],
    },
    {
        "t": "Komputer",
        "s": "Elektroniczne urządzenie programowalne przetwarzające informacje binarne za pomocą procesora (CPU), pamięci operacyjnej (RAM) i nośników danych.",
        "aliases": ["pc", "procesor"],
    },
    {
        "t": "Algorytm",
        "s": "Skończony, jednoznaczny ciąg kroków prowadzący od danych wejściowych do rozwiązania określonego problemu.",
        "aliases": ["algorytmy"],
    },
    {
        "t": "Sztuczna inteligencja",
        "s": "Dziedzina informatyki zajmująca się tworzeniem systemów wykonujących zadania wymagające zwykle inteligencji człowieka, takie jak rozpoznawanie mowy, obrazów, wnioskowanie i uczenie maszynowe.",
        "aliases": ["ai", "uczenie maszynowe", "ml"],
    },
    {
        "t": "Python",
        "s": "Wysokopoziomowy, interpretowany język programowania ogólnego przeznaczenia o czytelnej składni, szeroko stosowany w analizie danych, AI, automatyzacji i aplikacjach webowych.",
        "aliases": ["język python"],
    },
    {
        "t": "Linux",
        "s": "Rodzina systemów operacyjnych uniksopodobnych opartych na otwartym jądrze Linux, stworzonym przez Linusa Torvaldsa w 1991 roku. Dominuje na serwerach, w chmurze i w Androidzie.",
        "aliases": ["jądro linux"],
    },
    {
        "t": "Szachy",
        "s": "Strategiczna gra planszowa dla dwóch graczy rozgrywana na szachownicy 64 pól (8×8). Każdy gracz zaczyna z 16 bierkami, a celem jest danie mata królowi przeciwnika.",
        "aliases": ["gra w szachy", "szachownica"],
    },
    {
        "t": "Piłka nożna",
        "s": "Najpopularniejszy sport zespołowy świata, rozgrywany między dwiema drużynami po 11 zawodników przez dwie połowy po 45 minut.",
        "aliases": ["futbol", "mecz piłki nożnej"],
    },
    {
        "t": "Kawa",
        "s": "Napój sporządzany z palonych i zmielonych ziaren kawowca, zawierający kofeinę o działaniu pobudzającym.",
        "aliases": ["espresso", "kofeina"],
    },
    {
        "t": "Herbata",
        "s": "Napar z liści lub pąków krzewu herbacianego (Camellia sinensis). Zieloną herbatę parzy się zwykle w 70–80 °C przez 2–3 min, czarną w 95–100 °C przez 3–5 min.",
        "aliases": ["parzenie herbaty", "zielona herbata", "czarna herbata"],
    },
    {
        "t": "Chleb",
        "s": "Podstawowe pieczywo wypiekane z mąki, wody, soli i zakwasu lub drożdży.",
        "aliases": ["pieczywo"],
    },
    {
        "t": "Makaron",
        "s": "Wyrób mączny popularny m.in. w kuchni włoskiej. Standardowy suchy makaron gotuje się al dente w osolonym wrzątku zwykle 8–10 minut (zgodnie z instrukcją na opakowaniu).",
        "aliases": ["pasta", "gotowanie makaronu", "al dente"],
    },
    {
        "t": "Atom",
        "s": "Podstawowy składnik materii zbudowany z dodatnio naładowanego jądra (protony i neutrony) oraz otaczającej go chmury elektronów.",
        "aliases": ["budowa atomu"],
    },
    {
        "t": "Tlen",
        "s": "Pierwiastek chemiczny o symbolu O i liczbie atomowej 8. Stanowi ok. 21% objętości atmosfery Ziemi i jest niezbędny do oddychania tlenowego oraz spalania.",
        "aliases": ["o2"],
    },
    {
        "t": "Wodór",
        "s": "Najlżejszy i najpowszechniejszy pierwiastek we Wszechświecie (symbol H, liczba atomowa 1).",
        "aliases": ["wodor"],
    },
    {
        "t": "Węgiel",
        "s": "Pierwiastek chemiczny o symbolu C i liczbie atomowej 6, podstawa chemii organicznej i wszystkich znanych form życia (występuje m.in. jako grafit, diament i grafen).",
        "aliases": ["wegiel"],
    },
    {
        "t": "Światło",
        "s": "Promieniowanie elektromagnetyczne widzialne dla ludzkiego oka (długość fali ok. 380–750 nm). W próżni porusza się z prędkością dokładnie 299 792 458 m/s.",
        "aliases": ["prędkość światła", "swiatlo"],
    },
    {
        "t": "Dźwięk",
        "s": "Fala mechaniczna rozchodząca się w ośrodku sprężystym (np. w powietrzu z prędkością ok. 343 m/s w 20 °C). Człowiek słyszy dźwięki o częstotliwości w przybliżeniu 20 Hz – 20 kHz.",
        "aliases": ["prędkość dźwięku", "dzwiek"],
    },
    {
        "t": "Prąd elektryczny",
        "s": "Uporządkowany ruch ładunków elektrycznych (np. elektronów w przewodniku), mierzony w amperach (A). W domowych gniazdkach w Polsce napięcie wynosi 230 V / 50 Hz.",
        "aliases": ["prad", "elektryczność", "napięcie sieciowe"],
    },
    {
        "t": "Rower",
        "s": "Ekologiczny jednoślad napędzany siłą mięśni nóg przez pedały i łańcuch lub pasek zębaty.",
        "aliases": ["rowery"],
    },
    {
        "t": "Samolot",
        "s": "Statek powietrzny cięższy od powietrza, wytwarzający siłę nośną dzięki nieruchomym skrzydłom podczas ruchu postępowego.",
        "aliases": ["lotnictwo"],
    },
    {
        "t": "Pociąg",
        "s": "Zespół pojazdów szynowych połączonych ze sobą, ciągniętych przez lokomotywę lub napędzanych zespołem trakcyjnym.",
        "aliases": ["kolej"],
    },
    {
        "t": "Wulkan",
        "s": "Miejsce na powierzchni Ziemi lub innej planety, z którego wydobywa się magma (lawa), gazy wulkaniczne i popioły.",
        "aliases": ["erupcja"],
    },
    {
        "t": "Ocean",
        "s": "Rozległy zbiornik słonej wody pokrywający większość powierzchni Ziemi. Wyróżnia się 5 oceanów: Spokojny, Atlantycki, Indyjski, Południowy i Arktyczny.",
        "aliases": ["oceany", "wszechocean"],
    },
    {
        "t": "Las",
        "s": "Ekosystem lądowy zdominowany przez drzewa. Lasy pokrywają ok. 31% powierzchni lądów Ziemi i pełnią kluczową rolę w obiegu tlenu, wody oraz ochronie bioróżnorodności.",
        "aliases": ["lasy"],
    },
    {
        "t": "Kot",
        "s": "Udomowiony gatunek ssaka drapieżnego z rodziny kotowatych (Felis catus). Przeciętnie żyje 12–18 lat i słynie z doskonałego słuchu oraz zmysłu równowagi.",
        "aliases": ["kot domowy", "koty"],
    },
    {
        "t": "Pies",
        "s": "Udomowiony podgatunek wilka szarego (Canis lupus familiaris), najstarszy towarzysz człowieka o wyjątkowo czułym węchu.",
        "aliases": ["pies domowy", "psy"],
    },
    {
        "t": "Pszczoła",
        "s": "Owad społeczny z rzędu błonkówek, kluczowy zapylacz roślin kwitnących. Pszczoła miodna wytwarza miód, wosk i pyłek.",
        "aliases": ["pszczoly", "pszczoła miodna"],
    },
    {
        "t": "Czas",
        "s": "Podstawowa wielkość fizyczna opisująca kolejność zdarzeń i czas ich trwania. Jednostką podstawową w układzie SI jest sekunda (s); doba ma 24 h = 1440 min = 86 400 s.",
        "aliases": ["ile sekund ma doba", "doba", "godzina"],
    },
    {
        "t": "Kalendarz",
        "s": "System liczenia dni, miesięcy i lat. Rok gregoriański ma 365 dni, a rok przestępny 366 dni (dodatkowy 29 lutego).",
        "aliases": ["rok przestępny", "ile dni ma rok"],
    },
    {
        "t": "Temperatura",
        "s": "Miara średniej energii kinetycznej cząsteczek ciała. Najczęściej używa się stopni Celsjusza (°C), Fahrenheita (°F) i kelwinów (K); 0 °C = 273,15 K = 32 °F.",
        "aliases": ["skala celsjusza", "kelwin"],
    },
    {
        "t": "Książka",
        "s": "Dokument piśmienniczy o dużej objętości utrwalony na papierze lub w formie elektronicznej (e-book).",
        "aliases": ["ksiazka", "ebook"],
    },
    {
        "t": "Muzyka",
        "s": "Sztuka organizacji dźwięków w czasie za pomocą melodii, rytmu, harmonii i barwy.",
        "aliases": ["dźwięki muzyczne"],
    },
    {
        "t": "Mikołaj Kopernik",
        "s": "Polski astronom, matematyk, lekarz i ekonomista (1473–1543), twórca heliocentrycznej teorii Układu Słonecznego opisanej w dziele „De revolutionibus orbium coelestium”.",
        "aliases": ["kopernik"],
    },
    {
        "t": "Maria Skłodowska-Curie",
        "s": "Polsko-francuska fizyczka i chemiczka (1867–1934), dwukrotna laureatka Nagrody Nobla (fizyka 1903, chemia 1911). Odkryła pierwiastki polon i rad.",
        "aliases": ["skłodowska", "curie", "maria curie"],
    },
    {
        "t": "Adam Mickiewicz",
        "s": "Polski poeta, dramaturg i publicysta (1798–1855), czołowy przedstawiciel romantyzmu, autor „Pana Tadeusza”, „Dziadów” i „Konrada Wallenroda”.",
        "aliases": ["mickiewicz"],
    },
    {
        "t": "Fryderyk Chopin",
        "s": "Polski kompozytor i pianista epoki romantyzmu (1810–1849), autor mazurków, polonezów, etiud, nokturnów i ballad fortepianowych.",
        "aliases": ["chopin"],
    },
]

_SKIP_TITLE_RE = re.compile(
    r"(?:\(ujednoznacznienie\)|^(?:lista|kalendarium|kategoria:|szablon:|wikipedia:|plik:|portal:|pomoc:|mediawiki:|indeks|wykaz)\b)",
    re.IGNORECASE,
)
_DISAMBIG_TEXT_RE = re.compile(r"\bmoże\s+(?:dotyczyć|oznaczać|odnosić\s+się)\b", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_PAREN_EMPTY_RE = re.compile(r"\(\s*[,;]?\s*\)")


def bucket_for(folded: str) -> str:
    return folded[0] if folded and "a" <= folded[0] <= "z" else "_"


def clean_intro_summary(raw_text: str, max_chars: int = 360) -> str:
    txt = (raw_text or "").strip()
    if not txt:
        return ""
    # Take first non-empty paragraph (usually the crisp Wikipedia lead!)
    lead = ""
    for para in txt.split("\n"):
        p = _SPACE_RE.sub(" ", para).strip()
        p = _PAREN_EMPTY_RE.sub("", p)
        if len(p) >= 40:
            lead = p
            break
    if not lead:
        return ""
    # Keep 1-2 complete sentences up to max_chars
    sents = re.split(r"(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ„\"(])", lead)
    out = ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        cand = f"{out} {s}".strip() if out else s
        if len(cand) <= max_chars:
            out = cand
            if len(out) >= 180:
                break
        elif not out:
            out = s[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
            break
        else:
            break
    return _SPACE_RE.sub(" ", out).strip()


def should_skip_article(title: str, text: str) -> bool:
    t = (title or "").strip()
    if not t or len(t) < 2 or len(t) > 72:
        return True
    if _SKIP_TITLE_RE.search(t):
        return True
    raw = (text or "").strip()
    if len(raw) < 600:
        return True
    if _DISAMBIG_TEXT_RE.search(raw[:220]):
        return True
    return False


def build_from_hf(max_articles: int = 40000) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str], str]:
    import pyarrow.parquet as pq  # lazy import so seed builds stay stdlib-only!

    req = urllib.request.Request(HF_API_URL, headers={"User-Agent": "Iskra-RSI/2.7"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        shard_urls = json.loads(resp.read().decode("utf-8"))
    if not shard_urls:
        raise RuntimeError("Empty parquet shard list from HuggingFace API.")
    first_url = shard_urls[0]

    heap: List[Tuple[int, str, str, str]] = []
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tf:
        tmp_path = tf.name
    try:
        dl_req = urllib.request.Request(first_url, headers={"User-Agent": "Iskra-RSI/2.7"})
        with urllib.request.urlopen(dl_req, timeout=180) as r_in, open(tmp_path, "wb") as f_out:
            while True:
                chunk = r_in.read(1024 * 1024)
                if not chunk:
                    break
                f_out.write(chunk)

        pf = pq.ParquetFile(tmp_path)
        for batch in pf.iter_batches(batch_size=4096, columns=["title", "text"]):
            titles = batch.column(0).to_pylist()
            texts = batch.column(1).to_pylist()
            for title, text in zip(titles, texts):
                if should_skip_article(title, text):
                    continue
                summary = clean_intro_summary(text, max_chars=360)
                if len(summary) < 40:
                    continue
                fk = fold_pl(title)
                if not fk or len(fk) < 2:
                    continue
                score = len(text)
                if len(heap) < max_articles:
                    heapq.heappush(heap, (score, fk, title.strip(), summary))
                elif score > heap[0][0]:
                    heapq.heapreplace(heap, (score, fk, title.strip(), summary))
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    entries: Dict[str, Dict[str, str]] = {}
    aliases: Dict[str, str] = {}
    for _score, fk, title, summary in sorted(heap, key=lambda x: -x[0]):
        if fk not in entries:
            entries[fk] = {"t": title, "s": summary}
    return entries, aliases, "Wikipedia PL (wikimedia/wikipedia 20231101.pl, shard 0)"


def overlay_seed(entries: Dict[str, Dict[str, str]], aliases: Dict[str, str]) -> None:
    for item in CURATED_SEED:
        fk = fold_pl(item["t"])
        if not fk:
            continue
        entries[fk] = {"t": item["t"], "s": item["s"]}
        for al in item.get("aliases", []):
            af = fold_pl(al)
            if af and af != fk:
                aliases[af] = fk


def write_shards(
    entries: Dict[str, Dict[str, str]],
    aliases: Dict[str, str],
    out_dir: Path,
    source_name: str,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets: Dict[str, Dict[str, Any]] = {
        b: {"bucket": b, "entries": {}, "aliases": {}} for b in BUCKETS
    }
    for fk, val in sorted(entries.items()):
        buckets[bucket_for(fk)]["entries"][fk] = val
    for af, target_fk in sorted(aliases.items()):
        if target_fk in entries:
            buckets[bucket_for(af)]["aliases"][af] = target_fk

    total_bytes = 0
    max_shard_bytes = 0
    max_shard_name = ""
    for b in BUCKETS:
        p = out_dir / f"{b}.json"
        raw = json.dumps(buckets[b], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        p.write_bytes(raw)
        sz = len(raw)
        total_bytes += sz
        if sz > max_shard_bytes:
            max_shard_bytes = sz
            max_shard_name = p.name

    manifest = {
        "schema": "iskra-wiki-v1",
        "source": source_name,
        "license": "CC BY-SA 4.0 (Wikimedia / Wikipedia)",
        "articles_count": len(entries),
        "aliases_count": len(aliases),
        "shards": [f"{b}.json" for b in BUCKETS],
        "total_bytes": total_bytes,
        "max_shard": max_shard_name,
        "max_shard_bytes": max_shard_bytes,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build sharded offline Polish Wikipedia intro index.")
    ap.add_argument("--source", choices=("seed", "hf"), default="seed")
    ap.add_argument("--out", default=str(ROOT / "web" / "wiki"))
    ap.add_argument("--max-articles", type=int, default=40000)
    ap.add_argument("--fallback-seed", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    entries: Dict[str, Dict[str, str]] = {}
    aliases: Dict[str, str] = {}
    source_name = "Wikipedia PL — seed (Iskra curated)"

    if args.source == "hf":
        try:
            entries, aliases, source_name = build_from_hf(max_articles=args.max_articles)
            overlay_seed(entries, aliases)
        except Exception as exc:
            if not args.fallback_seed:
                raise
            print(f"WARN: HF Wikipedia build failed ({exc}); falling back to seed.", file=sys.stderr)
            entries, aliases = {}, {}
            overlay_seed(entries, aliases)
            source_name = "Wikipedia PL — seed fallback (Iskra curated)"
    else:
        overlay_seed(entries, aliases)

    manifest = write_shards(entries, aliases, out_dir, source_name)
    mb = manifest["total_bytes"] / (1024 * 1024)
    print(
        f"Wiki built ({args.source}): {manifest['articles_count']} articles, "
        f"{manifest['aliases_count']} aliases, {mb:.2f} MB total, "
        f"max shard {manifest['max_shard']} ({manifest['max_shard_bytes'] / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
