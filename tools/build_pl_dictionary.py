# -*- coding: utf-8 -*-
"""Build sharded offline Polish dictionary JSON files (`manifest.json` + 27 shards a..z, _).

Supports:
  - `--source seed`   : fast built-in Polish definitions (~185 lemmas + inflections), committed in repo.
  - `--source kaikki` : streams Polish Wiktionary (`plwiktionary` via Kaikki.org, CC BY-SA 4.0)
                        from `pl-extract.jsonl.gz` (or local `--input-jsonl`) without storing raw dumps.

Output shard schema (`a.json` .. `z.json`, `_.json`):
  {
    "bucket": "o",
    "entries": {
      "oksymoron": {"w": "oksymoron", "p": "rzecz.", "d": ["..."]}
    },
    "forms": {
      "oksymoronu": "oksymoron"
    }
  }
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from text_utils import fold_pl

KAIKKI_PL_URL = "https://kaikki.org/dictionary/downloads/pl/pl-extract.jsonl.gz"

POS_MAP = {
    "noun": "rzecz.",
    "verb": "czas.",
    "adj": "przym.",
    "adv": "przysł.",
    "abbrev": "skr.",
    "phrase": "wyraż.",
    "name": "nazwa wł.",
    "intj": "wykrz.",
    "prep": "przyim.",
    "conj": "spójn.",
    "pron": "zaim.",
    "num": "licz.",
    "particle": "partyk.",
    "proverb": "przysłow.",
}

_SKIP_GLOSS_RE = re.compile(
    r"^(?:zob\.|zobacz\b|por\.|forma\s+(?:odmienna|żeńska|męska|wyższa|najwyższa|czasownika|rzeczownika|przymiotnika|dopełniacza|celownika|biernika|narzędnika|miejscownika|wołacza|mnoga|pojedyncza)|"
    r"lp\.?\s+od|lm\.?\s+od|l\.?\s*p\.?\s+od|l\.?\s*m\.?\s+od|imiesłów\s+|aspekt\s+(?:dokonany|niedokonany)\s+od|"
    r"zdrobnienie\s+od|zgrubienie\s+od|rzeczownik\s+odczasownikowy\s+od|przysłówek\s+od)",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_BAD_FORM_TAGS = {"table-tags", "inflection-template", "romanization", "canonical", "class", "error-unknown-tag"}

# Built-in curated Polish dictionary seed (covers a..z + common literary, scientific, everyday terms).
# Each tuple: (lemma, pos_pl, [definitions], [common inflections])
SEED_ENTRIES: List[Tuple[str, str, List[str], List[str]]] = [
    ("abstrakcja", "rzecz.", ["pojęcie oderwane od konkretnych przedmiotów lub zjawisk", "oderwanie się myślą od rzeczywistości"], ["abstrakcji", "abstrakcję", "abstrakcją", "abstrakcje"]),
    ("adaptacja", "rzecz.", ["przystosowanie do nowych warunków lub funkcji", "przeróbka dzieła literackiego na film, teatr lub grę"], ["adaptacji", "adaptację", "adaptacją"]),
    ("aforyzm", "rzecz.", ["krótka, błyskotliwa wypowiedź o treści filozoficznej lub moralnej"], ["aforyzmu", "aforyzmem", "aforyzmy"]),
    ("algorytm", "rzecz.", ["skończony, jednoznaczny ciąg kroków prowadzący do rozwiązania problemu"], ["algorytmu", "algorytmem", "algorytmy", "algorytmów"]),
    ("altruizm", "rzecz.", ["bezinteresowna troska o dobro innych ludzi, kosztem własnych korzyści"], ["altruizmu", "altruizmem", "altruizmie"]),
    ("ambiwalentny", "przym.", ["niejednoznaczny, wywołujący jednocześnie sprzeczne uczucia lub oceny"], ["ambiwalentna", "ambiwalentne", "ambiwalentnego", "ambiwalentni"]),
    ("anachronizm", "rzecz.", ["zjawisko, rzecz lub pogląd niepasujący do danej epoki historycznej"], ["anachronizmu", "anachronizmem", "anachronizmy"]),
    ("analogia", "rzecz.", ["podobieństwo między różnymi rzeczami, procesami lub sytuacjami"], ["analogii", "analogię", "analogią"]),
    ("anomalia", "rzecz.", ["odchylenie od normy, typowego wzorca lub oczekiwanej wartości"], ["anomalii", "anomalię", "anomalią", "anomalie"]),
    ("antidotum", "rzecz.", ["odtrutka; środek przeciwdziałający szkodliwym skutkom czegoś"], ["antidota", "antidotum"]),
    ("antologia", "rzecz.", ["wybór tekstów literackich, najczęściej różnych autorów"], ["antologii", "antologię", "antologie"]),
    ("apogeum", "rzecz.", ["punkt największego nasilenia, szczytowy moment rozwoju czegoś", "punkt orbity najdalszy od Ziemi"], ["apogeum"]),
    ("archipelag", "rzecz.", ["grupa blisko położonych wysp o wspólnym pochodzeniu geograficznym"], ["archipelagu", "archipelagiem", "archipelagi"]),
    ("asertywność", "rzecz.", ["umiejętność spokojnego i stanowczego wyrażania własnego zdania bez naruszania praw innych"], ["asertywności", "asertywnością"]),
    ("asymilacja", "rzecz.", ["przyswojenie lub włączenie czegoś do większej całości"], ["asymilacji", "asymilację"]),
    ("autonomia", "rzecz.", ["niezależność, zdolność do samodzielnego podejmowania decyzji lub rządzenia się"], ["autonomii", "autonomię", "autonomią"]),
    ("bakteriofag", "rzecz.", ["wirus infekujący bakterie i namnażający się w ich komórkach"], ["bakteriofaga", "bakteriofagi", "bakteriofagów"]),
    ("bibliografia", "rzecz.", ["uporządkowany wykaz książek, artykułów lub innych źródeł wykorzystanych w tekście"], ["bibliografii", "bibliografię"]),
    ("bioluminescencja", "rzecz.", ["zjawisko wytwarzania światła przez żywe organizmy, np. świetliki"], ["bioluminescencji"]),
    ("bursztyn", "rzecz.", ["kopalna żywica drzew iglastych, ceniona jako kamień jubilerski"], ["bursztynu", "bursztynem", "bursztyny", "bursztynie"]),
    ("charyzma", "rzecz.", ["szczególna cecha osobowości wzbudzająca zaufanie i pociągająca innych"], ["charyzmy", "charyzmę", "charyzmą"]),
    ("chronologia", "rzecz.", ["kolejność zdarzeń ułożonych według czasu ich występowania"], ["chronologii", "chronologię"]),
    ("cynizm", "rzecz.", ["postawa lekceważąca wobec norm moralnych i bezinteresownych intencji innych"], ["cynizmu", "cynizmem", "cynizmie"]),
    ("dedukcja", "rzecz.", ["rozumowanie polegające na wyciąganiu szczegółowych wniosków z ogólnych przesłanek"], ["dedukcji", "dedukcję", "dedukcją"]),
    ("definicja", "rzecz.", ["dokładne wyjaśnienie znaczenia słowa, pojęcia lub terminu"], ["definicji", "definicję", "definicją", "definicje"]),
    ("demagogia", "rzecz.", ["posługiwanie się pustymi hasłami i emocjami zamiast rzetelnych argumentów"], ["demagogii", "demagogię", "demagogią"]),
    ("determinizm", "rzecz.", ["pogląd, że każde zdarzenie wynika jednoznacznie z wcześniejszych przyczyn"], ["determinizmu", "determinizmem"]),
    ("diagnoza", "rzecz.", ["rozpoznanie stanu rzeczy lub choroby na podstawie objawów i danych"], ["diagnozy", "diagnozę", "diagnozą"]),
    ("dylemat", "rzecz.", ["trudny wybór między dwiema równie niekorzystnymi lub sprzecznymi możliwościami"], ["dylematu", "dylematem", "dylematy"]),
    ("dychotomia", "rzecz.", ["podział całości na dwie wzajemnie wykluczające się części"], ["dychotomii", "dychotomię", "dychotomią"]),
    ("dygresja", "rzecz.", ["krótkie odejście od głównego wątku rozmowy lub tekstu"], ["dygresji", "dygresję", "dygresje"]),
    ("efemeryczny", "przym.", ["krótkotrwały, ulotny, szybko przemijający"], ["efemeryczna", "efemeryczne", "efemerycznego", "efemerycznym"]),
    ("eklektyczny", "przym.", ["łączący elementy pochodzące z różnych stylów, epok lub nurtów"], ["eklektyczna", "eklektyczne", "eklektycznego"]),
    ("elokwencja", "rzecz.", ["umiejętność płynnego, jasnego i przekonującego wypowiadania się"], ["elokwencji", "elokwencją"]),
    ("empatia", "rzecz.", ["zdolność rozumienia i współodczuwania emocji innych osób"], ["empatii", "empatię", "empatią"]),
    ("empiryzm", "rzecz.", ["kierunek uznający doświadczenie zmysłowe za główne źródło wiedzy"], ["empiryzmu", "empiryzmem"]),
    ("entropia", "rzecz.", ["miara nieuporządkowania układu fizycznego lub niepewności w teorii informacji"], ["entropii", "entropię", "entropią"]),
    ("epistemologia", "rzecz.", ["dział filozofii badający naturę, źródła i granice ludzkiego poznania"], ["epistemologii", "epistemologię"]),
    ("erudycja", "rzecz.", ["rozległa, pogłębiona wiedza zdobyta dzięki nauce i czytaniu"], ["erudycji", "erudycją"]),
    ("eufemizm", "rzecz.", ["łagodniejsze określenie użyte zamiast słowa dosadnego lub przykrego"], ["eufemizmu", "eufemizmem", "eufemizmy"]),
    ("falsyfikacja", "rzecz.", ["wykazanie fałszywości hipotezy przez dowód lub eksperyment sprzeczny z jej przewidywaniem"], ["falsyfikacji", "falsyfikację"]),
    ("fenomen", "rzecz.", ["zjawisko niezwykłe, rzadkie lub godne szczególnej uwagi"], ["fenomenu", "fenomenem", "fenomeny"]),
    ("filozofia", "rzecz.", ["dziedzina refleksji nad istotą bytu, poznania, prawdy i wartości"], ["filozofii", "filozofię", "filozofią"]),
    ("fleksja", "rzecz.", ["odmiana wyrazów przez przypadki, liczby, rodzaje lub osoby"], ["fleksji", "fleksję", "fleksją"]),
    ("fotosynteza", "rzecz.", ["proces wytwarzania związków organicznych z dwutlenku węgla i wody dzięki energii światła"], ["fotosyntezy", "fotosyntezę", "fotosyntezie"]),
    ("fraktal", "rzecz.", ["struktura geometryczna wykazująca samopodobieństwo w różnych skalach"], ["fraktala", "fraktalu", "fraktale"]),
    ("genezę", "rzecz.", ["pochodzenie, początkowe stadium i przyczyny powstania czegoś"], []),
    ("geneza", "rzecz.", ["pochodzenie, początkowe stadium i przyczyny powstania czegoś"], ["genezy", "genezę", "genezą"]),
    ("gradient", "rzecz.", ["kierunek i tempo najszybszej zmiany wielkości fizycznej lub funkcji"], ["gradientu", "gradientem", "gradienty"]),
    ("graf", "rzecz.", ["struktura matematyczna złożona z wierzchołków połączonych krawędziami"], ["grafu", "grafem", "grafy", "grafie"]),
    ("grawitacja", "rzecz.", ["powszechne przyciąganie ciał obdarzonych masą lub energią"], ["grawitacji", "grawitację", "grawitacją"]),
    ("grzebiuszka", "rzecz.", ["mały płaz bezogonowy z rodziny grzebiuszkowatych, prowadzący nocny tryb życia i zakopujący się w ziemi"], ["grzebiuszki", "grzebiuszkę", "grzebiuszką", "grzebiuszek"]),
    ("harmonia", "rzecz.", ["zgodne, proporcjonalne współdziałanie części tworzących spójną całość"], ["harmonii", "harmonię", "harmonią"]),
    ("hegemonia", "rzecz.", ["dominująca pozycja lub przewaga jednego państwa, grupy albo idei"], ["hegemonii", "hegemonię"]),
    ("heurystyka", "rzecz.", ["praktyczna zasada lub metoda przyspieszająca szukanie rozwiązania bez gwarancji optymalności"], ["heurystyki", "heurystykę", "heurystyką", "heurystyki"]),
    ("hiperbola", "rzecz.", ["celowe wyolbrzymienie użyte jako środek stylistyczny", "krzywa stożkowa złożona z dwóch rozłącznych gałęzi"], ["hiperboli", "hiperbolę"]),
    ("hipokamp", "rzecz.", ["struktura mózgu w płacie skroniowym kluczowa dla tworzenia pamięci i orientacji przestrzennej"], ["hipokampu", "hipokampie", "hipokampem"]),
    ("hipoteza", "rzecz.", ["przypuszczenie naukowe wymagające sprawdzenia przez obserwację lub eksperyment"], ["hipotezy", "hipotezę", "hipotezą", "hipotez"]),
    ("homeostaza", "rzecz.", ["zdolność organizmu lub systemu do utrzymywania względnie stałego stanu wewnętrznego"], ["homeostazy", "homeostazę", "homeostazą"]),
    ("horyzont", "rzecz.", ["pozorna linia styku nieba z ziemią; także zakres wiedzy lub planów"], ["horyzontu", "horyzontem", "horyzonty"]),
    ("idiosynkrazja", "rzecz.", ["szczególna, indywidualna reakcja lub niechęć do określonego bodźca, osoby czy rzeczy"], ["idiosynkrazji", "idiosynkrazję"]),
    ("immanentny", "przym.", ["stanowiący nieodłączną, wewnętrzną cechę danego zjawiska lub rzeczy"], ["immanentna", "immanentne", "immanentnego"]),
    ("implikacja", "rzecz.", ["wynikanie jednego zdania lub zdarzenia z drugiego; także następstwo"], ["implikacji", "implikację", "implikacje"]),
    ("indukcja", "rzecz.", ["rozumowanie polegające na uogólnianiu szczegółowych obserwacji"], ["indukcji", "indukcję", "indukcją"]),
    ("inferencja", "rzecz.", ["wnioskowanie na podstawie przesłanek lub uruchomienie wyuczonego modelu na nowych danych"], ["inferencji", "inferencję"]),
    ("inkrementacja", "rzecz.", ["zwiększenie wartości zmiennej lub licznika o stałą wielkość, zwykle o 1"], ["inkrementacji", "inkrementację"]),
    ("intuicja", "rzecz.", ["szybkie, często nieuświadomione wyczucie lub przeczucie rozwiązania bez pełnej analizy"], ["intuicji", "intuicję", "intuicją"]),
    ("inwariant", "rzecz.", ["własność lub warunek, który pozostaje niezmienny mimo przekształceń układu"], ["inwariantu", "inwariantem", "inwarianty"]),
    ("ironia", "rzecz.", ["sposób wypowiedzi wyrażający znaczenie przeciwne do dosłownego, często z nutą kpin"], ["ironii", "ironię", "ironią"]),
    ("iteracja", "rzecz.", ["pojedyncze powtórzenie sekwencji kroków w procesie lub pętli programu"], ["iteracji", "iterację", "iteracje"]),
    ("izotop", "rzecz.", ["odmiana pierwiastka o tej samej liczbie protonów, lecz różnej liczbie neutronów"], ["izotopu", "izotopem", "izotopy", "izotopów"]),
    ("jaskółka", "rzecz.", ["niewielki ptak wędrowny o smukłych skrzydłach i widlastym ogonie; zwiastun wiosny"], ["jaskółki", "jaskółkę", "jaskółką"]),
    ("kalibracja", "rzecz.", ["dostrojenie urządzenia lub modelu tak, aby jego wskazania odpowiadały wartościom wzorcowym"], ["kalibracji", "kalibrację"]),
    ("katalizator", "rzecz.", ["substancja lub czynnik przyspieszający reakcję bez trwałego zużycia się w jej trakcie"], ["katalizatora", "katalizatorem", "katalizatory"]),
    ("katarsis", "rzecz.", ["głębokie oczyszczenie emocjonalne, np. pod wpływem silnego przeżycia lub sztuki"], ["katharsis"]),
    ("kognitywistyka", "rzecz.", ["interdyscyplinarna nauka o umyśle, percepcji, pamięci i procesach poznawczych"], ["kognitywistyki", "kognitywistykę"]),
    ("koherencja", "rzecz.", ["logiczna i treściowa spójność elementów wypowiedzi, systemu lub teorii"], ["koherencji", "koherencję", "koherencją"]),
    ("kompromis", "rzecz.", ["porozumienie osiągnięte dzięki wzajemnym ustępstwom stron"], ["kompromisu", "kompromisem", "kompromisy"]),
    ("konfabulacja", "rzecz.", ["nieświadome lub celowe zmyślanie faktów w celu wypełnienia luk w pamięci"], ["konfabulacji", "konfabulację"]),
    ("konsekwencja", "rzecz.", ["wynik lub następstwo działania; także wytrwałość w trzymaniu się zasad"], ["konsekwencji", "konsekwencję", "konsekwencje"]),
    ("konsolidacja", "rzecz.", ["umocnienie, scalenie i uporządkowanie elementów, np. śladów pamięciowych podczas snu"], ["konsolidacji", "konsolidację"]),
    ("kontekst", "rzecz.", ["otoczenie językowe, sytuacyjne lub historyczne nadające właściwe znaczenie wypowiedzi"], ["kontekstu", "kontekstem", "kontekście"]),
    ("koreferencja", "rzecz.", ["odnoszenie się dwóch lub więcej wyrażeń w tekście do tej samej osoby lub rzeczy"], ["koreferencji", "koreferencję"]),
    ("korelacja", "rzecz.", ["statystyczny związek między dwiema zmiennymi, który nie musi oznaczać przyczynowości"], ["korelacji", "korelację"]),
    ("krasomówstwo", "rzecz.", ["sztuka pięknego, przekonującego i zręcznego przemawiania"], ["krasomówstwa", "krasomówstwem"]),
    ("kryterium", "rzecz.", ["miernik lub zasada służąca do oceny i wyboru czegoś"], ["kryteria", "kryteriów", "kryterium"]),
    ("kwant", "rzecz.", ["najmniejsza niepodzielna porcja wielkości fizycznej, np. energii"], ["kwantu", "kwantem", "kwanty", "kwantów"]),
    ("kwerenda", "rzecz.", ["poszukiwanie informacji w archiwach, bibliotekach lub bazach danych"], ["kwerendy", "kwerendę", "kwerendą"]),
    ("lakoniczny", "przym.", ["bardzo zwięzły, oszczędny w słowach, a zarazem treściwy"], ["lakoniczna", "lakoniczne", "lakonicznego", "lakonicznie"]),
    ("leksykon", "rzecz.", ["słownik lub encyklopedia ułożone alfabetycznie"], ["leksykonu", "leksykonem"]),
    ("lematyzacja", "rzecz.", ["sprowadzenie odmienionych form wyrazu do ich podstawowej formy słownikowej (lematu)"], ["lematyzacji", "lematyzację"]),
    ("logarytm", "rzecz.", ["wykładnik potęgi, do której należy podnieść podstawę, aby otrzymać daną liczbę"], ["logarytmu", "logarytmem", "logarytmy"]),
    ("logika", "rzecz.", ["nauka o zasadach poprawnego rozumowania i wnioskowania"], ["logiki", "logikę", "logiką"]),
    ("magnitudę", "rzecz.", ["wielkość lub skalę zjawiska"], []),
    ("makroekonomia", "rzecz.", ["dział ekonomii badający gospodarkę jako całość (PKB, inflację, bezrobocie)"], ["makroekonomii"]),
    ("melancholia", "rzecz.", ["głęboki, spokojny smutek lub zaduma bez wyraźnej jednej przyczyny"], ["melancholii", "melancholię"]),
    ("metafora", "rzecz.", ["przenośnia; zestawienie wyrazów nadające im nowe, niedosłowne znaczenie"], ["metafory", "metaforę", "metaforą", "metafory"]),
    ("metamorfizm", "rzecz.", ["przeobrażenie skał lub struktur pod wpływem temperatury, ciśnienia lub czasu"], ["metamorfizmu"]),
    ("metodologia", "rzecz.", ["zbiór zasad, metod i procedur stosowanych w badaniach naukowych lub pracy"], ["metodologii", "metodologię"]),
    ("mnemotechnika", "rzecz.", ["metoda ułatwiająca zapamiętywanie za pomocą skojarzeń, obrazów lub rytmu"], ["mnemotechniki", "mnemotechnikę"]),
    ("morfologia", "rzecz.", ["dział językoznawstwa badający budowę i odmianę wyrazów; w biologii nauka o budowie organizmów"], ["morfologii", "morfologię"]),
    ("neologizm", "rzecz.", ["nowo utworzony wyraz, zwrot lub nowe znaczenie starego słowa"], ["neologizmu", "neologizmem", "neologizmy"]),
    ("neuron", "rzecz.", ["komórka nerwowa przewodząca i przetwarzająca sygnały w układzie nerwowym"], ["neuronu", "neuronem", "neurony", "neuronów"]),
    ("nihilizm", "rzecz.", ["postawa negująca sens, wartości lub uznane zasady moralne"], ["nihilizmu", "nihilizmem"]),
    ("nostalgia", "rzecz.", ["tęsknota za przeszłością, dawnym miejscem lub minionymi chwilami"], ["nostalgii", "nostalgię", "nostalgią"]),
    ("obiektywizm", "rzecz.", ["dążenie do bezstronnej oceny opartej na faktach, a nie osobistych uprzedzeniach"], ["obiektywizmu", "obiektywizmem"]),
    ("oksymoron", "rzecz.", ["zestawienie wyrazów o sprzecznym lub przeciwstawnym znaczeniu, np. «żywy trup» albo «gorący lód»"], ["oksymoronu", "oksymoronem", "oksymorony", "oksymoronów"]),
    ("ontologia", "rzecz.", ["dział filozofii o strukturze bytu; w informatyce formalny model pojęć i relacji danej dziedziny"], ["ontologii", "ontologię"]),
    ("optymizacja", "rzecz.", ["poszukiwanie najlepszego rozwiązania przy zadanych ograniczeniach i kryteriach"], ["optymizacji", "optymalizację"]),
    ("osmoza", "rzecz.", ["przenikanie rozpuszczalnika przez błonę półprzepuszczalną w kierunku wyższego stężenia"], ["osmozy", "osmozę", "osmozą"]),
    ("paradygmat", "rzecz.", ["przyjęty w danym czasie zbiór wzorców, założeń i metod w nauce lub dziedzinie"], ["paradygmatu", "paradygmatem", "paradygmaty"]),
    ("paradoks", "rzecz.", ["pozornie sprzeczne twierdzenie, które po namyśle może zawierać głęboką prawdę"], ["paradoksu", "paradoksem", "paradoksy", "paradoksów"]),
    ("parafraza", "rzecz.", ["wyrażenie tej samej myśli innymi słowami przy zachowaniu sensu"], ["parafrazy", "parafrazę", "parafrazą", "parafrazy"]),
    ("percepcja", "rzecz.", ["postrzeganie i interpretacja bodźców zmysłowych przez mózg"], ["percepcji", "percepcję", "percepcją"]),
    ("pleonazm", "rzecz.", ["zbyteczne powtórzenie tej samej treści w dwóch wyrazach, np. «cofnąć się do tyłu»"], ["pleonazmu", "pleonazmem", "pleonazmy"]),
    ("pluralizm", "rzecz.", ["współistnienie i poszanowanie wielu różnych poglądów, kultur lub rozwiązań"], ["pluralizmu", "pluralizmem"]),
    ("polimorfizm", "rzecz.", ["występowanie w różnych postaciach; w programowaniu wspólny interfejs dla różnych typów"], ["polimorfizmu", "polimorfizmem"]),
    ("pragmatyka", "rzecz.", ["dział językoznawstwa badający znaczenie wypowiedzi w konkretnym kontekście użycia"], ["pragmatyki", "pragmatykę", "pragmatyką"]),
    ("prokrastynacja", "rzecz.", ["nawykowe, nieracjonalne odkładanie ważnych zadań na później"], ["prokrastynacji", "prokrastynację", "prokrastynacją"]),
    ("prototyp", "rzecz.", ["pierwsza robocza wersja produktu lub systemu służąca do testów"], ["prototypu", "prototypem", "prototypy"]),
    ("prozelita", "rzecz.", ["osoba świeżo nawrócona na nową religię, ideę lub pogląd, często bardzo gorliwa"], ["prozelity", "prozelitę", "prozelici"]),
    ("kwintesencja", "rzecz.", ["najistotniejszy, najbardziej charakterystyczny element lub sedno czegoś"], ["kwintesencji", "kwintesencję"]),
    ("racjonalizm", "rzecz.", ["kierunek uznający rozum i logiczne myślenie za główne narzędzie poznania"], ["racjonalizmu", "racjonalizmem"]),
    ("rekurencja", "rzecz.", ["odwołanie się funkcji, definicji lub procesu do samego siebie"], ["rekurencji", "rekurencję", "rekurencją"]),
    ("relatywizm", "rzecz.", ["pogląd, że oceny, prawdy lub normy zależą od punktu odniesienia i kontekstu"], ["relatywizmu", "relatywizmem"]),
    ("retoryka", "rzecz.", ["sztuka pięknego, skutecznego i przekonującego mówienia lub pisania"], ["retoryki", "retorykę", "retoryką"]),
    ("rezyliencja", "rzecz.", ["zdolność do szybkiego odzyskiwania równowagi po stresie, kryzysie lub zakłóceniu"], ["rezyliencji", "rezyliencję"]),
    ("sarkazm", "rzecz.", ["gryząca, złośliwa ironia używana w celu wytknięcia czyjegoś błędu lub wady"], ["sarkazmu", "sarkazmem", "sarkazmie"]),
    ("sceptycyzm", "rzecz.", ["postawa krytycznego powątpiewania i żądania solidnych dowodów przed uznaniem tezy"], ["sceptycyzmu", "sceptycyzmem"]),
    ("semantyka", "rzecz.", ["dział językoznawstwa i logiki badający znaczenie wyrazów oraz zdań"], ["semantyki", "semantykę", "semantyką"]),
    ("serendipity", "rzecz.", ["szczęśliwy traf; dokonanie wartościowego odkrycia przypadkiem, szukając czegoś innego"], []),
    ("sofizmat", "rzecz.", ["pozornie poprawne rozumowanie ukrywające błąd logiczny, aby zmylić rozmówcę"], ["sofizmatu", "sofizmatem", "sofizmaty"]),
    ("stoicyzm", "rzecz.", ["filozofia i postawa zachowania spokoju oraz opanowania niezależnie od przeciwności losu"], ["stoicyzmu", "stoicyzmem"]),
    ("sublimacja", "rzecz.", ["bezpośrednie przejście ciała stałego w gaz z pominięciem stanu ciekłego"], ["sublimacji", "sublimację"]),
    ("sylogizm", "rzecz.", ["klasyczny schemat rozumowania dedukcyjnego złożony z dwóch przesłanek i wniosku"], ["sylogizmu", "sylogizmem", "sylogizmy"]),
    ("symbioza", "rzecz.", ["bliskie współżycie dwóch różnych organizmów przynoszące im zwykle korzyść"], ["symbiozy", "symbiozę", "symbiozą"]),
    ("synapsa", "rzecz.", ["miejsce styku między neuronami, w którym przekazywany jest impuls nerwowy"], ["synapsy", "synapsę", "synapsą", "synaps"]),
    ("synergia", "rzecz.", ["współdziałanie elementów dające efekt większy niż suma ich oddzielnych działań"], ["synergii", "synergię", "synergią"]),
    ("synonim", "rzecz.", ["wyraz lub wyrażenie o takim samym lub bardzo bliskim znaczeniu jak inne"], ["synonimu", "synonimem", "synonimy", "synonimów"]),
    ("syntaksa", "rzecz.", ["składnia; reguły łączenia wyrazów w poprawne zdania lub instrukcje programu"], ["syntaksy", "syntaksę"]),
    ("szczęście", "rzecz.", ["stan głębokiego zadowolenia i radości z życia; także pomyślny zbieg okoliczności"], ["szczęścia", "szczęściem", "szczęściu"]),
    ("taksonomia", "rzecz.", ["systematyczna klasyfikacja pojęć, organizmów lub obiektów według hierarchii cech"], ["taksonomii", "taksonomię"]),
    ("tautologia", "rzecz.", ["zdanie logiczne zawsze prawdziwe; w stylu zbędne powtórzenie sensu"], ["tautologii", "tautologię", "tautologie"]),
    ("tezaurus", "rzecz.", ["słownik grupujący wyrazy według znaczeń, synonimów i pokrewieństw pojęciowych"], ["tezaurusa", "tezaurusem", "tezaurusy"]),
    ("toksyna", "rzecz.", ["trująca substancja wytwarzana przez organizmy żywe lub procesy chemiczne"], ["toksyny", "toksynę", "toksyn"]),
    ("tolerancja", "rzecz.", ["szacunek i akceptacja dla odmiennych poglądów lub zachowań; także dopuszczalny margines błędu"], ["tolerancji", "tolerancję", "tolerancją"]),
    ("topologia", "rzecz.", ["dział matematyki badający własności figur niezmienne przy ciągłych odkształceniach; układ sieci"], ["topologii", "topologię"]),
    ("transcendencja", "rzecz.", ["wykraczanie poza granice zwykłego doświadczenia lub świata fizycznego"], ["transcendencji", "transcendencję"]),
    ("ubiquitous", "przym.", ["wszechobecny, występujący jednocześnie w wielu miejscach"], []),
    ("utopia", "rzecz.", ["wizja idealnego, lecz trudnego lub niemożliwego do zrealizowania społeczeństwa"], ["utopii", "utopię", "utopią"]),
    ("walidacja", "rzecz.", ["sprawdzenie, czy dane, model lub rozwiązanie spełniają określone wymagania i działają poprawnie"], ["walidacji", "walidację", "walidacją"]),
    ("wektor", "rzecz.", ["obiekt matematyczny o określonej długości i kierunku; w informatyce lista liczb reprezentująca cechy"], ["wektora", "wektorem", "wektory", "wektorów"]),
    ("wiatrołom", "rzecz.", ["drzewo złamane lub powalone przez silny wiatr; także miejsce w lesie z takimi drzewami"], ["wiatrołomu", "wiatrołomem", "wiatrołomy", "wiatrołomów"]),
    ("wiedza", "rzecz.", ["ogół sprawdzonych informacji, doświadczeń i umiejętności zgromadzonych przez człowieka"], ["wiedzy", "wiedzę", "wiedzą"]),
    ("weryfikacja", "rzecz.", ["sprawdzenie prawdziwości, zgodności lub poprawności informacji albo hipotezy"], ["weryfikacji", "weryfikację", "weryfikacją"]),
    ("xeromorfizm", "rzecz.", ["zespół cech roślin przystosowujących je do życia w suchym środowisku"], []),
    ("zenit", "rzecz.", ["punkt na sferze niebieskiej leżący dokładnie nad obserwatorem; przenośnie szczyt powodzenia"], ["zenitu", "zenicie", "zenitem"]),
    ("zmierzch", "rzecz.", ["pora doby między zachodem słońca a nastaniem pełnej ciemności; także schyłek czegoś"], ["zmierzchu", "zmierzchem"]),
    ("źródło", "rzecz.", ["naturalny wypływ wody spod ziemi; miejsce pochodzenia informacji lub danych"], ["źródła", "źródłem", "źródłu", "źródeł"]),
    ("żargon", "rzecz.", ["specyficzne słownictwo używane przez określoną grupę zawodową lub środowisko"], ["żargonu", "żargonem", "żargonie"]),
]


def _bucket_for(folded: str) -> str:
    if folded and "a" <= folded[0] <= "z":
        return folded[0]
    return "_"


def _all_buckets() -> List[str]:
    return [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["_"]


def _clean_gloss(text: str) -> str:
    s = _HTML_TAG_RE.sub("", str(text or ""))
    s = _CTRL_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > 220:
        s = s[:217].rstrip() + "…"
    return s


def _is_good_word(word: str) -> bool:
    if not word:
        return False
    if len(word) < 2 or len(word) > 40:
        return False
    if _CTRL_RE.search(word) or "<" in word or ">" in word:
        return False
    if word.startswith("-") or word.endswith("-"):
        return False
    return True


def _empty_shards() -> Dict[str, Dict[str, Any]]:
    return {b: {"bucket": b, "entries": {}, "exact": {}, "forms": {}} for b in _all_buckets()}


def _is_proper(word: str, pos_pl: str) -> bool:
    return pos_pl == "nazwa wł." or (bool(word) and word[0].isupper())


def _add_entry(
    shards: Dict[str, Dict[str, Any]],
    word: str,
    pos_pl: str,
    defs: List[str],
    forms: List[str],
    *,
    prefer_existing: bool = False,
) -> Tuple[int, int]:
    w = unicodedata.normalize("NFC", str(word or "").strip())
    if not _is_good_word(w):
        return 0, 0
    kf = fold_pl(w)
    if not kf or len(kf) < 2:
        return 0, 0
    clean_defs: List[str] = []
    seen_d = set()
    for d in defs:
        cd = _clean_gloss(d)
        if not cd or len(cd) < 4 or _SKIP_GLOSS_RE.match(cd):
            continue
        df = fold_pl(cd)
        if df in seen_d:
            continue
        seen_d.add(df)
        clean_defs.append(cd)
        if len(clean_defs) >= 2:
            break
    if not clean_defs:
        return 0, 0

    b = _bucket_for(kf)
    entries = shards[b]["entries"]
    exact = shards[b]["exact"]
    added_lemma = 0
    new_is_proper = _is_proper(w, pos_pl)
    new_obj = {"w": w, "p": pos_pl or "", "d": clean_defs}

    def _merge_defs(target: Dict[str, Any]) -> None:
        if len(target["d"]) < 2:
            t_seen = {fold_pl(x) for x in target["d"]}
            for cd in clean_defs:
                if fold_pl(cd) not in t_seen and len(target["d"]) < 2:
                    target["d"].append(cd)
                    t_seen.add(fold_pl(cd))

    if kf not in entries:
        entries[kf] = new_obj
        added_lemma = 1
    elif not prefer_existing:
        cur = entries[kf]
        cur_w = cur.get("w", "")
        cur_is_proper = _is_proper(cur_w, cur.get("p", ""))
        if cur_w == w:
            _merge_defs(cur)
        elif cur_is_proper and not new_is_proper:
            # Preserve the displaced proper noun under its exact spelling before promoting the common word.
            if cur_w and cur_w not in exact:
                exact[cur_w] = cur
            entries[kf] = new_obj
        else:
            # Keep colliding proper noun or diacritic-distinct homograph (e.g. Łódź/łódź, Hel/hel, sąd/sad) in `exact`.
            if w not in exact:
                exact[w] = new_obj
            else:
                _merge_defs(exact[w])

    added_forms = 0
    for fm in forms:
        fm_s = unicodedata.normalize("NFC", str(fm or "").strip())
        if not _is_good_word(fm_s) or " " in fm_s:
            continue
        ff = fold_pl(fm_s)
        if not ff or ff == kf or len(ff) < 2:
            continue
        fb = _bucket_for(ff)
        fmap = shards[fb]["forms"]
        if ff not in fmap:
            fmap[ff] = kf
            added_forms += 1
        elif not new_is_proper:
            prev_target = fmap[ff]
            pt_bucket = _bucket_for(prev_target)
            prev_entry = shards[pt_bucket]["entries"].get(prev_target)
            if prev_entry and _is_proper(prev_entry.get("w", ""), prev_entry.get("p", "")):
                fmap[ff] = kf
    return added_lemma, added_forms


def build_from_seed(shards: Dict[str, Dict[str, Any]]) -> Tuple[int, int]:
    lemmas = 0
    forms = 0
    for word, pos_pl, defs, fms in SEED_ENTRIES:
        if word in ("genezę", "magnitudę"):
            continue
        dl, df = _add_entry(shards, word, pos_pl, defs, fms, prefer_existing=True)
        lemmas += dl
        forms += df
    return lemmas, forms


def _iter_jsonl_stream(stream, max_forms_per_lemma: int) -> Tuple[Dict[str, Dict[str, Any]], int, int]:
    shards = _empty_shards()
    lemmas = 0
    forms = 0
    for raw_line in stream:
        if not raw_line:
            continue
        try:
            line = raw_line.decode("utf-8") if isinstance(raw_line, (bytes, bytearray)) else raw_line
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict) or obj.get("lang_code") != "pl":
            continue
        word = str(obj.get("word") or "").strip()
        if not _is_good_word(word):
            continue
        pos_raw = str(obj.get("pos") or "").lower()
        pos_pl = POS_MAP.get(pos_raw, pos_raw[:8] if pos_raw else "")
        defs: List[str] = []
        for sense in (obj.get("senses") or []):
            if not isinstance(sense, dict):
                continue
            for g in (sense.get("glosses") or []):
                if isinstance(g, str):
                    defs.append(g)
            if len(defs) >= 6:
                break
        cand_forms: List[str] = []
        if max_forms_per_lemma > 0:
            word_fold = fold_pl(word)
            seen_forms = set()
            for fm in (obj.get("forms") or []):
                if not isinstance(fm, dict):
                    continue
                tags = set(fm.get("tags") or [])
                if tags & _BAD_FORM_TAGS:
                    continue
                fv = fm.get("form")
                if isinstance(fv, str) and " " not in fv.strip():
                    fvs = fv.strip()
                    fvf = fold_pl(fvs)
                    if not fvf or fvf == word_fold or fvf in seen_forms:
                        continue
                    seen_forms.add(fvf)
                    cand_forms.append(fvs)
                if len(cand_forms) >= max_forms_per_lemma:
                    break
        dl, df = _add_entry(shards, word, pos_pl, defs, cand_forms, prefer_existing=False)
        lemmas += dl
        forms += df
    # Always ensure curated seed entries exist too (without overwriting richer Kaikki entries)
    sl, sf = build_from_seed(shards)
    return shards, lemmas + sl, forms + sf


def write_shards(
    out_dir: Path,
    shards: Dict[str, Dict[str, Any]],
    source_name: str,
    license_name: str,
    lemmas_count: int,
    forms_count: int,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    exact_count = 0
    max_shard_bytes = 0
    max_shard_name = ""
    for b in _all_buckets():
        payload = shards[b]
        exact_count += len(payload["exact"])
        # Deterministic ordering
        ordered = {
            "bucket": b,
            "entries": dict(sorted(payload["entries"].items())),
            "exact": dict(sorted(payload["exact"].items())),
            "forms": dict(sorted(payload["forms"].items())),
        }
        raw = json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        p = out_dir / f"{b}.json"
        p.write_bytes(raw)
        sz = len(raw)
        total_bytes += sz
        if sz > max_shard_bytes:
            max_shard_bytes = sz
            max_shard_name = p.name

    manifest = {
        "schema": "iskra-dict-v1",
        "source": source_name,
        "license": license_name,
        "lemmas_count": lemmas_count,
        "exact_count": exact_count,
        "forms_count": forms_count,
        "shards": len(_all_buckets()),
        "total_bytes": total_bytes,
        "max_shard": max_shard_name,
        "max_shard_bytes": max_shard_bytes,
        "built_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build sharded offline Polish dictionary JSONs.")
    ap.add_argument("--source", choices=("seed", "kaikki"), default="seed")
    ap.add_argument("--out", required=True, help="Output directory for manifest.json and *.json shards")
    ap.add_argument("--input-jsonl", default=None, help="Optional local .jsonl or .jsonl.gz file (for tests)")
    ap.add_argument("--url", default=KAIKKI_PL_URL, help="Remote Kaikki pl-extract.jsonl.gz URL")
    ap.add_argument("--max-forms-per-lemma", type=int, default=20)
    ap.add_argument("--fallback-seed", action="store_true", help="Fallback to seed if remote download fails")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    if args.source == "seed":
        shards = _empty_shards()
        lemmas, forms = build_from_seed(shards)
        m = write_shards(
            out_dir,
            shards,
            source_name="Iskra Curated Seed (PL)",
            license_name="CC0 / MIT (repo seed)",
            lemmas_count=lemmas,
            forms_count=forms,
        )
        print(
            f"Dictionary built (seed): {m['lemmas_count']} lemmas, {m['forms_count']} forms, "
            f"{m['total_bytes'] / 1024:.1f} KB total, max shard {m['max_shard']} ({m['max_shard_bytes'] / 1024:.1f} KB)"
        )
        return

    try:
        if args.input_jsonl:
            p = Path(args.input_jsonl)
            if p.suffix == ".gz":
                with gzip.open(p, "rb") as gz:
                    shards, lemmas, forms = _iter_jsonl_stream(gz, args.max_forms_per_lemma)
            else:
                with open(p, "r", encoding="utf-8") as fh:
                    shards, lemmas, forms = _iter_jsonl_stream(fh, args.max_forms_per_lemma)
            src_label = f"Wikisłownik PL / Kaikki ({p.name})"
        else:
            req = urllib.request.Request(args.url, headers={"User-Agent": "Iskra-RSI-DictBuilder/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                with gzip.GzipFile(fileobj=resp) as gz:
                    shards, lemmas, forms = _iter_jsonl_stream(gz, args.max_forms_per_lemma)
            src_label = "Wikisłownik PL (plwiktionary / kaikki.org)"

        m = write_shards(
            out_dir,
            shards,
            source_name=src_label,
            license_name="CC BY-SA 4.0 (Wikimedia / Wiktionary)",
            lemmas_count=lemmas,
            forms_count=forms,
        )
        print(
            f"Dictionary built (kaikki): {m['lemmas_count']} lemmas, {m['forms_count']} forms, "
            f"{m['total_bytes'] / (1024 * 1024):.2f} MB total, max shard {m['max_shard']} ({m['max_shard_bytes'] / 1024:.1f} KB)"
        )
    except Exception as exc:
        if not args.fallback_seed:
            raise
        print(f"WARNING: Kaikki dictionary build failed ({exc}); falling back to seed.", file=sys.stderr)
        shards = _empty_shards()
        lemmas, forms = build_from_seed(shards)
        m = write_shards(
            out_dir,
            shards,
            source_name="Iskra Curated Seed (PL, fallback)",
            license_name="CC0 / MIT (repo seed)",
            lemmas_count=lemmas,
            forms_count=forms,
        )
        print(f"Dictionary built (fallback seed): {m['lemmas_count']} lemmas, {m['forms_count']} forms.")


if __name__ == "__main__":
    main()
