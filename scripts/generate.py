"""Synthetic Pakistani address generator with exact labels.

Every example is built from structured parts (gazetteer entries + templates), then rendered to a
messy surface string with realistic noise (Roman Urdu, abbreviations, typos, Urdu script, odd order).
The label is the structured parts, so labels are exact by construction.

Usage: python scripts/generate.py --n-train 16000 --n-valid 400 --n-test 600
Outputs data/{train,valid,test_synth}.jsonl in chat format plus *_gold.jsonl.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pakaddress.prompt import SYSTEM_PROMPT  # noqa: E402
from pakaddress.scoring import FIELDS, PROV_CODE  # noqa: E402

RAW = ROOT / "data" / "raw"

# ----------------------------------------------------------------------------- gazetteer
gaz = json.loads((ROOT / "data/gazetteer.json").read_text(encoding="utf-8"))
SKIP_DISTRICT_TOWNS = {"Lahore", "Karachi Central", "Karachi East", "Karachi South", "Karachi West",
                       "Korangi", "Malir", "Keamari", "Islamabad"}
BAD_TEHSIL = re.compile(r"\b(city|saddar|sadar|cantt|cantonment|town|rural|urban|zone|circle|tribal|frontier)\b", re.I)

places = {}  # normalized name -> dict(name, district, province, tehsil, aliases)


def nkey(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


MANUAL = {}   # normalized alias -> canonical manual name
manual_rows = []
for line in (ROOT / "data/manual_towns.tsv").read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    name, dist, prov, al = (line.split("|") + [""] * 4)[:4]
    als = [a.strip() for a in al.split(",") if a.strip()]
    manual_rows.append((name, dist or None, PROV_CODE[prov], als))
    for a in [name] + als:
        MANUAL.setdefault(nkey(a), name)


def canon_name(n):
    return MANUAL.get(nkey(n), n)


NUMWORD_P = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|left|right)\b", re.I)
BADWORD_P = re.compile(r"\b(tehsil|district|agency|area|subdivision|union council|uc)\b", re.I)
GOOD_NAME = re.compile(r"^[A-Za-z][A-Za-z .'\-]*[A-Za-z]$")


def add_place(name, district, province, tehsil=None, aliases=(), prio=0):
    name = re.sub(r"\s+(City|Town)$", "", name.strip()) if prio < 3 else name
    if not GOOD_NAME.match(name) or (prio < 3 and (NUMWORD_P.search(name) or BADWORD_P.search(name))):
        return
    if prio < 3 and nkey(name) in MANUAL:
        return  # the curated entry (with its spelling) wins
    k = nkey(name)
    if k in places and places[k]["prio"] >= prio:
        return
    places[k] = {"name": name, "district": district, "province": province, "tehsil": tehsil,
                 "aliases": list(aliases), "prio": prio}


for t in gaz["towns"]:
    if t["district"] in SKIP_DISTRICT_TOWNS and t["name"] not in ("Lahore",):
        continue
    add_place(t["name"], t["district"], t["province"], prio=1)
TEHSILS_BY_DISTRICT = {}
for t in gaz["tehsils"]:
    nm = canon_name(t["name"])
    if (BAD_TEHSIL.search(nm) or t["district"] in SKIP_DISTRICT_TOWNS or len(nm) < 3
            or not GOOD_NAME.match(nm) or re.search(r"\b(area|excluded|agency|subdivision)\b", nm, re.I)):
        continue
    if nm not in TEHSILS_BY_DISTRICT.get(t["district"], []):
        TEHSILS_BY_DISTRICT.setdefault(t["district"], []).append(nm)
    add_place(nm, t["district"], t["province"], tehsil=nm, prio=2)
for name, dist, prov, als in manual_rows:
    add_place(name, dist, prov, aliases=als, prio=3)
# keep tehsil info when a curated entry has the same name and district as a tehsil
for d, lst in TEHSILS_BY_DISTRICT.items():
    for nm in lst:
        k = nkey(nm)
        if k in places and places[k]["district"] == d:
            places[k]["tehsil"] = nm

PLACES = sorted(places.values(), key=lambda p: p["name"])
MAJOR = [p for p in PLACES if p["prio"] == 3]
DISTRICT_PROV = {d["name"]: d["province"] for d in gaz["districts"]}
DISTRICT_PROV["Islamabad"] = "Islamabad Capital Territory"
DISTRICTS = sorted(d for d in DISTRICT_PROV if d not in ("Karachi Central", "Karachi East", "Karachi South",
                                                          "Karachi West", "Korangi", "Malir", "Keamari"))

# City sub-areas
NUMWORD = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|number|twenty|thirty|forty|fifty)\b", re.I)
AREA_CITY_FIX = {"West Karachi": ("Karachi", "Karachi West"), "Karachi South": ("Karachi", "Karachi South"),
                 "Karachi Central": ("Karachi", "Karachi Central"), "Malir": ("Karachi", "Malir"),
                 "Korangi": ("Karachi", "Korangi"), "Muzaffarābād": ("Muzaffarabad", "Muzaffarabad")}
AREAS = {}  # city -> list of (area, district)
for a in gaz["areas"]:
    nm = a["name"]
    if NUMWORD.search(nm) or len(nm) > 32 or not nm.isascii() or "Society" in nm and len(nm) > 25:
        continue
    city, dist = AREA_CITY_FIX.get(a["city"], (a["city"], None))
    if nkey(city) not in places and city not in ("Karachi",):
        continue
    if dist is None:
        p = places.get(nkey(city))
        dist = p["district"] if p else None
    AREAS.setdefault(city, []).append((nm, dist))
KARACHI_EXTRA = {
    "Karachi Central": ["North Nazimabad", "Nazimabad", "New Karachi", "Liaquatabad", "Federal B Area", "Gulberg Town",
                        "Buffer Zone", "North Karachi", "Shadman Town", "Hussainabad", "Ancholi", "Karimabad", "Sir Syed Town"],
    "Karachi East": ["Gulshan-e-Iqbal", "Gulistan-e-Johar", "PECHS", "Bahadurabad", "Jamshed Town", "PIB Colony",
                     "Mehmoodabad", "Gulzar-e-Hijri", "Safoora Goth", "Dhoraji", "Soldier Bazaar", "KDA Scheme 1"],
    "Karachi South": ["Saddar", "Clifton", "DHA", "Lyari", "Garden East", "Kharadar", "Mithadar", "Bath Island",
                      "Civil Lines", "Burns Road", "Boat Basin"],
    "Karachi West": ["Orangi Town", "Manghopir", "Surjani Town", "Mominabad", "Ittehad Town"],
    "Keamari": ["Keamari", "Baldia Town", "SITE Area", "Mauripur", "Machar Colony", "Saeedabad"],
    "Korangi": ["Korangi", "Landhi", "Shah Faisal Colony", "Model Colony", "Korangi Industrial Area"],
    "Malir": ["Malir", "Malir Cantt", "Gadap Town", "Bin Qasim Town", "Ibrahim Hyderi", "Shah Latif Town",
              "Steel Town", "Memon Goth", "Saudabad", "Quaidabad"],
}
AREAS["Karachi"] = AREAS.get("Karachi", []) and [x for x in AREAS["Karachi"] if x[1]]
for d, lst in KARACHI_EXTRA.items():
    AREAS.setdefault("Karachi", []).extend((a, d) for a in lst)
ISB_SECTORS = [f"{l}-{n}" for l, rng in {"F": range(5, 12), "G": range(5, 16), "I": range(8, 15), "E": (7, 11),
                                          "H": range(8, 14), "D": (12, 17), "B": (17,)}.items() for n in rng]
AREAS["Islamabad"] = [(a, "Islamabad") for a in ["Bahria Town", "Blue Area", "DHA", "PWD Housing Society",
                                                  "Bhara Kahu", "Tarnol", "Sihala", "Chak Shahzad", "Bani Gala",
                                                  "Shahzad Town", "Gulberg Greens", "Multi Gardens", "Ghauri Town",
                                                  "Rawal Town", "Soan Garden", "Korang Town", "Pakistan Town",
                                                  "Media Town", "Jinnah Garden", "Sohan"]]
AREAS["Lahore"] = [(a, "Lahore") for a, _ in AREAS.get("Lahore", [])] + [
    (a, "Lahore") for a in ["Gulberg III", "Model Town", "Johar Town", "Iqbal Town", "Township", "Wapda Town",
                            "DHA Phase 5", "Bahria Town", "Valencia Town", "Samanabad", "Shadman", "Ichhra",
                            "Garden Town", "Faisal Town", "Shahdara", "Baghbanpura", "Mughalpura", "Harbanspura",
                            "Cantt", "Askari 10", "Sabzazar", "Marghazar Colony", "Green Town", "Thokar Niaz Baig"]]

VILLAGE_POOL = []
rows = [l.rstrip("\n").split("\t") for l in open(RAW / "PK.txt", encoding="utf-8")]
URDU = {}
for r in rows:
    if r[6] != "P":
        continue
    nm = r[2].strip()
    if nm.isascii() and 3 <= len(nm) <= 20 and not any(ch.isdigit() for ch in nm) and int(r[14] or 0) == 0:
        VILLAGE_POOL.append(nm)
    urs = [a for a in r[3].split(",") if a and all(("؀" <= ch <= "ۿ") or ch == " " for ch in a)]
    if urs and nkey(nm) in places:
        URDU.setdefault(places[nkey(nm)]["name"], urs[-1])
VILLAGE_POOL = sorted(v for v in set(VILLAGE_POOL) if not NUMWORD_P.search(v) and not BADWORD_P.search(v))
URDU.update({"Karachi": "کراچی", "Lahore": "لاہور", "Islamabad": "اسلام آباد", "Rawalpindi": "راولپنڈی",
             "Faisalabad": "فیصل آباد", "Multan": "ملتان", "Peshawar": "پشاور", "Quetta": "کوئٹہ",
             "Hyderabad": "حیدرآباد", "Sialkot": "سیالکوٹ", "Gujranwala": "گوجرانوالہ", "Sargodha": "سرگودھا",
             "Bahawalpur": "بہاولپور", "Sukkur": "سکھر", "Larkana": "لاڑکانہ", "Sahiwal": "ساہیوال",
             "Okara": "اوکاڑہ", "Kasur": "قصور", "Jhang": "جھنگ", "Gujrat": "گجرات", "Jhelum": "جہلم",
             "Chakwal": "چکوال", "Mianwali": "میانوالی", "Bhakkar": "بھکر", "Layyah": "لیہ",
             "Muzaffargarh": "مظفرگڑھ", "Dera Ghazi Khan": "ڈیرہ غازی خان", "Rahim Yar Khan": "رحیم یار خان",
             "Vehari": "وہاڑی", "Khanewal": "خانیوال", "Mardan": "مردان", "Swabi": "صوابی", "Swat": "سوات",
             "Abbottabad": "ایبٹ آباد", "Mansehra": "مانسہرہ", "Kohat": "کوہاٹ", "Bannu": "بنوں",
             "Dera Ismail Khan": "ڈیرہ اسماعیل خان", "Muzaffarabad": "مظفرآباد", "Mirpur": "میرپور",
             "Gilgit": "گلگت", "Skardu": "سکردو", "Toba Tek Singh": "ٹوبہ ٹیک سنگھ", "Gojra": "گوجرہ",
             "Mandi Bahauddin": "منڈی بہاؤالدین", "Sheikhupura": "شیخوپورہ", "Nankana Sahib": "ننکانہ صاحب",
             "Hafizabad": "حافظ آباد", "Narowal": "نارووال", "Attock": "اٹک", "Khushab": "خوشاب",
             "Chiniot": "چنیوٹ", "Pakpattan": "پاکپتن", "Lodhran": "لودھراں", "Bahawalnagar": "بہاولنگر",
             "Rajanpur": "راجن پور", "Taunsa": "تونسہ", "Sadiqabad": "صادق آباد", "Liaquatpur": "لیاقت پور",
             "Khanpur": "خانپور", "Nawabshah": "نوابشاہ", "Mirpur Khas": "میرپور خاص", "Dadu": "دادو",
             "Jacobabad": "جیکب آباد", "Shikarpur": "شکارپور", "Khairpur": "خیرپور", "Ghotki": "گھوٹکی",
             "Thatta": "ٹھٹھہ", "Badin": "بدین", "Kotli": "کوٹلی", "Bagh": "باغ", "Charsadda": "چارسدہ",
             "Nowshera": "نوشہرہ", "Haripur": "ہری پور", "Karak": "کرک", "Lakki Marwat": "لکی مروت",
             "Zhob": "ژوب", "Turbat": "تربت", "Gwadar": "گوادر", "Khuzdar": "خضدار", "Chaman": "چمن",
             "Murree": "مری", "Wah Cantt": "واہ کینٹ", "Taxila": "ٹیکسلا", "Kharian": "کھاریاں",
             "Lalamusa": "لالہ موسیٰ", "Daska": "ڈسکہ", "Kamoke": "کاموکی", "Muridke": "مریدکے"})

ROADS = ["GT Road", "Multan Road", "Ferozepur Road", "Jail Road", "Canal Road", "Airport Road", "University Road",
         "Mall Road", "Club Road", "Station Road", "Circular Road", "Railway Road", "Peshawar Road", "Kohat Road",
         "Jhang Road", "Sargodha Road", "Satiana Road", "Adyala Road", "Murree Road", "Raiwind Road", "Wahdat Road",
         "Bund Road", "Tariq Road", "Shahrah-e-Faisal", "Rashid Minhas Road", "Saidpur Road", "Allama Iqbal Road",
         "College Road", "Hospital Road", "Kutchery Road", "Chowk Bazar Road", "Model Town Road", "Link Road",
         "Bypass Road", "Ring Road", "Main Boulevard", "Defence Road", "Bosan Road", "Daewoo Road", "Millat Road",
         "Faisal Road", "Sheikhupura Road", "Lahore Road", "Grand Trunk Road", "Mian Channu Road", "Main Road",
         "Bhimber Road", "Arbab Road", "Dalazak Road", "Warsak Road", "Charsadda Road", "Samungli Road"]
AREA_SUFFIX = ["Colony", "Town", "Garden", "Park", "Mohallah", "Abad", "Nagar", "Housing Society", "Scheme",
               "Block", "Enclave", "City"]
AREA_NAMES = ["Madina", "Gulshan", "Gulistan", "Iqbal", "Jinnah", "Quaid", "Faisal", "Rehman", "Farooq", "Usman",
              "Bilal", "Ghousia", "Islam", "Muslim", "Rehmat", "Noor", "Ali", "Hussain", "Haider", "Model", "New",
              "Old", "Green", "Officers", "Police", "Railway", "Canal", "Teachers", "Wapda", "Askari", "Fazal",
              "Rashid", "Ahmad", "Shadab", "Shalimar", "Sabzazar", "Bismillah", "Allama Iqbal", "Khayaban",
              "Mustafa", "Zafar", "Javed", "Raza", "Hamza", "Satellite", "Garden", "Shah Faisal", "Sultan",
              "Ghazi", "Tariq", "Nishat", "Gulberg", "Samanabad", "Kashmir", "Punjab", "Mehran", "Sindhi"]
LANDMARKS = ["Jamia Masjid", "Government High School", "Govt Girls High School", "Civil Hospital", "General Bus Stand",
             "Railway Station", "Police Station", "Post Office", "Main Chowk", "Darbar", "Madrassa", "Petrol Pump",
             "National Bank", "HBL Bank", "Allied Bank", "Grid Station", "Tehsil Office", "Fawara Chowk",
             "Clock Tower", "Telephone Exchange", "Sabzi Mandi", "Ghalla Mandi", "Eidgah", "Imambargah",
             "DHQ Hospital", "Rescue 1122", "Water Tank", "Sugar Mill", "Degree College", "Press Club", "Katchery",
             "Medical Store", "Utility Store", "Bus Adda", "Park Hotel", "Askari Masjid", "Cricket Ground"]
FOREIGN = [("Dubai", "Deira"), ("Dubai", "Al Barsha"), ("Sharjah", None), ("Abu Dhabi", None), ("Riyadh", None),
           ("Jeddah", None), ("Doha", None), ("London", "Ilford"), ("Manchester", None), ("Birmingham", None),
           ("Toronto", "Mississauga"), ("Chicago", None), ("New York", "Brooklyn"), ("Muscat", None),
           ("Kuwait City", None), ("Kuala Lumpur", None), ("Oslo", None), ("Barcelona", None)]
PROV_SURFACE = {
    "Punjab": ["Punjab", "punjab", "PB", "Punjab Pakistan", "panjab", "پنجاب"],
    "Sindh": ["Sindh", "sindh", "Sind", "Sindh Pakistan", "سندھ"],
    "Khyber Pakhtunkhwa": ["KPK", "kpk", "KP", "Khyber Pakhtunkhwa", "khyber pakhtoonkhwa", "K.P.K", "NWFP", "خیبرپختونخوا"],
    "Balochistan": ["Balochistan", "balochistan", "Baluchistan", "بلوچستان"],
    "Islamabad Capital Territory": ["ICT", "Islamabad Capital Territory", "Federal"],
    "Gilgit-Baltistan": ["GB", "Gilgit Baltistan", "gilgit-baltistan", "G.B"],
    "Azad Kashmir": ["AJK", "Azad Kashmir", "azad kashmir", "A.J.K", "Azad Jammu & Kashmir", "Azad Jammu and Kashmir", "آزاد کشمیر"],
}

# ----------------------------------------------------------------------------- noise


class Noise:
    def __init__(self, rng):
        self.r = rng

    def typo(self, word, p=0.12):
        r = self.r
        if len(word) < 4 or r.random() > p or not word.isascii():
            return word
        i = r.randrange(1, len(word) - 1)
        op = r.random()
        vowels = {"a": "e", "e": "a", "i": "ee", "o": "u", "u": "oo", "y": "i"}
        if op < 0.25:
            return word[:i] + word[i + 1:]
        if op < 0.45:
            return word[:i] + word[i] + word[i:]
        if op < 0.6:
            return word[:i - 1] + word[i] + word[i - 1] + word[i + 1:]
        if op < 0.8 and word[i].lower() in vowels:
            return word[:i] + vowels[word[i].lower()] + word[i + 1:]
        if op < 0.9 and word[i] == "h":
            return word[:i] + word[i + 1:]
        if op < 0.9:
            return word[:i] + "h" + word[i:]
        # keyboard neighbour slip
        nb = KEY_NEIGH.get(word[i].lower())
        return word[:i] + r.choice(nb) + word[i + 1:] if nb else word

    def phonetic(self, word):
        """Common Roman Urdu / Punjabi spelling swaps (Muridke -> Muridkey, Sahiwal -> Saiwal, q <-> k)."""
        r = self.r
        rules = [(r"ke$", "key"), (r"ke$", "kay"), (r"ki$", "kee"), (r"abad$", "abaad"), (r"abad$", " abad"),
                 (r"pur$", "poor"), (r"pur$", " pur"), (r"wala$", " wala"), (r"wala$", "wal"), (r"q", "k"),
                 (r"k", "q"), (r"ee", "i"), (r"i", "ee"), (r"oo", "u"), (r"u", "o"), (r"z", "x"), (r"ph", "f"),
                 (r"sh", "s"), (r"kh", "k"), (r"gh", "g"), (r"ai", "e"), (r"aa", "a"), (r"a", "aa"),
                 (r"([bcdfgklmnprstz])\1", r"\1"), (r"([bdgklmnprt])([aeiou])", r"\1\1\2")]
        for _ in range(3):
            pat, rep = r.choice(rules)
            new = re.sub(pat, rep, word, count=1, flags=re.I)
            if new != word:
                return new
        return word

    def name(self, nm, aliases=(), p_alias=0.25, p_typo=0.12, p_join=0.08, p_phon=0.0):
        r = self.r
        if aliases and r.random() < p_alias:
            nm = r.choice(list(aliases))
        words = nm.split()
        words = [self.phonetic(w) if p_phon and r.random() < p_phon and w.isascii() else w for w in words]
        words = [self.typo(w, p_typo) for w in words]
        if len(words) > 1 and r.random() < p_join:
            return "".join(words)
        if len(words) == 1 and len(nm) > 7 and r.random() < 0.04:
            k = r.randrange(3, len(nm) - 3)
            return nm[:k] + " " + nm[k:]
        return " ".join(words)

    def case(self, s):
        x = self.r.random()
        if x < 0.35:
            return s.lower()
        if x < 0.45:
            return s.upper()
        if x < 0.6:
            return " ".join(w[:1].upper() + w[1:].lower() if w.isascii() else w for w in s.split())
        return s


_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
KEY_NEIGH = {}
for _ri, _row in enumerate(_ROWS):
    for _ci, _ch in enumerate(_row):
        nb = [_row[_ci - 1]] if _ci > 0 else []
        nb += [_row[_ci + 1]] if _ci + 1 < len(_row) else []
        KEY_NEIGH[_ch] = nb


def pick(r, xs, w=None):
    return r.choices(xs, weights=w)[0] if w else r.choice(xs)


DIST_WORD = ["District", "Distt", "Dist", "Distt.", "Dist.", "district", "distt", "dist", "Disst", "Distric",
             "Dstt", "Zila", "zilla", "D/", "Distt:", "District:"]
TEH_WORD = ["Tehsil", "Teh", "Teh.", "Tehseel", "tahseel", "tehsil", "Thsil", "Tehsil:", "Tensil", "Tahsil"]
TAL_WORD = ["Taluka", "Talka", "taluka", "Tal."]
VIL_WORD = ["Village", "Vill", "Vill.", "village", "Moza", "Mouza", "Basti", "Gaon", "Mauza"]
PO_WORD = ["P/O", "PO", "P.O", "Post Office", "post office", "P.O.", "Dakhana", "Dak khana", "p/o"]
CITY_WORD = ["City", "city", "City:", "Town", "Shehar"]
SEP = [", ", " ", " , ", " / ", " - ", ". ", ",", " ,"]


def t_and_d(r):
    return pick(r, ["Tehsil & District", "Teh & Distt", "Tehsil and District", "teh and distt", "Tehsil/District",
                    "Teh & Distt.", "tehsil & distt", "Tehsil & Distt"])


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.n = Noise(self.r)

    # -- helpers --------------------------------------------------------------
    def place(self, major_bias=0.45):
        r = self.r
        return r.choice(MAJOR) if r.random() < major_bias else r.choice(PLACES)

    def label(self, **kw):
        out = {f: None for f in FIELDS}
        out.update({k: v for k, v in kw.items() if v})
        return out

    def dist_s(self, d):
        return self.n.name(d, aliases=[a for a in places.get(nkey(d), {}).get("aliases", [])][:3], p_alias=0.15)

    def prov_tail(self, prov, p=0.25):
        if prov and self.r.random() < p:
            s = pick(self.r, PROV_SURFACE[prov])
            if self.r.random() < 0.3:
                s += pick(self.r, [" Pakistan", ", Pakistan", " pak"])
            return s
        if self.r.random() < 0.04:
            return pick(self.r, ["Pakistan", "PK", "pak"])
        return None

    def join(self, parts):
        parts = [p for p in parts if p]
        sep = pick(self.r, SEP, [5, 4, 1, 1, 1, 1, 1, 1])
        out = parts[0]
        for p in parts[1:]:
            out += (sep if self.r.random() < 0.85 else pick(self.r, SEP)) + p
        if self.r.random() < 0.08:
            out += pick(self.r, [".", "..", " .", ","])
        return out

    def house(self):
        r = self.r
        typ = pick(r, ["House", "Flat", "Plot", "Shop", "Apartment"], [8, 2, 2, 2, 1])
        num = str(r.randint(1, 999))
        if r.random() < 0.25:
            num += pick(r, ["A", "B", "C", "D", "-A", "-B", "/1", "/2"])
        if r.random() < 0.12:
            num = pick(r, "ABCDEFGHJKLMNPRS") + "-" + str(r.randint(1, 400))
        canon = f"{typ} {num.replace('/', '/')}"
        canon_num = num if not num[-1:].isalpha() or "-" in num else num[:-1] + "-" + num[-1]
        canon = f"{typ} {canon_num}"
        w = {"House": ["House no", "H#", "H.No", "House #", "H no.", "house", "House No.", "H. No", "Makan number",
                       "Makan No", "ghar no", "Mkn #", "House"],
             "Flat": ["Flat", "Flat no", "flat #", "Flat No."], "Plot": ["Plot", "Plot no", "plot #", "Plot No."],
             "Shop": ["Shop", "Shop no", "Dukan no", "dukan number", "Shop #"],
             "Apartment": ["Apartment", "Apt", "Apartment no"]}[typ]
        s = f"{pick(r, w)} {num}".replace("# ", "#" if r.random() < 0.5 else "# ")
        return s, canon

    def street(self, city=None):
        r = self.r
        x = r.random()
        if x < 0.5:
            num = r.randint(1, 60)
            suf = pick(r, ["", "", "", "-A", "-B", "A"])
            typ = pick(r, ["Street", "Lane", "Road"], [7, 2, 1])
            canon = f"{typ} {num}{suf if not suf or suf.startswith('-') else '-' + suf}"
            w = {"Street": ["Street", "St", "St#", "Street no", "Street No.", "street #", "Gali no", "gali number",
                            "Gali No"],
                 "Lane": ["Lane", "Lane no", "lane #"], "Road": ["Road no", "Sarak number", "road #"]}[typ]
            return f"{pick(r, w)} {num}{suf}", canon
        if x < 0.85:
            rd = pick(r, ROADS)
        else:
            p = r.choice(MAJOR)
            rd = p["name"] + " Road"
        s = rd
        if r.random() < 0.3:
            s = s.replace("Road", pick(r, ["Rd", "rd", "Rd.", "road", "rood", "Raod"]))
        return self.n.name(s, p_typo=0.06), rd

    def area_for(self, city):
        r = self.r
        if city in AREAS and AREAS[city] and r.random() < 0.8:
            a, d = r.choice(AREAS[city])
        else:
            a, d = f"{pick(r, AREA_NAMES)} {pick(r, AREA_SUFFIX)}", None
            if a.endswith(" Abad"):
                a = a.replace(" Abad", "abad")
        canon = a
        surface = a
        x = r.random()
        if city == "Islamabad" and x < 0.35:
            sec = pick(r, ISB_SECTORS)
            if r.random() < 0.5:
                sec += f"/{r.randint(1, 4)}"
            canon = f"Sector {sec}"
            surface = pick(r, [sec, sec.replace("-", ""), "Sector " + sec, sec + " sector", "sec " + sec])
            return surface, canon, "Islamabad"
        if x < 0.25:
            b = pick(r, ["Block", "Phase", "Sector"], [5, 3, 2])
            v = pick(r, ["A", "B", "C", "D", "E", "F", "1", "2", "3", "4", "5", "6", "7", "8", "10", "13-D", "10-A", "2"])
            canon = f"{a} {b} {v}"
            bs = {"Block": ["Block", "Blk", "block", "Block-", "blk#"], "Phase": ["Phase", "Ph", "phase", "Ph-"],
                  "Sector": ["Sector", "Sec", "sector"]}[b]
            bsurf = pick(r, bs)
            bsurf = f"{bsurf}{v}" if bsurf.endswith("-") or bsurf.endswith("#") else f"{bsurf} {v}"
            surface = f"{a} {bsurf}" if r.random() < 0.6 else f"{bsurf} {a}"
        if "-e-" in canon and r.random() < 0.6:
            surface = surface.replace("-e-", pick(r, [" e ", "e", " ", "-e-"]))
        surface = self.n.name(surface, p_typo=0.07)
        return surface, canon, d

    def landmark(self):
        r = self.r
        lm = pick(r, LANDMARKS)
        if lm == "Main Chowk":
            lm = pick(r, ["Fawara", "Ghanta Ghar", "Kalma", "Liberty", "Faisal", "Shaheedan", "Azam", "Fateh",
                          "Jamil", "Qandeel", "Committee", "Nawan"]) + " Chowk"
        kind = r.random()
        if kind < 0.7:
            canon = f"Near {lm}"
            s = pick(r, [f"near {lm}", f"Near {lm}", f"nr {lm}", f"nr. {lm}", f"{lm} ke paas", f"{lm} ke qareeb",
                         f"nazd {lm}", f"near by {lm}", f"close to {lm}"])
        elif kind < 0.85:
            canon = f"Opposite {lm}"
            s = pick(r, [f"opp {lm}", f"Opposite {lm}", f"opp. {lm}", f"{lm} ke samnay", f"in front of {lm}"])
        else:
            canon = f"Behind {lm}"
            s = pick(r, [f"behind {lm}", f"Behind {lm}", f"{lm} ke peechay", f"back side {lm}"])
        return self.n.name(s, p_typo=0.05), canon

    def po(self, name):
        return f"{pick(self.r, PO_WORD)} {self.n.name(name)}", f"Post Office {name}"

    def village(self):
        r = self.r
        if r.random() < 0.3:
            n = r.randint(1, 600)
            suf = pick(r, ["GB", "RB", "JB", "TDA", "WB", "EB", "ML", "NB", "SB", "DB", "P", "/9-L", "/12-L", "-A", ""])
            canon = f"Chak {n}{' ' + suf if suf and suf[0].isalpha() and len(suf) > 1 else suf}"
            s = pick(r, [f"Chak {n} {suf}", f"chak no {n}{suf}", f"Chak # {n}/{suf}", f"chak {n}{suf}",
                         f"Chak No. {n} {suf}"]).replace("//", "/").strip()
            if suf == "":
                s = pick(r, [f"Chak {n}", f"chak no {n}", f"Chak # {n}"])
            return s, canon
        nm = r.choice(VILLAGE_POOL)
        return self.n.name(nm), nm

    # -- templates ------------------------------------------------------------
    def t_town_only(self):
        p = self.place(0.6)
        s = self.n.name(p["name"], p["aliases"], p_typo=0.3, p_phon=0.35)
        tail = self.prov_tail(p["province"], 0.25)
        x = self.r.random()
        if x < 0.12:
            s = pick(self.r, CITY_WORD) + " " + s
        elif x < 0.2:
            s = s + " " + pick(self.r, ["City", "city", "Cantt", "Sadar", "Saddar"]) if False else s + " City"
        txt = self.join([s, tail])
        if p["name"] in URDU and self.r.random() < 0.2:
            txt = URDU[p["name"]]
        return txt, self.label(city=p["name"], district=p["district"], province=p["province"])

    def t_town_district(self):
        r = self.r
        p = self.place(0.35)
        if not p["district"]:
            return self.t_town_only()
        town = self.n.name(p["name"], p["aliases"], p_typo=0.25, p_phon=0.3)
        d = self.dist_s(p["district"])
        dw = pick(r, DIST_WORD)
        x = r.random()
        if x < 0.45:
            parts = [town, f"{dw} {d}"]
        elif x < 0.6:
            parts = [f"{dw} {d}", f"{pick(r, CITY_WORD + [''])} {town}".strip()]
        elif x < 0.75:
            parts = [f"{town} ({d})"]
        elif x < 0.88:
            parts = [town, d] if p["name"] != p["district"] else [town]
        else:
            parts = [d, town]
        parts.append(self.prov_tail(p["province"], 0.2))
        txt = self.join(parts)
        if p["name"] in URDU and p["district"] in URDU and r.random() < 0.2:
            txt = f"{URDU[p['name']]} ضلع {URDU[p['district']]}"
        return txt, self.label(city=p["name"], district=p["district"], province=p["province"])

    def t_tehsil(self):
        r = self.r
        d = pick(r, [x for x in DISTRICTS if x in TEHSILS_BY_DISTRICT])
        prov = DISTRICT_PROV[d]
        teh = pick(r, TEHSILS_BY_DISTRICT[d])
        tw = pick(r, TAL_WORD if prov == "Sindh" and r.random() < 0.4 else TEH_WORD)
        dw = pick(r, DIST_WORD)
        x = r.random()
        lab = {"tehsil": teh, "district": d, "province": prov}
        parts = []
        if x < 0.35:  # village / chak + tehsil + district
            vs, vc = self.village()
            vw = pick(r, VIL_WORD + ["", ""])
            parts.append(f"{vw} {vs}".strip())
            lab["city"] = vc
            if r.random() < 0.3:
                ps, pc = self.po(pick(r, [teh, r.choice(VILLAGE_POOL)]))
                parts.append(ps)
                lab["landmark"] = pc
        elif x < 0.55:  # town in tehsil
            lab["city"] = teh
            parts.append(f"{pick(r, CITY_WORD + [''] * 3)} {self.n.name(teh)}".strip())
        else:
            lab["city"] = teh  # only tehsil named -> its town
        if teh == d and r.random() < 0.5 and x >= 0.35:
            parts.append(f"{t_and_d(r)} {self.n.name(d)}")
        else:
            tparts = [f"{tw} {self.n.name(teh)}", f"{dw} {self.dist_s(d)}"]
            if r.random() < 0.3:
                tparts.reverse()
            parts.extend(tparts)
        if x >= 0.35 and r.random() < 0.2:
            parts = parts[::-1]
        parts.append(self.prov_tail(prov, 0.2))
        txt = self.join(parts)
        if r.random() < 0.12 and teh in URDU and d in URDU:
            txt = f"تحصیل {URDU[teh]} ضلع {URDU[d]}"
            lab = {"city": teh, "tehsil": teh, "district": d, "province": prov}
        return txt, self.label(**lab)

    def t_urban(self):
        r = self.r
        p = r.choice([places[k] for k in ("karachi", "karachi", "lahore", "islamabad", "rawalpindi", "faisalabad", "peshawar",
                                          "multan", "hyderabad", "quetta", "gujranwala", "sialkot")]) \
            if r.random() < 0.6 else self.place(0.7)
        city = p["name"]
        lab = {"city": city, "district": p["district"], "province": p["province"]}
        parts = []
        if r.random() < 0.45:
            hs, hc = self.house()
            parts.append(hs)
            lab["house"] = hc
        if r.random() < 0.45:
            ss, sc = self.street()
            parts.append(ss)
            lab["street"] = sc
        if r.random() < 0.85:
            asurf, acanon, ad = self.area_for(city)
            parts.append(asurf)
            lab["area"] = acanon
            if city == "Karachi":
                lab["district"] = ad if ad and ad.startswith(("Karachi", "Korangi", "Malir", "Keamari")) else None
        if r.random() < 0.25:
            ls, lc = self.landmark()
            parts.insert(r.randint(0, len(parts)), ls)
            lab["landmark"] = lc
        cs = self.n.name(city, p["aliases"], p_alias=0.2)
        if r.random() < 0.15:
            parts.insert(0, cs)
        else:
            parts.append(cs)
        if city != p["district"] and p["district"] and r.random() < 0.2:
            parts.append(f"{pick(r, DIST_WORD)} {self.dist_s(p['district'])}")
        parts.append(self.prov_tail(p["province"], 0.15))
        if not parts:
            return self.t_town_only()
        return self.join(parts), self.label(**lab)

    def t_district_only(self):
        r = self.r
        d = pick(r, DISTRICTS)
        prov = DISTRICT_PROV[d]
        s = pick(r, [f"{pick(r, DIST_WORD)} {self.dist_s(d)}", f"{self.dist_s(d)} {pick(r, ['District', 'distt', 'Dist'])}"])
        return self.join([s, self.prov_tail(prov, 0.25)]), self.label(district=d, province=prov)

    def t_province_only(self):
        prov = pick(self.r, list(PROV_SURFACE))
        return pick(self.r, PROV_SURFACE[prov]), self.label(province=prov)

    def t_unknown_town(self):
        r = self.r
        v = r.choice(VILLAGE_POOL)
        prov = pick(r, list(PROV_SURFACE)[:4] + ["Azad Kashmir", "Gilgit-Baltistan"])
        txt = self.join([self.n.name(v), pick(r, PROV_SURFACE[prov])])
        return txt, self.label(city=v, province=prov)

    def t_village_in_town(self):
        r = self.r
        p = self.place(0.3)
        if not p["district"]:
            return self.t_town_only()
        vs, vc = self.village()
        vw = pick(r, VIL_WORD + ["", "", ""])
        parts = [f"{vw} {vs}".strip()]
        lab = {"city": vc, "district": p["district"], "province": p["province"]}
        with_district = r.random() < 0.5
        if r.random() < 0.35:
            ps, pc = self.po(p["name"])
            parts.append(ps)
            lab["landmark"] = pc
        if with_district:
            parts.append(f"{pick(r, DIST_WORD)} {self.dist_s(p['district'])}")
        else:
            # "<village> <town>" with an explicit village word or chak: the village is the settlement.
            # "<locality> <town>" with no village word: the locality is an area inside the town.
            parts.append(self.n.name(p["name"], p["aliases"], p_typo=0.2, p_phon=0.2))
            if not vw and not vc.startswith("Chak") and "landmark" not in lab:
                lab["area"], lab["city"] = vc, p["name"]
        parts.append(self.prov_tail(p["province"], 0.2))
        return self.join(parts), self.label(**lab)

    def t_unknown_bare(self):
        """An unknown place name alone: copy it, do not guess a district or province."""
        v = self.r.choice(VILLAGE_POOL)
        return self.n.name(v, p_typo=0.1), self.label(city=v)

    def t_landmark_only(self):
        r = self.r
        if r.random() < 0.5:
            v = r.choice(VILLAGE_POOL)
            ps, pc = self.po(v)
            return ps, self.label(city=v, landmark=pc)
        ls, lc = self.landmark()
        if r.random() < 0.5:
            lc = lc.split(" ", 1)[1]  # bare landmark: "Fateh Chowk"
            ls = lc
        return self.n.name(ls, p_typo=0.05), self.label(landmark=lc)

    def t_foreign(self):
        r = self.r
        city, area = pick(r, FOREIGN)
        parts = []
        lab = {"city": city}
        if area and r.random() < 0.6:
            parts.append(area)
            lab["area"] = area
        parts.append(city)
        if r.random() < 0.3:
            parts.append(pick(r, ["UAE", "UK", "Canada", "USA", "KSA", "Saudi Arabia", "Qatar"]))
        return self.join(parts), self.label(**lab)

    def t_sabbi5(self, row):
        """Urdu/Roman template rows from the HF dataset; labels parsed from the Roman version."""
        return row

    TEMPLATES = [("t_town_only", 17), ("t_town_district", 20), ("t_tehsil", 16), ("t_urban", 26),
                 ("t_village_in_town", 9), ("t_district_only", 3), ("t_unknown_town", 2), ("t_unknown_bare", 2.5),
                 ("t_landmark_only", 2), ("t_province_only", 1), ("t_foreign", 1.5)]

    def sample(self):
        name = pick(self.r, [t for t, _ in self.TEMPLATES], [w for _, w in self.TEMPLATES])
        txt, lab = getattr(self, name)()
        txt = " ".join(txt.split())
        if not any("؀" <= c <= "ۿ" for c in txt):
            txt = self.n.case(txt)
        return txt, lab, name


# ----------------------------------------------------------------------------- sabbi5 rows
TYPE_MAP = {"ghar": "House", "makan": "House", "apartment": "Apartment", "flat": "Flat", "plot": "Plot",
            "dukan": "Shop"}
STREET_MAP = {"gali": "Street", "street": "Street", "lane": "Lane", "sarak": "Road", "road": "Road",
              "avenue": "Avenue"}
S5_CITY = {"multan": "Multan", "islamabad": "Islamabad", "lahore": "Lahore", "rawalpindi": "Rawalpindi",
           "karachi": "Karachi", "peshawar": "Peshawar", "quetta": "Quetta", "faisalabad": "Faisalabad"}


def sabbi5_examples(n, seed):
    import csv
    r = random.Random(seed)
    rows = list(csv.reader(open(RAW / "sabbi5.csv", encoding="utf-8")))[1:]
    r.shuffle(rows)
    out = []
    pat = re.compile(r"^(?:(ghar|makan|apartment|flat|plot|dukan) number (\d+) )?"
                     r"(?:(gali|street|lane|sarak|road|avenue) number (\d+) )?"
                     r"(?:(block|sector|phase) ([a-z]) )?(.+?)"
                     r"(?: (school|hospital|masjid|park|main bazar|bazar|market|chowk) ke (qareeb|samnay|paas))? (\w+)$")
    for row in rows:
        if len(row) != 2:
            continue
        ur, ro = row
        if len(out) >= n:
            break
        m = pat.match(ro)
        if not m or m.group(10) not in S5_CITY:
            continue
        typ, hn, st, sn, bk, bv, area, lm, rel, city = m.groups()
        if bk:  # block letters in the Urdu column often disagree with the Roman column; skip those rows
            continue
        lab = {f: None for f in FIELDS}
        c = S5_CITY[city]
        p = places[nkey(c)]
        lab.update(city=c, district=p["district"], province=p["province"])
        if typ:
            lab["house"] = f"{TYPE_MAP[typ]} {hn}"
        if st:
            lab["street"] = f"{STREET_MAP[st]} {sn}"
        if " ke " in area or area.endswith(" ke"):
            continue
        area_t = area.title().replace(" E ", "-e-")
        if c == "Islamabad" and re.match(r"^[a-i]-\d+$", area):
            area_t = "Sector " + area.upper()
        if re.search(r"\b(road|bazar)\b", area):
            lab["street"] = lab["street"] or area_t.replace("Bazar", "Bazar")
            if lab["street"] != area_t:
                lab["area"] = None
        else:
            lab["area"] = area_t.replace("Dha", "DHA").replace("Site", "SITE")
        if c == "Karachi":
            lab["district"] = None
            for d, lst in KARACHI_EXTRA.items():
                if any(nkey(area_t) == nkey(x) for x in lst):
                    lab["district"] = d
        if lm:
            word = {"school": "School", "hospital": "Hospital", "masjid": "Masjid", "park": "Park",
                    "main bazar": "Main Bazar", "bazar": "Bazar", "market": "Market", "chowk": "Chowk"}[lm]
            lab["landmark"] = {"qareeb": "Near ", "paas": "Near ", "samnay": "Opposite "}[rel] + word
        if re.search(r"\b(road|bazar)\b", area) and lab["street"] and lab["street"].lower() != area:
            continue
        txt = ur if r.random() < 0.55 else ro
        out.append((txt, lab, "sabbi5"))
    return out


def to_chat(text, lab):
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": text},
                         {"role": "assistant", "content": json.dumps(lab, ensure_ascii=False)}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=16000)
    ap.add_argument("--n-valid", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=600)
    ap.add_argument("--sabbi5-frac", type=float, default=0.06)
    args = ap.parse_args()

    def norm(s):
        return re.sub(r"[^a-z0-9؀-ۿ]", "", s.lower())

    forbidden = set()
    for f in ("test_real.jsonl", "dev_real.jsonl"):
        for line in (ROOT / "data" / f).read_text(encoding="utf-8").splitlines():
            forbidden.add(norm(json.loads(line)["text"]))

    def build(n, seed, exclude):
        g = Gen(seed)
        n_s5 = int(n * args.sabbi5_frac)
        items = sabbi5_examples(n_s5, seed)
        seen = set()
        while len(items) < n:
            items.append(g.sample())
        out = []
        for txt, lab, src in items:
            k = norm(txt)
            if k in forbidden or k in exclude or k in seen:
                continue
            seen.add(k)
            out.append((txt, lab, src))
        return out, seen

    # Export the place list used for training so the app/post-check uses the same knowledge
    (ROOT / "data/places.json").write_text(json.dumps({
        "places": [{k: p[k] for k in ("name", "district", "province", "aliases")} for p in PLACES],
        "district_province": DISTRICT_PROV}, ensure_ascii=False), encoding="utf-8")
    train, seen_train = build(args.n_train, 1, set())
    valid, seen_valid = build(args.n_valid, 2, seen_train)
    test, _ = build(args.n_test, 3, seen_train | seen_valid)
    for name, rows in (("train", train), ("valid", valid), ("test_synth", test)):
        with open(ROOT / f"data/{name}.jsonl", "w", encoding="utf-8") as fh:
            for txt, lab, _ in rows:
                fh.write(json.dumps(to_chat(txt, lab), ensure_ascii=False) + "\n")
        with open(ROOT / f"data/{name}_gold.jsonl", "w", encoding="utf-8") as fh:
            for i, (txt, lab, src) in enumerate(rows):
                fh.write(json.dumps({"id": f"{name}-{i}", "text": txt, "gold": lab, "template": src},
                                    ensure_ascii=False) + "\n")
        print(name, len(rows))
    print("places", len(PLACES), "major", len(MAJOR), "villages", len(VILLAGE_POOL), "urdu names", len(URDU),
          "areas cities", len(AREAS))


if __name__ == "__main__":
    main()
