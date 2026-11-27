"""Build a Pakistan gazetteer (province > district > tehsil > town/area).

Sources (all public):
  - Wikipedia "List of tehsils of <province>" tables (2023 census, CC BY-SA)
  - GeoNames PK dump (CC BY 4.0): populated places with population > 0
  - pk-address-parser areas.json (MIT, itself from GeoNames): city sub-areas
Output: data/gazetteer.json
"""
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

PROVINCES = {
    "Punjab": "List_of_tehsils_of_Punjab,_Pakistan",
    "Sindh": "List_of_tehsils_of_Sindh",
    "Khyber Pakhtunkhwa": "List_of_tehsils_of_Khyber_Pakhtunkhwa",
    "Balochistan": "List_of_tehsils_of_Balochistan",
    "Azad Kashmir": "List_of_tehsils_of_Azad_Kashmir",
    "Gilgit-Baltistan": "List_of_tehsils_of_Gilgit-Baltistan",
}
GEONAMES_ADMIN1 = {
    "04": "Punjab", "05": "Sindh", "03": "Khyber Pakhtunkhwa", "02": "Balochistan",
    "06": "Azad Kashmir", "07": "Gilgit-Baltistan", "08": "Islamabad Capital Territory",
}

# GeoNames / Wikipedia spellings -> common Pakistani spelling used in our labels.
DISTRICT_FIX = {
    "Shekhupura": "Sheikhupura", "Rahimyar Khan": "Rahim Yar Khan", "Thar Parkar": "Tharparkar",
    "Nawabshah": "Shaheed Benazirabad", "Multan": "Multan", "Dera Ghazi Khan": "Dera Ghazi Khan",
    "Kachhi": "Kachhi", "Malakand Protected Area": "Malakand", "Hunza-Nagar": "Hunza",
    "District of West Karachi": "Karachi West", "Karachi Central": "Karachi Central",
    "Karachi East": "Karachi East", "Karachi South": "Karachi South", "Korangi": "Korangi",
    "Malir": "Malir", "Keamari": "Keamari", "Qamber Shahdadkot": "Qambar Shahdadkot",
    "Naushahro Firoz": "Naushahro Feroze", "Jafarabad": "Jaffarabad", "Diamir": "Diamer",
    "Tor Ghar": "Torghar", "Bhimbar": "Bhimber", "Hatian": "Hattian Bala", "Haveli": "Haveli",
    "Upper Dir": "Upper Dir", "Lower Dir": "Lower Dir", "Ghizer (2019–)": "Ghizer",
    "Astor": "Astore", "Batagram": "Battagram", "Qilla Abdullah": "Qila Abdullah",
    "Sudhnoti": "Sudhanoti", "Tando Mohammad Khan": "Tando Muhammad Khan", "of West Karachi": "Karachi West",
    "Tonsa": "Taunsa", "Kambar Shahdadkot": "Qambar Shahdadkot", "Chagai": "Chagai", "Kurram": "Kurram",
}
DROP_DISTRICTS = {"Dera Ismail Khan Tribal Area", "Tank Frontier Region", "Bannu Tribal Area",
                  "Lakki Marwat Tribal Area", "Peshawar Frontier Region",
                  "Tribal Area Adjoining Kohat District"}


def ascii_fold(s):
    s = s.replace("’", "'").replace("‘", "'")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def clean_wiki(cell):
    cell = re.sub(r"<ref[^>]*/>", "", cell)
    cell = re.sub(r"<ref.*?</ref>", "", cell, flags=re.S)
    cell = re.sub(r"\{\{[^{}]*\}\}", "", cell)
    cell = re.sub(r"\[\[([^\]|]*)\|([^\]]*)\]\]", r"\2", cell)
    cell = re.sub(r"\[\[([^\]]*)\]\]", r"\1", cell)
    cell = re.sub(r"<[^>]+>", " ", cell)
    cell = re.sub(r"\(.*?\)", "", cell)
    cell = cell.replace("'''", "").replace("''", "")
    return " ".join(cell.split()).strip()


def strip_unit(name):
    name = re.sub(r"\b(Tehsil|Taluka|Taluqa|Subdivision|Sub-division|District|Agency)\b", "", name, flags=re.I)
    return " ".join(name.replace(",", " ").split()).strip()


def parse_tables(wikitext):
    """Yield rows (list of cleaned cells) for every wikitable with Tehsil + District columns."""
    out = []
    for tbl in re.findall(r"\{\|.*?\n\|\}", wikitext, flags=re.S):
        parts = re.split(r"\n\|-[^\n]*", tbl)
        header = []
        for line in parts[0].split("\n"):
            line = line.strip()
            if line.startswith("!"):
                for h in line[1:].split("!!"):
                    header.append(clean_wiki(h.split("|")[-1] if "=" in h.split("|")[0] else h))
        lower = [h.lower() for h in header]
        try:
            ti = next(i for i, h in enumerate(lower) if h.startswith("tehsil"))
            di = next(i for i, h in enumerate(lower) if h.startswith("district"))
        except StopIteration:
            continue
        pending = {}
        for body in parts[1:]:
            cells = []
            for line in body.split("\n"):
                line = line.strip()
                if not line.startswith("|") or line.startswith("|}") or line.startswith("|+"):
                    continue
                for c in line[1:].split("||"):
                    cells.append(c)
            row, col, used = {}, 0, set()
            for c in cells:
                while col in pending and col not in row:
                    row[col] = pending[col][0]
                    used.add(col)
                    col += 1
                span = 1
                m = re.match(r'\s*(?:[a-z]+="[^"]*"\s*)*rowspan="?(\d+)"?[^|]*\|(.*)$', c, flags=re.S)
                if m:
                    span, c = int(m.group(1)), m.group(2)
                elif re.match(r'\s*(?:style|class|align)="[^"]*"\s*\|', c):
                    c = c.split("|", 1)[1]
                val = clean_wiki(c)
                row[col] = val
                if span > 1:
                    pending[col] = [val, span - 1]
                col += 1
            while col in pending and col not in row:
                row[col] = pending[col][0]
                used.add(col)
                col += 1
            for k in used:
                pending[k][1] -= 1
                if pending[k][1] <= 0:
                    del pending[k]
            if ti in row and di in row and row[ti]:
                out.append((row[ti], row[di]))
    return out


def main():
    districts = {}  # name -> province
    tehsils = []
    for prov, page in PROVINCES.items():
        wt = json.loads((RAW / f"wiki_{page}.json").read_text(encoding="utf-8"))["parse"]["wikitext"]
        rows = parse_tables(wt)
        for t, d in rows:
            t, d = strip_unit(ascii_fold(t)), strip_unit(ascii_fold(d))
            d = DISTRICT_FIX.get(d, d)
            if not t or not d:
                continue
            districts.setdefault(d, prov)
            tehsils.append({"name": t, "district": d, "province": prov})
        print(prov, len(rows), "tehsil rows")
    districts["Islamabad"] = "Islamabad Capital Territory"

    # GeoNames ADM2 code -> name
    rows = [l.rstrip("\n").split("\t") for l in open(RAW / "PK.txt", encoding="utf-8")]
    adm2 = {}
    for r in rows:
        if r[7] == "ADM2":
            nm = strip_unit(ascii_fold(r[2]))
            adm2[(r[10], r[11])] = DISTRICT_FIX.get(nm, nm)
    best = {}
    for r in rows:
        if r[6] != "P" or r[7] not in ("PPL", "PPLA", "PPLA2", "PPLA3", "PPLC", "PPLL", "PPLF"):
            continue
        pop = int(r[14] or 0)
        if pop <= 0:
            continue
        prov = GEONAMES_ADMIN1.get(r[10])
        dist = adm2.get((r[10], r[11]))
        if not prov or not dist or dist in DROP_DISTRICTS:
            continue
        name = ascii_fold(r[2]).strip()
        key = name.lower()
        if key not in best or pop > best[key]["pop"]:
            best[key] = {"name": name, "district": dist, "province": prov, "pop": pop,
                         "lat": float(r[4]), "lng": float(r[5])}
    towns = sorted(best.values(), key=lambda x: -x["pop"])
    for t in towns:
        if t["district"] not in districts:
            districts[t["district"]] = t["province"]

    # Sub-areas of cities (pk-address-parser, from GeoNames)
    areas = json.loads((RAW / "pkparser_areas.json").read_text(encoding="utf-8"))["areas"]
    area_rows = [{"name": ascii_fold(a["name"]).strip(), "city": a["city"], "province": a["province"]}
                 for a in areas if a["name"].isascii() or ascii_fold(a["name"]).strip()]

    gaz = {
        "provinces": sorted(set(districts.values())),
        "districts": [{"name": k, "province": v} for k, v in sorted(districts.items())],
        "tehsils": tehsils,
        "towns": towns,
        "areas": area_rows,
    }
    (ROOT / "data" / "gazetteer.json").write_text(json.dumps(gaz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("districts", len(districts), "tehsils", len(tehsils), "towns", len(towns), "areas", len(area_rows))


if __name__ == "__main__":
    main()
