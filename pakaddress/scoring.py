"""Frozen scoring for PakAddress (see SCHEMA.md). Standard library only."""
import json
import re
from pathlib import Path

FIELDS = ["house", "street", "area", "city", "tehsil", "district", "province", "landmark"]
ADMIN = ["city", "tehsil", "district", "province"]
FREE = ["area", "landmark"]

PROVINCE_ALIASES = {
    "punjab": "Punjab", "pb": "Punjab", "panjab": "Punjab",
    "sindh": "Sindh", "sind": "Sindh",
    "khyberpakhtunkhwa": "Khyber Pakhtunkhwa", "kpk": "Khyber Pakhtunkhwa", "kp": "Khyber Pakhtunkhwa",
    "nwfp": "Khyber Pakhtunkhwa", "khyberpakhtoonkhwa": "Khyber Pakhtunkhwa", "pakhtunkhwa": "Khyber Pakhtunkhwa",
    "balochistan": "Balochistan", "baluchistan": "Balochistan", "blochistan": "Balochistan",
    "islamabadcapitalterritory": "Islamabad Capital Territory", "ict": "Islamabad Capital Territory",
    "islamabad": "Islamabad Capital Territory", "federalcapital": "Islamabad Capital Territory",
    "gilgitbaltistan": "Gilgit-Baltistan", "gb": "Gilgit-Baltistan", "gilgitbaltistanprovince": "Gilgit-Baltistan",
    "azadkashmir": "Azad Kashmir", "ajk": "Azad Kashmir", "azadjammuandkashmir": "Azad Kashmir",
    "azadjammukashmir": "Azad Kashmir", "ak": "Azad Kashmir",
}
PROV_CODE = {"PB": "Punjab", "SD": "Sindh", "KP": "Khyber Pakhtunkhwa", "BL": "Balochistan",
             "ICT": "Islamabad Capital Territory", "GB": "Gilgit-Baltistan", "AJK": "Azad Kashmir"}

STOP = {"no", "number", "num", "nmbr"}


def norm(v):
    if v is None:
        return ""
    s = str(v).lower().replace("#", " ")
    toks = re.findall(r"[a-z0-9]+|[؀-ۿ]+", s)
    return "".join(t for t in toks if t not in STOP)


def tokens(v):
    if v is None:
        return []
    return [t for t in re.findall(r"[a-z0-9]+|[؀-ۿ]+", str(v).lower()) if t not in STOP]


class Aliases:
    """Maps place-name spellings to one canonical form, identically for gold and predictions."""

    def __init__(self, data_dir):
        self.city, self.district = {}, {}
        data_dir = Path(data_dir)
        for line in (data_dir / "manual_towns.tsv").read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            name, dist, prov, al = (line.split("|") + ["", "", "", ""])[:4]
            for a in [name] + [x for x in al.split(",") if x.strip()]:
                self.city.setdefault(norm(a), name)
        gaz = data_dir / "gazetteer.json"
        if gaz.exists():
            g = json.loads(gaz.read_text(encoding="utf-8"))
            for d in g["districts"]:
                self.district.setdefault(norm(d["name"]), d["name"])
        extra = {"dikhan": "Dera Ismail Khan", "dgkhan": "Dera Ghazi Khan", "ryk": "Rahim Yar Khan",
                 "mbdin": "Mandi Bahauddin", "nawabshah": "Shaheed Benazirabad", "benazirabad": "Shaheed Benazirabad",
                 "tts": "Toba Tek Singh", "rahimyarkhan": "Rahim Yar Khan", "mandibahaudin": "Mandi Bahauddin",
                 "jafarabad": "Jaffarabad", "jacobabad": "Jacobabad", "kambarshahdadkot": "Qambar Shahdadkot",
                 "qambershahdadkot": "Qambar Shahdadkot", "naushahrofiroz": "Naushahro Feroze",
                 "karachiwest": "Karachi West", "westkarachi": "Karachi West", "karachieast": "Karachi East",
                 "eastkarachi": "Karachi East", "karachisouth": "Karachi South", "southkarachi": "Karachi South",
                 "karachicentral": "Karachi Central", "centralkarachi": "Karachi Central", "kemari": "Keamari",
                 "kiamari": "Keamari", "batagram": "Battagram", "tonsa": "Taunsa", "bhimbar": "Bhimber",
                 "sudhnoti": "Sudhanoti", "tandomohammadkhan": "Tando Muhammad Khan", "diamir": "Diamer",
                 "qillaabdullah": "Qila Abdullah", "killaabdullah": "Qila Abdullah",
                 "qillasaifullah": "Qila Saifullah", "killasaifullah": "Qila Saifullah"}
        for k, v in extra.items():
            self.district[k] = v

    def canon(self, field, value):
        if value is None:
            return ""
        n = norm(value)
        if field == "province":
            return norm(PROVINCE_ALIASES.get(n, value))
        if field == "district":
            n = re.sub(r"(district|distt|dist|zila|zilla)$", "", n) or n
            return norm(self.district.get(n, self.city.get(n, value) if n in self.city else value))
        if field in ("city", "tehsil"):
            return norm(self.city.get(n, value))
        return n


def parse_reply(text):
    """Return (dict or None). Accepts a bare JSON object or one inside a code fence / extra text."""
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, flags=re.S)
    if m:
        t = m.group(1)
    else:
        i, j = t.find("{"), t.rfind("}")
        if i == -1 or j == -1:
            return None
        t = t[i:j + 1]
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def field_match(field, gold, pred, aliases):
    golds = [None] if gold is None else [g.strip() or None for g in str(gold).split("|")]
    has_p = pred not in (None, "", "null")
    p = aliases.canon(field, pred) if has_p else ""
    p_sorted = sorted(tokens(pred)) if has_p else []
    for g in golds:
        gv = aliases.canon(field, g) if g else ""
        if gv == p:
            return True
        # Free-text fields: word order does not matter ("Block C Multi Gardens" == "Multi Gardens Block C").
        if field not in ADMIN and g and has_p and sorted(tokens(g)) == p_sorted:
            return True
    return False


def token_f1(gold, pred):
    g = tokens(gold.split("|")[0]) if gold else []
    p = tokens(pred) if pred not in (None, "", "null") else []
    if not g and not p:
        return None
    if not g or not p:
        return 0.0
    common = 0
    pc = list(p)
    for t in g:
        if t in pc:
            pc.remove(t)
            common += 1
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def score(golds, replies, aliases):
    """golds: list of dicts with FIELDS; replies: list of raw model strings. Returns (summary, per_item)."""
    n = len(golds)
    per = []
    agg = {f: 0 for f in FIELDS}
    valid = admin = allx = 0
    f1s = {f: [] for f in FREE}
    for gold, rep in zip(golds, replies):
        obj = parse_reply(rep) if isinstance(rep, str) else rep
        ok = obj is not None
        valid += ok
        obj = obj or {}
        res = {}
        for f in FIELDS:
            pv = obj.get(f)
            if isinstance(pv, (list, dict)):
                pv = json.dumps(pv, ensure_ascii=False)
            res[f] = field_match(f, gold.get(f), pv, aliases) if ok else False
            agg[f] += res[f]
        for f in FREE:
            v = token_f1(gold.get(f), obj.get(f) if ok and isinstance(obj.get(f), str) else None)
            if v is not None:
                f1s[f].append(v)
        a = all(res[f] for f in ADMIN)
        e = all(res.values())
        admin += a
        allx += e
        per.append({"valid_json": ok, "admin_exact": a, "all_exact": e, **{f"ok_{k}": v for k, v in res.items()}})
    summary = {
        "n": n,
        "valid_json": valid / n,
        "admin_exact": admin / n,
        "all_exact": allx / n,
        **{f"{f}_acc": agg[f] / n for f in FIELDS},
        **{f"{f}_f1": (sum(v) / len(v) if v else 0.0) for f, v in f1s.items()},
    }
    return summary, per
