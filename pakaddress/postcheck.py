"""Optional gazetteer check applied after the model (standard library only).

The model does the reading (typos, Roman Urdu, order, fields). This step only uses the public place list:
1. snap a misspelled known city to its standard spelling (close string match),
2. if the model's district contradicts the city's known district and the text does not mention the
   model's district, use the known district,
3. set province from the district.
"""
import difflib
import json
import re
from pathlib import Path


def key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


class PostCheck:
    def __init__(self, data_dir):
        d = json.loads((Path(data_dir) / "places.json").read_text(encoding="utf-8"))
        self.dprov = d["district_province"]
        self.dkeys = {key(k): k for k in self.dprov}
        self.by_key = {}
        for p in d["places"]:
            for a in [p["name"]] + p["aliases"]:
                self.by_key.setdefault(key(a), p)
        self.keys = list(self.by_key)

    def place(self, name):
        k = key(name)
        if not k:
            return None
        if k in self.by_key:
            return self.by_key[k]
        if len(k) < 5:
            return None
        m = difflib.get_close_matches(k, self.keys, n=2, cutoff=0.86)
        if m and (len(m) == 1 or self.by_key[m[0]] is self.by_key[m[1]] or
                  difflib.SequenceMatcher(None, k, m[0]).ratio() - difflib.SequenceMatcher(None, k, m[1]).ratio() > 0.04):
            return self.by_key[m[0]]
        return None

    def __call__(self, text, obj):
        if not isinstance(obj, dict):
            return obj
        out = dict(obj)
        tkey = key(text)
        city = out.get("city")
        p = self.place(city) if city else None
        if p:
            out["city"] = p["name"]
            dist = out.get("district")
            if p["district"] and dist != p["district"]:
                stated = dist and key(dist) and key(dist) in tkey
                if not stated:
                    out["district"] = p["district"]
        dist = out.get("district")
        if dist:
            dk = self.dkeys.get(key(dist))
            if dk:
                out["district"] = dk
                out["province"] = self.dprov[dk]
        return out
