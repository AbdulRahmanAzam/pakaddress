"""Join real candidates with hand labels -> data/test_real.jsonl, data/dev_real.jsonl."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pakaddress.scoring import FIELDS, PROV_CODE, Aliases, score  # noqa: E402

cands = {}
for line in (ROOT / "data/real_candidates.tsv").read_text(encoding="utf-8").splitlines():
    i, split, text = line.split("\t", 2)
    cands[i] = (split, text)


def conv(field, v):
    alts = []
    for a in v.split("|"):
        a = a.strip()
        if a in ("-", ""):
            alts.append("")
        elif field == "province":
            alts.append(PROV_CODE[a])
        else:
            alts.append(a)
    if alts == [""]:
        return None
    return "|".join(alts)


out = {"test": [], "dev": []}
dropped = 0
for line in (ROOT / "data/real_labels.tsv").read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    parts = line.split("\t")
    if parts[1] == "DROP":
        dropped += 1
        continue
    assert len(parts) == 9, (len(parts), line)
    split, text = cands[parts[0]]
    gold = {f: conv(f, v) for f, v in zip(FIELDS, parts[1:])}
    out[split].append({"id": parts[0], "text": text, "gold": gold})

missing = set(cands) - {r["id"] for s in out.values() for r in s}
print("dropped", dropped, "unlabeled", sorted(missing)[:10], len(missing))
aliases = Aliases(ROOT / "data")
for split, rows in out.items():
    (ROOT / f"data/{split}_real.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    # Self-check: first alternative of every gold must score 100%.
    preds = [json.dumps({f: (r["gold"][f].split("|")[0] or None) if r["gold"][f] else None for f in FIELDS})
             for r in rows]
    s, per = score([r["gold"] for r in rows], preds, aliases)
    bad = [rows[k]["id"] for k, p in enumerate(per) if not p["all_exact"]]
    print(split, len(rows), "self-check all_exact", round(s["all_exact"], 4), bad[:10])
