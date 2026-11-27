"""Select real address strings from the Gufhtugu orders dataset for hand labeling.

Deterministic: unique strings (after normalization), drop encoding-garbage ('???'),
stratify by length, seed 2026. Writes data/real_candidates.tsv (id, split, text).
"""
import csv
import glob
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
seen, uniq = set(), []
for f in sorted(glob.glob(str(ROOT / "data/raw/gp/*.csv"))):
    rows = list(csv.reader(open(f, encoding="utf-8-sig", errors="replace")))
    ci = [i for i, h in enumerate(rows[0]) if h.startswith("City")][0]
    for r in rows[1:]:
        if len(r) <= ci:
            continue
        s = " ".join(r[ci].split())
        if not s or "?" in s or "�" in s:
            continue
        key = re.sub(r"[^a-z0-9؀-ۿ]", "", s.lower())
        if len(key) < 3 or key in seen:
            continue
        seen.add(key)
        uniq.append(s)

long_ = [s for s in uniq if len(s.split()) >= 3]
short = [s for s in uniq if len(s.split()) < 3]
rng = random.Random(2026)
rng.shuffle(long_)
rng.shuffle(short)
# 75% multi-part strings, 25% short ones (single towns, often misspelled) to mirror real traffic.
test = long_[:240] + short[:80]
dev = long_[240:330] + short[80:110]
rng.shuffle(test)
rng.shuffle(dev)
with open(ROOT / "data/real_candidates.tsv", "w", encoding="utf-8", newline="") as fh:
    for i, s in enumerate(test):
        fh.write(f"T{i:03d}\ttest\t{s}\n")
    for i, s in enumerate(dev):
        fh.write(f"D{i:03d}\tdev\t{s}\n")
print("unique", len(uniq), "long", len(long_), "short", len(short), "test", len(test), "dev", len(dev))
