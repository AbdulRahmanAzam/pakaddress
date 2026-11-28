"""Build and execute notebooks/pakaddress_results.ipynb.

The notebook re-scores the raw model outputs saved by the Kaggle run (results/kaggle_v3b_outputs.jsonl)
and the laptop run (results/laptop_v3_test_real.json) with the frozen scorer, so anyone can check
every number in the README without a GPU.

  python scripts/build_results_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# PakAddress: scores re-computed from raw outputs\n\n"
       "This notebook does not run any model. It loads the raw text every system produced (saved by the "
       "Kaggle training notebook `pakaddress_kaggle.ipynb` and by `scripts/eval_local.py` on a laptop), "
       "joins it with the hand-labeled gold answers, and scores it with the frozen scorer "
       "`pakaddress/scoring.py` (rubric in `SCHEMA.md`, fixed before training).\n\n"
       "**admin_exact** = city, tehsil, district and province all correct."),
    code("import json, hashlib, sys\nfrom pathlib import Path\nimport pandas as pd\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "sys.path.insert(0, str(ROOT))\n"
         "from pakaddress.scoring import score, Aliases, parse_reply\n"
         "aliases = Aliases(ROOT / 'data')\n"
         "def load(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]"),
    md("## 1. The evaluation data is the same file the Kaggle run used\n\n"
       "SHA-256 of each data file here must equal the hash the Kaggle run recorded in `run.json`."),
    code("run = json.load(open(ROOT / 'results/kaggle_v3b_3ep_run.json', encoding='utf-8'))\n"
         "rows = []\n"
         "for name, h in run['data_sha256'].items():\n"
         "    local = hashlib.sha256((ROOT / 'data' / name).read_bytes()).hexdigest()\n"
         "    rows.append((name, h[:16], local[:16], h == local))\n"
         "df = pd.DataFrame(rows, columns=['file', 'kaggle sha256', 'local sha256', 'same'])\n"
         "assert df['same'].all()\ndf"),
    md("## 2. No test or dev address appears in training"),
    code("import re\n"
         "norm = lambda s: re.sub(r'[^a-z0-9\\u0600-\\u06ff]', '', s.lower())\n"
         "train = {norm(r['messages'][1]['content']) for r in load(ROOT / 'data/train.jsonl')}\n"
         "for split in ['test_real', 'dev_real']:\n"
         "    texts = [norm(r['text']) for r in load(ROOT / f'data/{split}.jsonl')]\n"
         "    print(split, len(texts), 'items, overlap with train:', sum(t in train for t in texts))\n"
         "    assert not any(t in train for t in texts)"),
    md("## 3. Re-score every system from its raw outputs (Kaggle run, 3 epochs)"),
    code("gold = {}\n"
         "for split in ['test_real', 'dev_real']:\n"
         "    for r in load(ROOT / f'data/{split}.jsonl'): gold[(split, r['id'])] = r['gold']\n"
         "for r in load(ROOT / 'data/test_synth_gold.jsonl'): gold[('test_synth', r['id'])] = r['gold']\n"
         "outs = load(ROOT / 'results/kaggle_v3b_outputs.jsonl')\n"
         "groups = {}\n"
         "for o in outs: groups.setdefault((o['system'], o['set']), []).append(o)\n"
         "table = []\n"
         "for (system, split), items in groups.items():\n"
         "    assert all(o['gold'] == gold[(split, o['id'])] for o in items)  # outputs carry the same gold\n"
         "    s, _ = score([o['gold'] for o in items], [o['output'] for o in items], aliases)\n"
         "    table.append({'set': split, 'system': system, 'n': s['n'], **{k: round(100 * s[k], 1) for k in\n"
         "                  ['admin_exact', 'city_acc', 'tehsil_acc', 'district_acc', 'province_acc', 'all_exact', 'valid_json']}})\n"
         "res = pd.DataFrame(table).sort_values(['set', 'admin_exact']).reset_index(drop=True)\n"
         "pd.set_option('display.width', 200)\nres"),
    md("These numbers must equal the ones the Kaggle notebook printed and stored in `run.json`:"),
    code("for r in table:\n"
         "    k = f\"{r['system']} | {r['set']}\"\n"
         "    assert abs(100 * run['results'][k]['admin_exact'] - r['admin_exact']) < 0.06, k\n"
         "print('all', len(table), 'rows match run.json')"),
    md("## 4. Laptop run (GGUF Q4_K_M, CPU only)"),
    code("lap = json.load(open(ROOT / 'results/laptop_v3_test_real.json', encoding='utf-8'))\n"
         "g = [gold[('test_real', o['id'])] for o in lap['outputs']]\n"
         "s, _ = score(g, [o['output'] for o in lap['outputs']], aliases)\n"
         "print(lap['label'])\n"
         "print('n', s['n'], '| admin_exact', round(100 * s['admin_exact'], 1), '| all_exact', round(100 * s['all_exact'], 1),\n"
         "      '| valid_json', round(100 * s['valid_json'], 1))\n"
         "print('latency s', {k: round(v, 2) for k, v in lap['latency_s'].items()}, '| tokens/s', round(lap['gen_tokens_per_s'], 1))"),
    md("## 5. How the final model was chosen (dev_real only)\n\n"
       "Two runs on identical data: 2 epochs (A) and 3 epochs (B). Rule fixed in advance: pick the higher "
       "dev_real model-only admin_exact."),
    code("a = json.load(open(ROOT / 'results/kaggle_v3a_2ep_run.json', encoding='utf-8'))['results']\n"
         "b = run['results']\nk = 'PakAddress 1.7B (LoRA) | dev_real'\n"
         "print('A (2 epochs) dev_real admin_exact', round(100 * a[k]['admin_exact'], 1))\n"
         "print('B (3 epochs) dev_real admin_exact', round(100 * b[k]['admin_exact'], 1), '<- chosen')"),
    md("## 6. Base vs fine-tuned on real held-out addresses (first 15 the base model gets wrong)"),
    code("base = {o['id']: o for o in groups[('Qwen3-1.7B base', 'test_real')]}\n"
         "tuned = {o['id']: o for o in groups[('PakAddress 1.7B (LoRA)', 'test_real')]}\n"
         "show = []\n"
         "A = ['city', 'tehsil', 'district', 'province']\n"
         "def admin(t):\n"
         "    p = parse_reply(t)\n"
         "    return {f: p.get(f) for f in A} if isinstance(p, dict) else 'not JSON'\n"
         "for i in tuned:\n"
         "    sb, _ = score([base[i]['gold']], [base[i]['output']], aliases)\n"
         "    if sb['admin_exact'] == 0:\n"
         "        st, _ = score([tuned[i]['gold']], [tuned[i]['output']], aliases)\n"
         "        show.append({'input': tuned[i]['text'], 'base': admin(base[i]['output']),\n"
         "                     'fine-tuned': admin(tuned[i]['output']), 'tuned correct': bool(st['admin_exact'])})\n"
         "pd.set_option('display.max_colwidth', 120)\npd.DataFrame(show[:15])"),
    md("## 7. Where the fine-tuned model still fails (test_real)"),
    code("fails = []\n"
         "for i in tuned:\n"
         "    st, _ = score([tuned[i]['gold']], [tuned[i]['output']], aliases)\n"
         "    if st['admin_exact'] == 0:\n"
         "        fails.append({'input': tuned[i]['text'], 'gold': {f: tuned[i]['gold'][f] for f in A},\n"
         "                      'model': admin(tuned[i]['output'])})\n"
         "print(len(fails), 'of', len(tuned), 'wrong on admin fields')\npd.DataFrame(fails[:15])"),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                 "language": "python"}})
out = ROOT / "notebooks" / "pakaddress_results.ipynb"
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, out)
print("wrote", out)
