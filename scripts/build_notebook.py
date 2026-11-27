"""Write notebooks/pakaddress_kaggle.ipynb from the cell list below (keeps the notebook diff-able)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(r"""
# PakAddress: a 1.7B Qwen that reads messy Pakistani addresses

**Qwen Local Hackathon 2026.** This notebook is the complete, honest record of the model: data checks, the untouched base models, training, and every score. Nothing is hidden. Every number in the README comes from a cell output below.

**Task.** Pakistani customers type delivery addresses like `zila toba tak sing tahseel gojjra` or `Teh.. Bhalwal. Distic.. Sargodha.`. Couriers return parcels when the city, district or province is wrong. PakAddress turns any such string (English, Roman Urdu or Urdu script) into strict JSON: `house, street, area, city, tehsil, district, province, landmark`.

**How we judge it.** The rubric was frozen before training (`SCHEMA.md`). The main proof is **`test_real`: 317 real address strings typed by real Pakistani customers** (public Gufhtugu Publications orders dataset on Kaggle), hand-labeled, never used for training or tuning. A second real set (`dev_real`, 119) is used only to choose settings. `test_synth` (530) is generator output with no string overlap with training.

**Systems compared, same prompt, greedy decoding:**
1. Qwen3-1.7B base (untouched)
2. Qwen3-4B base (untouched, 2.4x bigger)
3. Qwen3-1.7B + PakAddress LoRA (this work)
4. The same fine-tuned model after GGUF Q4_K_M quantization (what runs on a laptop)
""")

md("## 1. GPU")
code("!nvidia-smi")

md("## 2. Install")
code(r"""
# Kaggle's image (Nov 2026: CUDA 13 driver, Python 3.13) already has a matching torch; keep it.
%pip install -q unsloth
%pip uninstall -y -q mslk
import importlib.metadata as md_
for n in ['torch', 'unsloth', 'unsloth_zoo', 'transformers', 'trl', 'peft', 'torchao']:
    try: print(n, md_.version(n))
    except Exception as e: print(n, 'missing')
import unsloth  # fail fast here if the stack is broken
""")

md("## 3. Settings and data")
code(r"""
import os, sys, json, time, hashlib, random, re, shutil, platform, importlib.metadata, gc
from pathlib import Path

INPUT = next(p.parent for p in Path('/kaggle/input').rglob('test_real.jsonl'))
WORK = Path('/kaggle/working/pakaddress')
if WORK.exists():
    shutil.rmtree(WORK)
(WORK / 'data').mkdir(parents=True); (WORK / 'pakaddress').mkdir()
for f in INPUT.iterdir():
    dest = WORK / 'pakaddress' if f.suffix == '.py' else WORK / 'data'
    shutil.copy(f, dest / f.name)
sys.path.insert(0, str(WORK))
print('dataset files:', sorted(f.name for f in INPUT.iterdir()))
OUT = Path('/kaggle/working/out'); OUT.mkdir(exist_ok=True)

from pakaddress.scoring import FIELDS, Aliases, score, parse_reply
from pakaddress.prompt import SYSTEM_PROMPT

CFG = dict(
    base_model='unsloth/Qwen3-1.7B',      # same weights as Qwen/Qwen3-1.7B, Apache-2.0
    big_base_model='unsloth/Qwen3-4B',
    max_seq_length=512,
    lora_r=32, lora_alpha=32, lora_dropout=0.0,
    learning_rate=2e-4, epochs=int(os.environ.get('PAK_EPOCHS', '__EPOCHS__')), batch_size=16, grad_accum=1, warmup_ratio=0.03,
    weight_decay=0.01, scheduler='cosine', seed=3407,
    max_new_tokens=160, eval_batch_size=48,
)
random.seed(CFG['seed'])
DATA = WORK / 'data'
def read_jsonl(p): return [json.loads(l) for l in open(p, encoding='utf-8')]
train_rows = read_jsonl(DATA / 'train.jsonl')
valid_rows = read_jsonl(DATA / 'valid.jsonl')
EVAL = {
    'test_real': [{'text': r['text'], 'gold': r['gold'], 'id': r['id']} for r in read_jsonl(DATA / 'test_real.jsonl')],
    'dev_real': [{'text': r['text'], 'gold': r['gold'], 'id': r['id']} for r in read_jsonl(DATA / 'dev_real.jsonl')],
    'test_synth': [{'text': r['text'], 'gold': r['gold'], 'id': r['id']} for r in read_jsonl(DATA / 'test_synth_gold.jsonl')],
}
aliases = Aliases(DATA)
print('train', len(train_rows), 'valid', len(valid_rows), {k: len(v) for k, v in EVAL.items()})
print('SHA256:')
for f in sorted(DATA.glob('*.jsonl')) + [DATA / 'manual_towns.tsv']:
    print(' ', f.name, hashlib.sha256(f.read_bytes()).hexdigest()[:16])
""")

md("""
### 3a. Leakage check
No evaluation string may appear in training data (compared after removing case, spaces and punctuation).
""")
code(r"""
def nk(s): return re.sub(r'[^a-z0-9؀-ۿ]', '', s.lower())
train_keys = {nk(r['messages'][1]['content']) for r in train_rows} | {nk(r['messages'][1]['content']) for r in valid_rows}
for name, rows in EVAL.items():
    overlap = sum(nk(r['text']) in train_keys for r in rows)
    print(f'{name}: {overlap} of {len(rows)} strings also in train/valid')
    assert overlap == 0
print('\nReal test examples (as typed by customers):')
for r in EVAL['test_real'][:12]:
    print(' ', r['text'])
""")

md("""
### 3b. Rule-based baseline (pk-address-parser 0.0.8, MIT)
An existing open-source TypeScript parser for Pakistani addresses. Its fields are mapped onto ours (block/sector/phase are appended to `area`, chak becomes `city`); it has no tehsil or district output. Skipped automatically if Node.js is not available.
""")
code(r"""
import subprocess
RULE = {}
try:
    nodedir = Path('/kaggle/working/rule'); nodedir.mkdir(exist_ok=True)
    subprocess.run('npm init -y >/dev/null && npm install --silent pk-address-parser@0.0.8', shell=True, check=True, cwd=nodedir)
    js = r'''
const p = require('pk-address-parser');
const rows = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = rows.map(t => { try { return p.parseAddress(t); } catch (e) { return null; } });
process.stdout.write(JSON.stringify(out));
'''
    (nodedir / 'run.js').write_text(js)
    def to_ours(x):
        if not x: return json.dumps({f: None for f in FIELDS})
        area = ' '.join(v for v in [x.get('area'), ('Block ' + x['block']) if x.get('block') else None,
                                    ('Sector ' + x['sector']) if x.get('sector') else None,
                                    ('Phase ' + x['phase']) if x.get('phase') else None] if v) or None
        city = x.get('city') or (('Chak ' + x['chak']) if x.get('chak') else None)
        house = x.get('house'); house = ('House ' + house) if house and house[:1].isdigit() else house
        street = x.get('street'); street = ('Street ' + street) if street and street[:1].isdigit() else street
        return json.dumps({'house': house, 'street': street, 'area': area, 'city': city, 'tehsil': None,
                           'district': None, 'province': x.get('province'), 'landmark': x.get('landmark')})
    for name, rows in EVAL.items():
        res = subprocess.run(['node', 'run.js'], input=json.dumps([r['text'] for r in rows]), capture_output=True,
                             text=True, cwd=nodedir, check=True)
        RULE[name] = [to_ours(x) for x in json.loads(res.stdout)]
    print('rule parser ok; example:', EVAL['test_real'][0]['text'], '->', RULE['test_real'][0])
except Exception as e:
    print('Rule baseline skipped:', repr(e)[:300])
""")

md("## 4. Batched greedy generation (identical for every model)")
code(r"""
from unsloth import FastLanguageModel, is_bfloat16_supported
import torch
assert torch.cuda.is_available()
PREFIX = '{% set enable_thinking = false %}\n'

def prep_tokenizer(tok):
    if not tok.chat_template.startswith(PREFIX):
        tok.chat_template = PREFIX + tok.chat_template
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def build_prompt(tok, text):
    msgs = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

def generate_all(model, tok, texts, bs=None):
    bs = bs or CFG['eval_batch_size']
    FastLanguageModel.for_inference(model)
    outs = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    t0 = time.time(); new_tokens = 0
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        prompts = [build_prompt(tok, texts[i]) for i in idx]
        enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=CFG['max_new_tokens'], do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            g = gen[j, enc['input_ids'].shape[1]:]
            new_tokens += int((g != tok.pad_token_id).sum())
            outs[i] = tok.decode(g, skip_special_tokens=True).strip()
    dt = time.time() - t0
    print(f'  {len(texts)} prompts in {dt:.1f}s ({new_tokens / dt:.0f} new tokens/s batched)')
    return outs

RESULTS, OUTPUTS = {}, {}
def evaluate(system, model, tok, sets=('test_real', 'dev_real', 'test_synth')):
    for name in sets:
        rows = EVAL[name]
        print(system, name)
        outs = generate_all(model, tok, [r['text'] for r in rows])
        s, per = score([r['gold'] for r in rows], outs, aliases)
        RESULTS[(system, name)] = s
        OUTPUTS[(system, name)] = outs
        print('  admin_exact {admin_exact:.3f}  city {city_acc:.3f}  district {district_acc:.3f}  '
              'province {province_acc:.3f}  all_exact {all_exact:.3f}  valid_json {valid_json:.3f}'.format(**s))

if RULE:
    for name, outs in RULE.items():
        s, _ = score([r['gold'] for r in EVAL[name]], outs, aliases)
        RESULTS[('rule-parser', name)] = s; OUTPUTS[('rule-parser', name)] = outs
        print('rule-parser', name, 'admin_exact', round(s['admin_exact'], 3), 'city', round(s['city_acc'], 3))
""")

md("## 5. Untouched base models")
code(r"""
def free(*objs):
    for o in objs:
        del o
    gc.collect(); torch.cuda.empty_cache()

model, tok = FastLanguageModel.from_pretrained(CFG['big_base_model'], max_seq_length=CFG['max_seq_length'],
                                               dtype=None, load_in_4bit=False)
tok = prep_tokenizer(tok)
evaluate('Qwen3-4B base', model, tok, sets=('test_real', 'dev_real'))
print('example:', EVAL['test_real'][0]['text'], '->', OUTPUTS[('Qwen3-4B base', 'test_real')][0])
del model; gc.collect(); torch.cuda.empty_cache()
""")
code(r"""
model, tok = FastLanguageModel.from_pretrained(CFG['base_model'], max_seq_length=CFG['max_seq_length'],
                                               dtype=None, load_in_4bit=False)
tok = prep_tokenizer(tok)
evaluate('Qwen3-1.7B base', model, tok)
for i in range(5):
    print(EVAL['test_real'][i]['text'], '\n   ->', OUTPUTS[('Qwen3-1.7B base', 'test_real')][i][:300])
""")

md("""
## 6. Fine-tune Qwen3-1.7B with LoRA
16-bit base + LoRA (rank 32) on the 14,888 synthetic training examples. Loss is computed on the assistant answer only. The real sets are never shown to the trainer.
""")
code(r"""
FastLanguageModel.for_training(model)
model = FastLanguageModel.get_peft_model(
    model, r=CFG['lora_r'], lora_alpha=CFG['lora_alpha'], lora_dropout=CFG['lora_dropout'],
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    bias='none', use_gradient_checkpointing='unsloth', random_state=CFG['seed'])
model.print_trainable_parameters()

from datasets import Dataset
tok.padding_side = 'right'
def render(ex):
    return {'text': tok.apply_chat_template(ex['messages'], tokenize=False, add_generation_prompt=False,
                                            enable_thinking=False)}
train_ds = Dataset.from_list(train_rows).map(render, remove_columns=['messages'])
valid_ds = Dataset.from_list(valid_rows).map(render, remove_columns=['messages'])
lens = [len(tok(t, add_special_tokens=False)['input_ids']) for t in train_ds['text'][:2000]]
print('tokens per example: mean', sum(lens) / len(lens), 'max', max(lens))
print(train_ds[0]['text'])
""")
code(r"""
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only

trainer = SFTTrainer(
    model=model, processing_class=tok, train_dataset=train_ds, eval_dataset=valid_ds,
    args=SFTConfig(
        output_dir='/kaggle/working/ckpt', dataset_text_field='text', max_length=CFG['max_seq_length'],
        per_device_train_batch_size=CFG['batch_size'], gradient_accumulation_steps=CFG['grad_accum'],
        learning_rate=CFG['learning_rate'], num_train_epochs=CFG['epochs'], warmup_ratio=CFG['warmup_ratio'],
        lr_scheduler_type=CFG['scheduler'], weight_decay=CFG['weight_decay'], optim='adamw_8bit',
        fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
        per_device_eval_batch_size=32, eval_strategy='steps', eval_steps=200, save_strategy='no',
        logging_steps=25, seed=CFG['seed'], report_to='none', packing=False, dataset_num_proc=2),
)
trainer = train_on_responses_only(trainer, instruction_part='<|im_start|>user\n',
                                  response_part='<|im_start|>assistant\n')
# Show that only the answer is trained on
ex = trainer.train_dataset[0]
print(tok.decode([t for t, l in zip(ex['input_ids'], ex['labels']) if l != -100]))
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
train_result = trainer.train()
TRAIN_SECONDS = time.time() - t0
TRAIN_LOG = trainer.state.log_history
print('training minutes', round(TRAIN_SECONDS / 60, 1), 'peak GiB', round(torch.cuda.max_memory_allocated() / 2**30, 2))
""")

md("## 7. Fine-tuned model scores")
code(r"""
tok.padding_side = 'left'
evaluate('PakAddress 1.7B (LoRA)', model, tok)
""")

md("""
### 7a. Optional gazetteer check after the model
`pakaddress/postcheck.py` (frozen before this run, tuned on dev_real only) snaps a misspelled known town to its standard spelling, replaces a district that contradicts the town's known district when the text does not state it, and sets province from district. It reuses the generated outputs above; no new generation. Reported as its own row so the model-only scores stay visible.
""")
code(r"""
from pakaddress.postcheck import PostCheck
POST = PostCheck(DATA)
def add_postcheck(system, sets):
    for name in sets:
        outs = OUTPUTS[(system, name)]
        fixed = [json.dumps(POST(r['text'], parse_reply(o)), ensure_ascii=False) if parse_reply(o) else o
                 for r, o in zip(EVAL[name], outs)]
        s, _ = score([r['gold'] for r in EVAL[name]], fixed, aliases)
        RESULTS[(system + ' + gazetteer check', name)] = s; OUTPUTS[(system + ' + gazetteer check', name)] = fixed
        print(system, '+ check', name, 'admin_exact', round(s['admin_exact'], 3), 'city', round(s['city_acc'], 3))
add_postcheck('PakAddress 1.7B (LoRA)', ['test_real', 'dev_real', 'test_synth'])
""")

md("## 8. Results")
code(r"""
import pandas as pd
pd.set_option('display.width', 200)
METRICS = ['admin_exact', 'city_acc', 'district_acc', 'province_acc', 'tehsil_acc', 'all_exact', 'area_f1',
           'landmark_f1', 'valid_json']
def table(name):
    rows = []
    for (system, n), s in RESULTS.items():
        if n == name:
            rows.append({'system': system, **{m: round(100 * s[m], 1) for m in METRICS}})
    return pd.DataFrame(rows).set_index('system')
for name in ['test_real', 'dev_real', 'test_synth']:
    print(f'\n=== {name} (n={len(EVAL[name])}), percent ===')
    print(table(name).to_string())
""")
code(r"""
import matplotlib.pyplot as plt
t = table('test_real')
fig, ax = plt.subplots(figsize=(10, 4.5))
cols = ['admin_exact', 'city_acc', 'district_acc', 'province_acc']
t[cols].T.plot.bar(ax=ax, rot=0, width=0.8)
ax.set_ylabel('% correct on 317 real addresses'); ax.set_ylim(0, 100); ax.legend(loc='lower right', fontsize=8)
ax.set_title('PakAddress vs base models on real customer-typed addresses (test_real)')
for c in ax.containers: ax.bar_label(c, fmt='%.0f', fontsize=7)
plt.tight_layout(); plt.savefig(OUT / 'test_real_chart.png', dpi=150); plt.show()
""")

md("### Same held-out prompt, before and after (first 25 real test addresses, unedited outputs)")
code(r"""
B = OUTPUTS[('Qwen3-1.7B base', 'test_real')]; T = OUTPUTS[('PakAddress 1.7B (LoRA)', 'test_real')]
for i in range(25):
    print(f"[{EVAL['test_real'][i]['id']}] {EVAL['test_real'][i]['text']}")
    print('   base :', B[i].replace(chr(10), ' ')[:260])
    print('   tuned:', T[i])
""")

md("### Every fine-tuned failure on test_real (admin fields wrong), with the gold label")
code(r"""
_, per = score([r['gold'] for r in EVAL['test_real']], T, aliases)
fails = [(r, o, p) for r, o, p in zip(EVAL['test_real'], T, per) if not p['admin_exact']]
print(len(fails), 'of', len(per), 'have at least one wrong admin field')
for r, o, p in fails:
    wrong = [f for f in ['city', 'tehsil', 'district', 'province'] if not p['ok_' + f]]
    print(f"[{r['id']}] {r['text']}\n   wrong={wrong}\n   pred={o}\n   gold={ {k: v for k, v in r['gold'].items() if v} }")
""")

md("## 9. Save adapter, merge and export GGUF Q4_K_M")
code(r"""
ADIR = OUT / 'pakaddress-lora'
model.save_pretrained(str(ADIR)); tok.save_pretrained(str(ADIR))
t0 = time.time()
model.save_pretrained_gguf(str(OUT / 'gguf'), tok, quantization_method='q4_k_m')
EXPORT_SECONDS = time.time() - t0
GGUF = sorted(p for p in Path('/kaggle/working').rglob('*.gguf') if 'Q4_K_M' in p.name.upper() and p.stat().st_size > 0)
print(GGUF, [round(p.stat().st_size / 1e9, 3) for p in GGUF], 'GB', round(EXPORT_SECONDS), 's')
""")

md("""
## 10. Score the quantized GGUF (the file that runs on a laptop)
Served by llama.cpp's `llama-server` (the build Unsloth compiled for the export), greedy decoding, the chat template stored inside the GGUF (`--jinja`), same system prompt. CPU only here, like a laptop.
""")
code(r"""
del trainer; gc.collect(); torch.cuda.empty_cache()
import urllib.request, signal
cands = [p for p in Path('/kaggle/working').rglob('llama-server') if p.is_file() and os.access(p, os.X_OK)]
cands += [p for p in Path.home().rglob('llama-server') if p.is_file() and os.access(p, os.X_OK)]
print('llama-server binaries:', cands)
srv = subprocess.Popen([str(cands[0]), '-m', str(GGUF[0]), '--port', '8089', '-c', '2048', '--jinja', '-t', '4',
                        '-np', '1', '--temp', '0'], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
for _ in range(120):
    try:
        urllib.request.urlopen('http://127.0.0.1:8089/health', timeout=2); break
    except Exception:
        time.sleep(2)
def gguf_answer(text):
    body = json.dumps({'messages': [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': text}],
                       'temperature': 0, 'max_tokens': CFG['max_new_tokens'],
                       'chat_template_kwargs': {'enable_thinking': False}}).encode()
    req = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', body, {'Content-Type': 'application/json'})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return r['choices'][0]['message']['content'], r.get('timings', {})
GGUF_SPEED = []
for name in ['test_real', 'dev_real']:
    t0 = time.time(); outs = []
    for r in EVAL[name]:
        o, tm = gguf_answer(r['text']); outs.append(o)
        if tm: GGUF_SPEED.append(tm.get('predicted_per_second', 0))
    s, _ = score([r['gold'] for r in EVAL[name]], outs, aliases)
    RESULTS[('PakAddress 1.7B GGUF Q4_K_M (CPU)', name)] = s; OUTPUTS[('PakAddress 1.7B GGUF Q4_K_M (CPU)', name)] = outs
    print(name, 'admin_exact', round(s['admin_exact'], 3), 'city', round(s['city_acc'], 3),
          f'{(time.time() - t0) / len(outs):.2f}s per address on 4 CPU threads')
srv.send_signal(signal.SIGTERM)
if GGUF_SPEED: print('mean generation speed on CPU:', round(sum(GGUF_SPEED) / len(GGUF_SPEED), 1), 'tokens/s')
add_postcheck('PakAddress 1.7B GGUF Q4_K_M (CPU)', ['test_real', 'dev_real'])
print(table('test_real').to_string())
""")

md("## 11. Evidence bundle")
code(r"""
run = {
    'config': CFG, 'system_prompt': SYSTEM_PROMPT, 'gpu': torch.cuda.get_device_name(0),
    'python': platform.python_version(),
    'packages': {n: importlib.metadata.version(n) for n in ['unsloth', 'torch', 'transformers', 'trl', 'peft', 'datasets']},
    'train_seconds': TRAIN_SECONDS, 'train_metrics': train_result.metrics, 'export_seconds': EXPORT_SECONDS,
    'gguf': [{'name': p.name, 'bytes': p.stat().st_size} for p in GGUF],
    'results': {f'{a} | {b}': v for (a, b), v in RESULTS.items()},
    'data_sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(DATA.glob('*.jsonl'))},
}
(OUT / 'run.json').write_text(json.dumps(run, indent=2, ensure_ascii=False))
with open(OUT / 'outputs.jsonl', 'w', encoding='utf-8') as fh:
    for (system, name), outs in OUTPUTS.items():
        for r, o in zip(EVAL[name], outs):
            fh.write(json.dumps({'system': system, 'set': name, 'id': r['id'], 'text': r['text'], 'output': o,
                                 'gold': r['gold']}, ensure_ascii=False) + '\n')
(OUT / 'training_log.json').write_text(json.dumps(TRAIN_LOG, indent=1))
print(json.dumps(run['results'], indent=1)[:3000])
print(sorted(p.name for p in OUT.iterdir()))
""")


def main():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (t, s) in enumerate(CELLS):
        cell = {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True), "id": f"c{i:02d}"}
        if t == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    out = ROOT / "notebooks" / "pakaddress_kaggle.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, len(CELLS), "cells")


if __name__ == "__main__":
    main()
