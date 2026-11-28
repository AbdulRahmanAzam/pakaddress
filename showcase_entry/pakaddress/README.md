# PakAddress

## What it does

PakAddress reads a Pakistani delivery address as the customer typed it and returns one JSON object: `house, street, area, city, tehsil, district, province, landmark`. Input can be English, Roman Urdu or Urdu script, with typos, shortcuts (`distt`, `teh`, `khi`, `DGK`), villages, chaks and landmarks. It is a 1.1 GB GGUF that runs on a normal laptop CPU through llama.cpp, plus a small local web app for pasting addresses or cleaning a CSV of orders.

```
in : City Warburton DIST nenkana saab
out: {"city": "Warburton", "tehsil": null, "district": "Nankana Sahib", "province": "Punjab", ...}
```

## Why we built it

Most Pakistani online orders are cash on delivery and buyers type their own address. A wrong city, district or province sends the parcel to the wrong courier hub or back to the seller. Rule parsers break on spelling and word order (3.2% correct on our real test set), and sending every customer's address to a cloud LLM is a privacy and cost problem for a small seller. A small base model does not know Pakistani admin geography well enough (18.6%), and even Qwen3-4B reaches only 24.3%. Fine-tuning taught the 1.7B model the schema, the geography and the spelling fixes.

## Dataset

- **Training:** 16,971 synthetic chat examples (372 validation, 542 synthetic test), built by `scripts/generate.py` from Wikipedia tehsil tables (CC BY-SA 4.0), GeoNames (CC BY 4.0), pk-address-parser localities (MIT) and 520 curated towns with common misspellings. Addresses are assembled from known parts, then written the way people type (Roman Urdu keywords, typos, phonetic spellings, Urdu script, random order), so labels are exact.
- **Real evaluation:** 3,260 unique free-text city strings typed by real customers in the public Gufhtugu Publications order dataset (Kaggle). We drew 320 test + 120 dev strings with a fixed seed, labeled them by hand against a rubric frozen before training (`SCHEMA.md`), and dropped 4 that held personal names. Result: **test_real 317**, **dev_real 119**. No test or dev string appears in training (the notebook asserts it). dev_real was the only set used to choose settings; test_real was only scored.

## Training

- Base: `unsloth/Qwen3-1.7B` (Qwen/Qwen3-1.7B), thinking disabled.
- Unsloth 2026.11.12, 16-bit LoRA r=32, alpha=32, dropout 0, lr 2e-4 cosine, warmup 3%, batch 16, 3 epochs, max length 512, loss on the assistant answer only, seed 3407.
- Kaggle Tesla T4, torch 2.11.0, transformers 5.17.0, trl 1.15.0, peft 0.21.2. Training took 136.5 min, peak 3.95 GiB VRAM.
- We trained two runs (2 and 3 epochs) and picked 3 epochs on dev_real model-only admin_exact (68.9 vs 66.4) before looking at the test numbers.
- Export: Unsloth GGUF Q4_K_M (1.107 GB).

The whole pipeline (base models, rule baseline, training, every score, GGUF export, GGUF scoring on CPU) is one Kaggle notebook: `notebooks/pakaddress_kaggle.ipynb`.

## Run it locally

```bash
# 1. get the model (https://huggingface.co/AbdulRahmanAzam/pakaddress-qwen3-1.7b-gguf)
hf download AbdulRahmanAzam/pakaddress-qwen3-1.7b-gguf pakaddress-qwen3-1.7b-Q4_K_M.gguf --local-dir .
# 2. serve it with llama.cpp (CPU is fine)
llama-server -m pakaddress-qwen3-1.7b-Q4_K_M.gguf --port 8080 -c 2048 --jinja --temp 0
# 3. web app, Node 18+, no npm install
git clone https://github.com/AbdulRahmanAzam/pakaddress && cd pakaddress && node app/server.js   # http://127.0.0.1:3000
# score it on the real test set and time it on your machine
python scripts/eval_local.py --set test_real --label my-laptop
```

Ollama also works: `ollama create pakaddress -f Modelfile`. Context 2048, temperature 0, system prompt in `pakaddress/prompt.py`.

Measured on an Intel i5-12450H laptop, CPU only (8 threads, llama.cpp b12816): 71.9% admin_exact on test_real, mean 2.46 s per address (p95 3.0 s), 24.3 tokens/s, 1.06 GB private RAM, 100% valid JSON.

## Before and after

Metric: **admin_exact** = city, tehsil, district and province all correct (what a courier needs). Same system prompt, greedy decoding and alias table for every system. 317 real held-out addresses:

| System | admin_exact | city | district | province | all 8 fields |
| --- | --- | --- | --- | --- | --- |
| Rule parser (pk-address-parser) | 3.2 | 6.9 | 13.2 | 8.8 | 0.6 |
| Qwen3-1.7B base | 18.6 | 50.8 | 50.2 | 51.1 | 9.5 |
| Qwen3-4B base | 24.3 | 63.7 | 60.9 | 78.9 | 13.2 |
| **PakAddress 1.7B (LoRA, GPU)** | **71.6** | 78.9 | 85.2 | 91.2 | 65.9 |
| **PakAddress GGUF Q4_K_M (CPU)** | **72.6** | 81.7 | 83.3 | 91.8 | 66.6 |
| PakAddress GGUF + gazetteer check | 77.0 | 83.3 | 87.1 | 94.0 | 71.0 |

The gazetteer check is an optional, rule-only step in the app (snap a misspelled known town, fix a contradicting district, set province from district). It is reported separately; the model-only rows are the headline.

Held-out example (`T014` in test_real):

- Input: `City Warburton DIST nenkana saab`
- Base Qwen3-1.7B: `{"city": "Warburton", "tehsil": "Nenkana", "district": "Nenkana", "province": null}` (invented tehsil, misspelled district, no province, missing keys)
- PakAddress: `{"house": null, "street": null, "area": null, "city": "Warburton", "tehsil": null, "district": "Nankana Sahib", "province": "Punjab", "landmark": null}`

Limitation: rare villages with no district in the text can still get a wrong or null district, and Urdu script is only 9 of the 317 real strings, so Urdu accuracy is less certain.

## What we learned

- Real data first: hand-labeling 436 real strings and freezing the rubric before training kept us honest. The first run scored 67.2%; error analysis on dev_real only (typo'd towns, village vs area, landmark-only inputs, unknown names) drove the data changes that reached 72%.
- Synthetic data with exact labels beat trying to label thousands of real strings by hand in one day.
- Q4_K_M lost nothing measurable against the 16-bit LoRA on this task.
- Uncertain: district changes after 2021 (Wazirabad, Talagang, Murree) and Karachi's seven districts are accepted either way in the labels.

## Team

- Abdul Rahman Azam (AbdulRahmanAzam)

Credits: Qwen team (Qwen3), Unsloth, llama.cpp, Kaggle, GeoNames, Wikipedia, pk-address-parser, Gufhtugu Publications dataset, sabbi5 Urdu/Roman Urdu address templates.
