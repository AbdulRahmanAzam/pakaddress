# PakAddress

A 1.1 GB fine-tuned Qwen3-1.7B that turns messy Pakistani delivery addresses into clean JSON, offline, on a normal laptop CPU.

```
in : zila toba tak sing tahseel gojjra
out: {"house": null, "street": null, "area": null, "city": "Gojra", "tehsil": "Gojra",
      "district": "Toba Tek Singh", "province": "Punjab", "landmark": null}
```

Works with English, Roman Urdu and Urdu script, typos, shortcuts (`distt`, `teh`, `khi`, `DGK`, `P/O`), villages, chaks and landmarks.

<!-- RESULTS:START -->
## Results

**admin_exact** = city, tehsil, district and province all correct. Scored on **317 real customer-typed addresses**, hand-labeled and held out (never used for training or for choosing settings). Same prompt, greedy decoding and alias table for every system.

![headline](charts/01-headline-test-real.png)

| System (test_real, n=317) | admin_exact | city | district | province | all 8 fields |
| --- | --- | --- | --- | --- | --- |
| Rule parser (pk-address-parser) | 3.2 | 6.9 | 13.2 | 8.8 | 0.6 |
| Qwen3-1.7B base | 18.6 | 50.8 | 50.2 | 51.1 | 9.5 |
| Qwen3-4B base (2.4x bigger) | 24.3 | 63.7 | 60.9 | 78.9 | 13.2 |
| **PakAddress 1.7B LoRA (T4 GPU)** | **71.6** | 78.9 | 85.2 | 91.2 | 65.9 |
| **PakAddress GGUF Q4_K_M (Kaggle CPU)** | **72.6** | 81.7 | 83.3 | 91.8 | 66.6 |
| **PakAddress GGUF Q4_K_M (laptop CPU)** | **71.9** | 82.0 | 83.3 | 91.5 | 66.2 |
| Laptop GGUF + optional gazetteer check | 76.7 | 83.6 | 87.4 | 93.7 | 71.0 |

Other sets (admin_exact): dev_real (119 real) base 20.2, 4B 22.7, PakAddress 68.9. test_synth (542 synthetic) base 12.2, PakAddress 81.9.

**Laptop:** Intel i5-12450H, CPU only, 8 threads, llama.cpp b12816: mean 2.46 s per address (p95 3.0 s), 24.3 tokens/s, 1.06 GB private RAM, 100% valid JSON. Raw outputs: `results/laptop_v3_test_real.json`.

**How the final model was chosen:** three Kaggle runs (2, 3 and 4 epochs) on the same data. The 3-epoch run won on dev_real model-only admin_exact (68.9 vs 66.4 and 65.5); test_real was not used for the choice. The 4-epoch run later turned out higher on test_real (74.8 vs 71.6), but we kept the model the dev rule picked. A Qwen3-4B LoRA run (2 epochs) scored higher on GPU (dev_real 70.6, test_real 76.3) but ran out of GPU memory before its adapter was saved, so there is no 4B model to ship; at about 2.5 GB it would also be slower on a laptop. Its score lines are in `results/kaggle_v4_4b_log_scores.txt`. Both runs' full score tables are in `results/`. An earlier version (v2) scored 67.2 on test_real; its errors on dev_real (not test) guided the v3 data changes.

The gazetteer check is a rule step (snap a misspelled known town, fix a contradicting district, set province from district). It is optional and reported separately; the model-only rows are the headline.

![fields](charts/02-fields-test-real.png)
<!-- RESULTS:END -->

## Why

Most Pakistani online orders are cash on delivery, and buyers type their own address. Real examples from a public Pakistani e-commerce order export:

- `Teh.. Bhalwal. Distic.. Sargodha.`
- `Tehsil phalia District Mandi bhuddin`
- `House no C-149 phase 1 first floor p i a society karachi near johar thanq`
- `تحصیل کروڑ ضلع لیہ`

A wrong or missing city, district or province sends a parcel to the wrong courier hub or back to the seller. Rule-based parsers break on spelling and word order. Cloud LLMs work, but sending every customer's address to a cloud API is a privacy and cost problem for a small seller. PakAddress runs on the seller's own laptop.

The output also flags addresses that cannot be shipped yet (no city, or only "Karachi" with no area), so the seller can ask the buyer on WhatsApp before dispatch.

## Repository layout

| Path | What |
| --- | --- |
| `notebooks/pakaddress_kaggle.ipynb` | End-to-end Kaggle notebook: data checks, base models, training, every score, GGUF export, GGUF scoring |
| `notebooks/pakaddress_results.ipynb` | Re-scores every saved raw output (Kaggle and laptop) with the frozen scorer, checks data hashes and train/test overlap; runs in seconds, no GPU |
| `results/` | Raw outputs and score tables of the final runs (Kaggle 2-, 3- and 4-epoch runs, laptop) |
| `SCHEMA.md` | Output schema and scoring rubric, frozen before training |
| `data/test_real.jsonl` | 317 real customer-typed addresses, hand-labeled (final test) |
| `data/dev_real.jsonl` | 119 more real addresses, hand-labeled (only for choosing settings) |
| `data/train.jsonl` etc. | Synthetic training data (chat format) |
| `scripts/generate.py` | Synthetic data generator |
| `scripts/build_gazetteer.py` | Province > district > tehsil > town gazetteer builder |
| `pakaddress/scoring.py` | The frozen scorer |
| `scripts/eval_local.py` | Score a locally served GGUF and measure speed |
| `app/` | Zero-dependency Node web app for pasting addresses or cleaning a CSV |

## Data

**Training (synthetic, exact labels by construction).** `scripts/generate.py` builds an address from structured parts, then writes it the way people type: Roman Urdu words (`zila`, `tehseel`, `gali`, `makan`, `ke paas`), abbreviations, typos, joined or split names, random order and separators, Urdu script, villages and chaks, post offices, landmarks, Karachi and Islamabad sectors. Because the parts are known, the label is exact.

Sources for the parts:

| Source | Used for | License |
| --- | --- | --- |
| Wikipedia tehsil tables (2023 census) | 862 tehsils with district and province | CC BY-SA 4.0 |
| GeoNames Pakistan dump | Towns with population, 100k village names, Urdu names | CC BY 4.0 |
| pk-address-parser `areas.json` | 3,231 city localities | MIT (data from GeoNames, CC BY 4.0) |
| `sabbi5/urdu_Roman_Urdu_Addresses_Dataset` (Hugging Face) | Paired Urdu/Roman house-street-area templates (957 rows) | No license stated on the card; used only as surface templates |
| `data/manual_towns.tsv` | 500+ curated towns, district, province and common misspellings | Ours, MIT |

Splits: 16,971 train, 372 validation, 542 synthetic test. No test or dev string appears in training (checked after normalization; the notebook asserts it).

**Real evaluation.** The Kaggle dataset *Gufhtugu Publications Dataset Challenge* contains about 57,000 real book orders from Pakistani customers, including the free-text billing city field they typed. We took the 3,260 unique strings, removed encoding garbage, and drew 320 test and 120 dev strings with a fixed seed (75% multi-part strings, 25% short ones). We labeled every string by hand following `SCHEMA.md`, and dropped 4 that contained a person's name or were not addresses. Where a place is genuinely ambiguous, the label lists the accepted alternatives (for example `Gujranwala|Wazirabad` for a town in a district created after the data was collected). The dataset's license line reads "Data files © Original Authors", so we publish only our labeled subset for evaluation and credit the source.

## Scoring

See `SCHEMA.md`. Key metric: **admin_exact**, which means city, tehsil, district and province are all right. That is what a courier needs to route a parcel. All systems get the same system prompt, greedy decoding and the same alias table, so `D.I. Khan`, `DI Khan` and `Dera Ismail Khan` count the same for every system.

## Run it locally

Download the GGUF from Hugging Face (https://huggingface.co/AbdulRahmanAzam/pakaddress-qwen3-1.7b-gguf) and serve it with llama.cpp:

```bash
llama-server -m pakaddress-qwen3-1.7b-Q4_K_M.gguf --port 8080 -c 2048 --jinja --temp 0
```

Then start the app (Node 18+, no npm install needed):

```bash
node app/server.js
# open http://127.0.0.1:3000
```

With Ollama instead:

```bash
ollama create pakaddress -f Modelfile
LLM_URL=http://127.0.0.1:11434/v1/chat/completions LLM_MODEL=pakaddress node app/server.js
```

Score the GGUF on the real test set and measure speed on your machine:

```bash
python scripts/eval_local.py --url http://127.0.0.1:8080/v1/chat/completions --set test_real --label my-laptop
```

## Reproduce training

Open `notebooks/pakaddress_kaggle.ipynb` on Kaggle with a T4 GPU and Internet on, attach the `pakaddress-data` dataset (or upload `data/` and `pakaddress/`), and run all cells. To rebuild the data from scratch: `python scripts/build_gazetteer.py`, `python scripts/select_real.py`, `python scripts/build_real_sets.py`, `python scripts/generate.py`.

## Limits

- District inference depends on the town being known. Rare villages with no district in the text can come back with `district: null` or a wrong district.
- Karachi is split into seven districts. The model names the district only when the area makes it clear.
- The real test set is book orders from 2021. Districts created after that (Wazirabad, Talagang, Kot Addu, Taunsa, Murree) are accepted either way in the labels.
- Urdu-script inputs are a small share of the real data (9 strings in test_real), so Urdu accuracy is less certain.
