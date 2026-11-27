# PakAddress

A 1.1 GB fine-tuned Qwen3-1.7B that turns messy Pakistani delivery addresses into clean JSON, offline, on a normal laptop CPU.

```
in : zila toba tak sing tahseel gojjra
out: {"house": null, "street": null, "area": null, "city": "Gojra", "tehsil": "Gojra",
      "district": "Toba Tek Singh", "province": "Punjab", "landmark": null}
```

Works with English, Roman Urdu and Urdu script, typos, shortcuts (`distt`, `teh`, `khi`, `DGK`, `P/O`), villages, chaks and landmarks.

<!-- RESULTS:START -->
Results are filled in from the Kaggle notebook outputs.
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

Splits: 14,888 train, 359 validation, 530 synthetic test. No test or dev string appears in training (checked after normalization; the notebook asserts it).

**Real evaluation.** The Kaggle dataset *Gufhtugu Publications Dataset Challenge* contains about 57,000 real book orders from Pakistani customers, including the free-text billing city field they typed. We took the 3,260 unique strings, removed encoding garbage, and drew 320 test and 120 dev strings with a fixed seed (75% multi-part strings, 25% short ones). We labeled every string by hand following `SCHEMA.md`, and dropped 4 that contained a person's name or were not addresses. Where a place is genuinely ambiguous, the label lists the accepted alternatives (for example `Gujranwala|Wazirabad` for a town in a district created after the data was collected). The dataset's license line reads "Data files © Original Authors", so we publish only our labeled subset for evaluation and credit the source.

## Scoring

See `SCHEMA.md`. Key metric: **admin_exact**, which means city, tehsil, district and province are all right. That is what a courier needs to route a parcel. All systems get the same system prompt, greedy decoding and the same alias table, so `D.I. Khan`, `DI Khan` and `Dera Ismail Khan` count the same for every system.

## Run it locally

Download the GGUF from Hugging Face (link in the model card) and serve it with llama.cpp:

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
