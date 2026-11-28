---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
language: [en, ur]
tags: [qwen3, gguf, llama.cpp, unsloth, lora, address-parsing, pakistan, roman-urdu, QwenLocalHackathon]
pipeline_tag: text-generation
---

# PakAddress (Qwen3-1.7B fine-tune, GGUF Q4_K_M)

Turns messy Pakistani delivery addresses (English, Roman Urdu, Urdu script, typos) into one JSON object:
`house, street, area, city, tehsil, district, province, landmark`. Runs offline on a laptop CPU with llama.cpp.

Code, data, scorer and the full Kaggle notebook: https://github.com/AbdulRahmanAzam/pakaddress

## Results on 317 real customer-typed addresses (hand-labeled, held out)

admin_exact = city, tehsil, district and province all correct.

| System | admin_exact |
| --- | --- |
| Rule parser | 3.2 |
| Qwen3-1.7B base | 18.6 |
| Qwen3-4B base | 24.3 |
| **PakAddress 1.7B (LoRA) (GPU)** | **71.6** |
| **PakAddress 1.7B GGUF Q4_K_M (CPU)** | **72.6** |
| This GGUF on a laptop CPU | **71.9** |

Laptop (laptop i5-12450H CPU, llama.cpp b12816, Q4_K_M v3): mean 2.46 s per address, 24.3 tokens/s, 100% valid JSON.

## Use

```bash
llama-server -m pakaddress-qwen3-1.7b-Q4_K_M.gguf --port 8080 -c 2048 --jinja --temp 0
```

Send the system prompt below plus the address as the user message, with thinking disabled
(`chat_template_kwargs: {"enable_thinking": false}`).

System prompt:

```
You parse Pakistani delivery addresses written in English, Roman Urdu or Urdu. Return only one JSON object with exactly these keys: house, street, area, city, tehsil, district, province, landmark. Use null when a value is missing. Rules: city is the most specific settlement (city, town, village or chak); tehsil only when the text states it; district is the stated district or the district the city is in; province is one of Punjab, Sindh, Khyber Pakhtunkhwa, Balochistan, Islamabad Capital Territory, Gilgit-Baltistan, Azad Kashmir, or null outside Pakistan. Fix spelling and write place names in standard English spelling.
```

## Training

Unsloth 16-bit LoRA (r=32, alpha=32), lr 0.0002,
3 epochs, batch 16x1, on a Kaggle Tesla T4
(137 min). 16,971 synthetic examples with exact labels built from public gazetteers
(Wikipedia tehsil tables CC BY-SA 4.0, GeoNames CC BY 4.0). The real evaluation strings come from the public Gufhtugu
Publications order dataset and were never used for training or for choosing settings.

## Limits

Rare villages without a district in the text can get a wrong or null district. Urdu script is a small share of the
real test set, so Urdu accuracy is less certain.
