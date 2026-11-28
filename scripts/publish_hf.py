"""Upload the GGUF, the LoRA adapter and a model card to Hugging Face.

Needs a write token from `hf auth login` (never stored in this repo).

  python scripts/publish_hf.py --repo <hf-user>/pakaddress-qwen3-1.7b-gguf \
      --gguf models/pakaddress-qwen3-1.7b-Q4_K_M.gguf --lora kaggle/out_v3b/out/pakaddress-lora \
      --run results/kaggle_v3b_3ep_run.json --laptop results/laptop_v3_test_real.json \
      --github https://github.com/AbdulRahmanAzam/pakaddress
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def card(a, run, lap):
    r = run["results"]
    pct = lambda k, m="admin_exact": f"{100 * r[k][m]:.1f}" if k in r else "n/a"
    tuned = next(k.split(" | ")[0] for k in r if k.startswith("PakAddress") and k.endswith("(LoRA) | test_real"))
    gguf = tuned.replace("(LoRA)", "GGUF Q4_K_M (CPU)")
    base = run["config"].get("tuned_model", run["config"]["base_model"]).replace("unsloth/", "Qwen/")
    ls = lap["scores"]
    return f"""---
license: apache-2.0
base_model: {base}
language: [en, ur]
tags: [qwen3, gguf, llama.cpp, unsloth, lora, address-parsing, pakistan, roman-urdu, QwenLocalHackathon]
pipeline_tag: text-generation
---

# PakAddress ({base.split('/')[-1]} fine-tune, GGUF Q4_K_M)

Turns messy Pakistani delivery addresses (English, Roman Urdu, Urdu script, typos) into one JSON object:
`house, street, area, city, tehsil, district, province, landmark`. Runs offline on a laptop CPU with llama.cpp.

Code, data, scorer and the full Kaggle notebook: {a.github}

## Results on 317 real customer-typed addresses (hand-labeled, held out)

admin_exact = city, tehsil, district and province all correct.

| System | admin_exact |
| --- | --- |
| Rule parser | {pct('rule-parser | test_real')} |
| Qwen3-1.7B base | {pct('Qwen3-1.7B base | test_real')} |
| Qwen3-4B base | {pct('Qwen3-4B base | test_real')} |
| **{tuned} (GPU)** | **{pct(tuned + ' | test_real')}** |
| **{gguf}** | **{pct(gguf + ' | test_real')}** |
| This GGUF on a laptop CPU | **{100 * ls['admin_exact']:.1f}** |

Laptop ({lap['label']}): mean {lap['latency_s']['mean']:.2f} s per address, {lap['gen_tokens_per_s']:.1f} tokens/s, {100 * ls['valid_json']:.0f}% valid JSON.

## Use

```bash
llama-server -m {Path(a.gguf).name} --port 8080 -c 2048 --jinja --temp 0
```

Send the system prompt below plus the address as the user message, with thinking disabled
(`chat_template_kwargs: {{"enable_thinking": false}}`).

System prompt:

```
{run['system_prompt']}
```

## Training

Unsloth 16-bit LoRA (r={run['config']['lora_r']}, alpha={run['config']['lora_alpha']}), lr {run['config']['learning_rate']},
{run['config']['epochs']} epochs, batch {run['config']['batch_size']}x{run['config']['grad_accum']}, on a Kaggle {run['gpu']}
({run['train_seconds'] / 60:.0f} min). 16,971 synthetic examples with exact labels built from public gazetteers
(Wikipedia tehsil tables CC BY-SA 4.0, GeoNames CC BY 4.0). The real evaluation strings come from the public Gufhtugu
Publications order dataset and were never used for training or for choosing settings.

## Limits

Rare villages without a district in the text can get a wrong or null district. Urdu script is a small share of the
real test set, so Urdu accuracy is less certain.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--run", required=True)
    ap.add_argument("--laptop", required=True)
    ap.add_argument("--github", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run = json.loads(Path(a.run).read_text(encoding="utf-8"))
    lap = json.loads(Path(a.laptop).read_text(encoding="utf-8"))
    text = card(a, run, lap)
    out = ROOT / "results" / "hf_model_card.md"
    out.write_text(text, encoding="utf-8")
    print("card written to", out)
    if a.dry_run:
        return
    api = HfApi()
    api.create_repo(a.repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=str(out), path_in_repo="README.md", repo_id=a.repo)
    api.upload_file(path_or_fileobj=a.gguf, path_in_repo=Path(a.gguf).name, repo_id=a.repo)
    if a.lora:
        api.upload_folder(folder_path=a.lora, path_in_repo="lora", repo_id=a.repo)
    for f in ["Modelfile"]:
        api.upload_file(path_or_fileobj=str(ROOT / f), path_in_repo=f, repo_id=a.repo)
    print("https://huggingface.co/" + a.repo)


if __name__ == "__main__":
    main()
