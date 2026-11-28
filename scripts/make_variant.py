"""Make a Kaggle kernel folder for a training variant from notebooks/pakaddress_kaggle.ipynb.

  python scripts/make_variant.py --name 4b    # Qwen3-4B, 2 epochs, batch 8 x 2, GGUF CPU scoring on test_real only
  python scripts/make_variant.py --name 4ep   # Qwen3-1.7B, 4 epochs
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELOAD_4B = (
    "# This variant fine-tunes Qwen3-4B instead of Qwen3-1.7B.\n"
    "del model; gc.collect(); torch.cuda.empty_cache()\n"
    "model, tok = FastLanguageModel.from_pretrained('unsloth/Qwen3-4B', max_seq_length=CFG['max_seq_length'],\n"
    "                                               dtype=None, load_in_4bit=False)\n"
    "tok = prep_tokenizer(tok)\n"
    "CFG['tuned_model'] = 'unsloth/Qwen3-4B'\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", choices=["4b", "4ep"], required=True)
    a = ap.parse_args()
    nb = json.loads((ROOT / "notebooks/pakaddress_kaggle.ipynb").read_text(encoding="utf-8"))
    for c in nb["cells"]:
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if a.name == "4ep":
            src = src.replace("os.environ.get('PAK_EPOCHS', '3')", "os.environ.get('PAK_EPOCHS', '4')")
        else:
            src = src.replace("os.environ.get('PAK_EPOCHS', '3')", "os.environ.get('PAK_EPOCHS', '2')")
            src = src.replace("batch_size=16, grad_accum=1", "batch_size=8, grad_accum=2")
            src = src.replace("PakAddress 1.7B", "PakAddress 4B")
            src = src.replace("## 6. Fine-tune Qwen3-1.7B", "## 6. Fine-tune Qwen3-4B")
            src = src.replace("3. Qwen3-1.7B + PakAddress LoRA", "3. Qwen3-4B + PakAddress LoRA")
            src = src.replace("# PakAddress: a 1.7B Qwen", "# PakAddress: a 4B Qwen")
            src = src.replace(
                "model.save_pretrained_gguf(str(OUT / 'gguf'), tok, quantization_method='q4_k_m')",
                "# 4B merged weights + f16 GGUF are ~16 GB: export on /tmp, keep only the Q4 file in the output\n"
                "model.save_pretrained_gguf('/tmp/gguf', tok, quantization_method='q4_k_m')\n"
                "import shutil\n(OUT / 'gguf_gguf').mkdir(parents=True, exist_ok=True)\n"
                "for p in Path('/tmp').rglob('*.gguf'):\n"
                "    if 'Q4_K_M' in p.name.upper(): shutil.copy(p, OUT / 'gguf_gguf' / p.name)")
            if src.startswith("FastLanguageModel.for_training(model)"):
                src = RELOAD_4B + src
            src = src.replace("for name in ['test_real', 'dev_real']:\n    t0 = time.time(); outs = []",
                              "for name in ['test_real']:  # 4B on CPU is slow; dev_real selection uses the GPU rows\n"
                              "    t0 = time.time(); outs = []")
            src = src.replace("add_postcheck('PakAddress 4B GGUF Q4_K_M (CPU)', ['test_real', 'dev_real'])",
                              "add_postcheck('PakAddress 4B GGUF Q4_K_M (CPU)', ['test_real'])")
        c["source"] = src
    full = json.dumps(nb)
    if a.name == "4b":
        for must in ["unsloth/Qwen3-4B', max_seq_length", "batch_size=8, grad_accum=2", "for name in ['test_real']:",
                     "'PAK_EPOCHS', '2'", "PakAddress 4B (LoRA)", "save_pretrained_gguf('/tmp/gguf'"]:
            assert must in full, must
        assert "PakAddress 1.7B" not in full
        slug, title = "pakaddress-qwen3-4b-finetune", "PakAddress Qwen3-4B finetune"
    else:
        assert "'PAK_EPOCHS', '4'" in full
        slug, title = "pakaddress-qwen3-1-7b-finetune-4ep", "PakAddress Qwen3-1.7B finetune 4ep"
    out = ROOT / f"kaggle/kernel_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pakaddress_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = json.loads((ROOT / "kaggle/kernel_b/kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(id=f"abdulrahmanazam1/{slug}", title=title)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
