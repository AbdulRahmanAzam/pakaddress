"""Run the Qwen3-4B variant of the Kaggle notebook on a Modal A100 and keep the executed notebook.

The notebook is kaggle/kernel_4b/pakaddress_kaggle.ipynb (made by scripts/make_variant.py --name 4b), with:
  - Kaggle paths mapped to /data_in (the same dataset files) and /work,
  - the untouched base-model cells skipped (their scores are already in the Kaggle 4B run log),
  - the CPU GGUF scoring cell skipped (the GGUF is scored on a laptop with scripts/eval_local.py),
  - UNSLOTH_LORA_FOLD_GENERATE=0, which avoids the out-of-memory crash of the Kaggle 4B run.

  python ~/.claude/tools/modal_budget.py --profile mufeez-hanif123 --cap 17.6 run --gpu-rate 2.5 --max-usd 5 \
      --app-name pakaddress-4b -- modal run scripts/modal_4b.py
  modal volume get pakaddress-4b-out / kaggle/out_modal4b
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("pakaddress-4b")
vol = modal.Volume.from_name("pakaddress-4b-out", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "cmake", "curl", "libcurl4-openssl-dev", "git")
    .pip_install("unsloth", "nbclient", "nbformat", "ipykernel", "pandas", "matplotlib")
    .env({"UNSLOTH_LORA_FOLD_GENERATE": "0", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(ROOT / "kaggle/dataset"), "/data_in/pakaddress-data")
)

SKIP_START = ("!nvidia-smi", "def free(*objs)", "model, tok = FastLanguageModel.from_pretrained(CFG['base_model']",
              "import matplotlib.pyplot", "del trainer; gc.collect()")


def patched_notebook():
    nb = json.loads((ROOT / "kaggle/kernel_4b/pakaddress_kaggle.ipynb").read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        if src.startswith(SKIP_START):
            src = "# skipped on Modal (see scripts/modal_4b.py)"
        src = src.replace("%pip install -q unsloth\n%pip uninstall -y -q mslk\n", "")
        src = src.replace("/kaggle/input", "/data_in").replace("/kaggle/working", "/work")
        src = src.replace("del model; gc.collect(); torch.cuda.empty_cache()\nmodel, tok = FastLanguageModel",
                          "model, tok = FastLanguageModel")
        src = src.replace("'export_seconds': EXPORT_SECONDS,", "'export_seconds': EXPORT_SECONDS, 'platform': 'Modal',")
        src = src.replace("B = OUTPUTS[('Qwen3-1.7B base', 'test_real')]",
                          "B = ['(base outputs are in the Kaggle run)'] * len(EVAL['test_real'])")
        c["source"] = src
        c["outputs"], c["execution_count"] = [], None
    return nb


@app.function(image=image, gpu="A100-80GB", timeout=2 * 3600, max_containers=1, volumes={"/out": vol})
def run(nb_json: str):
    import os, shutil, nbformat
    from nbclient import NotebookClient
    os.makedirs("/work", exist_ok=True)
    nb = nbformat.reads(nb_json, as_version=4)
    try:
        NotebookClient(nb, timeout=3 * 3600, kernel_name="python3", resources={"metadata": {"path": "/work"}}).execute()
    finally:
        nbformat.write(nb, "/out/pakaddress_4b_modal.ipynb")
        for p in Path("/work/out").glob("*"):
            if p.is_file():
                shutil.copy(p, "/out/" + p.name)
        if Path("/work/out/pakaddress-lora").exists():
            shutil.copytree("/work/out/pakaddress-lora", "/out/pakaddress-lora", dirs_exist_ok=True)
        for p in Path("/work/out/gguf_gguf").glob("*.gguf"):
            shutil.copy(p, "/out/" + p.name)
        vol.commit()


@app.local_entrypoint()
def main():
    nb = patched_notebook()
    full = json.dumps(nb)
    assert "/kaggle" not in full and "PAK_EPOCHS', '2'" in full
    run.remote(json.dumps(nb))
    print("done; fetch with: modal volume get pakaddress-4b-out / kaggle/out_modal4b")
