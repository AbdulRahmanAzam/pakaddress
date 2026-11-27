"""Charts for the README / showcase from the Kaggle run.json (and optional laptop results).

  python scripts/make_charts.py --run kaggle/out_v2/out/run.json --laptop results/laptop_v2_test_real.json
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["rule-parser", "Qwen3-1.7B base", "Qwen3-4B base", "PakAddress 1.7B (LoRA)",
         "PakAddress 1.7B GGUF Q4_K_M (CPU)"]
LABEL = {"rule-parser": "Rule parser\n(pk-address-parser)", "Qwen3-1.7B base": "Qwen3-1.7B\nbase",
         "Qwen3-4B base": "Qwen3-4B\nbase", "PakAddress 1.7B (LoRA)": "PakAddress 1.7B\n(fine-tuned)",
         "PakAddress 1.7B GGUF Q4_K_M (CPU)": "PakAddress\nGGUF Q4 on CPU"}
COLOR = {"rule-parser": "#9aa5a0", "Qwen3-1.7B base": "#b9c4d6", "Qwen3-4B base": "#7d93b8",
         "PakAddress 1.7B (LoRA)": "#0b6e4f", "PakAddress 1.7B GGUF Q4_K_M (CPU)": "#3fae86"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--laptop", default="")
    ap.add_argument("--out", default=str(ROOT / "charts"))
    a = ap.parse_args()
    res = json.loads(Path(a.run).read_text(encoding="utf-8"))["results"]
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    def get(system, split, metric):
        v = res.get(f"{system} | {split}")
        return None if v is None else 100 * v[metric]

    # 1. headline: admin_exact on test_real
    systems = [s for s in ORDER if get(s, "test_real", "admin_exact") is not None]
    vals = [get(s, "test_real", "admin_exact") for s in systems]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.bar([LABEL[s] for s in systems], vals, color=[COLOR[s] for s in systems])
    ax.bar_label(bars, fmt="%.1f%%", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("city + tehsil + district + province all correct (%)")
    ax.set_title("317 real customer-typed Pakistani addresses (held out, hand-labeled)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out / "01-headline-test-real.png", dpi=150)
    plt.close()

    # 2. per field
    metrics = [("city_acc", "City"), ("district_acc", "District"), ("province_acc", "Province"),
               ("tehsil_acc", "Tehsil"), ("all_exact", "All 8 fields")]
    show = [s for s in ["Qwen3-1.7B base", "Qwen3-4B base", "PakAddress 1.7B (LoRA)"] if s in systems]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    w = 0.8 / len(show)
    for i, s in enumerate(show):
        xs = [j + i * w for j in range(len(metrics))]
        b = ax.bar(xs, [get(s, "test_real", m) for m, _ in metrics], w, label=LABEL[s].replace("\n", " "),
                   color=COLOR[s])
        ax.bar_label(b, fmt="%.0f", fontsize=8)
    ax.set_xticks([j + w * (len(show) - 1) / 2 for j in range(len(metrics))], [n for _, n in metrics])
    ax.set_ylim(0, 105)
    ax.set_ylabel("% correct on test_real")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Field accuracy on real addresses", fontsize=11)
    plt.tight_layout()
    plt.savefig(out / "02-fields-test-real.png", dpi=150)
    plt.close()

    # 3. all sets
    splits = [("test_real", "test_real (317 real)"), ("dev_real", "dev_real (119 real)"),
              ("test_synth", "test_synth (synthetic)")]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    show = [s for s in ["rule-parser", "Qwen3-1.7B base", "Qwen3-4B base", "PakAddress 1.7B (LoRA)"] if s in systems]
    w = 0.8 / len(show)
    for i, s in enumerate(show):
        xs = [j + i * w for j in range(len(splits))]
        ys = [get(s, sp, "admin_exact") or 0 for sp, _ in splits]
        b = ax.bar(xs, ys, w, label=LABEL[s].replace("\n", " "), color=COLOR[s])
        ax.bar_label(b, labels=[f"{y:.0f}" if get(s, sp, "admin_exact") is not None else "n/a"
                                for y, (sp, _) in zip(ys, splits)], fontsize=8)
    ax.set_xticks([j + w * (len(show) - 1) / 2 for j in range(len(splits))], [n for _, n in splits])
    ax.set_ylim(0, 100)
    ax.set_ylabel("admin_exact (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out / "03-all-sets.png", dpi=150)
    plt.close()

    if a.laptop:
        lap = json.loads(Path(a.laptop).read_text(encoding="utf-8"))
        print("laptop:", lap["label"], round(100 * lap["scores"]["admin_exact"], 1), lap["latency_s"])
    print("charts in", out, sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
