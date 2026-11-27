"""Score a locally served model (llama-server / Ollama, OpenAI-compatible) on the real test set.

  python scripts/eval_local.py --url http://127.0.0.1:8080/v1/chat/completions --set test_real \
         --label "PakAddress GGUF Q4_K_M, laptop CPU" --out results/laptop_test_real.json

Standard library only. Records per-address latency and the server's reported tokens/s.
"""
import argparse
import json
import platform
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pakaddress.prompt import SYSTEM_PROMPT  # noqa: E402
from pakaddress.scoring import Aliases, score  # noqa: E402


def ask(url, model, text, max_tokens):
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": text}],
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return r["choices"][0]["message"]["content"], time.time() - t0, r.get("timings", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="pakaddress")
    ap.add_argument("--set", default="test_real", choices=["test_real", "dev_real"])
    ap.add_argument("--label", default="local")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "data" / f"{a.set}.jsonl", encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    outs, lat, tps = [], [], []
    for i, r in enumerate(rows):
        o, dt, tm = ask(a.url, a.model, r["text"], a.max_tokens)
        outs.append(o)
        lat.append(dt)
        if tm.get("predicted_per_second"):
            tps.append(tm["predicted_per_second"])
        if i < 3 or (i + 1) % 50 == 0:
            print(f"[{i + 1}/{len(rows)}] {dt:.2f}s  {r['text'][:50]!r} -> {o[:120]}", flush=True)
    s, per = score([r["gold"] for r in rows], outs, Aliases(ROOT / "data"))
    lat_sorted = sorted(lat)
    report = {"label": a.label, "set": a.set, "n": len(rows), "scores": s,
              "latency_s": {"mean": sum(lat) / len(lat), "p50": lat_sorted[len(lat) // 2],
                            "p95": lat_sorted[int(len(lat) * 0.95) - 1]},
              "gen_tokens_per_s": (sum(tps) / len(tps)) if tps else None,
              "machine": {"platform": platform.platform(), "processor": platform.processor()},
              "outputs": [{"id": r["id"], "text": r["text"], "output": o, "ok": p}
                          for r, o, p in zip(rows, outs, per)]}
    print(json.dumps({k: v for k, v in report.items() if k != "outputs"}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
