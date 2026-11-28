"""Record the demo video: title card, live parsing in the local app, held-out results, end card.

Needs llama-server on :8080 and `node app/server.js` on :3000. Writes demo/pakaddress_demo.mp4.
  python scripts/record_demo.py
"""
import base64
import shutil
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo"
W, H = 1280, 720
ADDRESSES = [
    "zila toba tak sing tahseel gojjra",
    "Teh.. Bhalwal. Distic.. Sargodha.",
    "City Warburton DIST nenkana saab",
    "house 12 gali 4 near jamia masjid samanabad lahore",
    "District mansehra City shinkiari",
    "گلشن اقبال کراچی",
]
CARD = """<html><body style="margin:0;width:{w}px;height:{h}px;display:flex;align-items:center;justify-content:center;
background:#0f1412;color:#e7ece9;font-family:'Segoe UI',system-ui,sans-serif;text-align:center">
<div style="max-width:1050px">{body}</div></body></html>"""
CAPTION_JS = """t => { let d = document.getElementById('cap');
 if (!d) { d = document.createElement('div'); d.id = 'cap';
  d.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);background:rgba(10,20,15,.88);color:#fff;' +
   'font:600 24px Segoe UI,sans-serif;padding:12px 22px;border-radius:10px;z-index:99;max-width:1150px;text-align:center';
  document.body.appendChild(d); }
 d.textContent = t; d.style.display = t ? 'block' : 'none'; }"""


def card(page, body, seconds):
    page.set_content(CARD.format(w=W, h=H, body=body))
    page.wait_for_timeout(int(seconds * 1000))


def main():
    vids = OUT / "raw"
    shutil.rmtree(vids, ignore_errors=True)
    vids.mkdir(parents=True)
    chart = base64.b64encode((ROOT / "charts/01-headline-test-real.png").read_bytes()).decode()
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": W, "height": H}, record_video_dir=str(vids),
                            record_video_size={"width": W, "height": H}, color_scheme="light")
        page = ctx.new_page()
        card(page, "<div style='font-size:64px;font-weight:700'>PakAddress</div>"
                   "<div style='font-size:30px;margin-top:18px;color:#9fd8bf'>Messy Pakistani addresses &rarr; clean JSON</div>"
                   "<div style='font-size:24px;margin-top:26px;color:#aab5af'>Fine-tuned Qwen3-1.7B &middot; 1.1 GB &middot; "
                   "runs offline on a laptop CPU</div>", 4)
        page.goto("http://127.0.0.1:3000")
        page.add_style_tag(content="main{max-width:1240px} textarea{min-height:170px}")
        cap = lambda t: page.evaluate(CAPTION_JS, t)
        cap("This is how customers really type addresses. Couriers have to route them.")
        page.fill("#inp", "")
        page.wait_for_timeout(600)
        for i, a in enumerate(ADDRESSES):
            page.type("#inp", a, delay=28 if a.isascii() else 60)
            if i < len(ADDRESSES) - 1:
                page.keyboard.press("Enter")
        page.wait_for_timeout(800)
        cap("Typos, Roman Urdu, landmarks, Urdu script. One click.")
        page.click("#go")
        t0 = time.time()
        cap("Parsing on this laptop's CPU, no internet, no GPU...")
        page.wait_for_function("document.querySelectorAll('#tbl tbody tr').length >= %d && "
                               "!document.querySelector('#go').disabled" % len(ADDRESSES), timeout=180000)
        print("parse took", round(time.time() - t0, 1), "s")
        page.evaluate("() => { const d = document.getElementById('cap'); d.style.bottom = 'auto'; d.style.top = '14px'; }")
        cap("City, tehsil, district and province filled in and spelled correctly.")
        page.wait_for_timeout(5500)
        page.mouse.wheel(0, 260)
        page.wait_for_timeout(2500)
        cap("Download the cleaned CSV for your courier.")
        page.wait_for_timeout(2500)
        cap("")
        card(page, f"<div style='font-size:30px;font-weight:700;margin-bottom:10px'>317 real customer addresses the model never saw</div>"
                   f"<img src='data:image/png;base64,{chart}' style='max-width:1050px;max-height:560px;background:#fff;border-radius:8px'>",
             9)
        card(page, "<div style='font-size:40px;font-weight:700'>All 4 admin fields right</div>"
                   "<div style='font-size:34px;margin-top:24px;line-height:1.7'>Qwen3-1.7B untouched: <b>18.6%</b><br>"
                   "Qwen3-4B untouched: <b>24.3%</b><br><span style='color:#3fbf8f'>PakAddress on a laptop CPU: <b>71.9%</b></span></div>"
                   "<div style='font-size:22px;margin-top:26px;color:#aab5af'>Trained with Unsloth on a free Kaggle T4 &middot; "
                   "every score re-computed in a public notebook</div>", 7)
        card(page, "<div style='font-size:34px;font-weight:700'>github.com/AbdulRahmanAzam/pakaddress</div>"
                   "<div style='font-size:26px;margin-top:18px;color:#9fd8bf'>huggingface.co/AbdulRahmanAzam/pakaddress-qwen3-1.7b-gguf</div>"
                   "<div style='font-size:26px;margin-top:30px;color:#aab5af'>#QwenLocalHackathon</div>", 4)
        ctx.close()
        b.close()
    webm = next(vids.glob("*.webm"))
    mp4 = OUT / "pakaddress_demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-r", "30", "-movflags", "+faststart", str(mp4)], check=True)
    print("wrote", mp4)


if __name__ == "__main__":
    main()
