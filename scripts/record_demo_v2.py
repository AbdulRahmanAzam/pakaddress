"""Demo video v2: animated motion-graphics scenes around the live app recording.

Needs llama-server on :8080 and `node app/server.js` on :3000. Writes demo/pakaddress_demo_v2.mp4.
  python scripts/record_demo_v2.py
"""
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

BASE = """<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=JetBrains+Mono:wght@500&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0}
body{width:%dpx;height:%dpx;overflow:hidden;background:radial-gradient(ellipse at 30%% 20%%,#123a2c 0%%,#0b1411 55%%,#070c0a 100%%);
 color:#e9f1ec;font-family:Inter,'Segoe UI',sans-serif;position:relative}
.grid{position:absolute;inset:-80px;background-image:linear-gradient(rgba(80,200,150,.07) 1px,transparent 1px),
 linear-gradient(90deg,rgba(80,200,150,.07) 1px,transparent 1px);background-size:48px 48px;animation:pan 20s linear infinite}
@keyframes pan{to{transform:translate(48px,48px)}}
.glow{position:absolute;width:520px;height:520px;border-radius:50%%;background:radial-gradient(circle,rgba(63,191,143,.25),transparent 70%%);
 animation:float 6s ease-in-out infinite alternate}
@keyframes float{from{transform:translate(-60px,-30px)}to{transform:translate(60px,30px)}}
.c{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center}
.up{opacity:0;transform:translateY(30px);animation:up .7s cubic-bezier(.2,.8,.2,1) forwards}
@keyframes up{to{opacity:1;transform:none}}
.pop{opacity:0;transform:scale(.6);animation:pop .6s cubic-bezier(.3,1.6,.5,1) forwards}
@keyframes pop{to{opacity:1;transform:none}}
.mono{font-family:'JetBrains Mono',Consolas,monospace}
.accent{color:#3fd69b}
%s
</style></head><body><div class="grid"></div><div class="glow" style="left:%dpx;top:%dpx"></div>%s</body></html>"""


def scene(page, css, body, seconds, glow=(380, 100), script=""):
    page.set_content(BASE % (W, H, css, glow[0], glow[1], body) + (f"<script>{script}</script>" if script else ""),
                     wait_until="networkidle")
    page.wait_for_timeout(int(seconds * 1000))


INTRO_CSS = """
.chip{position:absolute;padding:10px 18px;border:1px solid rgba(255,120,120,.45);background:rgba(60,20,20,.55);color:#ffb3b3;
 border-radius:10px;font-size:22px;opacity:0;animation:chip 3.2s ease forwards}
@keyframes chip{0%{opacity:0;transform:scale(.8) rotate(var(--r))}12%{opacity:1;transform:scale(1) rotate(var(--r))}
 70%{opacity:1;filter:blur(0)}100%{opacity:0;filter:blur(8px);transform:scale(.9) translateY(-20px) rotate(var(--r))}}
.title{font-size:96px;font-weight:800;letter-spacing:-2px;opacity:0;animation:pop .8s 3s cubic-bezier(.3,1.6,.5,1) forwards}
.bar{height:6px;width:0;background:linear-gradient(90deg,#3fd69b,#9ff0cf);border-radius:3px;margin:14px auto;animation:sweep .8s 3.5s ease forwards}
@keyframes sweep{to{width:420px}}
"""
chips = [("zila toba tak sing tahseel gojjra", 90, 110, -4, 0), ("Teh.. Bhalwal. Distic.. Sargodha.", 700, 90, 3, .25),
         ("City Warburton DIST nenkana saab", 140, 520, 2, .5), ("near jamia masjid samanabad lhr", 720, 560, -3, .75),
         ("District mansehra City shinkiari", 420, 300, 1, 1.0), ("گلشن اقبال کراچی", 980, 330, -2, 1.2),
         ("gojra tobateksing", 120, 330, 4, 1.4), ("mohallah islampura, sahiwl", 560, 440, -1, 1.6)]
INTRO = "".join(f"<div class='chip mono' style='left:{x}px;top:{y}px;--r:{r}deg;animation-delay:{d}s'>{t}</div>"
                for t, x, y, r, d in chips) + """
<div class="c"><div class="title">Pak<span class="accent">Address</span></div><div class="bar"></div>
<div class="up" style="font-size:30px;animation-delay:3.8s">Messy Pakistani addresses &rarr; clean JSON</div>
<div class="up" style="font-size:22px;color:#9fb3a9;margin-top:14px;animation-delay:4.2s">
Fine-tuned Qwen3-1.7B &middot; 1.1 GB &middot; offline on a laptop CPU</div></div>"""

XF_CSS = """
.wrap{display:flex;align-items:center;gap:30px}
.box{background:rgba(15,30,24,.85);border:1px solid rgba(63,214,155,.3);border-radius:16px;padding:28px 32px;text-align:left;
 box-shadow:0 20px 60px rgba(0,0,0,.4)}
.in{width:560px;font-size:24px;color:#ffb3b3}
.type{display:inline-block;overflow:hidden;white-space:nowrap;width:0;border-right:3px solid #ffb3b3;vertical-align:bottom;
 animation:type 1.6s steps(33) .6s forwards,blink .6s step-end infinite}
@keyframes type{to{width:33ch}} @keyframes blink{50%{border-color:transparent}}
.arrow{font-size:64px;color:#3fd69b;opacity:0;animation:pop .5s 2.3s forwards,nudge 1s 2.8s ease-in-out infinite}
@keyframes nudge{50%{transform:translateX(10px)}}
.out{width:500px;font-size:22px;line-height:1.8;white-space:nowrap}
.row{opacity:0;transform:translateX(-20px);animation:up .5s forwards}
.k{color:#7fa596} .v{color:#3fd69b;font-weight:600}
.lbl{font-size:16px;letter-spacing:3px;color:#7fa596;margin-bottom:12px;text-transform:uppercase}
.fix{position:relative} .fix:after{content:'';position:absolute;left:0;bottom:2px;height:3px;width:0;background:#3fd69b;
 animation:sweep2 .5s forwards;animation-delay:inherit} @keyframes sweep2{to{width:100%}}
"""
XF_ROWS = [("city", "Gojra"), ("tehsil", "Gojra"), ("district", "Toba Tek Singh"), ("province", "Punjab")]
XF = """<div class="c"><div class="up" style="font-size:34px;font-weight:800;margin-bottom:34px">What a customer types
 &nbsp;vs&nbsp; <span class="accent">what a courier needs</span></div><div class="wrap">
<div class="box in mono"><div class="lbl">Customer typed</div><span class="type">zila toba tak sing tahseel gojjra</span></div>
<div class="arrow">&#10140;</div><div class="box out mono"><div class="lbl">PakAddress JSON</div>{""" + "".join(
    f"<div class='row' style='animation-delay:{2.7 + .35 * i}s'>&nbsp;&nbsp;<span class='k'>\"{k}\"</span>: "
    f"<span class='v'>\"{v}\"</span>,</div>" for i, (k, v) in enumerate(XF_ROWS)) + "}</div></div>" + \
    "<div class='up' style='font-size:22px;color:#9fb3a9;margin-top:30px;animation-delay:4.4s'>Spelling fixed. Missing district " \
    "and province filled in.</div></div>"

CHART_CSS = """
.chart{display:flex;align-items:flex-end;gap:70px;height:360px;margin-top:30px}
.col{display:flex;flex-direction:column;align-items:center;width:200px}
.b{width:150px;height:0;border-radius:12px 12px 4px 4px;animation:grow 1.6s cubic-bezier(.2,.8,.2,1) forwards}
@keyframes grow{to{height:var(--h)}}
.n{font-size:44px;font-weight:800;margin-bottom:10px}
.l{font-size:20px;color:#9fb3a9;margin-top:14px;height:52px}
.axis{width:760px;height:2px;background:rgba(255,255,255,.25)}
"""
BARS = [(18.6, "Qwen3-1.7B<br>untouched", "#56635d", .6), (24.3, "Qwen3-4B<br>untouched", "#6f7f77", 1.1),
        (71.9, "<b style='color:#3fd69b'>PakAddress</b><br>laptop CPU", "linear-gradient(#5ff0b5,#1f9e6e)", 1.8)]
CHART = """<div class="c"><div class="up" style="font-size:34px;font-weight:800">317 real customer addresses
 the model <span class="accent">never saw</span></div>
<div class="up" style="font-size:21px;color:#9fb3a9;margin-top:8px;animation-delay:.3s">% with city, tehsil, district and province all correct</div>
<div class="chart">""" + "".join(
    f"<div class='col'><div class='n' data-v='{v}' data-d='{d}'>0.0%</div>"
    f"<div class='b' style='--h:{v * 4.2:.0f}px;background:{c};animation-delay:{d}s'></div></div>" for v, _, c, d in BARS) + \
    "</div><div class='axis'></div><div style='display:flex;gap:70px'>" + "".join(
    f"<div class='col'><div class='l'>{lbl}</div></div>" for _, lbl, _, _ in BARS) + "</div>" + \
    "<div class='pop' style='font-size:28px;font-weight:800;margin-top:16px;animation-delay:3.8s'>" \
    "<span class='accent'>3.9&times;</span> the base model &middot; beats a model 2.4&times; its size</div></div>"
CHART_JS = """document.querySelectorAll('.n').forEach(el=>{const v=+el.dataset.v,d=+el.dataset.d*1000;
const t0=performance.now()+d;function f(t){const p=Math.min(1,Math.max(0,(t-t0)/1600));const e=1-Math.pow(1-p,3);
el.textContent=(v*e).toFixed(1)+'%';if(p<1)requestAnimationFrame(f)}requestAnimationFrame(f)});"""

STATS_CSS = """
.g{display:grid;grid-template-columns:repeat(2,420px);gap:26px;margin-top:34px}
.s{background:rgba(15,30,24,.85);border:1px solid rgba(63,214,155,.3);border-radius:18px;padding:26px;text-align:left;
 display:flex;gap:20px;align-items:center}
.s svg{flex:none} .big{font-size:36px;font-weight:800} .sm{font-size:19px;color:#9fb3a9;margin-top:4px}
"""
ICON = {
    "disk": "<rect x='6' y='10' width='36' height='28' rx='4'/><path d='M14 10v10h20V10'/>",
    "clock": "<circle cx='24' cy='24' r='17'/><path d='M24 14v11l7 5'/>",
    "wifi": "<path d='M8 20a23 23 0 0 1 32 0M14 27a14 14 0 0 1 20 0M20 33a6 6 0 0 1 8 0'/><path d='M8 8l32 32'/>",
    "gpu": "<rect x='6' y='12' width='36' height='24' rx='3'/><circle cx='18' cy='24' r='5'/><circle cx='31' cy='24' r='5'/>",
}
STATS_ITEMS = [("disk", "1.1 GB", "Q4_K_M GGUF, runs in llama.cpp"), ("clock", "~2.5 s", "per address on a laptop CPU"),
               ("wifi", "Offline", "addresses never leave the machine"), ("gpu", "Free T4", "trained with Unsloth on Kaggle")]
STATS = "<div class='c'><div class='up' style='font-size:38px;font-weight:800'>Small enough for a <span class='accent'>" \
        "courier's laptop</span></div><div class='g'>" + "".join(
    f"<div class='s pop' style='animation-delay:{.4 + .3 * i}s'><svg width='56' height='56' viewBox='0 0 48 48' fill='none' "
    f"stroke='#3fd69b' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'>{ICON[ic]}</svg>"
    f"<div><div class='big'>{b}</div><div class='sm'>{s}</div></div></div>" for i, (ic, b, s) in enumerate(STATS_ITEMS)) + \
    "</div></div>"

END_CSS = """
.link{font-size:30px;padding:14px 28px;border-radius:12px;background:rgba(15,30,24,.85);border:1px solid rgba(63,214,155,.35);margin:10px}
.tag{font-size:40px;font-weight:800;background:linear-gradient(90deg,#3fd69b,#c9ffe9,#3fd69b);background-size:200%;
 -webkit-background-clip:text;color:transparent;animation:pop .6s 1.4s forwards,shine 2s 2s linear infinite;opacity:0}
@keyframes shine{to{background-position:-200%}}
"""
END = """<div class="c"><div class="pop" style="font-size:64px;font-weight:800">Pak<span class="accent">Address</span></div>
<div class="link mono up" style="animation-delay:.5s">github.com/AbdulRahmanAzam/pakaddress</div>
<div class="link mono up" style="animation-delay:.8s;font-size:24px">huggingface.co/AbdulRahmanAzam/pakaddress-qwen3-1.7b-gguf</div>
<div class="up" style="font-size:22px;color:#9fb3a9;margin:18px 0 22px;animation-delay:1.1s">Code, data, scorer and every score in a public notebook</div>
<div class="tag">#QwenLocalHackathon</div></div>"""

CAPTION_JS = """t => { let d = document.getElementById('cap');
 if (!d) { d = document.createElement('div'); d.id = 'cap';
  d.style.cssText = 'position:fixed;left:50%;top:14px;transform:translateX(-50%);background:linear-gradient(90deg,#0f3d2c,#13261e);' +
   'color:#fff;font:700 24px Inter,Segoe UI,sans-serif;padding:12px 24px;border-radius:12px;z-index:99;max-width:1150px;' +
   'text-align:center;border:1px solid rgba(63,214,155,.5);box-shadow:0 10px 30px rgba(0,0,0,.35);transition:opacity .3s';
  document.body.appendChild(d); }
 d.textContent = t; d.style.opacity = t ? 1 : 0; }"""


def main():
    vids = OUT / "raw_v2"
    shutil.rmtree(vids, ignore_errors=True)
    vids.mkdir(parents=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": W, "height": H}, record_video_dir=str(vids),
                            record_video_size={"width": W, "height": H}, color_scheme="light")
        page = ctx.new_page()
        scene(page, INTRO_CSS, INTRO, 6.5)
        scene(page, XF_CSS, XF, 6.5, glow=(650, 250))
        page.goto("http://127.0.0.1:3000")
        page.add_style_tag(content="main{max-width:1240px;padding-top:70px} textarea{min-height:170px}")
        cap = lambda t: page.evaluate(CAPTION_JS, t)
        cap("Live: the real app, on this laptop's CPU")
        page.fill("#inp", "")
        page.wait_for_timeout(500)
        for i, a in enumerate(ADDRESSES):
            page.type("#inp", a, delay=22 if a.isascii() else 50)
            if i < len(ADDRESSES) - 1:
                page.keyboard.press("Enter")
        cap("Typos, Roman Urdu, landmarks, Urdu script")
        page.wait_for_timeout(900)
        page.click("#go")
        t0 = time.time()
        cap("Parsing offline: no internet, no GPU")
        page.wait_for_function("document.querySelectorAll('#tbl tbody tr').length >= %d && "
                               "!document.querySelector('#go').disabled" % len(ADDRESSES), timeout=180000)
        print("parse took", round(time.time() - t0, 1), "s")
        cap("City, tehsil, district, province: filled in and spelled right")
        page.wait_for_timeout(5000)
        page.mouse.wheel(0, 260)
        page.wait_for_timeout(2000)
        cap("Export a clean CSV for the courier")
        page.wait_for_timeout(2200)
        scene(page, CHART_CSS, CHART, 7.5, glow=(700, 300), script=CHART_JS)
        scene(page, STATS_CSS, STATS, 5.5, glow=(150, 300))
        scene(page, END_CSS, END, 5.5)
        ctx.close()
        b.close()
    webm = next(vids.glob("*.webm"))
    mp4 = OUT / "pakaddress_demo_v2.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", "-r", "30", "-movflags", "+faststart", str(mp4)], check=True)
    print("wrote", mp4)


if __name__ == "__main__":
    main()
