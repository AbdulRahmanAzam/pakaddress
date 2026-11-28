# Demo video script (about 75 seconds) and LinkedIn post

## Before recording

1. `tools/llamacpp/bin/llama-server.exe -m models/pakaddress-qwen3-1.7b-Q4_K_M.gguf --port 8080 -c 2048 --jinja --temp 0 -t 8`
2. `node app/server.js`, then open http://127.0.0.1:3000
3. Turn Wi-Fi off before recording, so the video shows it works offline.

## Shots

| Time | On screen | Say (or caption) |
| --- | --- | --- |
| 0-8 s | Paste `zila toba tak sing tahseel gojjra` | "This is how Pakistani customers type addresses. Couriers send these parcels to the wrong city." |
| 8-20 s | Click Parse; JSON shows Gojra / Toba Tek Singh / Punjab | "PakAddress, a fine-tuned Qwen3-1.7B, fixes the spelling and fills in district and province." |
| 20-35 s | Paste 5 more lines: `Teh.. Bhalwal. Distic.. Sargodha.`, `City Warburton DIST nenkana saab`, `house 12 gali 4 near jamia masjid samanabad lahore`, `District mansehra City shinkiari`, an Urdu line | "Roman Urdu, typos, landmarks, Urdu script." |
| 35-45 s | Show the Wi-Fi-off icon and Task Manager (llama-server about 1 GB, CPU only) | "Fully offline on my laptop CPU. 1.1 GB, about 2.5 seconds per address, no GPU." |
| 45-60 s | Show `charts/01-headline-test-real.png` | "On 317 real customer addresses we held out: base model 18.6%, Qwen3-4B 24.3%, ours 71.9%." |
| 60-75 s | Show the Kaggle notebook score table, then the CSV download in the app | "Trained on a free Kaggle T4 with Unsloth. Every score is in the public notebook." |

## LinkedIn post (attach the video; type @ to tag both accounts)

Option A (number first):

> A 1.1 GB model on my laptop now reads Pakistani addresses better than a model 2.4x its size.
>
> Customers type things like "zila toba tak sing tahseel gojjra". Couriers need: Gojra, Toba Tek Singh, Punjab. Get it wrong and the cash-on-delivery parcel comes back.
>
> I fine-tuned Qwen3-1.7B with Unsloth on a free Kaggle T4. On 317 real customer-typed addresses it never saw:
> • untouched Qwen3-1.7B: 18.6% fully correct
> • untouched Qwen3-4B: 24.3%
> • PakAddress: 71.9%, offline on a laptop CPU, about 2.5 s per address
>
> It still struggles with rare villages and Urdu script. Notebook, code and model are linked in the comments.
>
> Built for the Qwen Local Hackathon. Thanks @M Junaid and @Qwen Pakistan for running it.
>
> #QwenLocalHackathon

Other first lines to try:

- Mid-scene: "Teh.. Bhalwal. Distic.. Sargodha. That is a real address a customer typed, and a courier has to route it."
- Claim: "You don't need a cloud API to clean your customers' addresses. A 1.1 GB model on a laptop does it."
