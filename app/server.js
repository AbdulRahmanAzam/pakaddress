// PakAddress local demo: zero dependencies, Node 18+.
// Talks to a local OpenAI-compatible server (llama.cpp `llama-server` or Ollama). Nothing leaves the machine.
//   LLM_URL   default http://127.0.0.1:8080/v1/chat/completions  (llama-server)
//             Ollama: http://127.0.0.1:11434/v1/chat/completions with LLM_MODEL=pakaddress
//   PORT      default 3000
const http = require("http");
const fs = require("fs");
const path = require("path");

const LLM_URL = process.env.LLM_URL || "http://127.0.0.1:8080/v1/chat/completions";
const LLM_MODEL = process.env.LLM_MODEL || "pakaddress";
const PORT = Number(process.env.PORT || 3000);
const FIELDS = ["house", "street", "area", "city", "tehsil", "district", "province", "landmark"];
const SYSTEM_PROMPT =
  "You parse Pakistani delivery addresses written in English, Roman Urdu or Urdu. " +
  "Return only one JSON object with exactly these keys: house, street, area, city, tehsil, district, " +
  "province, landmark. Use null when a value is missing. Rules: city is the most specific settlement " +
  "(city, town, village or chak); tehsil only when the text states it; district is the stated district " +
  "or the district the city is in; province is one of Punjab, Sindh, Khyber Pakhtunkhwa, Balochistan, " +
  "Islamabad Capital Territory, Gilgit-Baltistan, Azad Kashmir, or null outside Pakistan. " +
  "Fix spelling and write place names in standard English spelling.";

// ---- gazetteer check (same logic as pakaddress/postcheck.py) ----
const key = (s) => String(s ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");
let GAZ = null;
try {
  const d = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "data", "places.json"), "utf8"));
  const byKey = new Map();
  for (const p of d.places) for (const a of [p.name, ...p.aliases]) if (!byKey.has(key(a))) byKey.set(key(a), p);
  const dkeys = new Map(Object.keys(d.district_province).map((k) => [key(k), k]));
  GAZ = { byKey, keys: [...byKey.keys()], dkeys, dprov: d.district_province };
} catch { console.warn("data/places.json not found: gazetteer check off"); }

function ratio(a, b) { // difflib-like similarity: 2*matches/len, via LCS on characters
  const m = a.length, n = b.length; if (!m || !n) return 0;
  const dp = Array(n + 1).fill(0);
  for (let i = 1; i <= m; i++) { let prev = 0; for (let j = 1; j <= n; j++) { const t = dp[j]; dp[j] = a[i - 1] === b[j - 1] ? prev + 1 : Math.max(dp[j], dp[j - 1]); prev = t; } }
  return (2 * dp[n]) / (m + n);
}
function findPlace(name) {
  const k = key(name); if (!k || !GAZ) return null;
  if (GAZ.byKey.has(k)) return GAZ.byKey.get(k);
  if (k.length < 5) return null;
  const scored = GAZ.keys.filter((c) => Math.abs(c.length - k.length) <= 3).map((c) => [ratio(k, c), c]).sort((x, y) => y[0] - x[0]);
  if (!scored.length || scored[0][0] < 0.86) return null;
  if (scored.length > 1 && scored[1][0] >= 0.86 && GAZ.byKey.get(scored[0][1]) !== GAZ.byKey.get(scored[1][1]) && scored[0][0] - scored[1][0] <= 0.04) return null;
  return GAZ.byKey.get(scored[0][1]);
}
function postcheck(text, a) {
  if (!a || !GAZ) return a;
  const out = { ...a }, tkey = key(text);
  const p = out.city ? findPlace(out.city) : null;
  if (p) {
    out.city = p.name;
    if (p.district && out.district !== p.district && !(out.district && key(out.district) && tkey.includes(key(out.district)))) out.district = p.district;
  }
  if (out.district && GAZ.dkeys.has(key(out.district))) { out.district = GAZ.dkeys.get(key(out.district)); out.province = GAZ.dprov[out.district]; }
  return out;
}

function parseReply(text) {
  const t = String(text || "").replace(/<think>[\s\S]*?<\/think>/g, "");
  const i = t.indexOf("{"), j = t.lastIndexOf("}");
  if (i < 0 || j < 0) return null;
  try { return JSON.parse(t.slice(i, j + 1)); } catch { return null; }
}

// Courier rule: a parcel can be routed when city and province are known; doorstep delivery also needs
// a house or street or area for addresses inside big cities.
const BIG = new Set(["Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Peshawar", "Multan",
  "Hyderabad", "Quetta", "Gujranwala", "Sialkot"]);
function check(a) {
  const issues = [];
  if (!a) return ["model reply was not JSON"];
  if (!a.city && !a.district) issues.push("no city or district");
  if (!a.province) issues.push("province unknown");
  if (a.city && BIG.has(a.city) && !a.house && !a.street && !a.area) issues.push(`only "${a.city}": ask for area/street`);
  return issues;
}

async function parseOne(text) {
  const t0 = Date.now();
  const res = await fetch(LLM_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: LLM_MODEL, temperature: 0, max_tokens: 160,
      messages: [{ role: "system", content: SYSTEM_PROMPT }, { role: "user", content: text }],
      chat_template_kwargs: { enable_thinking: false },
    }),
  });
  if (!res.ok) throw new Error(`LLM server ${res.status}: ${await res.text()}`);
  const data = await res.json();
  const raw = data.choices?.[0]?.message?.content ?? "";
  const obj = parseReply(raw);
  const fields = obj ? postcheck(text, Object.fromEntries(FIELDS.map((f) => [f, obj[f] ?? null]))) : null;
  return { input: text, fields, issues: check(fields), raw, ms: Date.now() - t0 };
}

function send(res, code, body, type = "application/json") {
  res.writeHead(code, { "Content-Type": type });
  res.end(typeof body === "string" ? body : JSON.stringify(body));
}

http.createServer(async (req, res) => {
  try {
    if (req.method === "GET" && (req.url === "/" || req.url === "/index.html")) {
      return send(res, 200, fs.readFileSync(path.join(__dirname, "index.html"), "utf8"), "text/html; charset=utf-8");
    }
    if (req.method === "POST" && req.url === "/api/parse") {
      let body = "";
      for await (const chunk of req) body += chunk;
      const { lines } = JSON.parse(body || "{}");
      const list = (Array.isArray(lines) ? lines : []).map((s) => String(s).trim()).filter(Boolean).slice(0, 500);
      const out = [];
      for (const line of list) out.push(await parseOne(line)); // sequential: one small model, one CPU
      return send(res, 200, { results: out });
    }
    send(res, 404, { error: "not found" });
  } catch (e) {
    send(res, 500, { error: String(e.message || e) });
  }
}).listen(PORT, "127.0.0.1", () => {
  console.log(`PakAddress demo on http://127.0.0.1:${PORT}  (model server: ${LLM_URL})`);
});
