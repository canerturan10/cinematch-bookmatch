// Offline demo provası (Faz 5 kriteri). Çalıştırma: .\tasks.ps1 rehearse
//
// Derlenmiş arayüzü ve backend'i geçici bir veritabanıyla başlatır; ağı İKİ tarafta da keser:
//  - tarayıcı: localhost dışındaki her ad çözümlemesi başarısız olur (--host-resolver-rules),
//  - backend: loopback dışına açılan her soket hata verir.
// Sonra gerçek arayüzde film ve kitap akışını, geçmişi, geri almayı ve jüri modunu dener.
// Adımlardan biri başarısızsa çıkış kodu 1'dir. Ekran görüntüleri: PROVA_DIR ya da geçici klasör.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const FRONTEND = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ROOT = resolve(FRONTEND, "..");
const WEB = "http://localhost:5173";
const API = "http://localhost:8000";
const tmp = mkdtempSync(join(tmpdir(), "cinematch-prova-"));
const shots = process.env.PROVA_DIR ?? join(tmpdir(), "cinematch-prova");
mkdirSync(shots, { recursive: true });
const children = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const find = (paths, what) => {
  const p = paths.find((x) => existsSync(x));
  if (!p) throw new Error(`${what} bulunamadı`);
  return p;
};

async function until(fn, what, ms = 60000) {
  const end = Date.now() + ms;
  let last;
  while (Date.now() < end) {
    try {
      last = await fn();
      if (last) return last;
    } catch (e) {
      last = e.message;
    }
    await sleep(150);
  }
  throw new Error(`Zaman aşımı: ${what} (son: ${last})`);
}

const portFree = (port) =>
  new Promise((ok) => {
    const s = net.connect(port, "localhost");
    s.once("connect", () => (s.destroy(), ok(false)));
    s.once("error", () => ok(true));
  });

const BACKEND = `
import pathlib, socket, sys
import uvicorn
real = socket.socket.connect
def connect(self, address):
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
        print("DIS BAGLANTI DENEMESI", address, flush=True)
        raise OSError("prova: dis ag kapali")
    return real(self, address)
socket.socket.connect = connect
from backend.main import create_app
uvicorn.run(create_app(db_path=pathlib.Path(sys.argv[1])), host="127.0.0.1", port=8000, log_level="warning")
`;

function start(cmd, args, opts) {
  const p = spawn(cmd, args, { stdio: ["ignore", "pipe", "pipe"], ...opts });
  p.log = "";
  for (const s of [p.stdout, p.stderr]) s.on("data", (d) => (p.log += d));
  children.push(p);
  return p;
}

/** Küçük CDP istemcisi (ek bağımlılık yok; Node'un yerleşik WebSocket'i). */
async function openPage(port) {
  const target = await until(async () => {
    const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
    return list.find((t) => t.type === "page");
  }, "tarayıcı");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok, no) => ((ws.onopen = ok), (ws.onerror = no)));
  let id = 0;
  const pending = new Map();
  const failed = new Set();
  const urls = new Map();
  ws.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.id) {
      const { ok, no } = pending.get(m.id);
      pending.delete(m.id);
      return m.error ? no(new Error(m.error.message)) : ok(m.result);
    }
    if (m.method === "Network.requestWillBeSent") urls.set(m.params.requestId, m.params.request.url);
    if (m.method === "Network.loadingFailed" && !m.params.canceled)
      failed.add(urls.get(m.params.requestId));
  };
  const send = (method, params = {}) =>
    new Promise((ok, no) => {
      pending.set(++id, { ok, no });
      ws.send(JSON.stringify({ id, method, params }));
    });
  const js = async (expression) => {
    const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? "JS hatası");
    return r.result.value;
  };
  await send("Network.enable");
  await send("Page.enable");
  const shot = async (name, height = 900, width = 1280) => {
    await send("Emulation.setDeviceMetricsOverride", {
      width, height, deviceScaleFactor: 1, mobile: false,
    });
    const { data } = await send("Page.captureScreenshot", { captureBeyondViewport: false });
    writeFileSync(join(shots, `${name}.png`), Buffer.from(data, "base64"));
  };
  return { send, js, shot, failed, urls };
}

let passed = 0;
const step = (text) => console.log(`  ✓ ${text}`, (passed++, ""));
const assert = (cond, text) => {
  if (!cond) throw new Error(text);
  step(text);
};

async function main() {
  for (const port of [5173, 8000]) {
    if (!(await portFree(port))) throw new Error(`${port} portu dolu; çalışan api/web'i kapatın.`);
  }
  if (!existsSync(join(FRONTEND, "dist", "index.html"))) throw new Error("Önce: npm run build");
  const python = find(
    [join(ROOT, ".venv", "python.exe"), join(ROOT, ".venv", "Scripts", "python.exe")],
    ".venv",
  );
  const browser = find(
    [
      "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
      "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
      "C:/Program Files/Google/Chrome/Application/chrome.exe",
    ],
    "Edge ya da Chrome",
  );
  const backend = start(python, ["-c", BACKEND, join(tmp, "prova.db")], {
    cwd: ROOT,
    env: { ...process.env, PYTHONUTF8: "1" },
  });
  start(process.execPath, [join(FRONTEND, "node_modules", "vite", "bin", "vite.js"), "preview"], {
    cwd: FRONTEND,
  });
  const cdp = 9333;
  start(browser, [
    "--headless=new",
    `--remote-debugging-port=${cdp}`,
    `--user-data-dir=${join(tmp, "profil")}`,
    "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE localhost , EXCLUDE 127.0.0.1",
    "--no-first-run",
    "--window-size=1280,900",
    "about:blank",
  ]);
  await until(async () => (await fetch(`${API}/health`)).ok, "backend");
  await until(async () => (await fetch(WEB)).ok, "arayüz");
  const page = await openPage(cdp);
  const { js } = page;

  await page.send("Page.navigate", { url: WEB });
  await until(() => js(`document.body.innerText.includes("3 film daha seç")`), "ilk ekran");
  assert(
    await js(`fetch("https://www.themoviedb.org", { mode: "no-cors" }).then(() => false, () => true)`),
    "Tarayıcının interneti kapalı",
  );

  const tab = (name) =>
    js(`[...document.querySelectorAll("header button")].find((b) => b.innerText === ${JSON.stringify(name)}).click()`);
  const pick = async (query, title, n) => {
    await js(`(() => {
      const i = document.querySelector("input[type=search]");
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(i, ${JSON.stringify(query)});
      i.dispatchEvent(new Event("input", { bubbles: true }));
    })()`);
    await until(
      () => js(`(() => {
        const b = [...document.querySelectorAll("[role=option] button:not(:disabled)")]
          .find((x) => x.innerText.includes(${JSON.stringify(title)}));
        b?.click();
        return !!b;
      })()`),
      `arama sonucu ${title}`,
    );
    await until(
      () => js(`document.querySelectorAll("ul[aria-label='Seçimlerin'] li").length === ${n}`),
      `${title} seçimi`,
    );
  };
  const recs = () => js(`document.querySelectorAll("article").length`);
  /** Sayfayı kaydırıp tüm görsellerin yüklenmesini bekler; boş görsel olmamalı. */
  const covers = async () => {
    await js(`document.querySelectorAll("img").forEach((i) => (i.loading = "eager"))`);
    await until(
      () => js(`[...document.images].every((i) => i.complete && i.naturalWidth > 0)`),
      "kapaklar",
    );
    return js(`(() => {
      const s = [...document.querySelectorAll("article img")].map((i) => i.src);
      return { total: s.length, local: s.filter((u) => u.includes("/covers/")).length };
    })()`);
  };

  for (const d of [
    { tab: "Film", id: "film", picks: [["matrix", "The Matrix"], ["toy story", "Toy Story"], ["amelie", "Amelie"]] },
    { tab: "Kitap", id: "kitap", picks: [["da vinci code", "The Da Vinci Code"], ["lovely bones", "The Lovely Bones"], ["hobbit", "The Hobbit"]] },
  ]) {
    await tab(d.tab);
    await until(() => js(`document.body.innerText.includes("3 ${d.id} daha seç")`), `${d.tab} sekmesi`);
    for (const [i, [q, t]] of d.picks.entries()) await pick(q, t, i + 1);
    await until(async () => (await recs()) === 20, `${d.tab} önerileri`);
    assert(true, `${d.tab}: 3 seçimden sonra 20 öneri geldi`);
    const c = await covers();
    assert(c.total === 20, `${d.tab}: boş görsel yok (${c.local}/20 gerçek kapak, kalanı yer tutucu)`);
    await page.shot(d.id);
  }

  const user = await js(`localStorage.getItem("cinematch.user_id")`);
  const rows = async () => (await (await fetch(`${API}/history/${user}`)).json()).items;
  assert((await rows()).length === 6, "6 seçim veritabanına yazıldı");

  const before = await js(`[...document.querySelectorAll("article h3")].map((h) => h.innerText).join()`);
  await js(`document.querySelectorAll("ul[aria-label='Seçimlerin'] [aria-label='1 yıldız']")[0].click()`);
  await until(
    async () => (await js(`[...document.querySelectorAll("article h3")].map((h) => h.innerText).join()`)) !== before,
    "puan sonrası öneriler",
  );
  assert((await rows()).some((r) => r.kind === "rating" && r.rating === 2), "1★ puan kaydedildi, öneriler yenilendi");

  await js(`document.querySelector("[aria-label$='seçimini kaldır']").click()`);
  await until(() => js(`document.body.innerText.includes("1 kitap daha seç")`), "geri alma");
  assert((await rows()).every((r) => r.item_key !== "book:23a6d7722111"), "Seçim geri alındı, kaydı silindi");

  await tab("Jüri modu");
  await until(() => js(`document.body.innerText.includes("Model karşılaştırması")`), "jüri modu");
  const metrics = await (await fetch(`${API}/metrics`)).json();
  const p10 = metrics.domain.movies.warm.hybrid["precision@10"]
    .toLocaleString("tr-TR", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
  assert(await js(`document.querySelector("table").innerText.includes("${p10}")`), `Jüri modu ölçümleri gösteriyor (hibrit P@10 ${p10})`);
  await page.shot("juri", 1800);
  await js(`document.querySelectorAll("[aria-label='Veri kümesi'] button")[1].click()`);
  const book = metrics.domain.books.split.test_users_evaluated.toLocaleString("tr-TR");
  await until(() => js(`document.querySelector("dl").innerText.includes("${book}")`), "jüri modu kitap");
  step("Jüri modu kitap ölçümlerine geçiyor");
  await page.shot("juri-kitap", 1900);
  await page.shot("juri-dar", 900, 390);
  assert(
    await js(`document.documentElement.scrollWidth <= window.innerWidth`),
    "Jüri modu dar ekrana sığıyor",
  );

  const bad = [...page.failed].filter((u) => u && /localhost|127\.0\.0\.1/.test(u));
  assert(bad.length === 0, "Yerel isteklerin hiçbiri başarısız olmadı");
  const external = [...page.urls.values()].filter(
    (u) => /^https?:/.test(u) && !/localhost|127\.0\.0\.1|themoviedb\.org|image\.tmdb\.org|covers\.openlibrary\.org/.test(u),
  );
  assert(external.length === 0, `Arayüz kapak dışında dış kaynak istemiyor ${external.slice(0, 3)}`.trim());
  assert(!backend.log.includes("DIS BAGLANTI"), "Backend dışarı bağlanmaya çalışmadı");
  console.log(`\nProva başarılı: ${passed} kontrol. Ekran görüntüleri: ${shots}`);
}

let code = 0;
try {
  await main();
} catch (e) {
  code = 1;
  console.error(`\nProva BAŞARISIZ: ${e.message}`);
  for (const c of children) if (c.log) console.error(c.log.slice(-1500));
} finally {
  // Yalnızca bu betiğin başlattığı süreçler kapatılır.
  for (const c of children) c.kill();
  await sleep(800);
  try {
    rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 });
  } catch {
    /* tarayıcı profili hâlâ kilitliyse geçici klasör kalabilir */
  }
}
process.exit(code);
