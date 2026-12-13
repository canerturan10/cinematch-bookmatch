import { useEffect, useState } from "react";
import { api } from "../lib/api.js";
import { DOMAINS } from "../lib/domains.js";
import { fmt, METRICS, MODELS, SCENARIOS, summarize } from "../lib/metrics.js";
import AlphaCurve from "./AlphaCurve.jsx";

const card = "rounded-lg bg-ink-900 p-5 ring-1 ring-ink-700";

function Toggle({ label, options, value, onChange }) {
  return (
    <div className="flex flex-wrap items-center gap-1" role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          aria-pressed={value === o.id}
          onClick={() => onChange(o.id)}
          className={`rounded px-3 py-1.5 text-sm ${value === o.id ? "bg-ink-700 text-white" : "text-zinc-400 hover:text-white"}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Senaryo başına bir panel, ortak eksen; her çubuk adı ve değeriyle etiketli. */
function ModelBars({ data, metric }) {
  const max = Math.max(...SCENARIOS.flatMap((s) => MODELS.map((m) => data[s.id][m.id][metric])));
  return (
    <div className="grid gap-6 md:grid-cols-3">
      {SCENARIOS.map((s) => (
        <div key={s.id} data-testid={`bars-${s.id}`}>
          <h4 className="text-sm text-zinc-200">{s.label}</h4>
          <p className="mb-3 text-xs text-zinc-500">{s.hint}</p>
          <ul className="space-y-2">
            {MODELS.map((m) => {
              const v = data[s.id][m.id][metric];
              return (
                <li
                  key={m.id}
                  className="grid grid-cols-[5.5rem_1fr] items-center gap-2 rounded px-1 py-0.5 text-xs hover:bg-ink-800"
                  title={`${m.label} · ${s.label}: ${fmt(v)}`}
                >
                  <span className="text-zinc-400">{m.label}</span>
                  <span className="flex items-center gap-2 border-l border-ink-700 pr-12">
                    <span
                      className="h-4 rounded-r"
                      style={{ width: `${max ? (v / max) * 100 : 0}%`, minWidth: 2, background: m.color }}
                    />
                    <span className="-mr-12 w-10 shrink-0 tabular-nums text-zinc-300">{fmt(v)}</span>
                  </span>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </div>
  );
}

function MetricsTable({ rows }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-right text-sm tabular-nums">
        <thead className="text-xs text-zinc-500">
          <tr>
            <th scope="col" className="py-2 text-left font-normal">Model</th>
            {METRICS.map((c) => (
              <th key={c.id} scope="col" className="px-2 py-2 font-normal">{c.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {MODELS.map((m) => (
            <tr key={m.id} className="border-t border-ink-700">
              <th scope="row" className="py-2 text-left font-normal text-zinc-200">
                <span className="mr-2 inline-block h-2.5 w-2.5 rounded-sm" style={{ background: m.color }} />
                {m.label}
              </th>
              {METRICS.map((c) => {
                const best = rows[m.id][c.id] === Math.max(...MODELS.map((x) => rows[x.id][c.id]));
                return (
                  <td key={c.id} className={`px-2 py-2 ${best ? "font-semibold text-white" : "text-zinc-400"}`}>
                    {fmt(rows[m.id][c.id])}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Formula({ alpha }) {
  return (
    <section className={card} aria-labelledby="formul">
      <h3 id="formul" className="font-display text-xl">Hibrit skor nasıl hesaplanır?</h3>
      <p className="my-4 rounded bg-ink-950 px-4 py-3 text-center font-mono text-sm">
        hibrit = α<sub>etkin</sub> · işbirlikçi + (1 − α<sub>etkin</sub>) · içerik
      </p>
      <ul className="space-y-2 text-sm text-zinc-400">
        <li>
          <b className="text-zinc-200">İçerik:</b> beğenilen öğelerin metin profiliyle (TF-IDF) kosinüs
          benzerliği, 0–1.
        </li>
        <li>
          <b className="text-zinc-200">İşbirlikçi:</b> SVD&apos;nin tahmin ettiği puan, 0–1 aralığına
          getirilir. SVD&apos;nin tanımadığı öğede ağırlıklı popülerlik kullanılır.
        </li>
        <li>
          <b className="text-zinc-200">α = {fmt(alpha, 1)}</b> yalnızca doğrulama setinde seçildi.
          Kullanıcının puanı 5&apos;ten azsa α, puan sayısının beşe oranı kadar küçülür: az veri varken
          içeriğe daha çok güvenilir.
        </li>
        <li>
          Karttaki iki renkli çubuk, skorun ne kadarının içerikten, ne kadarının işbirlikçiden geldiğini
          gösterir.
        </li>
      </ul>
    </section>
  );
}

const COLD_STEPS = [
  ["Seçim", "Yeni kullanıcı 3–5 öğe seçer. Puan vermezse seçim “beğendim” sayılır."],
  ["Fold-in", "Öğe faktörleri sabit tutulur, kullanıcının vektörü ridge regresyonla anında bulunur."],
  ["Yedek", "SVD'nin tanıdığı öğe sayısı 2'den azsa ağırlıklı popülerlik devreye girer."],
  ["Öneri", "Hibrit skor sıralanır. Model yeniden eğitilmez, her yeni seçim listeyi günceller."],
];

function ColdStart() {
  return (
    <section className={card} aria-labelledby="soguk">
      <h3 id="soguk" className="font-display text-xl">Yeni kullanıcı (cold-start) akışı</h3>
      <ol className="mt-4 space-y-3">
        {COLD_STEPS.map(([title, text], i) => (
          <li key={title} className="grid grid-cols-[1.75rem_1fr] text-sm">
            <span className="font-display text-lg leading-tight text-zinc-500">{i + 1}</span>
            <span className="text-zinc-400">
              <b className="text-zinc-200">{title}.</b> {text}
            </span>
          </li>
        ))}
      </ol>
    </section>
  );
}

export default function JuryPanel() {
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  const [domainId, setDomainId] = useState("movie");
  const [metric, setMetric] = useState("precision@10");
  const [scenario, setScenario] = useState("warm");

  useEffect(() => {
    api.metrics().then(setReport).catch((e) => setError(e.message));
  }, []);

  if (error) {
    return <p role="alert" className="rounded bg-collab/10 px-3 py-2 text-sm text-collab">{error}</p>;
  }
  if (!report) return <p className="text-sm text-zinc-500">Ölçümler yükleniyor…</p>;

  const domains = Object.values(DOMAINS).filter((d) => report.domain[d.healthKey]);
  const data = report.domain[DOMAINS[domainId].healthKey];
  const metricInfo = METRICS.find((m) => m.id === metric);

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl">Jüri modu</h2>
          <p className="mt-1 text-sm text-zinc-400">
            Dört model, aynı test kullanıcıları. Ölçüm tarihi{" "}
            {new Date(report.generated_at).toLocaleDateString("tr-TR")}, tohum {report.seed}.
          </p>
        </div>
        <Toggle label="Veri kümesi" options={domains} value={domainId} onChange={setDomainId} />
      </header>

      <dl className="grid grid-cols-2 gap-4 md:grid-cols-4">
        {[
          ["Test kullanıcısı", data.split.test_users_evaluated.toLocaleString("tr-TR")],
          ["Seçilen α", fmt(data.alpha, 1)],
          ["SVD test RMSE", fmt(data.rmse, 3)],
          ["SVD test MAE", fmt(data.mae, 3)],
        ].map(([k, v]) => (
          <div key={k} className={card}>
            <dt className="text-xs text-zinc-500">{k}</dt>
            <dd className="mt-1 text-2xl font-semibold">{v}</dd>
          </div>
        ))}
      </dl>

      <section className={`${card} space-y-5`} aria-labelledby="karsilastirma">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 id="karsilastirma" className="font-display text-xl">Model karşılaştırması</h3>
          <Toggle label="Ölçüt" options={METRICS} value={metric} onChange={setMetric} />
        </div>
        <p className="text-sm text-zinc-400">{metricInfo.hint}</p>
        <ModelBars data={data} metric={metric} />
        <p className="border-t border-ink-700 pt-4 text-sm text-zinc-300" data-testid="ozet">
          {summarize(data, metric)}
        </p>
      </section>

      <section className={`${card} space-y-3`} aria-labelledby="tablo">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 id="tablo" className="font-display text-xl">Tüm ölçütler</h3>
          <Toggle label="Senaryo" options={SCENARIOS} value={scenario} onChange={setScenario} />
        </div>
        <MetricsTable rows={data[scenario]} />
        <p className="text-xs text-zinc-500">
          Sütundaki en yüksek değer koyu yazılır. SVD satırında, modelin tanımadığı öğelerde ağırlıklı
          popülerlik kullanılır.
        </p>
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <Formula alpha={data.alpha} />
        <AlphaCurve key={domainId} data={data} />
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <ColdStart />
        <section className={card} aria-labelledby="protokol">
          <h3 id="protokol" className="font-display text-xl">Ölçüm nasıl yapıldı?</h3>
          <ul className="mt-4 space-y-2 text-sm text-zinc-400">
            <li><b className="text-zinc-200">Ayrım:</b> {data.split.method}.</li>
            <li>
              <b className="text-zinc-200">İlgili öğe:</b> puanı en az{" "}
              {data.split.relevant_min_rating.toLocaleString("tr-TR")} olan test öğesi.
            </li>
            <li>
              <b className="text-zinc-200">Kapsam dışı:</b> testte ilgili öğesi olmayan{" "}
              {data.split.test_users_excluded_no_relevant} kullanıcı.
            </li>
            {data.split.min_ratings_per_user != null && (
              <li>
                <b className="text-zinc-200">Kimler ölçüldü:</b> tüm kullanıcılar değil, seyreklik
                filtresinden geçenler (kullanıcı başına en az {data.split.min_ratings_per_user}, kitap
                başına en az {data.split.min_ratings_per_book} puan).
              </li>
            )}
            {data.split.rmse_ratings != null && (
              <li>
                <b className="text-zinc-200">RMSE ve MAE:</b> yalnızca SVD&apos;nin tanıdığı kullanıcı ve
                kitaplardaki {data.split.rmse_ratings.toLocaleString("tr-TR")} test puanından.
              </li>
            )}
            <li>
              <b className="text-zinc-200">3 ve 5 seçim:</b> gerçek kullanıcılar eğitimden çıkarılır,
              geçmişlerinden rastgele seçilen öğeler gerçek puanlarıyla verilir.
            </li>
            {data.split.relevant_pairs_outside_catalog != null && (
              <li>
                <b className="text-zinc-200">Ulaşılamayan:</b> ilgili test çiftlerinin yüzde{" "}
                {Math.round(
                  (100 * data.split.relevant_pairs_outside_catalog) / data.split.relevant_pairs,
                )}{" "}
                kadarı eğitimde hiç görülmeyen eserlerde. Hiçbir model bunları öneremez ama kayıp
                sayılır.
              </li>
            )}
          </ul>
        </section>
      </div>
    </div>
  );
}
