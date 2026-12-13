// Jüri modu: reports/metrics.json'un gösterimi. Sayılar yalnızca /metrics'ten gelir, burada
// metrik hesaplanmaz. Renkler varlığa bağlıdır ve koyu yüzeyde (#121218) doğrulanmıştır.
export const MODELS = [
  { id: "popularity", label: "Popülerlik", color: "#199e70" },
  { id: "content_only", label: "İçerik", color: "#c98500" },
  { id: "svd_only", label: "SVD", color: "#e5484d" },
  { id: "hybrid", label: "Hibrit", color: "#3987e5" },
];

export const SCENARIOS = [
  { id: "warm", label: "Geçmişi olan", hint: "Kullanıcının tüm eğitim geçmişi biliniyor." },
  { id: "cold_start_3", label: "3 seçim", hint: "Geçmişinden rastgele 3 öğe, gerçek puanlarıyla." },
  { id: "cold_start_5", label: "5 seçim", hint: "Geçmişinden rastgele 5 öğe, gerçek puanlarıyla." },
];

export const METRICS = [
  { id: "precision@5", label: "P@5", hint: "Önerilen ilk 5 öğeden ilgili olanların oranı." },
  { id: "precision@10", label: "P@10", hint: "Önerilen ilk 10 öğeden ilgili olanların oranı." },
  { id: "recall@5", label: "R@5", hint: "İlgili öğelerin ilk 5 öneride yakalanan oranı." },
  { id: "recall@10", label: "R@10", hint: "İlgili öğelerin ilk 10 öneride yakalanan oranı." },
  { id: "ndcg@10", label: "NDCG@10", hint: "İlgili öğeler listede ne kadar üstteyse o kadar yüksek." },
  {
    id: "catalog_coverage@10",
    label: "Kapsam@10",
    hint: "Tüm kullanıcılara yapılan ilk 10 önerinin kataloğun ne kadarına yayıldığı.",
  },
];

export const fmt = (v, digits = 4) =>
  v.toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

const label = (id) => MODELS.find((m) => m.id === id).label;

/** Seçilen α'nın çevresinde, değeri en iyinin %10 yakınında kalan kesintisiz aralık. */
export function alphaBand(rows, alpha) {
  const ok = (r) => r && r["precision@10"] >= 0.9 * rows[at]["precision@10"];
  const at = rows.findIndex((r) => r.alpha === alpha);
  let [lo, hi] = [at, at];
  while (ok(rows[lo - 1])) lo -= 1;
  while (ok(rows[hi + 1])) hi += 1;
  return [rows[lo].alpha, rows[hi].alpha];
}

/** Seçili ölçüt için ölçümden türetilen özet; model adı ya da sonuç sabit yazılmaz. */
export function summarize(data, metric) {
  const rows = data.warm;
  const best = MODELS.map((m) => m.id).reduce((a, b) => (rows[b][metric] > rows[a][metric] ? b : a));
  const parts = [
    `Geçmişi olan kullanıcıda en yüksek değer: ${label(best)} (${fmt(rows[best][metric])}).`,
  ];
  if (best !== "hybrid") parts.push(`Hibrit: ${fmt(rows.hybrid[metric])}.`);
  if (metric.startsWith("catalog_coverage")) {
    return [...parts, "Kapsam çeşitliliği ölçer; yüksek olması önerilerin isabetli olduğunu göstermez."].join(" ");
  }
  const component = rows.content_only[metric] >= rows.svd_only[metric] ? "content_only" : "svd_only";
  const [h, c] = [rows.hybrid[metric], rows[component][metric]];
  if (c > 0) {
    const diff = (h - c) / c;
    // VARSAYIM: %5'ten küçük fark "başa baş" diye anlatılır; anlamlılık testi değildir.
    parts.push(
      Math.abs(diff) < 0.05
        ? `Aynı kullanıcılarda hibrit, daha güçlü bileşeni olan ${label(component)} ile başa baş (fark %5'ten küçük).`
        : `Aynı kullanıcılarda hibrit, daha güçlü bileşeni olan ${label(component)} modelinin ${fmt(h / c, 1)} katı.`,
    );
  }
  return parts.join(" ");
}
