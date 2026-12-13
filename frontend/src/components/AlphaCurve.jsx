import { useState } from "react";
import { alphaBand, fmt } from "../lib/metrics.js";

const W = 440;
const H = 210;
const PAD = { l: 48, r: 16, t: 24, b: 34 };

/** Doğrulama setinde α seçimi: seçilen durak kelime ayarı için hibrit Precision@10. */
export default function AlphaCurve({ data }) {
  const [hover, setHover] = useState(null);
  const rows = data.validation.grid.filter((r) => r.stop_words === data.tfidf_stop_words);
  const max = Math.max(...rows.map((r) => r["precision@10"]));
  const x = (a) => PAD.l + a * (W - PAD.l - PAD.r);
  const y = (v) => H - PAD.b - (v / max) * (H - PAD.t - PAD.b);
  const chosen = rows.find((r) => r.alpha === data.alpha);
  const [lo, hi] = alphaBand(rows, data.alpha);
  const active = hover ?? chosen;
  const half = (W - PAD.l - PAD.r) / 20;
  return (
    <section className="rounded-lg bg-ink-900 p-5 ring-1 ring-ink-700" aria-labelledby="alfa">
      <h3 id="alfa" className="font-display text-xl">α nasıl seçildi?</h3>
      <p className="mt-1 text-sm text-zinc-400">
        Doğrulama setinde hibrit Precision@10. Test seti bu seçimde kullanılmadı.
      </p>
      <p className="mt-3 text-sm tabular-nums text-zinc-200" data-testid="alfa-deger">
        α = {fmt(active.alpha, 1)}: {fmt(active["precision@10"])}
        {active === chosen && <span className="text-zinc-500"> (seçilen)</span>}
      </p>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        role="img"
        aria-label={`α eğrisi; en yüksek değer α ${fmt(data.alpha, 1)} noktasında`}
        onMouseLeave={() => setHover(null)}
      >
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(max * t)} y2={y(max * t)} stroke="#272733" />
            <text x={PAD.l - 8} y={y(max * t) + 4} textAnchor="end" fontSize="11" fill="#a1a1aa">
              {fmt(max * t, 3)}
            </text>
          </g>
        ))}
        {[0, 0.2, 0.4, 0.6, 0.8, 1].map((a) => (
          <text key={a} x={x(a)} y={H - PAD.b + 16} textAnchor="middle" fontSize="11" fill="#a1a1aa">
            {fmt(a, 1)}
          </text>
        ))}
        <text x={x(0)} y={H - 4} fontSize="11" fill="#a1a1aa">yalnızca içerik</text>
        <text x={x(1)} y={H - 4} textAnchor="end" fontSize="11" fill="#a1a1aa">yalnızca işbirlikçi</text>
        <line x1={x(active.alpha)} x2={x(active.alpha)} y1={PAD.t} y2={H - PAD.b} stroke="#6b6b7b" />
        <polyline
          points={rows.map((r) => `${x(r.alpha)},${y(r["precision@10"])}`).join(" ")}
          fill="none"
          stroke="#3987e5"
          strokeWidth="2"
          strokeLinejoin="round"
          strokeLinecap="round"
        />
        <circle cx={x(active.alpha)} cy={y(active["precision@10"])} r="5" fill="#3987e5" stroke="#121218" strokeWidth="2" />
        {rows.map((r) => (
          <rect
            key={r.alpha}
            x={x(r.alpha) - half}
            y={0}
            width={half * 2}
            height={H}
            fill="transparent"
            onMouseEnter={() => setHover(r)}
          />
        ))}
      </svg>
      <p className="mt-2 text-sm text-zinc-400" data-testid="alfa-aralik">
        {fmt(lo, 1)}–{fmt(hi, 1)} aralığındaki değerler en iyinin %10 yakınında. Seçilen α kesin bir
        optimum değil, bu aralığın en yüksek noktasıdır.
      </p>
    </section>
  );
}
