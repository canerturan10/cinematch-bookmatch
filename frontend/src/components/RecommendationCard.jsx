import Cover from "./Cover.jsx";
import MatchBar from "./MatchBar.jsx";

export default function RecommendationCard({ rec, onLike, busy }) {
  const tags = rec.subtitle ? rec.subtitle.split(", ").slice(0, 3) : [];
  return (
    <article className="group flex flex-col overflow-hidden rounded-lg bg-ink-900 ring-1 ring-ink-700 transition hover:ring-zinc-500">
      <div className="relative">
        <Cover item={rec} />
        <span className="absolute left-2 top-2 rounded bg-black/75 px-1.5 py-0.5 text-sm font-semibold text-emerald-400">
          %{Math.round(rec.score.hybrid * 100)} eşleşme
        </span>
        <button
          type="button"
          onClick={() => onLike(rec)}
          disabled={busy}
          className="absolute bottom-2 right-2 rounded-full bg-black/75 px-2.5 py-1 text-xs opacity-0 transition hover:bg-collab focus:opacity-100 group-hover:opacity-100 disabled:opacity-50"
        >
          ♥ Beğendim
        </button>
      </div>
      <div className="flex flex-1 flex-col gap-2 p-3">
        <h3 className="font-display text-[15px] leading-tight">
          {rec.title}
          {rec.year && <span className="ml-1 text-zinc-500">({rec.year})</span>}
        </h3>
        <div className="flex flex-wrap gap-1">
          {tags.map((t) => (
            <span key={t} className="rounded bg-ink-800 px-1.5 py-0.5 text-[11px] text-zinc-400">
              {t}
            </span>
          ))}
        </div>
        <div className="mt-auto">
          <MatchBar score={rec.score} />
        </div>
      </div>
    </article>
  );
}
