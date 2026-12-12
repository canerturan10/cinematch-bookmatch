const SOURCE_LABEL = {
  svd: "SVD",
  fold_in: "SVD (fold-in)",
  popularity: "popülerlik",
  none: "yok",
};

/** Hibrit skorun İçerik / İşbirlikçi payları (§6.5, §10). */
export default function MatchBar({ score }) {
  const content = Math.round(score.content_share * 100);
  const collab = Math.round(score.collab_share * 100);
  return (
    <div
      className="space-y-1"
      title={`İçerik ${content}% · İşbirlikçi ${collab}% (${SOURCE_LABEL[score.cf_source]}) · α=${score.alpha_effective.toFixed(2)}`}
    >
      <div className="flex h-1.5 overflow-hidden rounded-full bg-ink-700" role="img"
        aria-label={`İçerik yüzde ${content}, işbirlikçi yüzde ${collab}`}>
        <div className="bg-content" style={{ width: `${score.content_share * 100}%` }} />
        <div className="bg-collab" style={{ width: `${score.collab_share * 100}%` }} />
      </div>
      <div className="flex justify-between text-[10px] uppercase tracking-wide text-zinc-500">
        <span className="text-content/80">İçerik {content}%</span>
        <span className="text-collab/80">İşbirlikçi {collab}%</span>
      </div>
    </div>
  );
}
