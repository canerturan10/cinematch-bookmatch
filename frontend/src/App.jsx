import { useCallback, useEffect, useMemo, useState } from "react";
import Cover from "./components/Cover.jsx";
import HistoryPanel from "./components/HistoryPanel.jsx";
import JuryPanel from "./components/JuryPanel.jsx";
import RecommendationCard from "./components/RecommendationCard.jsx";
import SearchBox from "./components/SearchBox.jsx";
import Stars from "./components/Stars.jsx";
import { api, getUserId } from "./lib/api.js";
import { DOMAINS, ratingToStars } from "./lib/domains.js";
import { collapseHistory, MIN_SELECTIONS } from "./lib/history.js";

export default function App() {
  const userId = useMemo(() => getUserId(), []);
  const [tab, setTab] = useState("movie");
  const [jury, setJury] = useState(false);
  const [available, setAvailable] = useState({ movie: true, book: true });
  const domain = DOMAINS[tab];
  const [entries, setEntries] = useState([]);
  const [recs, setRecs] = useState(null);
  const [loadingRecs, setLoadingRecs] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [panelOpen, setPanelOpen] = useState(false);

  // DB tek doğruluk kaynağı: her etkileşimden sonra geçmiş ve öneriler sunucudan yeniden okunur.
  const refresh = useCallback(async () => {
    const hist = await api.history(userId);
    const collapsed = collapseHistory(hist.items, domain.prefix);
    setEntries(collapsed);
    if (collapsed.length >= MIN_SELECTIONS) {
      setLoadingRecs(true);
      try {
        setRecs(await api.recommend(domain.recommendPath, userId));
      } finally {
        setLoadingRecs(false);
      }
    } else {
      setRecs(null);
    }
  }, [userId, domain]);

  useEffect(() => {
    setRecs(null);
    setError(null);
    refresh().catch((e) => setError(e.message));
  }, [refresh]);

  // Kitap modeli yüklü değilse (artefakt yok) sekme devre dışı kalır.
  useEffect(() => {
    api
      .health()
      .then((h) =>
        setAvailable(
          Object.fromEntries(Object.values(DOMAINS).map((d) => [d.id, d.healthKey in h.models])),
        ),
      )
      .catch(() => {});
  }, []);

  const act = async (fn) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      await refresh();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const selectedKeys = useMemo(() => new Set(entries.map((e) => e.item_key)), [entries]);
  const onSelect = (hit) => act(() => api.interact(userId, hit.item_key, "select"));
  const onRate = (key, stars) =>
    act(() => api.interact(userId, key, "rating", stars * domain.starValue));
  const onLike = (rec) => act(() => api.interact(userId, rec.item_key, "like"));
  const onRemove = (key) => act(() => api.removeItem(userId, key));
  const remaining = Math.max(0, MIN_SELECTIONS - entries.length);

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-10 border-b border-ink-800 bg-ink-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <h1 className="font-display text-xl tracking-tight">
            <span className="text-collab">Cine</span>Match <span className="text-zinc-600">&amp;</span>{" "}
            <span className="text-content">Book</span>Match
          </h1>
          <nav className="flex gap-1" aria-label="Alan">
            {Object.values(DOMAINS).map((t) => (
              <button
                key={t.id}
                type="button"
                disabled={!available[t.id]}
                aria-pressed={!jury && tab === t.id}
                onClick={() => {
                  setTab(t.id);
                  setJury(false);
                }}
                title={available[t.id] ? undefined : `${t.label} modeli yüklü değil`}
                className={`rounded px-3 py-1.5 text-sm ${!jury && tab === t.id ? "bg-ink-700 text-white" : "text-zinc-400 hover:text-white"} disabled:cursor-not-allowed disabled:opacity-40`}
              >
                {t.label}
              </button>
            ))}
            <button
              type="button"
              aria-pressed={jury}
              onClick={() => setJury(true)}
              className={`rounded px-3 py-1.5 text-sm ${jury ? "bg-ink-700 text-white" : "text-zinc-400 hover:text-white"}`}
            >
              Jüri modu
            </button>
          </nav>
          <button
            type="button"
            onClick={() => setPanelOpen(true)}
            className="ml-auto rounded bg-ink-800 px-3 py-1.5 text-sm ring-1 ring-ink-700 hover:ring-zinc-500"
          >
            Geçmişim / Beğendiklerim <span className="ml-1 text-zinc-500">{entries.length}</span>
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-8 px-4 py-8">
        {jury ? (
          <JuryPanel />
        ) : (
          <>
            <section className="space-y-4">
              <SearchBox
                domain={domain}
                userId={userId}
                selectedKeys={selectedKeys}
                onSelect={onSelect}
              />
              {error && (
                <p role="alert" className="rounded bg-collab/10 px-3 py-2 text-sm text-collab">
                  {error}
                </p>
              )}
              {entries.length > 0 && (
                <ul className="flex gap-3 overflow-x-auto pb-2" aria-label="Seçimlerin">
                  {entries.map((e) => (
                    <li key={e.item_key} className="w-28 shrink-0 space-y-1">
                      <div className="group relative overflow-hidden rounded ring-1 ring-ink-700">
                        <Cover item={e.item} />
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => onRemove(e.item_key)}
                          aria-label={`${e.item?.title ?? e.item_key} seçimini kaldır`}
                          title="Seçimi kaldır"
                          className="absolute right-1 top-1 flex h-6 w-6 items-center justify-center rounded-full bg-black/75 text-sm leading-none text-zinc-200 hover:bg-collab disabled:opacity-50"
                        >
                          ×
                        </button>
                      </div>
                      <div className="truncate text-xs" title={e.item?.title}>
                        {e.item?.title ?? e.item_key}
                      </div>
                      <Stars
                        value={ratingToStars(e.rating, domain)}
                        disabled={busy}
                        onChange={(n) => onRate(e.item_key, n)}
                      />
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <section aria-label="Öneriler" className="space-y-4">
              <div className="flex items-baseline gap-3">
                <h2 className="font-display text-2xl">Senin için öneriler</h2>
                {recs && (
                  <span className="text-xs text-zinc-500">
                    {recs.strategy === "warm" ? "Kişisel profil" : "Soğuk başlangıç (fold-in)"} ·{" "}
                    {recs.model_version}
                  </span>
                )}
                {(loadingRecs || busy) && <span className="text-xs text-zinc-500">güncelleniyor…</span>}
              </div>
              {remaining > 0 ? (
                <div className="rounded-lg border border-dashed border-ink-700 p-10 text-center text-zinc-400">
                  Öneriler için {remaining} {domain.noun} daha seç ({entries.length}/{MIN_SELECTIONS}).
                  <div className="mt-1 text-xs text-zinc-600">
                    Puan vermezsen “beğendim” ({domain.defaultLikeText}) sayılır.
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
                  {recs?.items.map((r) => (
                    <RecommendationCard key={r.item_key} rec={r} onLike={onLike} busy={busy} />
                  ))}
                </div>
              )}
            </section>
          </>
        )}
      </main>

      {/* Kaynak bildirimi: TMDB bu cümleyi ve onaylı logosunu ister. Logo themoviedb.org/about/
          logos-attribution'dan değiştirilmeden alındı; rengi ve oranı değiştirilmemeli. */}
      <footer className="mx-auto max-w-6xl space-y-2 px-4 pb-8 text-xs text-zinc-500">
        <div className="flex flex-wrap items-center gap-3">
          <a href="https://www.themoviedb.org" className="shrink-0">
            <img src="/tmdb.svg" alt="TMDB" className="h-3 w-auto" />
          </a>
          <p>This product uses the TMDB API but is not endorsed or certified by TMDB.</p>
        </div>
        <p>
          Film verisi: MovieLens (GroupLens), özet ve posterler:{" "}
          <a className="underline" href="https://www.themoviedb.org">TMDB</a>. Kitap verisi:
          Book-Crossing, konu ve kapaklar:{" "}
          <a className="underline" href="https://openlibrary.org">Open Library</a>.
        </p>
      </footer>

      {panelOpen && (
        <HistoryPanel domain={domain} entries={entries} onClose={() => setPanelOpen(false)} />
      )}
    </div>
  );
}
