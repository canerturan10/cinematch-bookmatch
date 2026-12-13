import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api.js";
import { useDebounce } from "../lib/useDebounce.js";
import Cover from "./Cover.jsx";

export default function SearchBox({ domain, userId, selectedKeys, onSelect }) {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState([]);
  const [open, setOpen] = useState(false);
  const [error, setError] = useState(null);
  const debounced = useDebounce(query.trim());
  const box = useRef(null);

  useEffect(() => {
    if (!debounced) {
      setHits([]);
      return;
    }
    const ctrl = new AbortController();
    api
      .search(debounced, domain.id, userId, ctrl.signal)
      .then((h) => {
        setHits(h);
        setError(null);
        setOpen(true);
      })
      .catch((e) => e.name !== "AbortError" && setError(e.message));
    return () => ctrl.abort();
  }, [debounced, userId, domain.id]);

  useEffect(() => {
    const close = (e) => box.current && !box.current.contains(e.target) && setOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  const pick = (hit) => {
    onSelect(hit);
    setQuery("");
    setHits([]);
    setOpen(false);
  };

  return (
    <div ref={box} className="relative">
      <input
        type="search"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onFocus={() => hits.length && setOpen(true)}
        onKeyDown={(e) => e.key === "Enter" && hits[0] && pick(hits[0])}
        placeholder={domain.placeholder}
        aria-label={`${domain.label} ara`}
        className="w-full rounded-lg bg-ink-800 px-4 py-3 text-base outline-none ring-1 ring-ink-700 placeholder:text-zinc-500 focus:ring-2 focus:ring-collab"
      />
      {error && <p className="mt-1 text-sm text-collab">Arama başarısız: {error}</p>}
      {open && debounced && (
        <ul className="absolute z-20 mt-1 max-h-96 w-full overflow-auto rounded-lg bg-ink-900 shadow-2xl ring-1 ring-ink-700" role="listbox">
          {hits.length === 0 && <li className="px-4 py-3 text-sm text-zinc-500">Sonuç yok</li>}
          {hits.map((h) => {
            const chosen = selectedKeys.has(h.item_key);
            return (
              <li key={h.item_key} role="option" aria-selected={chosen}>
                <button
                  type="button"
                  disabled={chosen}
                  onClick={() => pick(h)}
                  className="flex w-full items-center gap-3 px-3 py-2 text-left hover:bg-ink-800 disabled:opacity-50"
                >
                  <div className="w-8 shrink-0 overflow-hidden rounded">
                    <Cover item={h} />
                  </div>
                  <div className="min-w-0">
                    <div className="truncate">
                      {h.title} {h.year && <span className="text-zinc-500">({h.year})</span>}
                    </div>
                    <div className="truncate text-xs text-zinc-500">{h.subtitle}</div>
                  </div>
                  {chosen && <span className="ml-auto text-xs text-zinc-500">seçildi</span>}
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
