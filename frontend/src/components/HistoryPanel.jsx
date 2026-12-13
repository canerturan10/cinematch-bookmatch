import { useState } from "react";
import { isLiked } from "../lib/history.js";
import Cover from "./Cover.jsx";

const KIND_LABEL = { select: "seçildi", rating: "puanlandı", like: "beğenildi" };

export default function HistoryPanel({ domain, entries, onClose }) {
  const [tab, setTab] = useState("history");
  const shown = (tab === "liked" ? entries.filter((e) => isLiked(e, domain.likeMin)) : entries)
    .slice()
    .sort((a, b) => (a.updated_at < b.updated_at ? 1 : -1));
  return (
    <div className="fixed inset-0 z-30 flex justify-end bg-black/50" onClick={onClose}>
      <aside
        className="flex h-full w-full max-w-sm flex-col bg-ink-900 shadow-2xl ring-1 ring-ink-700"
        onClick={(e) => e.stopPropagation()}
        aria-label="Geçmişim / Beğendiklerim"
      >
        <header className="flex items-center gap-2 border-b border-ink-700 p-3">
          {[
            ["history", "Geçmişim"],
            ["liked", "Beğendiklerim"],
          ].map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`rounded px-3 py-1.5 text-sm ${tab === id ? "bg-ink-700 text-white" : "text-zinc-400 hover:text-white"}`}
            >
              {label}
            </button>
          ))}
          <button type="button" onClick={onClose} aria-label="Kapat" className="ml-auto px-2 text-xl text-zinc-400 hover:text-white">
            ×
          </button>
        </header>
        <ul className="flex-1 divide-y divide-ink-800 overflow-auto">
          {shown.length === 0 && (
            <li className="p-6 text-center text-sm text-zinc-500">
              {tab === "liked" ? `Henüz beğenilen ${domain.noun} yok.` : "Henüz etkileşim yok."}
            </li>
          )}
          {shown.map((e) => (
            <li key={e.item_key} className="flex items-center gap-3 p-3">
              <div className="w-10 shrink-0 overflow-hidden rounded">
                <Cover item={e.item} />
              </div>
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm">{e.item?.title ?? e.item_key}</div>
                <div className="text-xs text-zinc-500">
                  {[...e.kinds].map((k) => KIND_LABEL[k]).join(" · ")}
                  {e.rating != null &&
                    (domain.starValue === 1 ? ` · ${e.rating}★` : ` · ${e.rating}/10`)}
                </div>
              </div>
            </li>
          ))}
        </ul>
      </aside>
    </div>
  );
}
