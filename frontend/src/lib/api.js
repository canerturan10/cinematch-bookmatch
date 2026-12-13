// Backend istemcisi (CLAUDE.md §8). Adres yalnızca VITE_API_URL'den okunur.
export const API_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

const USER_KEY = "cinematch.user_id";

/** Kimlik doğrulama yok (§9): kullanıcı = localStorage'daki UUID. */
export function getUserId(storage = globalThis.localStorage) {
  let id = storage.getItem(USER_KEY);
  if (!id) {
    id = crypto.randomUUID();
    storage.setItem(USER_KEY, id);
  }
  return id;
}

async function request(path, { method = "GET", body, signal } = {}) {
  const res = await fetch(`${API_URL}${path}`, {
    method,
    signal,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* gövde JSON değil */
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

export const api = {
  health: () => request("/health"),
  metrics: () => request("/metrics"),
  search: (q, type, userId, signal) =>
    request(`/search?${new URLSearchParams({ q, type, limit: "8", user_id: userId })}`, {
      signal,
    }),
  interact: (userId, itemKey, kind, rating = null) =>
    request("/interact", {
      method: "POST",
      body: { user_id: userId, item_key: itemKey, kind, ...(rating != null && { rating }) },
    }),
  // Seçimi geri al: öğenin tüm kayıtları (select/rating/like) silinir.
  removeItem: (userId, itemKey) =>
    request(`/interact?${new URLSearchParams({ user_id: userId, item_key: itemKey })}`, {
      method: "DELETE",
    }),
  history: (userId) => request(`/history/${userId}`),
  // seed_items boş: sunucu DB'deki etkileşimleri kullanır (§8), açık puan önceliği orada uygulanır.
  // VARSAYIM: Sayfada 20 öneri gösterilir (API varsayılanı 10).
  recommend: (path, userId, k = 20) =>
    request(path, { method: "POST", body: { user_id: userId, k } }),
};
