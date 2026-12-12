export const MIN_SELECTIONS = 3; // §10: 3. seçimden itibaren öneri

/**
 * /history kayıtlarını (yeniden eskiye) öğe başına tek satıra indirir, en eskisi başta.
 * Puan: açık 'rating' kaydı varsa o (§8); liked: 'like' kaydı var mı.
 */
export function collapseHistory(items, prefix = "movie:") {
  const byKey = new Map();
  for (const row of [...items].reverse()) {
    if (!row.item_key.startsWith(prefix)) continue;
    const cur = byKey.get(row.item_key) ?? {
      item_key: row.item_key,
      item: row.item,
      rating: null,
      liked: false,
      kinds: new Set(),
      updated_at: row.created_at,
    };
    cur.kinds.add(row.kind);
    if (row.kind === "rating") cur.rating = row.rating;
    if (row.kind === "like") cur.liked = true;
    if (row.created_at > cur.updated_at) cur.updated_at = row.created_at;
    byKey.set(row.item_key, cur);
  }
  return [...byKey.values()];
}

/** Beğendiklerim: beğeni ya da "beğendim" eşiğinde/üstünde puan (film ≥ 4.0, §7). */
export const isLiked = (entry, likeMin = 4.0) =>
  entry.liked || (entry.rating != null && entry.rating >= likeMin);
