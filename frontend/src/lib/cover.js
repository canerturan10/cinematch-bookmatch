import { API_URL } from "./api.js";

export const PLACEHOLDER = "/placeholder.svg";

/**
 * Sunucuya indirilmiş kapakta cover_url "/covers/..." biçimindedir ve backend'den gelir.
 * Kapak yedek zinciri (§10): cover_url → OpenLibrary (ISBN varsa) → yerel yer tutucu.
 * Boş görsel asla gösterilmez: zincir her zaman yer tutucuyla biter.
 */
export function coverChain(item) {
  const chain = [];
  const url = item?.cover_url;
  if (url) chain.push(url.startsWith("/") ? `${API_URL}${url}` : url);
  if (item?.isbn) chain.push(`https://covers.openlibrary.org/b/isbn/${item.isbn}-M.jpg?default=false`);
  chain.push(PLACEHOLDER);
  return chain;
}
