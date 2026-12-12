export const PLACEHOLDER = "/placeholder.svg";

/**
 * Kapak yedek zinciri (§10): cover_url → OpenLibrary (ISBN varsa) → yerel yer tutucu.
 * Boş görsel asla gösterilmez: zincir her zaman yer tutucuyla biter.
 */
export function coverChain(item) {
  const chain = [];
  if (item?.cover_url) chain.push(item.cover_url);
  if (item?.isbn) chain.push(`https://covers.openlibrary.org/b/isbn/${item.isbn}-M.jpg?default=false`);
  chain.push(PLACEHOLDER);
  return chain;
}
