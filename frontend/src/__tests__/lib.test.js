import { describe, expect, it } from "vitest";
import { coverChain, PLACEHOLDER } from "../lib/cover.js";
import { collapseHistory, isLiked } from "../lib/history.js";
import { getUserId } from "../lib/api.js";

describe("coverChain (§10)", () => {
  it("cover_url → OpenLibrary → yer tutucu", () => {
    const c = coverChain({ cover_url: "http://x/a.jpg", isbn: "0451524934" });
    expect(c[0]).toBe("http://x/a.jpg");
    expect(c[1]).toContain("covers.openlibrary.org/b/isbn/0451524934-M.jpg");
    expect(c.at(-1)).toBe(PLACEHOLDER);
  });
  it("kapak yoksa bile boş görsel yok", () => {
    expect(coverChain({ cover_url: null })).toEqual([PLACEHOLDER]);
    expect(coverChain(undefined)).toEqual([PLACEHOLDER]);
  });
});

describe("collapseHistory", () => {
  const rows = [
    { item_key: "movie:1", kind: "rating", rating: 2, created_at: "3" },
    { item_key: "movie:2", kind: "like", rating: null, created_at: "2" },
    { item_key: "movie:1", kind: "select", rating: null, created_at: "1" },
    { item_key: "book:x", kind: "select", rating: null, created_at: "0" },
  ];
  it("öğe başına tek satır, en eskisi başta, alan filtresi", () => {
    const out = collapseHistory(rows);
    expect(out.map((e) => e.item_key)).toEqual(["movie:1", "movie:2"]);
    expect(out[0].rating).toBe(2);
    expect(out[0].kinds).toEqual(new Set(["select", "rating"]));
  });
  it("Beğendiklerim: beğeni ya da puan ≥ 4", () => {
    const [m1, m2] = collapseHistory(rows);
    expect(isLiked(m1)).toBe(false);
    expect(isLiked(m2)).toBe(true);
    expect(isLiked({ liked: false, rating: 4 })).toBe(true);
  });
});

describe("getUserId", () => {
  it("UUID'yi bir kez üretir ve saklar", () => {
    const store = new Map();
    const storage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) };
    const id = getUserId(storage);
    expect(id).toMatch(/^[0-9a-f-]{36}$/);
    expect(getUserId(storage)).toBe(id);
  });
});
