import { describe, expect, it } from "vitest";
import { coverChain, PLACEHOLDER } from "../lib/cover.js";
import { collapseHistory, isLiked } from "../lib/history.js";
import { API_URL, getUserId } from "../lib/api.js";
import { alphaBand, fmt, MODELS, summarize } from "../lib/metrics.js";

describe("coverChain (§10)", () => {
  it("cover_url → OpenLibrary → yer tutucu", () => {
    const c = coverChain({ cover_url: "http://x/a.jpg", isbn: "0451524934" });
    expect(c[0]).toBe("http://x/a.jpg");
    expect(c[1]).toContain("covers.openlibrary.org/b/isbn/0451524934-M.jpg");
    expect(c.at(-1)).toBe(PLACEHOLDER);
  });
  it("indirilmiş kapak backend'den gelir (offline demo)", () => {
    expect(coverChain({ cover_url: "/covers/books/a.jpg" })).toEqual([
      `${API_URL}/covers/books/a.jpg`,
      PLACEHOLDER,
    ]);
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

describe("summarize (jüri modu)", () => {
  const data = (v) => ({
    warm: Object.fromEntries(MODELS.map((m, i) => [m.id, { "precision@10": v[i] }])),
  });
  it("sonucu ölçümden türetir", () => {
    const t = summarize(data([0.05, 0.01, 0.008, 0.02]), "precision@10");
    expect(t).toContain("en yüksek değer: Popülerlik (0,0500)");
    expect(t).toContain("İçerik modelinin 2,0 katı");
  });
  it("küçük farkı başa baş diye yazar", () => {
    const t = summarize(data([0.001, 0.0302, 0.001, 0.0309]), "precision@10");
    expect(t).toContain("başa baş");
    expect(t).not.toContain("katı");
  });
  it("kapsamı başarı gibi anlatmaz", () => {
    const warm = Object.fromEntries(MODELS.map((m, i) => [m.id, { "catalog_coverage@10": 0.1 * (i + 1) }]));
    const t = summarize({ warm }, "catalog_coverage@10");
    expect(t).toContain("çeşitliliği ölçer");
    expect(t).not.toContain("katı");
  });
  it("α aralığı: en iyinin %10 yakınındaki komşu değerler", () => {
    const rows = [0.5, 0.95, 1, 0.92, 0.8, 0.95].map((v, i) => ({ alpha: i / 10, "precision@10": v }));
    expect(alphaBand(rows, 0.2)).toEqual([0.1, 0.3]);
  });
  it("Türkçe ondalık biçimi", () => expect(fmt(0.01686)).toBe("0,0169"));
});
