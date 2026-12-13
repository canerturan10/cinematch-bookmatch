import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "../App.jsx";
import REPORT from "../../../reports/metrics.json";

const MOVIES = ["movie:2571", "movie:260", "movie:1196"].map((key, i) => ({
  item_key: key,
  title: ["The Matrix", "Star Wars", "Empire"][i],
  year: 1999,
  subtitle: "Sci-Fi",
  cover_url: null,
  match: 90,
}));

const BOOKS = ["book:aaa", "book:bbb", "book:ccc"].map((key, i) => ({
  item_key: key,
  title: ["Dune", "Emma", "Ulysses"][i],
  year: 1965,
  subtitle: "Author",
  cover_url: null,
  isbn: "0441013597",
  match: 90,
}));

function fakeBackend({ books = true } = {}) {
  const db = [];
  const calls = [];
  const json = (body) => Promise.resolve({ ok: true, json: () => Promise.resolve(body) });
  const fetch = vi.fn((url, opts = {}) => {
    const { pathname, searchParams } = new URL(url);
    calls.push(`${opts.method ?? "GET"} ${pathname}`);
    if (pathname === "/health") {
      return json({ status: "ok", models: { movies: {}, ...(books && { books: {} }) } });
    }
    if (pathname === "/metrics") return json(REPORT);
    if (pathname === "/search") {
      const q = searchParams.get("q").toLowerCase();
      calls.push(`search type=${searchParams.get("type")}`);
      const pool = searchParams.get("type") === "book" ? BOOKS : MOVIES;
      return json(pool.filter((m) => m.title.toLowerCase().includes(q)));
    }
    if (pathname === "/interact" && opts.method === "DELETE") {
      const key = searchParams.get("item_key");
      const before = db.length;
      db.splice(0, db.length, ...db.filter((r) => r.item_key !== key));
      return json({ user_id: searchParams.get("user_id"), item_key: key, deleted: before - db.length });
    }
    if (pathname === "/interact") {
      const b = JSON.parse(opts.body);
      const row = { ...b, rating: b.rating ?? null, created_at: String(db.length) };
      db.unshift(row);
      return json(row);
    }
    if (pathname.startsWith("/history/")) {
      const all = [...MOVIES, ...BOOKS];
      return json({ items: db.map((r) => ({ ...r, item: all.find((m) => m.item_key === r.item_key) })) });
    }
    if (pathname === "/recommend/movies" || pathname === "/recommend/books") {
      const score = { hybrid: 0.5, cb_score: 0.4, cf_score: 0.6, cf_source: "fold_in",
        alpha_effective: 0.24, content_share: 0.7, collab_share: 0.3 };
      return json({ strategy: "cold_start", model_version: "movies@test",
        items: [{ item_key: "movie:1", title: "Toy Story", year: 1995, subtitle: "Animation", cover_url: null, score }] });
    }
    throw new Error(`beklenmeyen istek ${url}`);
  });
  return { fetch, db, calls };
}

let backend;
beforeEach(() => {
  localStorage.clear();
  backend = fakeBackend();
  vi.stubGlobal("fetch", backend.fetch);
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function pick(title, label = "Film ara") {
  const input = screen.getByLabelText(label);
  fireEvent.change(input, { target: { value: title } });
  const option = await screen.findByRole("button", { name: new RegExp(title) }, { timeout: 2000 });
  fireEvent.click(option);
  const key = [...MOVIES, ...BOOKS].find((m) => m.title === title).item_key;
  await waitFor(() =>
    expect(backend.db.some((r) => r.kind === "select" && r.item_key === key)).toBe(true),
  );
}

it("her seçim /interact ile kaydedilir, öneriler 3. seçimde gelir (Faz 3 kriteri)", async () => {
  render(<App />);
  await screen.findByText(/3 film daha seç/);

  await pick("The Matrix");
  await screen.findByText(/2 film daha seç/);
  await pick("Star Wars");
  await screen.findByText(/1 film daha seç/);
  expect(backend.calls).not.toContain("POST /recommend/movies");

  await pick("Empire");
  expect(await screen.findByText("Toy Story")).toBeTruthy();
  expect(backend.calls.filter((c) => c === "POST /interact")).toHaveLength(3);
  expect(screen.getByText("%50 eşleşme")).toBeTruthy();
  expect(screen.getByLabelText("İçerik yüzde 70, işbirlikçi yüzde 30")).toBeTruthy();

  const before = backend.calls.filter((c) => c === "POST /recommend/movies").length;
  fireEvent.click(screen.getAllByRole("radio", { name: "2 yıldız" })[0]);
  await waitFor(() =>
    expect(backend.calls.filter((c) => c === "POST /recommend/movies").length).toBe(before + 1),
  );
  expect(backend.db[0]).toMatchObject({ kind: "rating", rating: 2, item_key: "movie:2571" });
});

it("arama 300 ms debounce ile tek istek atar", async () => {
  render(<App />);
  const input = screen.getByLabelText("Film ara");
  for (const v of ["M", "Ma", "Mat", "Matr"]) fireEvent.change(input, { target: { value: v } });
  await screen.findByRole("button", { name: /The Matrix/ }, { timeout: 2000 });
  expect(backend.calls.filter((c) => c === "GET /search")).toHaveLength(1);
});

it("seçimi kaldırma DB'den siler ve 3'ün altına düşünce öneriler kaybolur", async () => {
  render(<App />);
  await pick("The Matrix");
  await pick("Star Wars");
  await pick("Empire");
  await screen.findByText("Toy Story");

  fireEvent.click(screen.getByRole("button", { name: "Star Wars seçimini kaldır" }));
  await screen.findByText(/1 film daha seç/);
  expect(backend.calls).toContain("DELETE /interact");
  expect(backend.db.map((r) => r.item_key)).not.toContain("movie:260");
  expect(screen.queryByText("Toy Story")).toBeNull();
});

it("Kitap sekmesi: type=book arama, /recommend/books, 4★ = 8/10", async () => {
  render(<App />);
  const tab = await screen.findByRole("button", { name: "Kitap" });
  await waitFor(() => expect(tab.disabled).toBe(false));
  fireEvent.click(tab);
  await screen.findByText(/3 kitap daha seç/);
  await pick("Dune", "Kitap ara");
  await pick("Emma", "Kitap ara");
  await pick("Ulysses", "Kitap ara");
  await screen.findByText("Toy Story");
  expect(backend.calls).toContain("search type=book");
  expect(backend.calls).toContain("POST /recommend/books");
  expect(backend.calls).not.toContain("POST /recommend/movies");

  fireEvent.click(screen.getAllByRole("radio", { name: "4 yıldız" })[0]);
  await waitFor(() => expect(backend.db[0]).toMatchObject({ kind: "rating", rating: 8 }));
});

it("kitap modeli yoksa Kitap sekmesi kapalı", async () => {
  backend = fakeBackend({ books: false });
  vi.stubGlobal("fetch", backend.fetch);
  render(<App />);
  const tab = screen.getByRole("button", { name: /Kitap/ });
  await waitFor(() => expect(backend.calls).toContain("GET /health"));
  await waitFor(() => expect(tab.disabled).toBe(true));
});

it("jüri modu: /metrics tablosu, grafik, formül ve cold-start anlatımı", async () => {
  render(<App />);
  expect(backend.calls).not.toContain("GET /metrics");
  fireEvent.click(screen.getByRole("button", { name: "Jüri modu" }));
  await screen.findByText("Model karşılaştırması");
  expect(screen.queryByLabelText("Film ara")).toBeNull();

  // Tablo ve grafik gerçek ölçümlerle birebir aynı.
  const tr = (v) => v.toLocaleString("tr-TR", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
  const row = (name) => screen.getByRole("rowheader", { name }).closest("tr").textContent;
  const movies = REPORT.domain.movies;
  for (const v of Object.values(movies.warm.hybrid)) expect(row("Hibrit")).toContain(tr(v));
  expect(screen.getByTestId("bars-cold_start_3").textContent).toContain(
    tr(movies.cold_start_3.popularity["precision@10"]),
  );
  fireEvent.click(screen.getByRole("button", { name: "3 seçim" }));
  expect(row("SVD")).toContain(tr(movies.cold_start_3.svd_only["ndcg@10"]));

  fireEvent.click(screen.getByRole("button", { name: "NDCG@10" }));
  expect(screen.getByTestId("bars-warm").textContent).toContain(tr(movies.warm.hybrid["ndcg@10"]));

  // Alan değişince sayılar kitabınkiler olur ("Kitap": üst sekme ve veri kümesi düğmesi).
  fireEvent.click(screen.getAllByRole("button", { name: "Kitap" }).at(-1));
  expect(row("Hibrit")).toContain(tr(REPORT.domain.books.cold_start_3.hybrid["precision@10"]));
  expect(screen.getByText("Hibrit skor nasıl hesaplanır?")).toBeTruthy();
  expect(screen.getByText("Yeni kullanıcı (cold-start) akışı")).toBeTruthy();

  fireEvent.click(screen.getAllByRole("button", { name: "Film" })[0]);
  expect(screen.getByLabelText("Film ara")).toBeTruthy();
});

it("TMDB kaynak bildirimi ve logosu görünür", () => {
  render(<App />);
  expect(screen.getByText(/uses the TMDB API but is not endorsed or certified by TMDB/)).toBeTruthy();
  expect(screen.getByAltText("TMDB").getAttribute("src")).toBe("/tmdb.svg");
});
