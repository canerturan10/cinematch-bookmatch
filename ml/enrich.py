"""Offline, önbellekli zenginleştirme. Çalıştırma: python -m ml.enrich [movies|books|covers]

- Film: TMDB özet ve poster yolu -> data/external/tmdb/{movie_id}.json
- Kitap: OpenLibrary konular, ilk cümle ve kapak ID'si -> data/external/openlibrary/{work_id}.json
  Yalnızca SVD'deki (seyreklik filtresinden geçen) eserler sorgulanır (Faz 4 kararı).
- Kapaklar (offline demo): data/external/covers/{movies|books}/. Filmde hepsi; kitapta yalnızca
  küçük bir demo kümesi, çünkü OpenLibrary kapak API'si toplu indirmeye kapalıdır.

Önbellekte olan öğe için tekrar istek atılmaz. Geçici hatalar önbelleğe YAZILMAZ, sonraki
çalıştırmada yeniden denenir.

TMDB v3 anahtarı URL'de taşındığı için hata mesajlarına URL asla yazılmaz.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from ml import config

API = "https://api.themoviedb.org/3"
OPENLIBRARY_API = "https://openlibrary.org"
# OpenLibrary yönergesi: kimliği belirtilmemiş istemci için 1 istek/sn; toplu sonuç için
# search.json kullanılmalı. Kişisel iletişim bilgisi User-Agent'a konmaz (gizlilik).
OPENLIBRARY_HEADERS = {"User-Agent": "CineMatchBookMatch/0.4 (academic project; offline cache)"}
OPENLIBRARY_MIN_INTERVAL = 1.05  # sn
OPENLIBRARY_BATCH_ISBNS = 100
OPENLIBRARY_MAX_ISBNS_PER_WORK = 10
OPENLIBRARY_MAX_SUBJECTS = 20
WORKERS = 12
COVER_WORKERS = 6
DEMO_RECOMMENDATIONS = 20  # arayüzün istediği öneri sayısı
MAX_TRIES = 4


class TransientError(Exception):
    """Yeniden denenebilir hata (önbelleğe yazılmaz)."""


def make_client(key: str, **kw) -> httpx.Client:
    # v4 "read access token" JWT'dir (eyJ...) ve başlıkta gider; v3 anahtarı sorgu parametresidir.
    if key.startswith("eyJ"):
        auth = {"headers": {"Authorization": f"Bearer {key}"}}
    else:
        auth = {"params": {"api_key": key}}
    return httpx.Client(base_url=API, timeout=20, **auth, **kw)


def get_json(client: httpx.Client, path: str, **params) -> dict | None:
    """200 -> dict, 404 -> None, diğer -> TransientError."""
    r = get_response(client, path, **params)
    return None if r is None else r.json()


def get_response(client: httpx.Client, path: str, **params) -> httpx.Response | None:
    """200 -> yanıt, 404 -> None, diğer -> TransientError (yeniden denemelerden sonra)."""
    reason = ""
    for attempt in range(MAX_TRIES):
        wait = 2.0**attempt
        try:
            r = client.get(path, params=params)
        except httpx.HTTPError as e:
            reason = type(e).__name__
        else:
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
            reason = f"HTTP {r.status_code}"
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else wait
            elif r.status_code < 500:
                break
        if attempt < MAX_TRIES - 1:
            time.sleep(wait)
    raise TransientError(reason)


def fetch_movie(client: httpx.Client, tmdb_id: str | None, imdb_id: str | None) -> dict:
    """Önce tmdbId; yoksa ya da silinmişse imdbId ile /find (film, sonra dizi)."""
    data, source = None, "tmdb_id"
    if tmdb_id:
        data = get_json(client, f"/movie/{tmdb_id}", language="en-US")
    if data is None and imdb_id:
        source = "imdb_id"
        found = get_json(client, f"/find/tt{imdb_id}", external_source="imdb_id") or {}
        hits = found.get("movie_results") or found.get("tv_results") or []
        data = hits[0] if hits else None
    if data is None:
        return {"status": "not_found"}
    return {
        "status": "ok",
        "source": source,
        "tmdb_id": data.get("id"),
        "overview": (data.get("overview") or "").strip(),
        "poster_path": data.get("poster_path"),
    }


def cache_path(movie_id: int) -> Path:
    return config.TMDB_CACHE / f"{movie_id}.json"


def load_cache() -> pd.DataFrame:
    """Önbellek -> movie_id, overview, cover_url. Önbellek yoksa boş tablo döner."""
    rows = []
    for p in sorted(config.TMDB_CACHE.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        poster = d.get("poster_path")
        rows.append(
            {
                "movie_id": int(p.stem),
                "overview": d.get("overview") or "",
                "cover_url": config.TMDB_POSTER_BASE + poster if poster else None,
            }
        )
    return pd.DataFrame(rows, columns=["movie_id", "overview", "cover_url"])


def enrich_movies(client: httpx.Client, items: pd.DataFrame) -> Counter:
    config.TMDB_CACHE.mkdir(parents=True, exist_ok=True)

    def work(row) -> str:
        path = cache_path(row.movie_id)
        if path.exists():
            return "önbellek"
        tmdb = row.tmdb_id if isinstance(row.tmdb_id, str) else None
        imdb = row.imdb_id if isinstance(row.imdb_id, str) else None
        try:
            rec = fetch_movie(client, tmdb, imdb)
        except TransientError as e:
            return f"hata ({e})"
        tmp = path.with_suffix(".tmp")  # yarım dosya önbellekte kalmasın
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return rec["status"]

    stats: Counter = Counter()
    rows = list(items[["movie_id", "tmdb_id", "imdb_id"]].itertuples(index=False))
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, status in enumerate(pool.map(work, rows), 1):
            stats[status] += 1
            if i % 1000 == 0:
                print(f"  {i:,}/{len(rows):,} {dict(stats)}", flush=True)
    return stats


# --- OpenLibrary (kitap) ------------------------------------------------------------
def ol_cache_path(work: str) -> Path:
    return config.OPENLIBRARY_CACHE / f"{work}.json"


def match_docs(docs: list[dict], works: dict[str, list[str]]) -> dict[str, dict]:
    """search.json belgelerini ISBN kesişimiyle eserlere eşler.

    Sorgu, bizim ISBN'imizi içermeyen belgeler de döndürebilir (ör. sahte ISBN'ler); bunlar
    yok sayılır. Bir esere birden çok belge uyarsa en çok ISBN'i örtüşen seçilir.
    # VARSAYIM: eşitlikte daha çok konusu olan, sonra OpenLibrary anahtarı küçük olan belge.
    """
    owner = {isbn: w for w, isbns in works.items() for isbn in isbns}
    best: dict[str, tuple] = {}
    for doc in docs:
        hits = Counter(owner[i] for i in doc.get("isbn", []) if i in owner)
        for w, n in hits.items():
            rank = (n, len(doc.get("subject") or []), _neg_key(doc.get("key", "")))
            if w not in best or rank > best[w][0]:
                best[w] = (rank, doc)
    return {w: doc_record(doc) for w, (_, doc) in best.items()}


def _neg_key(key: str) -> tuple:
    return tuple(-ord(c) for c in key)


def doc_record(doc: dict) -> dict:
    first = doc.get("first_sentence") or [""]
    return {
        "status": "ok",
        "ol_key": doc.get("key"),
        "subjects": (doc.get("subject") or [])[:OPENLIBRARY_MAX_SUBJECTS],
        "first_sentence": (first[0] if isinstance(first, list) else str(first)).strip(),
        "cover_id": doc.get("cover_i"),
    }


def batches(works: dict[str, list[str]]):
    """Eserleri, istek başına en fazla OPENLIBRARY_BATCH_ISBNS ISBN olacak şekilde gruplar."""
    batch: dict[str, list[str]] = {}
    size = 0
    for w, isbns in works.items():
        isbns = isbns[:OPENLIBRARY_MAX_ISBNS_PER_WORK]
        if batch and size + len(isbns) > OPENLIBRARY_BATCH_ISBNS:
            yield batch
            batch, size = {}, 0
        batch[w] = isbns
        size += len(isbns)
    if batch:
        yield batch


def write_cache(path: Path, rec: dict) -> None:
    tmp = path.with_suffix(".tmp")  # yarım dosya önbellekte kalmasın
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def enrich_books(client: httpx.Client, works: dict[str, list[str]]) -> Counter:
    config.OPENLIBRARY_CACHE.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    todo = {w: i for w, i in works.items() if not ol_cache_path(w).exists()}
    stats["önbellek"] = len(works) - len(todo)
    last = 0.0
    for n, batch in enumerate(batches(todo), 1):
        wait = OPENLIBRARY_MIN_INTERVAL - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.monotonic()
        isbns = [i for v in batch.values() for i in v]
        q = "isbn:(" + " OR ".join(isbns) + ")"
        try:
            data = (
                get_json(
                    client,
                    "/search.json",
                    q=q,
                    limit=500,
                    fields="key,isbn,subject,first_sentence,cover_i",
                )
                or {}
            )
        except TransientError as e:
            stats[f"hata ({e})"] += len(batch)
            continue
        found = match_docs(data.get("docs", []), batch)
        for w in batch:
            rec = found.get(w, {"status": "not_found"})
            write_cache(ol_cache_path(w), rec)
            stats[rec["status"]] += 1
        if n % 10 == 0:
            print(f"  {n} istek {dict(stats)}", flush=True)
    return stats


def load_openlibrary_cache() -> pd.DataFrame:
    """Önbellek -> work_id, subjects ('; ' ile), first_sentence, cover_url."""
    rows = []
    for p in sorted(config.OPENLIBRARY_CACHE.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        cover = d.get("cover_id")
        rows.append(
            {
                "work_id": p.stem,
                "subjects": "; ".join(d.get("subjects") or []),
                "first_sentence": d.get("first_sentence") or "",
                "cover_url": f"{config.OPENLIBRARY_COVER_BASE}/{cover}-M.jpg" if cover else None,
            }
        )
    return pd.DataFrame(rows, columns=["work_id", "subjects", "first_sentence", "cover_url"])


def main_books() -> None:
    items = pd.read_parquet(config.BOOKS_DIR / "items_clean.parquet")
    cf = items[items["in_cf"]]
    works = dict(zip(cf["work_id"], cf["isbns"].map(list), strict=True))
    with httpx.Client(base_url=OPENLIBRARY_API, timeout=60, headers=OPENLIBRARY_HEADERS) as c:
        stats = enrich_books(c, works)
    print("Sonuç:", dict(stats))
    cache = load_openlibrary_cache()
    cache = cache[cache["work_id"].isin(works)]
    print(
        f"Önbellek: {len(cache):,}/{len(works):,} eser"
        f" | konulu: {(cache['subjects'] != '').sum():,}"
        f" | kapaklı: {cache['cover_url'].notna().sum():,}"
    )
    if len(cache) < len(works):
        sys.exit("Bazı eserler alınamadı; enrich'i yeniden çalıştırın.")


# --- Offline demo kapakları (§10) ---------------------------------------------------
def download_cover(client: httpx.Client, url: str, path: Path) -> str:
    if path.exists():
        return "önbellek"
    try:
        r = get_response(client, url)
    except TransientError as e:
        return f"hata ({e})"
    if r is None or not r.content.startswith(b"\xff\xd8"):  # yalnızca gerçek JPEG saklanır
        return "kapak yok"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(r.content)
    tmp.replace(path)
    return "ok"


def demo_books() -> pd.DataFrame:
    """Kapağı indirilecek kitaplar: en çok puanlananlar, demo kitapları, komşuları ve demo
    kitaplarından herhangi üçü seçilince sunulan öneriler."""
    from backend.recommender import BookRecommender  # yalnızca burada: sunulan listenin aynısı

    d = config.BOOKS_DIR
    items = pd.read_parquet(d / "items.parquet", columns=["item_key", "rating_count", "cover_url"])
    seeds = np.flatnonzero(items["item_key"].isin(config.DEMO_BOOK_SEEDS))
    with np.load(d / "neighbors.npz") as z:
        near = z["indices"][seeds, : config.DEMO_BOOK_NEIGHBORS].ravel()
    top = items["rating_count"].nlargest(config.DEMO_BOOK_POPULAR).index
    model = BookRecommender(d)
    shown = {
        s.index
        for trio in itertools.combinations(seeds.tolist(), 3)
        for s in model.recommend([(i, model.default_like) for i in trio], DEMO_RECOMMENDATIONS)[0]
    }
    chosen = items.loc[sorted({*seeds.tolist(), *near[near >= 0].tolist(), *top, *shown})]
    return chosen[chosen["cover_url"].notna()]


def main_covers() -> None:
    movies = pd.read_parquet(config.MOVIES_DIR / "items.parquet", columns=["item_key", "cover_url"])
    movies = movies[movies["cover_url"].notna()]
    jobs = {"movies": movies, "books": demo_books()}
    failed = 0
    for name, df in jobs.items():
        out = config.COVERS_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        todo = [
            (u, out / f"{k.split(':')[1]}.jpg") for k, u in df[["item_key", "cover_url"]].values
        ]
        stats: Counter = Counter()
        # TMDB anahtarı görsel isteklerine eklenmez; görseller anahtarsızdır.
        with httpx.Client(timeout=30, headers=OPENLIBRARY_HEADERS, follow_redirects=True) as c:
            if name == "movies":
                with ThreadPoolExecutor(COVER_WORKERS) as pool:
                    stats.update(pool.map(lambda j: download_cover(c, *j), todo))
            else:
                for url, path in todo:
                    status = download_cover(c, url, path)
                    stats[status] += 1
                    if status != "önbellek":
                        time.sleep(OPENLIBRARY_MIN_INTERVAL)
        failed += sum(n for s, n in stats.items() if s.startswith("hata"))
        print(f"Kapaklar ({name}): {dict(stats)}", flush=True)
    if failed:
        sys.exit(f"{failed} kapak alınamadı; enrich covers'ı yeniden çalıştırın.")


def main(argv: list[str] | None = None) -> None:
    target = (argv if argv is not None else sys.argv[1:]) or ["movies", "books"]
    if "covers" in target:  # eğitimden sonra: items.parquet ve neighbors.npz gerekir
        main_covers()
    if "movies" in target:
        main_movies()
    if "books" in target and (config.BOOKS_DIR / "items_clean.parquet").exists():
        main_books()


def main_movies() -> None:
    items = pd.read_parquet(config.MOVIES_DIR / "items_clean.parquet")
    # utf-8-sig: Not Defteri'nin eklediği BOM anahtar adını bozmasın.
    load_dotenv(config.ROOT / ".env", encoding="utf-8-sig")
    key = (os.environ.get("TMDB_API_KEY") or "").strip()
    missing = [m for m in items["movie_id"] if not cache_path(m).exists()]
    if missing and not key:
        sys.exit("TMDB_API_KEY bulunamadı (.env). Özet/poster olmadan da eğitim yapılabilir.")
    if missing:
        with make_client(key) as client:
            try:
                get_json(client, "/configuration")
            except TransientError as e:
                sys.exit(f"TMDB'ye erişilemedi: {e} (HTTP 401 ise anahtar geçersizdir)")
            stats = enrich_movies(client, items)
        print("Sonuç:", dict(stats))
    cache = load_cache()
    print(
        f"Önbellek: {len(cache):,}/{len(items):,} film | özetli: "
        f"{(cache['overview'] != '').sum():,} | posterli: {cache['cover_url'].notna().sum():,}"
    )
    if len(cache) < len(items):
        sys.exit("Bazı filmler alınamadı; enrich'i yeniden çalıştırın.")


if __name__ == "__main__":
    main()
