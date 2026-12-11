"""TMDB özet ve poster yolu (offline, önbellekli). Çalıştırma: python -m ml.enrich

Her film için data/external/tmdb/{movie_id}.json yazılır; önbellekte olan film için tekrar
istek atılmaz. Geçici hatalar önbelleğe YAZILMAZ, sonraki çalıştırmada yeniden denenir.
OpenLibrary (kitap) Faz 4'te eklenir.

TMDB v3 anahtarı URL'de taşındığı için hata mesajlarına URL asla yazılmaz.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

from ml import config

API = "https://api.themoviedb.org/3"
WORKERS = 12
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
    reason = ""
    for attempt in range(MAX_TRIES):
        wait = 2.0**attempt
        try:
            r = client.get(path, params=params)
        except httpx.HTTPError as e:
            reason = type(e).__name__
        else:
            if r.status_code == 200:
                return r.json()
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


def main() -> None:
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
