"""Kitap modelleri (CLAUDE.md §6). train_movies ile aynı yol, kitaba özgü farklarla:

- Katalog: en az bir açık puanlı eserler (136k). İçerik modeli ve popülerlik tüm katalogda.
- SVD yalnızca seyreklik filtresinden geçen puanlarla (`in_cf`); diğer eserlerde cf_score
  normalize popülerliktir (§5.3, §6.5).
- Puanlar yalnızca açık puanlardır (1–10); 0 (örtük) hiçbir modele girmez (§5.2, §12).

python -m ml.train_books --tune   # SVD + fold-in λ ızgarası, YALNIZCA doğrulama setinde
python -m ml.train_books          # artefaktları yazar (§6.6)
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from ml import config, scoring
from ml.enrich import load_openlibrary_cache
from ml.preprocess_books import sparsity_filter
from ml.splits import random_split
from ml.train_movies import _grid_job, build_tfidf, encode, rmse, sha1, tune_fold_in

D = config.BOOKS
SVD_GRID = {
    "n_factors": [10, 25, 50, 100],
    "lr": [0.005, 0.01, 0.02],
    "reg": [0.05, 0.1, 0.2, 0.4],
}
NEIGHBOR_CHUNK = 256  # 256 × 136k float32 ≈ 140 MB blok


def book_text(items: pd.DataFrame) -> pd.Series:
    """§6.2: başlık + yazar (×2) + yayınevi + OpenLibrary konuları ve ilk cümlesi."""
    # VARSAYIM: OpenLibrary "açıklama"sı eser başına ayrı istek gerektirdiği için alınmadı
    # (toplu istek yönergesi); yerine search.json'un verdiği ilk cümle kullanılır.
    author = items["author"].fillna("")
    return (
        items["display_title"] + " " + author + " " + author + " " + items["publisher"].fillna("")
        + " " + items["subjects"].fillna("") + " " + items["first_sentence"].fillna("")
    )  # fmt: skip


def load_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    items = pd.read_parquet(D.directory / "items_clean.parquet")
    ratings = pd.read_parquet(D.directory / "ratings_clean.parquet")
    items = items.merge(load_openlibrary_cache(), on="work_id", how="left", validate="one_to_one")
    for col in ("subjects", "first_sentence"):
        items[col] = items[col].fillna("")
    return items, ratings


def cf_part(ratings: pd.DataFrame) -> pd.DataFrame:
    """Seyreklik filtresi verilen puanlar üzerinde yeniden kurulur (§5.3).

    Değerlendirmede train'e uygulanır ki test puanları filtre üyeliğini etkilemesin.
    """
    df = ratings.assign(work_id=ratings["item_key"])
    kept = sparsity_filter(df, config.MIN_RATINGS_PER_BOOK, config.MIN_RATINGS_PER_USER)
    return kept.drop(columns="work_id")


def popularity(ratings: pd.DataFrame, keys: pd.Index) -> np.ndarray:
    """Tüm açık puanlarla (filtre dışı eserler dahil) ağırlıklı popülerlik, puan ölçeğinde."""
    i = keys.get_indexer(ratings["item_key"])
    r = ratings["rating"].to_numpy(float)
    return scoring.weighted_popularity(i, r, len(keys), config.POPULARITY_M_QUANTILE)


# --- Hiperparametre seçimi (yalnızca doğrulama seti) ---------------------------
def tune() -> None:
    items, ratings = load_clean()
    train_df, val_df, test_df = random_split(ratings)
    cf_train = cf_part(train_df)
    users = pd.Index(sorted(cf_train["user_id"].unique()))
    keys = pd.Index(items["item_key"])
    cf_items = set(cf_train["item_key"])
    val_cf = val_df[val_df["user_id"].isin(users) & val_df["item_key"].isin(cf_items)]
    print(
        f"train {len(train_df):,} (SVD: {len(cf_train):,}, {len(users):,} kullanıcı, "
        f"{len(cf_items):,} eser) | doğrulama SVD {len(val_cf):,} | test {len(test_df):,} (kapalı)"
    )
    train, val = encode(cf_train, users, keys), encode(val_cf, users, keys)
    shape = (len(users), len(keys))

    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    grid = [dict(zip(SVD_GRID, v, strict=True)) for v in itertools.product(*SVD_GRID.values())]
    n = len(grid)
    with ProcessPoolExecutor(min(n, max(1, (os.cpu_count() or 2) // 2))) as pool:
        jobs = pool.map(_grid_job, grid, [train] * n, [val] * n, [shape] * n, [D] * n)
        table = pd.DataFrame([row for rows in jobs for row in rows])
    table = table.sort_values("rmse", kind="stable", ignore_index=True)
    base = rmse(np.full(len(val[2]), train[2].mean()), val[2], D)
    print(f"\nTaban çizgi (yalnızca μ) RMSE: {base:.4f}\nSVD ızgarası (ilk 10 / {len(table)}):")
    print(table.head(10).to_string(index=False))

    best = {k: table.iloc[0][k] for k in ("n_factors", "lr", "reg", "n_epochs")}
    best |= {"n_factors": int(best["n_factors"]), "n_epochs": int(best["n_epochs"])}
    print("\nTohum duyarlılığı (doğrulama RMSE):")
    for name, params in (("ızgara en iyisi", best), ("config.BOOK_SVD_PARAMS", D.svd_params)):
        scores = [
            rmse(scoring.svd_fit(*train, *shape, seed=s, **params).predict(*val[:2]), val[2], D)
            for s in (42, 1, 2)
        ]
        print(f"  {name:22} {params} -> " + " ".join(f"{x:.4f}" for x in scores))

    model = scoring.svd_fit(*train, *shape, seed=config.SEED, **D.svd_params)
    print(f"\nFold-in λ ({D.svd_params}):")
    print(tune_fold_in(model, train, val, D).to_string(index=False))


# --- Artefaktlar (§6.6) -----------------------------------------------------------
def train() -> None:
    if D.alpha is None:
        raise SystemExit("config.BOOK_ALPHA yok: önce python -m ml.evaluate ile doğrulamada seçin.")
    out = D.directory
    items, ratings = load_clean()
    keys = pd.Index(items["item_key"])
    cf = ratings[ratings["in_cf"]]
    users = pd.Index(sorted(cf["user_id"].unique()))
    u, i, r = encode(cf, users, keys)

    vec, X = build_tfidf(book_text(items), D.tfidf_params)
    indices, scores = scoring.top_neighbors(X, config.TOP_K_NEIGHBORS, chunk=NEIGHBOR_CHUNK)
    svd = scoring.svd_fit(u, i, r, len(users), len(keys), seed=config.SEED, **D.svd_params)
    items["popularity"] = popularity(ratings, keys)
    items["cover_url"] = items["cover_url"].astype("object")

    joblib.dump(vec, out / "tfidf_vectorizer.joblib")
    sparse.save_npz(out / "tfidf_matrix.npz", X)
    np.savez_compressed(out / "neighbors.npz", indices=indices, scores=scores)
    svd.save(out / "svd.npz", users.to_numpy())
    items.to_parquet(out / "items.parquet", index=False)
    pd.DataFrame({"item_key": keys, "index": np.arange(len(keys))}).to_parquet(
        out / "item_index.parquet", index=False
    )
    meta = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": config.SEED,
        "alpha": D.alpha,
        "params": {
            "tfidf": D.tfidf_params,
            "svd": D.svd_params,
            "svd_batch_size": scoring.SVD_BATCH_SIZE,
            "fold_in_lambda": D.fold_in_lambda,
            "popularity_m_quantile": config.POPULARITY_M_QUANTILE,
            "top_k_neighbors": config.TOP_K_NEIGHBORS,
            "min_ratings_per_book": config.MIN_RATINGS_PER_BOOK,
            "min_ratings_per_user": config.MIN_RATINGS_PER_USER,
        },
        "sizes": {
            "items": len(items),
            "users": len(users),
            "ratings": len(ratings),
            "svd_ratings": len(cf),
            "svd_items": int(svd.item_seen.sum()),
            "tfidf_features": X.shape[1],
            "items_with_subjects": int((items["subjects"] != "").sum()),
            "items_with_cover": int(items["cover_url"].notna().sum()),
        },
        "raw_sha1": {
            f: sha1(config.BOOKCROSSING_RAW / f) for f in config.BOOKCROSSING_FILES.values()
        },
    }
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta["sizes"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="doğrulama setinde ızgara araması")
    tune() if ap.parse_args().tune else train()
