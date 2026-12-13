"""Film modelleri (CLAUDE.md §6).

python -m ml.train_movies --tune   # SVD + fold-in λ ızgarası, YALNIZCA doğrulama setinde;
                                   # seçilen değerler elle ml/config.py'ye yazılır
python -m ml.train_movies          # tüm puanlarla eğitir, artefaktları yazar (§6.6)
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from ml import config, scoring
from ml.enrich import load_cache
from ml.splits import temporal_split

SVD_GRID = {
    "n_factors": [50, 100, 150],
    "lr": [0.005, 0.01, 0.02],
    "reg": [0.05, 0.1, 0.15, 0.2],
}
MAX_EPOCHS = 60
EPOCH_STEP = 5
FOLD_IN_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 1e6]  # 1e6 ≈ kişiselleştirmesiz
FOLD_IN_SIZES = (3, 5)
TUNE_SEEDS = (42, 1, 2)


def movie_text(items: pd.DataFrame) -> pd.Series:
    """TF-IDF metni: türler + etiketler + TMDB özeti."""
    # "Sci-Fi" -> "SciFi": çok sözcüklü türler tek token kalsın.
    # Etiketlere de aynısı uygulanır ki "sci-fi" etiketi "SciFi" türüyle aynı token olsun.
    genres = items["genres"].str.replace("-", "", regex=False).str.replace(",", " ", regex=False)
    tags = items["tags"].str.replace("-", "", regex=False)
    return genres + " " + tags + " " + items["overview"]


def build_tfidf(
    text: pd.Series, params: dict | None = None, **overrides
) -> tuple[TfidfVectorizer, sparse.csr_matrix]:
    """Alanın TF-IDF ayarlarıyla (varsayılan film); overrides yalnızca doğrulama denemeleri için."""
    base = config.TFIDF_PARAMS if params is None else params
    vec = TfidfVectorizer(norm="l2", dtype=np.float32, **(base | overrides))
    return vec, vec.fit_transform(text).tocsr()


def encode(ratings: pd.DataFrame, users: pd.Index, items: pd.Index):
    u = users.get_indexer(ratings["user_id"])
    i = items.get_indexer(ratings["item_key"])
    if (u < 0).any() or (i < 0).any():
        raise ValueError("Katalogda olmayan kullanıcı veya öğe")
    return u, i, ratings["rating"].to_numpy(float)


# --- Hiperparametre seçimi (yalnızca doğrulama seti) ---------------------------
def rmse(pred: np.ndarray, truth: np.ndarray, domain: config.Domain = config.MOVIES) -> float:
    clipped = np.clip(pred, domain.rating_min, domain.rating_max)
    return float(np.sqrt(np.mean((clipped - truth) ** 2)))


def _grid_job(params: dict, train, val, shape, domain: config.Domain = config.MOVIES) -> list[dict]:
    rows = []

    def on_epoch(epoch: int, model: scoring.SVDModel) -> None:
        if epoch % EPOCH_STEP == 0:
            score = rmse(model.predict(val[0], val[1]), val[2], domain)
            rows.append({**params, "n_epochs": epoch, "rmse": score})

    try:
        scoring.svd_fit(
            *train, *shape, n_epochs=MAX_EPOCHS, seed=config.SEED, on_epoch=on_epoch, **params
        )
    except FloatingPointError:
        pass  # ıraksayan ayar; o ana kadarki satırlar yeterli
    return rows


def tune_fold_in(
    model: scoring.SVDModel, train, val, domain: config.Domain = config.MOVIES
) -> pd.DataFrame:
    """Kullanıcı başına rastgele 3 ve 5 train puanıyla fold-in, doğrulama RMSE'si."""
    rng = np.random.default_rng(config.SEED)
    (tu, ti, tr), (vu, vi, vr) = train, val
    cases = []
    for u in np.unique(vu):
        own, target = np.flatnonzero(tu == u), vu == u
        for size in FOLD_IN_SIZES:
            pick = rng.choice(own, size, replace=False)
            cases.append((ti[pick], tr[pick], vi[target], vr[target]))
    rows = []
    for lam in FOLD_IN_GRID:
        preds = [
            model.mu + model.b_i[q] + model.Q[q] @ scoring.fold_in(model, s, r, lam)
            for s, r, q, _ in cases
        ]
        truth = np.concatenate([c[3] for c in cases])
        rows.append({"lambda": lam, "rmse": rmse(np.concatenate(preds), truth, domain)})
    return pd.DataFrame(rows).sort_values("rmse", ignore_index=True)


def tune() -> None:
    items, ratings = load_clean()
    train_df, val_df, test_df = temporal_split(ratings)
    print(f"train {len(train_df):,} | doğrulama {len(val_df):,} | test {len(test_df):,} (kapalı)")
    users, keys = pd.Index(sorted(ratings["user_id"].unique())), pd.Index(items["item_key"])
    train, val = encode(train_df, users, keys), encode(val_df, users, keys)
    shape = (len(users), len(keys))

    # Süreç havuzunda BLAS iş parçacıkları çakışmasın (çakışınca ~25 kat yavaşlıyor).
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    grid = [dict(zip(SVD_GRID, v, strict=True)) for v in itertools.product(*SVD_GRID.values())]
    n = len(grid)
    with ProcessPoolExecutor(min(n, max(1, (os.cpu_count() or 2) // 2))) as pool:
        jobs = pool.map(_grid_job, grid, [train] * n, [val] * n, [shape] * n)
        table = pd.DataFrame([row for rows in jobs for row in rows])
    table = table.sort_values("rmse", kind="stable", ignore_index=True)
    base = rmse(np.full(len(val[2]), train[2].mean()), val[2])
    print(f"\nTaban çizgi (yalnızca μ) RMSE: {base:.4f}\nSVD ızgarası (ilk 10 / {len(table)}):")
    print(table.head(10).to_string(index=False))

    best = {k: table.iloc[0][k] for k in ("n_factors", "lr", "reg", "n_epochs")}
    best |= {"n_factors": int(best["n_factors"]), "n_epochs": int(best["n_epochs"])}
    print("\nTohum duyarlılığı (doğrulama RMSE):")
    for name, params in (("ızgara en iyisi", best), ("config.SVD_PARAMS", config.SVD_PARAMS)):
        scores = [
            rmse(scoring.svd_fit(*train, *shape, seed=s, **params).predict(*val[:2]), val[2])
            for s in TUNE_SEEDS
        ]
        print(f"  {name:18} {params} -> " + " ".join(f"{x:.4f}" for x in scores))

    # λ, sunulacak modelin (config.SVD_PARAMS) faktörleri üzerinde seçilir.
    model = scoring.svd_fit(*train, *shape, seed=config.SEED, **config.SVD_PARAMS)
    print(f"\nFold-in λ ({config.SVD_PARAMS}):")
    print(tune_fold_in(model, train, val).to_string(index=False))


# --- Artefaktlar (§6.6) -----------------------------------------------------------
def load_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    return tuple(
        pd.read_parquet(config.MOVIES_DIR / f"{name}_clean.parquet")
        for name in ("items", "ratings")
    )


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def train() -> None:
    out = config.MOVIES_DIR
    items, ratings = load_clean()
    items = items.merge(load_cache(), on="movie_id", how="left", validate="one_to_one")
    items["overview"] = items["overview"].fillna("")
    keys = pd.Index(items["item_key"])
    users = pd.Index(sorted(ratings["user_id"].unique()))
    u, i, r = encode(ratings, users, keys)

    vec, X = build_tfidf(movie_text(items))
    indices, scores = scoring.top_neighbors(X, config.TOP_K_NEIGHBORS)
    svd = scoring.svd_fit(u, i, r, len(users), len(keys), seed=config.SEED, **config.SVD_PARAMS)

    items["popularity"] = scoring.weighted_popularity(i, r, len(keys), config.POPULARITY_M_QUANTILE)
    items["rating_count"] = np.bincount(i, minlength=len(keys))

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
        "alpha": config.ALPHA,  # Faz 1b'de seçilir
        "params": {
            "tfidf": config.TFIDF_PARAMS,
            "svd": config.SVD_PARAMS,
            "svd_batch_size": scoring.SVD_BATCH_SIZE,
            "fold_in_lambda": config.FOLD_IN_LAMBDA,
            "popularity_m_quantile": config.POPULARITY_M_QUANTILE,
            "top_k_neighbors": config.TOP_K_NEIGHBORS,
        },
        "sizes": {
            "items": len(items),
            "users": len(users),
            "ratings": len(ratings),
            "svd_items": int(svd.item_seen.sum()),
            "tfidf_features": X.shape[1],
            "items_with_overview": int((items["overview"] != "").sum()),
            "items_with_cover": int(items["cover_url"].notna().sum()),
        },
        "raw_sha1": {f: sha1(config.MOVIELENS_RAW / f) for f in config.MOVIELENS_FILES.values()},
    }
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta["sizes"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="doğrulama setinde ızgara araması")
    tune() if ap.parse_args().tune else train()
