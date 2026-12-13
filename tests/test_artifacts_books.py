"""Faz 4: üretilmiş kitap artefaktları (§6.6). Artefakt yoksa atlanır (git'e girmezler)."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from ml import config, scoring

D = config.BOOKS_DIR
pytestmark = pytest.mark.skipif(
    not (D / "meta.json").exists(), reason="önce: .\\tasks.ps1 preprocess; enrich; train"
)


@pytest.fixture(scope="module")
def items():
    return pd.read_parquet(D / "items.parquet")


@pytest.fixture(scope="module")
def ratings():
    return pd.read_parquet(D / "ratings_clean.parquet")


def test_items_and_index(items):
    need = {"item_key", "display_title", "year", "author", "cover_url", "popularity", "isbns"}
    assert need <= set(items.columns)
    assert items["item_key"].is_unique
    assert items["item_key"].str.fullmatch(r"book:[0-9a-f]{12}").all()
    assert (items["item_key"] == "book:" + items["work_id"]).all()
    index = pd.read_parquet(D / "item_index.parquet")
    assert index["item_key"].tolist() == items["item_key"].tolist()
    assert index["index"].tolist() == list(range(len(items)))
    assert items["popularity"].between(config.BOOK_RATING_MIN, config.BOOK_RATING_MAX).all()
    assert not items["display_title"].str.contains("&amp;", regex=False).any()
    assert items["isbns"].map(len).min() >= 1
    assert (items["cover_isbn"] == items["isbns"].str[0]).all()


def test_no_implicit_zero_ratings(ratings):
    """§5.2/§12: 0 (örtük) puan hiçbir modele girmez."""
    assert ratings["rating"].between(1, 10).all()


def test_catalog_keeps_books_outside_cf(items):
    """§5.3: filtre dışındaki kitaplar katalogda kalır, yalnızca SVD'de yoktur."""
    assert items["in_cf"].sum() < len(items)
    assert (items["rating_count"] >= 1).all()  # katalog: en az bir açık puanlı eserler


def test_tfidf(items):
    X = sparse.load_npz(D / "tfidf_matrix.npz")
    vec = joblib.load(D / "tfidf_vectorizer.joblib")
    assert X.shape == (len(items), len(vec.vocabulary_))
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A1
    assert np.all(np.isclose(norms, 1, atol=1e-5) | (norms == 0))


def test_neighbors(items):
    with np.load(D / "neighbors.npz") as z:
        idx, val = z["indices"], z["scores"]
    assert idx.shape == val.shape == (len(items), config.TOP_K_NEIGHBORS)
    assert val.min() >= 0 and val.max() <= 1 and (np.diff(val, axis=1) <= 0).all()
    assert not (idx == np.arange(len(items))[:, None]).any(), "öğe kendine komşu olmamalı"


def test_svd_only_on_filtered_ratings(items, ratings):
    svd, users = scoring.SVDModel.load(D / "svd.npz")
    assert len(svd.b_i) == len(svd.Q) == len(items)
    assert len(svd.b_u) == len(svd.P) == len(users)
    np.testing.assert_array_equal(svd.item_seen, items["in_cf"].to_numpy())
    assert set(users) == set(ratings.loc[ratings["in_cf"], "user_id"])


def test_meta_matches_config():
    meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
    p = meta["params"]
    assert meta["seed"] == config.SEED
    assert meta["alpha"] == config.BOOK_ALPHA
    assert p["svd"] == config.BOOK_SVD_PARAMS, "config değişti; yeniden eğitin"
    assert p["fold_in_lambda"] == config.BOOK_FOLD_IN_LAMBDA
    assert p["tfidf"] == config.BOOK_TFIDF_PARAMS
    assert p["popularity_m_quantile"] == config.POPULARITY_M_QUANTILE
    assert (p["min_ratings_per_book"], p["min_ratings_per_user"]) == (
        config.MIN_RATINGS_PER_BOOK,
        config.MIN_RATINGS_PER_USER,
    )
    assert set(meta["raw_sha1"]) == set(config.BOOKCROSSING_FILES.values())
    for name, digest in meta["raw_sha1"].items():
        raw = (config.BOOKCROSSING_RAW / name).read_bytes()
        assert hashlib.sha1(raw).hexdigest() == digest, f"{name} değişti; yeniden eğitin"
