"""Faz 1a: üretilmiş film artefaktları (§6.6). Artefakt yoksa atlanır (git'e girmezler)."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from ml import config, scoring

D = config.MOVIES_DIR
pytestmark = pytest.mark.skipif(
    not (D / "meta.json").exists(), reason="önce: .\\tasks.ps1 preprocess; enrich; train"
)


@pytest.fixture(scope="module")
def items():
    return pd.read_parquet(D / "items.parquet")


def test_items_and_index(items):
    need = {"item_key", "display_title", "year", "genres", "cover_url", "popularity"}
    assert need <= set(items.columns)
    assert items["item_key"].is_unique and items["item_key"].str.match(r"^movie:\d+$").all()
    index = pd.read_parquet(D / "item_index.parquet")
    assert index["item_key"].tolist() == items["item_key"].tolist()
    assert index["index"].tolist() == list(range(len(items)))
    assert items["popularity"].between(config.MOVIE_RATING_MIN, config.MOVIE_RATING_MAX).all()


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


def test_svd(items):
    svd, users = scoring.SVDModel.load(D / "svd.npz")
    assert len(svd.b_i) == len(svd.Q) == len(items)
    assert len(svd.b_u) == len(svd.P) == len(users)
    np.testing.assert_array_equal(svd.item_seen, items["rating_count"] > 0)


def test_meta_matches_config():
    meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
    assert meta["params"]["svd"] == config.SVD_PARAMS, "config değişti; yeniden eğitin"
    assert meta["params"]["fold_in_lambda"] == config.FOLD_IN_LAMBDA
    p = meta["params"]
    assert meta["seed"] == config.SEED
    assert p["tfidf"] == config.TFIDF_PARAMS
    assert p["svd_batch_size"] == scoring.SVD_BATCH_SIZE
    assert p["popularity_m_quantile"] == config.POPULARITY_M_QUANTILE
    assert p["top_k_neighbors"] == config.TOP_K_NEIGHBORS
    assert set(meta["raw_sha1"]) == set(config.MOVIELENS_FILES.values())
    for name, digest in meta["raw_sha1"].items():
        raw = (config.MOVIELENS_RAW / name).read_bytes()
        assert hashlib.sha1(raw).hexdigest() == digest, f"{name} değişti; yeniden eğitin"
