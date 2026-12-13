"""Faz 1a: ml/scoring.py — normalizasyon, hibrit, açıklanabilirlik, SVD, fold-in."""

import numpy as np
import pytest
from scipy import sparse

from ml import scoring

N_USERS, N_ITEMS = 40, 30
FIT_KW = {"n_factors": 4, "lr": 0.02, "reg": 0.02, "n_epochs": 60, "seed": 42, "batch_size": 32}


def _ratings():
    """Bilinen düşük ranklı yapıdan puanlar; son öğe hiç puanlanmamış (SVD dışı)."""
    rng = np.random.default_rng(0)
    P, Q = rng.normal(0, 0.8, (N_USERS, 2)), rng.normal(0, 0.8, (N_ITEMS, 2))
    u, i = np.nonzero(rng.random((N_USERS, N_ITEMS)) < 0.6)
    keep = i != N_ITEMS - 1
    u, i = u[keep], i[keep]
    return u, i, np.clip(3.5 + (P[u] * Q[i]).sum(1), 0.5, 5.0)


@pytest.fixture(scope="module")
def svd():
    return scoring.svd_fit(*_ratings(), N_USERS, N_ITEMS, **FIT_KW)


@pytest.fixture(scope="module")
def X():
    m = np.random.default_rng(1).random((N_ITEMS, 12))
    m[m < 0.5] = 0
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    return sparse.csr_matrix(m)


def _score(X, svd, items, ratings, alpha=0.6, **kw):
    return scoring.score_user(
        X,
        svd,
        np.full(N_ITEMS, 3.2),
        np.array(items, dtype=int),
        np.array(ratings, dtype=float),
        alpha=alpha,
        r_min=0.5,
        r_max=5.0,
        fold_in_lambda=2.0,
        cold_start_threshold=5,
        min_fold_in_items=2,
        like_min=4.0,
        **kw,
    )


# --- Normalizasyon -------------------------------------------------------------
@pytest.mark.parametrize(
    "r,lo,hi,expected",
    [(0.5, 0.5, 5, 0), (5, 0.5, 5, 1), (2.75, 0.5, 5, 0.5), (1, 1, 10, 0), (10, 1, 10, 1)],
)
def test_normalize_rating_bounds(r, lo, hi, expected):
    assert scoring.normalize_rating(np.array([r]), lo, hi)[0] == pytest.approx(expected)


def test_normalize_rating_clips():
    out = scoring.normalize_rating(np.array([-3.0, 9.0]), 0.5, 5.0)
    assert out.tolist() == [0.0, 1.0]


def test_combine_rejects_unnormalized_scores():
    with pytest.raises(ValueError, match="normalize"):
        scoring.combine(np.array([0.2]), np.array([4.5]), np.array([0]), 0.5)
    with pytest.raises(ValueError, match="normalize"):
        scoring.combine(np.array([1.7]), np.array([0.5]), np.array([0]), 0.5)


# --- Hibrit ve paylar ------------------------------------------------------------
def test_hybrid_formula_and_shares():
    s = scoring.combine(np.array([0.5]), np.array([0.8]), np.array([0]), 0.6)
    assert s.hybrid[0] == pytest.approx(0.6 * 0.8 + 0.4 * 0.5)
    assert s.collab_share[0] == pytest.approx(0.48 / 0.68)
    assert s.content_share[0] == pytest.approx(0.20 / 0.68)


@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_shares_sum_to_one_or_zero(X, svd, alpha):
    s = _score(X, svd, [0, 1, 2], [4.5, 4.5, 4.5], alpha=alpha)
    expected = np.where(s.hybrid > 0, 1.0, 0.0)
    np.testing.assert_allclose(s.content_share + s.collab_share, expected)


def test_zero_hybrid_has_zero_shares():
    s = scoring.combine(np.array([0.0]), np.array([0.0]), np.array([0]), 0.5)
    assert (s.hybrid[0], s.content_share[0], s.collab_share[0]) == (0, 0, 0)


def test_missing_cf_uses_content_only():
    s = scoring.combine(np.array([0.4]), np.array([np.nan]), np.array([0]), 0.7)
    assert s.hybrid[0] == pytest.approx(0.4)
    assert s.alpha_effective[0] == 0
    assert scoring.CF_SOURCES[s.cf_source[0]] == "none"


@pytest.mark.parametrize("n,expected", [(0, 0), (3, 0.36), (5, 0.6), (50, 0.6)])
def test_effective_alpha(n, expected):
    assert scoring.effective_alpha(0.6, n, 5) == pytest.approx(expected)


# --- SVD ---------------------------------------------------------------------------
def test_svd_learns(svd):
    u, i, r = _ratings()
    rmse = np.sqrt(np.mean((svd.predict(u, i) - r) ** 2))
    assert rmse < 0.6 * r.std()


def test_svd_is_deterministic(svd):
    again = scoring.svd_fit(*_ratings(), N_USERS, N_ITEMS, **FIT_KW)
    np.testing.assert_array_equal(svd.Q, again.Q)
    np.testing.assert_array_equal(svd.P, again.P)


def test_svd_unseen_item_has_no_factors(svd):
    assert not svd.item_seen[-1]
    assert svd.b_i[-1] == 0 and not svd.Q[-1].any()


def test_svd_predict_all_matches_predict(svd):
    every = np.arange(N_ITEMS)
    np.testing.assert_allclose(svd.predict_all(3), svd.predict(np.full(N_ITEMS, 3), every))


def test_svd_save_load(svd, tmp_path):
    ids = np.arange(100, 100 + N_USERS)
    svd.save(tmp_path / "svd.npz", ids)
    loaded, user_ids = scoring.SVDModel.load(tmp_path / "svd.npz")
    np.testing.assert_array_equal(user_ids, ids)
    np.testing.assert_array_equal(loaded.predict_all(0), svd.predict_all(0))


# --- Fold-in ------------------------------------------------------------------------
def test_fold_in_hand_computed():
    """Tek faktör: p = q·e / (q² + λ) = 2·1 / (4 + 1) = 0.4"""
    m = scoring.SVDModel(
        mu=3.0,
        b_u=np.zeros(1),
        b_i=np.array([0.5]),
        P=np.zeros((1, 1)),
        Q=np.array([[2.0]]),
        item_seen=np.array([True]),
    )
    p = scoring.fold_in(m, np.array([0]), np.array([4.5]), lam=1.0)
    np.testing.assert_allclose(p, [0.4])


def test_fold_in_recovers_known_vector(svd):
    items = np.arange(20)
    p_true = np.array([0.5, -0.3, 0.2, 0.1])
    r = svd.mu + svd.b_i[items] + svd.Q[items] @ p_true
    np.testing.assert_allclose(scoring.fold_in(svd, items, r, 1e-9), p_true, atol=1e-5)


def test_fold_in_shrinks_with_lambda_and_keeps_model(svd):
    before = svd.Q.copy()
    items, r = np.array([0, 1, 2]), np.array([5.0, 4.5, 1.0])
    small, big = (np.linalg.norm(scoring.fold_in(svd, items, r, x)) for x in (0.1, 100))
    assert big < small
    np.testing.assert_array_equal(svd.Q, before)


# --- score_user: kaynak seçimi --------------------------------------------------------
def _sources(s):
    return [scoring.CF_SOURCES[c] for c in s.cf_source]


def test_cold_start_uses_fold_in(X, svd):
    src = _sources(_score(X, svd, [0, 1, 2], [4.5, 5.0, 3.0]))
    assert set(src[:-1]) == {"fold_in"}
    assert src[-1] == "popularity"  # SVD'de olmayan öğe


def test_too_few_svd_items_fall_back_to_popularity(X, svd):
    # 2 seçim var ama biri SVD'de değil -> |S| = 1 < 2
    s = _score(X, svd, [0, N_ITEMS - 1], [4.5, 4.5])
    assert set(_sources(s)) == {"popularity"}
    np.testing.assert_allclose(s.cf_score, (3.2 - 0.5) / 4.5)


def test_known_user_uses_svd(X, svd):
    s = _score(X, svd, range(6), [4, 5, 3, 2, 4, 5], svd_user=7)
    assert set(_sources(s)[:-1]) == {"svd"}
    np.testing.assert_allclose(
        s.cf_score[:-1], scoring.normalize_rating(svd.predict_all(7), 0.5, 5.0)[:-1]
    )


def test_all_scores_in_unit_interval(X, svd):
    s = _score(X, svd, [0, 1, 2], [5.0, 0.5, 5.0])
    for a in (s.hybrid, s.cb_score, s.cf_score):
        assert a.min() >= 0 and a.max() <= 1


def test_cold_start_alpha_scales_with_n(X, svd):
    """§6.5: n < 5 ise α_eff = α·n/5 — score_user bunu gerçekten uyguluyor mu?"""
    for n in (3, 4, 5, 6):
        s = _score(X, svd, range(n), [4.0 + 0.1 * k for k in range(n)], alpha=0.6)
        has_cf = ~np.isnan(s.cf_score)
        np.testing.assert_allclose(s.alpha_effective[has_cf], 0.6 * min(n / 5, 1))
        cf = np.nan_to_num(s.cf_score)
        expected = s.alpha_effective * cf + (1 - s.alpha_effective) * s.cb_score
        np.testing.assert_allclose(s.hybrid, expected)


def test_fold_in_scores_match_formula(X, svd):
    items, r = np.array([0, 1, 2, 3]), np.array([5.0, 4.0, 1.0, 3.5])
    s = _score(X, svd, items, r)
    p_u = scoring.fold_in(svd, items, r, 2.0)
    expected = scoring.normalize_rating(svd.mu + svd.b_i + svd.Q @ p_u, 0.5, 5.0)
    np.testing.assert_allclose(s.cf_score[:-1], expected[:-1])


def test_duplicates_count_once(X, svd):
    """Aynı öğe 3 kez: |S| = 1 < 2 -> popülerlik, n = 1 -> α_eff = α/5."""
    s = _score(X, svd, [0, 0, 0], [4.5, 4.5, 4.5])
    assert set(_sources(s)) == {"popularity"}
    np.testing.assert_allclose(s.alpha_effective, 0.6 / 5)
    items, r = scoring.dedupe([2, 0, 2], [5.0, 3.0, 4.0])
    assert items.tolist() == [0, 2] and r.tolist() == [3.0, 4.5]


def test_combine_rejects_nan_content():
    with pytest.raises(ValueError, match="NaN"):
        scoring.combine(np.array([np.nan]), np.array([0.5]), np.array([0]), 0.5)


def test_svd_regularization_shrinks_factors():
    kw = FIT_KW | {"n_epochs": 30}
    weak = scoring.svd_fit(*_ratings(), N_USERS, N_ITEMS, **(kw | {"reg": 0.0}))
    strong = scoring.svd_fit(*_ratings(), N_USERS, N_ITEMS, **(kw | {"reg": 0.5}))
    assert np.linalg.norm(strong.Q) < 0.7 * np.linalg.norm(weak.Q)
    assert np.abs(strong.b_i).sum() < np.abs(weak.b_i).sum()


def test_no_history_is_safe(X, svd):
    s = _score(X, svd, [], [])
    assert not np.isnan(s.hybrid).any()


# --- İçerik ---------------------------------------------------------------------------
def test_profile_weights_above_mean_only(X):
    p = scoring.user_profile(X, np.array([0, 1]), np.array([5.0, 1.0]), like_min=4.0)
    np.testing.assert_allclose(p, X[0].toarray().ravel(), atol=1e-12)


@pytest.mark.parametrize("ratings", [[4.5] * 3, [4.0] * 3, [4.4 + 0.1, 4.5, 4.5]])
def test_profile_equal_ratings_use_equal_weights(X, ratings):
    expected = X[[0, 1, 2]].toarray().sum(0)
    p = scoring.user_profile(X, np.array([0, 1, 2]), np.array(ratings), like_min=4.0)
    np.testing.assert_allclose(p, expected / np.linalg.norm(expected))


@pytest.mark.parametrize("ratings", [[1.0] * 3, [3.5] * 3, [0.5]])
def test_profile_ignores_equal_low_ratings(X, ratings):
    """Hepsi aynı ve beğendim eşiğinin altında: profil boş, içerik skoru 0."""
    items = np.arange(len(ratings))
    assert not scoring.user_profile(X, items, np.array(ratings), like_min=4.0).any()
    assert not scoring.content_scores(X, items, np.array(ratings), like_min=4.0).any()


def test_low_rated_cold_start_has_no_content_share(X, svd):
    s = _score(X, svd, [0, 1, 2], [1.0, 1.0, 1.0])
    assert not s.cb_score.any() and not s.content_share.any()


def test_top_neighbors_matches_brute_force(X):
    idx, val = scoring.top_neighbors(X, 5, chunk=7)
    dense = (X @ X.T).toarray()
    np.fill_diagonal(dense, -1)
    np.testing.assert_allclose(val, -np.sort(-dense, axis=1)[:, :5], atol=1e-6)
    assert not (idx == np.arange(N_ITEMS)[:, None]).any()


def test_top_neighbors_marks_zero_similarity():
    idx, val = scoring.top_neighbors(sparse.csr_matrix(np.eye(3)), 2)
    assert (idx == -1).all() and (val == 0).all()


# --- Popülerlik ve top-k ----------------------------------------------------------------
def test_weighted_popularity_imdb_formula():
    items, r = np.array([0, 0, 0, 1]), np.array([5.0, 5.0, 5.0, 1.0])
    pop = scoring.weighted_popularity(items, r, 3, m_quantile=0.5)  # v=[3,1] -> m=2, C=4
    np.testing.assert_allclose(pop, [(15 + 8) / 5, (1 + 8) / 3, 4.0])


def test_top_k_excludes_seen():
    out = scoring.top_k(np.array([0.9, 0.8, 0.8, 0.1]), np.array([0]), 2)
    assert out.tolist() == [1, 2]


def test_top_k_never_returns_seen_when_k_is_large():
    assert scoring.top_k(np.array([0.9, 0.8]), np.array([0]), 10).tolist() == [1]


# --- Faz 4: kısmi sıralama eşdeğerliği (büyük katalog için hızlandırma) -------------------
def _reference_top_k(scores, exclude, k):
    s = np.array(scores, dtype=float)
    s[np.asarray(exclude, dtype=np.int64)] = -np.inf
    order = np.argsort(-s, kind="stable")[:k]
    return order[np.isfinite(s[order])]


@pytest.mark.parametrize("seed", range(30))
def test_top_k_matches_full_stable_sort(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 300))
    # Bol eşitlik: az sayıda farklı değer.
    s = rng.integers(0, 6, n) / 5.0
    exclude = rng.choice(n, int(rng.integers(0, n + 1)), replace=False)
    for k in (1, 5, 10, n - 1, n, n + 3):
        if k < 1:
            continue
        got = scoring.top_k(s, exclude, k)
        assert got.tolist() == _reference_top_k(s, exclude, k).tolist()


@pytest.mark.parametrize("seed", range(10))
def test_top_neighbors_matches_full_stable_sort(seed):
    rng = np.random.default_rng(seed)
    dense = (rng.random((60, 12)) < 0.3) * rng.integers(1, 3, (60, 12))
    X = sparse.csr_matrix(dense.astype(np.float32))
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A1
    norms[norms == 0] = 1
    X = sparse.csr_matrix(X.multiply(1 / norms[:, None]))
    k = 7
    idx, val = scoring.top_neighbors(X, k, chunk=16)
    block = (X @ X.T).toarray()
    np.fill_diagonal(block, -1.0)
    ref = np.argsort(-block, axis=1, kind="stable")[:, :k]
    ref_val = np.clip(np.take_along_axis(block, ref, axis=1), 0, 1)
    np.testing.assert_array_equal(idx, np.where(ref_val > 0, ref, -1))
    np.testing.assert_allclose(val, ref_val, atol=1e-6)
