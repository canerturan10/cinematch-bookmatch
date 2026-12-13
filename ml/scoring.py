"""Skorlamanın TEK kaynağı (CLAUDE.md §3, §6). Backend ve evaluate.py yalnızca burayı kullanır.

İçerik: bias'lı SVD (SGD), fold-in, ağırlıklı popülerlik, içerik profili, [0,1]
normalizasyonu, hibrit skor ve açıklanabilirlik payları. Film ve kitap aynı kodu paylaşır;
puan aralığı ve diğer ayarlar parametre olarak gelir.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

_EPS = 1e-9
SVD_BATCH_SIZE = 256

# cf_source kodları; sıra ScoreBreakdown.cf_source (§8) değerlerine karşılık gelir.
CF_SOURCES = ("svd", "fold_in", "popularity", "none")
_SVD, _FOLD_IN, _POPULARITY, _NONE = range(4)


# --- İşbirlikçi: bias'lı SVD (§6.3) ------------------------------------------
@dataclass
class SVDModel:
    """r̂_ui = μ + b_u + b_i + p_u·q_i"""

    mu: float
    b_u: np.ndarray
    b_i: np.ndarray
    P: np.ndarray
    Q: np.ndarray
    item_seen: np.ndarray  # bool[n_items]: eğitimde en az bir puanı olan öğeler

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        dot = np.einsum("ij,ij->i", self.P[users], self.Q[items])
        return self.mu + self.b_u[users] + self.b_i[items] + dot

    def predict_all(self, user: int) -> np.ndarray:
        return self.mu + self.b_u[user] + self.b_i + self.Q @ self.P[user]

    def save(self, path: Path, user_ids: np.ndarray) -> None:
        arrays = {k: getattr(self, k) for k in ("mu", "b_u", "b_i", "P", "Q", "item_seen")}
        np.savez_compressed(path, user_index=user_ids, **arrays)

    @classmethod
    def load(cls, path: Path) -> tuple[SVDModel, np.ndarray]:
        """(model, user_ids). user_ids[j], P ve b_u'nun j. satırındaki kullanıcıdır."""
        with np.load(path) as z:
            arrays = {k: z[k] for k in ("b_u", "b_i", "P", "Q", "item_seen")}
            return cls(mu=float(z["mu"]), **arrays), z["user_index"]


def svd_fit(
    users: np.ndarray,
    items: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_items: int,
    *,
    n_factors: int,
    lr: float,
    reg: float,
    n_epochs: int,
    seed: int,
    batch_size: int = SVD_BATCH_SIZE,
    on_epoch: Callable[[int, SVDModel], None] | None = None,
) -> SVDModel:
    """Mini-batch SGD ile L2 düzenlileştirilmiş kare hata minimizasyonu.

    Gradyanlar batch içinde toplanır (ortalanmaz); küçük batch'te örnek örnek SGD'ye denktir
    ama NumPy ile çok daha hızlıdır.
    """
    if len(ratings) == 0:
        raise ValueError("SVD için puan yok")
    rng = np.random.default_rng(seed)
    ratings = np.asarray(ratings, dtype=np.float64)
    m = SVDModel(
        mu=float(ratings.mean()),
        b_u=np.zeros(n_users),
        b_i=np.zeros(n_items),
        P=rng.normal(0, 0.1, (n_users, n_factors)),
        Q=rng.normal(0, 0.1, (n_items, n_factors)),
        item_seen=np.bincount(items, minlength=n_items) > 0,
    )
    m.Q[~m.item_seen] = 0.0
    m.P[np.bincount(users, minlength=n_users) == 0] = 0.0

    for epoch in range(1, n_epochs + 1):
        order = rng.permutation(len(ratings))
        for start in range(0, len(order), batch_size):
            b = order[start : start + batch_size]
            u, i = users[b], items[b]
            err = ratings[b] - m.predict(u, i)
            pu, qi = m.P[u], m.Q[i]
            np.add.at(m.b_u, u, lr * (err - reg * m.b_u[u]))
            np.add.at(m.b_i, i, lr * (err - reg * m.b_i[i]))
            np.add.at(m.P, u, lr * (err[:, None] * qi - reg * pu))
            np.add.at(m.Q, i, lr * (err[:, None] * pu - reg * qi))
        if not all(np.isfinite(a).all() for a in (m.b_u, m.b_i, m.P, m.Q)):
            raise FloatingPointError("SVD ıraksadı; lr değerini düşürün")
        if on_epoch:
            on_epoch(epoch, m)
    return m


def fold_in(svd: SVDModel, items: np.ndarray, ratings: np.ndarray, lam: float) -> np.ndarray:
    """Yeni kullanıcı vektörü (§6.4): p_u = (QᵀQ + λI)⁻¹ Qᵀ(r − μ − b). Model değişmez."""
    Q = svd.Q[items]
    residual = np.asarray(ratings, dtype=float) - svd.mu - svd.b_i[items]
    return np.linalg.solve(Q.T @ Q + lam * np.eye(Q.shape[1]), Q.T @ residual)


# --- Popülerlik ve normalizasyon (§6.4, §6.5) ---------------------------------
def weighted_popularity(
    items: np.ndarray, ratings: np.ndarray, n_items: int, m_quantile: float
) -> np.ndarray:
    """IMDB formülü v/(v+m)·R + m/(v+m)·C, puan ölçeğinde. Puansız öğe C alır."""
    ratings = np.asarray(ratings, dtype=float)
    v = np.bincount(items, minlength=n_items).astype(float)
    total = np.bincount(items, weights=ratings, minlength=n_items)
    m = np.quantile(v[v > 0], m_quantile)
    c = ratings.mean()
    return (total + m * c) / (v + m)  # v·R = total


def normalize_rating(r: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    return np.clip((np.asarray(r, dtype=float) - r_min) / (r_max - r_min), 0.0, 1.0)


# --- İçerik tabanlı (§6.2) -----------------------------------------------------
def user_profile(
    X: sparse.csr_matrix, items: np.ndarray, ratings: np.ndarray, *, like_min: float
) -> np.ndarray:
    """Puan ağırlıklı, L2 normalize TF-IDF profili (§6.2). Ağırlık = max(puan − ortalama, 0).

    Tüm ağırlıklar 0 ise (puanlar eşit) yalnızca `like_min` ve üstü puanlı öğeler eşit ağırlık
    alır; hiçbiri beğenilmemişse profil boştur (cb = 0). Sevilmeyen öğelerden profil kurulmaz.
    """
    if len(items) == 0:
        return np.zeros(X.shape[1])
    r = np.asarray(ratings, dtype=float)
    w = np.maximum(r - r.mean(), 0.0)
    if w.max() < _EPS:
        w = (r >= like_min).astype(float)
    profile = np.asarray(X[items].T @ w).ravel()
    norm = np.linalg.norm(profile)
    return profile / norm if norm > 0 else profile


def content_scores(
    X: sparse.csr_matrix, items: np.ndarray, ratings: np.ndarray, *, like_min: float
) -> np.ndarray:
    """Tüm öğelerin profile kosinüs benzerliği, [0,1]. X satırları L2 normalize olmalı."""
    profile = user_profile(X, items, ratings, like_min=like_min)
    return np.clip(np.asarray(X @ profile).ravel(), 0.0, 1.0)


def top_neighbors(X: sparse.csr_matrix, k: int, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Her öğenin en benzer k komşusu. Parça parça hesaplanır, N×N matris oluşmaz (§6.2).

    Benzerliği 0 olan yerler indices=-1, scores=0 ile doldurulur.
    """
    n = X.shape[0]
    k = min(k, n - 1)
    indices = np.full((n, k), -1, dtype=np.int32)
    scores = np.zeros((n, k), dtype=np.float32)
    Xt = X.T.tocsr()
    for start in range(0, n, chunk):
        block = (X[start : start + chunk] @ Xt).toarray()
        rows = np.arange(len(block))
        block[rows, start + rows] = -1.0  # öğenin kendisi
        idx = _row_top_k(block, k)
        val = np.clip(np.take_along_axis(block, idx, axis=1), 0.0, 1.0)
        indices[start : start + len(block)] = np.where(val > 0, idx, -1)
        scores[start : start + len(block)] = val
    return indices, scores


def _row_top_k(block: np.ndarray, k: int) -> np.ndarray:
    """Satır başına `np.argsort(-block, kind="stable")[:, :k]` ile aynı sonuç, kısmi sıralamayla.

    Sınırda pozitif eşitlik varsa (hangi öğenin gireceği indekse bağlı) o satır tam sıralanır;
    benzerliği 0 olan yerlerin sırası önemsizdir, çünkü top_neighbors onları -1 yapar.
    """
    if k >= block.shape[1]:
        return np.argsort(-block, axis=1, kind="stable")[:, :k]
    idx = np.argpartition(-block, k - 1, axis=1)[:, :k]
    val = np.take_along_axis(block, idx, axis=1)
    order = np.lexsort((idx, -val), axis=-1)
    idx = np.take_along_axis(idx, order, axis=1)
    kth = np.take_along_axis(val, order, axis=1)[:, -1:]
    ambiguous = (kth[:, 0] > 0) & ((block >= kth).sum(axis=1) > k)
    for r in np.flatnonzero(ambiguous):
        idx[r] = np.argsort(-block[r], kind="stable")[:k]
    return idx


# --- Hibrit (§6.5) ---------------------------------------------------------------
def effective_alpha(alpha: float, n_ratings: int, threshold: int) -> float:
    return alpha * min(n_ratings / threshold, 1.0)


@dataclass
class HybridScores:
    """Tüm katalog için skorlar; her alan n_items uzunluğunda dizi."""

    hybrid: np.ndarray
    cb_score: np.ndarray
    cf_score: np.ndarray  # yoksa NaN
    cf_source: np.ndarray  # CF_SOURCES indeksi
    alpha_effective: np.ndarray
    content_share: np.ndarray
    collab_share: np.ndarray


def combine(
    cb: np.ndarray, cf: np.ndarray, cf_source: np.ndarray, alpha_eff: float
) -> HybridScores:
    """hybrid = α·cf + (1−α)·cb. Girdiler [0,1]'de olmalı; cf NaN ise o öğede α = 0."""
    if np.isnan(cb).any():
        raise ValueError("cb skoru NaN içeriyor")
    for name, s in (("cb", cb), ("cf", cf[~np.isnan(cf)])):
        if len(s) and (s.min() < -_EPS or s.max() > 1 + _EPS):
            raise ValueError(f"{name} skoru normalize edilmemiş: [{s.min()}, {s.max()}]")
    has_cf = ~np.isnan(cf)
    alpha = np.where(has_cf, alpha_eff, 0.0)
    collab = alpha * np.where(has_cf, cf, 0.0)
    content = (1 - alpha) * cb
    hybrid = collab + content
    safe = np.where(hybrid > 0, hybrid, 1.0)
    return HybridScores(
        hybrid=hybrid,
        cb_score=cb,
        cf_score=cf,
        cf_source=np.where(has_cf, cf_source, _NONE),
        alpha_effective=alpha,
        content_share=content / safe,
        collab_share=collab / safe,
    )


def dedupe(items, ratings) -> tuple[np.ndarray, np.ndarray]:
    """Aynı öğe bir kez sayılır; aksi halde tekrarlar fold-in eşiğini ve α·n/5 kuralını aşar.

    VARSAYIM: Bir öğenin birden çok puanı varsa ortalaması alınır. Hangi kaydın (select/rating)
    öncelikli olduğuna backend karar verir (Faz 2).
    """
    items = np.asarray(items, dtype=np.int64)
    ratings = np.asarray(ratings, dtype=float)
    uniq, inv = np.unique(items, return_inverse=True)
    if len(uniq) == len(items):
        return items, ratings
    return uniq, np.bincount(inv, weights=ratings) / np.bincount(inv)


def score_user(
    X: sparse.csr_matrix,
    svd: SVDModel,
    popularity: np.ndarray,
    items: np.ndarray,
    ratings: np.ndarray,
    *,
    alpha: float,
    r_min: float,
    r_max: float,
    fold_in_lambda: float,
    cold_start_threshold: int,
    min_fold_in_items: int,
    like_min: float,
    svd_user: int | None = None,
) -> HybridScores:
    """Bir kullanıcının tüm katalog skorları.

    items/ratings: kullanıcının bilinen puanları. popularity: puan ölçeğinde (§6.4).
    like_min: "beğendim" eşiği (film MOVIE_RELEVANT_MIN, kitap BOOK_RELEVANT_MIN), §6.2.
    svd_user: kullanıcı SVD eğitimindeyse satır indeksi; değilse fold-in uygulanır.
    """
    items, ratings = dedupe(items, ratings)
    in_svd = svd.item_seen[items]

    raw = np.array(popularity, dtype=float)
    source = np.full(len(raw), _POPULARITY)
    predicted = None
    if svd_user is not None:
        predicted, code = svd.predict_all(svd_user), _SVD
    elif in_svd.sum() >= min_fold_in_items:
        p_u = fold_in(svd, items[in_svd], ratings[in_svd], fold_in_lambda)
        predicted, code = svd.mu + svd.b_i + svd.Q @ p_u, _FOLD_IN
    if predicted is not None:  # SVD'de olmayan öğelerde popülerlik kalır
        raw = np.where(svd.item_seen, predicted, raw)
        source = np.where(svd.item_seen, code, source)

    return combine(
        content_scores(X, items, ratings, like_min=like_min),
        normalize_rating(raw, r_min, r_max),
        source,
        effective_alpha(alpha, len(items), cold_start_threshold),
    )


def popularity_only(popularity: np.ndarray, r_min: float, r_max: float) -> HybridScores:
    """Geçmişi olmayan kullanıcı (§8): cf = normalize popülerlik, α_eff = 0 (hybrid her yerde 0).
    Sıralama cf_score ile yapılır."""
    cf = normalize_rating(popularity, r_min, r_max)
    source = np.full(len(cf), _POPULARITY)
    return combine(np.zeros(len(cf)), cf, source, 0.0)


def top_k(scores: np.ndarray, exclude: np.ndarray, k: int) -> np.ndarray:
    """En yüksek skorlu k öğe; `exclude` (etkileşilenler) çıkarılır, eşitlikte küçük indeks."""
    s = np.array(scores, dtype=float)
    s[np.asarray(exclude, dtype=np.int64)] = -np.inf
    if 0 < k < len(s):
        # Kısmi sıralama: k. en büyük değer ve ona eşit/büyük adaylar (artan indeksle) stabil
        # sıralanır; tam stabil argsort ile aynı sonucu verir (tests/test_scoring.py).
        threshold = -np.partition(-s, k - 1)[k - 1]
        candidates = np.flatnonzero(s >= threshold)
        order = candidates[np.argsort(-s[candidates], kind="stable")][:k]
    else:
        order = np.argsort(-s, kind="stable")[:k]
    return order[np.isfinite(s[order])]
