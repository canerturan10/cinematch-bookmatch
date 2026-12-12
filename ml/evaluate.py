"""Film değerlendirmesi (CLAUDE.md §7). Çalıştırma: python -m ml.evaluate -> reports/metrics.json

Akış
1. Kullanıcı bazlı zamansal ayrım (ml.splits): train | doğrulama | test.
2. Doğrulama: modeller YALNIZCA train ile kurulur; α ve TF-IDF durak kelimeleri doğrulama
   kullanıcılarında hybrid Precision@10'a göre seçilir. Test bu adımda hiç okunmaz.
3. Test: modeller train+doğrulama ile kurulur, seçilen α ve stop_words ile 4 model ölçülür.
   - warm: kullanıcının tüm train geçmişi; kullanıcı SVD eğitiminde (cf_source=svd).
   - cold_start_3/5: kullanıcılar COLD_FOLDS gruba bölünür; her grubun puanları SVD ve
     popülerlik eğitiminden çıkarılır, kullanıcının train geçmişinden rastgele 3/5 öğe
     fold-in'e verilir.
     Böylece fold-in gerçekten "eğitimde olmayan" bir kullanıcıya uygulanır.

Sızıntı önlemleri: popülerlik ve SVD yalnızca ilgili eğitim verisiyle; etiketler kullanıcının train
kesim zamanından sonra yazılmışsa ya da tutulan (doğrulama/test) bir çifte aitse atılır (§7).
Skorlama yalnızca ml.scoring ile yapılır (tek kaynak kuralı).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from ml import config, scoring
from ml.enrich import load_cache
from ml.preprocess_movies import load_raw, top_tags
from ml.splits import temporal_split
from ml.train_movies import build_tfidf, encode, movie_text, rmse

MODELS = ("popularity", "content_only", "svd_only", "hybrid")
ALPHA_GRID = tuple(round(a / 10, 1) for a in range(11))
STOP_WORDS_GRID = (None, "english")
COLD_SIZES = (3, 5)
COLD_FOLDS = 5
TOP_N = 10


# --- Metrikler -------------------------------------------------------------------
def ranking_metrics(recommended: np.ndarray, relevant: np.ndarray) -> dict[str, float]:
    """İkili ilgililikle P@5/10, R@5/10, NDCG@10. `relevant` boş olmamalı."""
    hits = np.isin(recommended[:TOP_N], relevant).astype(float)
    hits = np.pad(hits, (0, TOP_N - len(hits)))
    discounts = 1 / np.log2(np.arange(2, TOP_N + 2))
    ideal = discounts[: min(len(relevant), TOP_N)].sum()
    return {
        "precision@5": hits[:5].sum() / 5,
        "precision@10": hits.sum() / 10,
        "recall@5": hits[:5].sum() / len(relevant),
        "recall@10": hits.sum() / len(relevant),
        "ndcg@10": float((hits * discounts).sum() / ideal),
    }


def mae(pred: np.ndarray, truth: np.ndarray) -> float:
    clipped = np.clip(pred, config.MOVIE_RATING_MIN, config.MOVIE_RATING_MAX)
    return float(np.mean(np.abs(clipped - truth)))


class Accumulator:
    """Model başına kullanıcı ortalaması + katalog kapsamı."""

    def __init__(self, n_items: int):
        self.n_items = n_items
        self.rows: dict[str, list[dict]] = defaultdict(list)
        self.items: dict[str, set] = defaultdict(set)

    def add(self, model: str, recommended: np.ndarray, relevant: np.ndarray) -> None:
        self.rows[model].append(ranking_metrics(recommended, relevant))
        self.items[model].update(recommended[:TOP_N].tolist())

    def result(self) -> dict[str, dict[str, float]]:
        out = {}
        for model in MODELS:
            if not self.rows[model]:
                continue
            means = pd.DataFrame(self.rows[model]).mean().round(6).to_dict()
            cov = round(len(self.items[model]) / self.n_items, 6)
            out[model] = {**means, "catalog_coverage@10": cov}
        return out


# --- Veri hazırlığı ---------------------------------------------------------------
def filter_tags(tags: pd.DataFrame, train: pd.DataFrame, held_out: pd.DataFrame) -> pd.DataFrame:
    """Sızıntısız etiketler: kullanıcının son train puanından sonra yazılanlar ve tutulan
    (kullanıcı, film) çiftlerine ait olanlar atılır. Puanı olmayan kullanıcının etiketi kalır."""
    t = tags.assign(item_key="movie:" + tags["movieId"].astype(str))
    cutoff = t["userId"].map(train.groupby("user_id")["timestamp"].max())
    held = pd.MultiIndex.from_frame(held_out[["user_id", "item_key"]])
    in_held = pd.MultiIndex.from_arrays([t["userId"], t["item_key"]]).isin(held)
    return t[(cutoff.isna() | (t["timestamp"] <= cutoff)) & ~in_held]


def content_matrix(items: pd.DataFrame, tags: pd.DataFrame, stop_words) -> sparse.csr_matrix:
    tagged = items.assign(
        tags=items["movie_id"].map(top_tags(tags, config.MOVIE_TOP_TAGS)).fillna("")
    )
    return build_tfidf(movie_text(tagged), stop_words=stop_words)[1]


@dataclass
class CF:
    svd: scoring.SVDModel
    popularity: np.ndarray  # puan ölçeğinde


def fit_cf(ratings: pd.DataFrame, users: pd.Index, keys: pd.Index) -> CF:
    u, i, r = encode(ratings, users, keys)
    svd = scoring.svd_fit(u, i, r, len(users), len(keys), seed=config.SEED, **config.SVD_PARAMS)
    pop = scoring.weighted_popularity(i, r, len(keys), config.POPULARITY_M_QUANTILE)
    return CF(svd, pop)


def history(ratings: pd.DataFrame, keys: pd.Index) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    idx = keys.get_indexer(ratings["item_key"])
    out = {}
    for user, rows in ratings.assign(idx=idx).groupby("user_id", sort=True):
        out[user] = (rows["idx"].to_numpy(), rows["rating"].to_numpy(float))
    return out


def relevant_items(target: pd.DataFrame, keys: pd.Index) -> dict[int, np.ndarray]:
    rel = target[target["rating"] >= config.MOVIE_RELEVANT_MIN]
    return {u: keys.get_indexer(g["item_key"]) for u, g in rel.groupby("user_id", sort=True)}


def user_scores(X, cf: CF, items, ratings, alpha: float, svd_user=None) -> scoring.HybridScores:
    return scoring.score_user(
        X,
        cf.svd,
        cf.popularity,
        items,
        ratings,
        alpha=alpha,
        r_min=config.MOVIE_RATING_MIN,
        r_max=config.MOVIE_RATING_MAX,
        fold_in_lambda=config.FOLD_IN_LAMBDA,
        cold_start_threshold=config.COLD_START_THRESHOLD,
        min_fold_in_items=config.MIN_SVD_ITEMS_FOR_FOLD_IN,
        like_min=config.MOVIE_RELEVANT_MIN,
        svd_user=svd_user,
    )


def model_scores(s: scoring.HybridScores, cf: CF) -> dict[str, np.ndarray]:
    pop = scoring.normalize_rating(cf.popularity, config.MOVIE_RATING_MIN, config.MOVIE_RATING_MAX)
    return {
        "popularity": pop,
        "content_only": s.cb_score,
        "svd_only": np.nan_to_num(s.cf_score, nan=-1.0),
        "hybrid": s.hybrid,
    }


# --- Doğrulama: α ve stop_words seçimi -----------------------------------------------
def rescore(base: scoring.HybridScores, alpha: float, n_seen: int) -> scoring.HybridScores:
    """α=0 ile hesaplanmış skorları başka bir α ile yeniden birleştirir (ızgarada score_user'ı
    α başına çağırmamak için). score_user ile eşdeğerliğini tests/test_evaluate.py sınar."""
    a_eff = scoring.effective_alpha(alpha, n_seen, config.COLD_START_THRESHOLD)
    return scoring.combine(base.cb_score, base.cf_score, base.cf_source, a_eff)


def select_on_validation(items, keys, users, tags, train, val, test) -> tuple[dict, list[dict]]:
    cf = fit_cf(train, users, keys)
    clean_tags = filter_tags(tags, train, pd.concat([val, test]))
    seen, relevant = history(train, keys), relevant_items(val, keys)
    svd_row = {u: j for j, u in enumerate(users)}
    table = []
    for stop in STOP_WORDS_GRID:
        X = content_matrix(items, clean_tags, stop)
        acc = {a: Accumulator(len(keys)) for a in ALPHA_GRID}
        for user, rel in relevant.items():
            items_u, ratings_u = seen[user]
            base = user_scores(X, cf, items_u, ratings_u, 0.0, svd_row[user])
            for a in ALPHA_GRID:
                s = rescore(base, a, len(np.unique(items_u)))
                acc[a].add("hybrid", scoring.top_k(s.hybrid, items_u, TOP_N), rel)
        for a in ALPHA_GRID:
            m = acc[a].result()["hybrid"]
            table.append({"stop_words": stop, "alpha": a, **m})
    best = max(table, key=lambda r: r["precision@10"])  # eşitlikte ızgaradaki ilk satır
    chosen = {
        "alpha": best["alpha"],
        "stop_words": best["stop_words"],
        "users": len(relevant),
        "excluded": int(val["user_id"].nunique()) - len(relevant),
    }
    return chosen, table


# --- Test -----------------------------------------------------------------------------
def evaluate_warm(X, cf, seen, relevant, users, alpha, n_items) -> dict:
    acc = Accumulator(n_items)
    svd_row = {u: j for j, u in enumerate(users)}
    for user, rel in relevant.items():
        items_u, ratings_u = seen[user]
        s = user_scores(X, cf, items_u, ratings_u, alpha, svd_row[user])
        for model, scores in model_scores(s, cf).items():
            acc.add(model, scoring.top_k(scores, items_u, TOP_N), rel)
    return acc.result()


def evaluate_cold(X, full_train, seen, relevant, users, keys, alpha) -> dict[str, dict]:
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(np.array(sorted(relevant)))
    folds = np.array_split(order, COLD_FOLDS)
    acc = {n: Accumulator(len(keys)) for n in COLD_SIZES}
    for fold in folds:
        cf = fit_cf(full_train[~full_train["user_id"].isin(fold)], users, keys)
        for user in sorted(fold):
            items_u, ratings_u = seen[user]
            for n in COLD_SIZES:
                pick = rng.choice(len(items_u), n, replace=False)
                s = user_scores(X, cf, items_u[pick], ratings_u[pick], alpha)
                for model, scores in model_scores(s, cf).items():
                    # Aday kümesi warm ile aynı: train'de görülen her şey hariç.
                    acc[n].add(model, scoring.top_k(scores, items_u, TOP_N), relevant[user])
    return {f"cold_start_{n}": acc[n].result() for n in COLD_SIZES}


def print_table(result: dict) -> None:
    cols = [
        "precision@5",
        "precision@10",
        "recall@5",
        "recall@10",
        "ndcg@10",
        "catalog_coverage@10",
    ]
    for scenario in ("warm", *(f"cold_start_{n}" for n in COLD_SIZES)):
        df = pd.DataFrame(result[scenario]).T.reindex(MODELS)[cols]
        print(f"\n[{scenario}]\n" + df.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nSVD test RMSE {result['rmse']:.4f} | MAE {result['mae']:.4f}")


def evaluate_movies() -> dict:
    items = pd.read_parquet(config.MOVIES_DIR / "items_clean.parquet")
    items = items.merge(load_cache(), on="movie_id", how="left", validate="one_to_one")
    items["overview"] = items["overview"].fillna("")
    ratings = pd.read_parquet(config.MOVIES_DIR / "ratings_clean.parquet")
    tags = load_raw()["tags"]
    keys = pd.Index(items["item_key"])
    users = pd.Index(sorted(ratings["user_id"].unique()))
    train, val, test = temporal_split(ratings)

    chosen, grid = select_on_validation(items, keys, users, tags, train, val, test)
    print(f"Doğrulamada seçilen: α={chosen['alpha']}, stop_words={chosen['stop_words']}")

    full_train = pd.concat([train, val])
    cf = fit_cf(full_train, users, keys)
    X = content_matrix(items, filter_tags(tags, full_train, test), chosen["stop_words"])
    seen, relevant = history(full_train, keys), relevant_items(test, keys)

    u, i, r = encode(test, users, keys)
    pred = cf.svd.predict(u, i)
    result = {
        "split": {
            "method": "kullanıcı bazlı zamansal; test son %20, doğrulama kalan train'in son %10'u",
            "ratings": {"train": len(train), "validation": len(val), "test": len(test)},
            "users": len(users),
            "test_users_evaluated": len(relevant),
            "test_users_excluded_no_relevant": len(users) - len(relevant),
            "validation_users_evaluated": chosen["users"],
            "validation_users_excluded_no_relevant": chosen["excluded"],
            "relevant_min_rating": config.MOVIE_RELEVANT_MIN,
            "cold_start_folds": COLD_FOLDS,
        },
        "alpha": chosen["alpha"],
        "tfidf_stop_words": chosen["stop_words"],
        "svd_params": config.SVD_PARAMS,
        "fold_in_lambda": config.FOLD_IN_LAMBDA,
        "validation": {"selection_metric": "hybrid precision@10 (warm)", "grid": grid},
        "warm": evaluate_warm(X, cf, seen, relevant, users, chosen["alpha"], len(keys)),
        **evaluate_cold(X, full_train, seen, relevant, users, keys, chosen["alpha"]),
        "rmse": round(rmse(pred, r), 6),
        "mae": round(mae(pred, r), 6),
    }
    return result


def main() -> None:
    # Küçük matris işlemlerinde (fold-in 150×150 çözüm, mini-batch SGD) OpenBLAS'ın çok iş
    # parçacığı açması hızlandırmıyor, yavaşlatıyor (backend'de 188 ms -> 3 ms; Faz 2).
    with threadpool_limits(limits=1, user_api="blas"):
        movies = evaluate_movies()
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": config.SEED,
        "domain": {"movies": movies},
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS_DIR / "metrics.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_table(movies)
    print(f"\nYazıldı: {out}")


if __name__ == "__main__":
    main()
