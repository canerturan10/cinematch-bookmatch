"""Faz 1b: değerlendirme metrikleri, sızıntı filtreleri ve metrics.json sözleşmesi (§7)."""

import json

import numpy as np
import pandas as pd
import pytest

from ml import config
from ml import evaluate as ev
from ml.evaluate import COLD_SIZES, MODELS, Accumulator, filter_tags, mae, ranking_metrics


# --- Metrikler ---------------------------------------------------------------------
def test_ranking_metrics_hand_computed():
    rec = np.array([7, 1, 9, 2, 8, 3, 4, 5, 6, 0])
    m = ranking_metrics(rec, np.array([1, 3, 11]))
    assert m["precision@5"] == pytest.approx(1 / 5)
    assert m["precision@10"] == pytest.approx(2 / 10)
    assert m["recall@5"] == pytest.approx(1 / 3)
    assert m["recall@10"] == pytest.approx(2 / 3)
    dcg = 1 / np.log2(3) + 1 / np.log2(7)  # 2. ve 6. sıra
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert m["ndcg@10"] == pytest.approx(dcg / idcg)


def test_perfect_ranking_has_ndcg_one():
    m = ranking_metrics(np.arange(10), np.array([0, 1]))
    assert m["ndcg@10"] == pytest.approx(1.0)
    assert m["recall@10"] == 1.0


def test_short_list_counts_missing_slots_as_misses():
    m = ranking_metrics(np.array([4]), np.array([4]))
    assert m["precision@10"] == pytest.approx(0.1)


def test_coverage_counts_distinct_items():
    acc = Accumulator(n_items=100)
    acc.add("hybrid", np.arange(10), np.array([0]))
    acc.add("hybrid", np.arange(5, 15), np.array([0]))
    assert acc.result()["hybrid"]["catalog_coverage@10"] == pytest.approx(15 / 100)


def test_mae_clips_predictions():
    assert mae(np.array([7.0, 0.0]), np.array([5.0, 0.5])) == 0.0


# --- Sızıntı ---------------------------------------------------------------------------
def test_filter_tags_removes_future_and_held_out():
    train = pd.DataFrame(
        {"user_id": [1, 1], "item_key": ["movie:10", "movie:11"], "timestamp": [100, 200]}
    )
    held = pd.DataFrame({"user_id": [1], "item_key": ["movie:12"]})
    tags = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2],
            "movieId": [10, 12, 13, 13],
            "tag": ["ok", "held-out", "future", "no-ratings"],
            "timestamp": [150, 150, 300, 999],
        }
    )
    kept = filter_tags(tags, train, held)["tag"].tolist()
    assert kept == ["ok", "no-ratings"]


# --- metrics.json ----------------------------------------------------------------------
METRICS = config.REPORTS_DIR / "metrics.json"


@pytest.fixture(scope="module")
def movies():
    if not METRICS.exists():
        pytest.skip("önce: .\\tasks.ps1 evaluate")
    report = json.loads(METRICS.read_text(encoding="utf-8"))
    assert report["seed"] == config.SEED
    return report["domain"]["movies"]


def test_metrics_schema(movies):
    keys = [
        "precision@5",
        "precision@10",
        "recall@5",
        "recall@10",
        "ndcg@10",
        "catalog_coverage@10",
    ]
    for scenario in ("warm", *(f"cold_start_{n}" for n in COLD_SIZES)):
        assert set(movies[scenario]) == set(MODELS), scenario
        for model in MODELS:
            assert set(movies[scenario][model]) == set(keys)
            assert all(0 <= v <= 1 for v in movies[scenario][model].values())
    assert movies["rmse"] > 0 and movies["mae"] > 0
    assert movies["split"]["test_users_excluded_no_relevant"] >= 0


def test_config_matches_validation_choice(movies):
    """α ve stop_words doğrulamanın seçtiğiyle aynı olmalı ve sunulan modele işlenmiş olmalı."""
    grid = movies["validation"]["grid"]
    best = max(grid, key=lambda r: r["precision@10"])
    assert (best["alpha"], best["stop_words"]) == (movies["alpha"], movies["tfidf_stop_words"])
    assert config.ALPHA == movies["alpha"]
    assert config.TFIDF_PARAMS.get("stop_words") == movies["tfidf_stop_words"]
    assert movies["svd_params"] == config.SVD_PARAMS
    meta = json.loads((config.MOVIES_DIR / "meta.json").read_text(encoding="utf-8"))
    assert meta["alpha"] == movies["alpha"], "config değişti; .\\tasks.ps1 train"


def test_alpha_grid_complete(movies):
    alphas = sorted({r["alpha"] for r in movies["validation"]["grid"]})
    assert alphas == [round(a / 10, 1) for a in range(11)]


# --- Değerlendirme mantığı (sentetik veri, ağsız, hızlı) ---------------------------------
N_U, N_I = 15, 40


@pytest.fixture
def synth(monkeypatch):
    """Küçük sentetik film verisi; SVD hızlı olsun diye küçültülür."""
    monkeypatch.setattr(
        config, "SVD_PARAMS", {"n_factors": 3, "lr": 0.02, "reg": 0.05, "n_epochs": 5}
    )
    rng = np.random.default_rng(0)
    words = ["space", "love", "war", "robot", "crime", "magic"]
    items = pd.DataFrame(
        {
            "movie_id": range(N_I),
            "item_key": [f"movie:{i}" for i in range(N_I)],
            "genres": [words[i % 6].title() for i in range(N_I)],
            "tags": "",
            "overview": [f"{words[i % 6]} {words[(i + 1) % 6]} story" for i in range(N_I)],
        }
    )
    rows = [
        (u, f"movie:{i}", float(rng.integers(1, 11) / 2), t)
        for u in range(N_U)
        for t, i in enumerate(rng.choice(N_I, 20, replace=False))
    ]
    ratings = pd.DataFrame(rows, columns=["user_id", "item_key", "rating", "timestamp"])
    tags = ratings.sample(60, random_state=0).assign(
        userId=lambda d: d["user_id"],
        movieId=lambda d: d["item_key"].str[6:].astype(int),
        tag="secret",
    )[["userId", "movieId", "tag", "timestamp"]]
    keys = pd.Index(items["item_key"])
    users = pd.Index(sorted(ratings["user_id"].unique()))
    return items, ratings, tags, keys, users


def _pairs(df):
    return set(zip(df["user_id"], df["item_key"], strict=True))


def test_validation_never_sees_test_or_validation(synth, monkeypatch):
    items, ratings, tags, keys, users = synth
    train, val, test = ev.temporal_split(ratings)
    seen_ratings, seen_tags = [], []
    real_fit, real_cm = ev.fit_cf, ev.content_matrix
    monkeypatch.setattr(ev, "fit_cf", lambda r, *a: seen_ratings.append(r) or real_fit(r, *a))
    monkeypatch.setattr(
        ev, "content_matrix", lambda i, t, s: seen_tags.append(t) or real_cm(i, t, s)
    )
    ev.select_on_validation(items, keys, users, tags, train, val, test)
    assert len(seen_ratings) == 1 and _pairs(seen_ratings[0]) == _pairs(train)
    held = _pairs(val) | _pairs(test)
    for t in seen_tags:
        assert not set(zip(t["userId"], t["item_key"], strict=True)) & held


def test_cold_start_folds_remove_users_from_cf(synth, monkeypatch):
    items, ratings, tags, keys, users = synth
    train, _, test = ev.temporal_split(ratings)
    X = ev.content_matrix(items, tags.iloc[:0], None)
    seen, relevant = ev.history(train, keys), ev.relevant_items(test, keys)
    excluded, calls = [], []
    real_fit, real_us = ev.fit_cf, ev.user_scores

    def fit(r, *a):
        excluded.append(set(users) - set(r["user_id"]))
        return real_fit(r, *a)

    def scores(X, cf, items_u, ratings_u, alpha, svd_user=None, domain=ev.config.MOVIES):
        calls.append((len(items_u), svd_user, alpha))
        return real_us(X, cf, items_u, ratings_u, alpha, svd_user, domain)

    monkeypatch.setattr(ev, "fit_cf", fit)
    monkeypatch.setattr(ev, "user_scores", scores)
    result = ev.evaluate_cold(X, train, seen, relevant, users, keys, 0.5)
    # Her fold'un kullanıcıları CF/popülerlikten çıkar; fold'lar ilgili kullanıcıları böler.
    assert len(excluded) == ev.COLD_FOLDS
    assert set().union(*excluded) == set(relevant)
    assert sum(len(e) for e in excluded) == len(relevant)
    # Fold-in: kullanıcı SVD satırı verilmez, yalnızca 3 veya 5 öğe görülür.
    assert {(n, u) for n, u, _ in calls} == {(3, None), (5, None)}
    assert set(result) == {f"cold_start_{n}" for n in COLD_SIZES}


def test_warm_never_recommends_seen_items(synth, monkeypatch):
    items, ratings, tags, keys, users = synth
    train, _, test = ev.temporal_split(ratings)
    X = ev.content_matrix(items, tags.iloc[:0], None)
    cf = ev.fit_cf(train, users, keys)
    seen, relevant = ev.history(train, keys), ev.relevant_items(test, keys)
    owner = {id(rel): u for u, rel in relevant.items()}
    real_add = ev.Accumulator.add
    checked = []

    def add(self, model, recommended, rel):
        user = owner[id(rel)]
        assert not set(recommended) & set(seen[user][0]), (model, user)
        checked.append(model)
        real_add(self, model, recommended, rel)

    monkeypatch.setattr(ev.Accumulator, "add", add)
    ev.evaluate_warm(X, cf, seen, relevant, users, 0.5, len(keys))
    assert set(checked) == set(MODELS) and len(checked) == 4 * len(relevant)


def test_models_are_pure(synth):
    items, ratings, tags, keys, users = synth
    cf = ev.fit_cf(ratings, users, keys)
    X = ev.content_matrix(items, tags.iloc[:0], None)
    s = ev.user_scores(X, cf, np.array([0, 1, 2, 3, 4, 5]), np.full(6, 4.0), 0.5, 0)
    m = ev.model_scores(s, cf)
    np.testing.assert_array_equal(m["content_only"], s.cb_score)
    np.testing.assert_array_equal(m["svd_only"], s.cf_score)
    np.testing.assert_array_equal(m["hybrid"], s.hybrid)
    expected_pop = (cf.popularity - config.MOVIE_RATING_MIN) / (
        config.MOVIE_RATING_MAX - config.MOVIE_RATING_MIN
    )
    np.testing.assert_allclose(m["popularity"], expected_pop)


@pytest.mark.parametrize("n_seen", [3, 5, 8])
def test_validation_shortcut_matches_score_user(synth, n_seen):
    items, ratings, tags, keys, users = synth
    cf = ev.fit_cf(ratings, users, keys)
    X = ev.content_matrix(items, tags.iloc[:0], None)
    it, r = np.arange(n_seen), np.linspace(2, 5, n_seen)
    base = ev.user_scores(X, cf, it, r, 0.0, 1)
    for alpha in ev.ALPHA_GRID:
        direct = ev.user_scores(X, cf, it, r, alpha, 1)
        np.testing.assert_allclose(ev.rescore(base, alpha, n_seen).hybrid, direct.hybrid)


# --- Kitap sızıntısı (Faz 4 denetimi) ------------------------------------------------------
@pytest.fixture
def toy_books(monkeypatch):
    """a ve b train filtresinden geçer, c train'de 1 puanlı, d yalnızca tutulan kümede."""
    monkeypatch.setattr(config, "MIN_RATINGS_PER_BOOK", 2)
    monkeypatch.setattr(config, "MIN_RATINGS_PER_USER", 2)
    names = ["a", "b", "c", "d"]
    items = pd.DataFrame(
        {
            "item_key": [f"book:{n}" for n in names],
            "subjects": [f"konu {n}" for n in names],
            "first_sentence": [f"cümle {n}" for n in names],
        }
    )
    train = pd.DataFrame(
        [(1, "a", 8.0), (1, "b", 9.0), (2, "a", 7.0), (2, "b", 5.0), (3, "c", 9.0)],
        columns=["user_id", "item_key", "rating"],
    )
    held = pd.DataFrame(
        [(1, "c", 9.0), (1, "d", 10.0), (2, "d", 8.0), (3, "d", 9.0)],
        columns=["user_id", "item_key", "rating"],
    )
    for df in (train, held):
        df["item_key"] = "book:" + df["item_key"]
    return items, train, held


def test_book_stage_catalog_and_text_come_only_from_train(toy_books):
    items, train, held = toy_books
    st = ev.book_stage(items, train, held)
    assert st.keys.tolist() == ["book:a", "book:b", "book:c"]  # d yalnızca tutulan kümede
    # c katalogda ama train filtresinden geçmiyor: OpenLibrary metni kullanılmaz.
    assert st.items["subjects"].tolist() == ["konu a", "konu b", ""]
    assert st.items["first_sentence"].tolist() == ["cümle a", "cümle b", ""]
    assert items["subjects"].ne("").all(), "girdi değiştirilmemeli"
    # Tutulan puanlar ne olursa olsun katalog, metin ve kitle aynı kalır.
    other = ev.book_stage(items, train, held.iloc[:1])
    pd.testing.assert_frame_equal(st.items, other.items)
    assert st.users.tolist() == other.users.tolist() == [1, 2]


def test_book_stage_keeps_unreachable_relevant_items_in_recall(toy_books):
    items, train, held = toy_books
    st = ev.book_stage(items, train, held)
    assert sorted(st.relevant[1].tolist()) == [-1, 2] and st.relevant[2].tolist() == [-1]
    m = ranking_metrics(np.array([2, 0, 1]), st.relevant[1])
    assert m["recall@10"] == pytest.approx(1 / 2)  # ulaşılamayan d paydada


def test_cold_start_filter_runs_after_fold_users_removed(synth, monkeypatch):
    items, ratings, tags, keys, users = synth
    train, _, test = ev.temporal_split(ratings)
    X = ev.content_matrix(items, tags.iloc[:0], None)
    seen, relevant = ev.history(train, keys), ev.relevant_items(test, keys)
    inputs, fitted = [], []
    real_fit = ev.fit_cf

    def cf_filter(r):
        inputs.append(r)
        return r.iloc[::2]

    def fit(r, u, k, d, cf_ratings):
        fitted.append((r, cf_ratings))
        return real_fit(r, u, k, d, cf_ratings)

    monkeypatch.setattr(ev, "fit_cf", fit)
    ev.evaluate_cold(X, train, seen, relevant, users, keys, 0.5, cf_filter=cf_filter)
    assert len(inputs) == ev.COLD_FOLDS
    for given, (rest, cf_ratings) in zip(inputs, fitted, strict=True):
        assert set(given["user_id"]) < set(train["user_id"])  # fold kullanıcıları yok
        pd.testing.assert_frame_equal(given, rest)
        pd.testing.assert_frame_equal(cf_ratings, rest.iloc[::2])


def test_book_metrics_match_config():
    report = json.loads((config.REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    books = report["domain"].get("books")
    if books is None:
        pytest.skip("kitap değerlendirmesi yok")
    assert books["alpha"] == config.BOOK_ALPHA
    assert books["tfidf_stop_words"] == config.BOOK_TFIDF_PARAMS["stop_words"]
    assert books["svd_params"] == config.BOOK_SVD_PARAMS
    assert books["fold_in_lambda"] == config.BOOK_FOLD_IN_LAMBDA
    assert set(books["warm"]) == set(ev.MODELS)
    assert len(books["validation"]["grid"]) == len(ev.ALPHA_GRID) * len(ev.STOP_WORDS_GRID)
    assert books["split"]["min_ratings_per_book"] == config.MIN_RATINGS_PER_BOOK
    split = books["split"]
    assert 0 < split["relevant_pairs_outside_catalog"] < split["relevant_pairs"]


def test_readme_table_matches_metrics():
    """README'deki sonuç tablosu evaluate çıktısından kopuk kalmasın (§2.7)."""
    domains = json.loads(METRICS.read_text(encoding="utf-8"))["domain"]
    readme = (config.ROOT / "README.md").read_text(encoding="utf-8")
    labels = {
        "popularity": "Popülerlik",
        "content_only": "İçerik",
        "svd_only": "SVD",
        "hybrid": "Hibrit",
    }
    for model, label in labels.items():
        cells = [
            f"{domains[d][s][model]['precision@10']:.4f}".replace(".", ",")
            for d in ("movies", "books")
            for s in ("warm", "cold_start_3", "cold_start_5")
        ]
        assert f"| {label} | " + " | ".join(cells) + " |" in readme
