"""Faz 2: film API'si (CLAUDE.md §8, §9). Gerçek artefaktlarla çalışır; yoksa atlanır."""

import builtins
import json
import pathlib
import shutil
import sqlite3
import time
import uuid

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import sparse

from backend.main import create_app
from backend.recommender import MovieRecommender
from backend.schemas import MAX_SEED_ITEMS
from ml import config, evaluate, scoring

pytestmark = pytest.mark.skipif(
    not (config.MOVIES_DIR / "meta.json").exists(), reason="önce: .\\tasks.ps1 train"
)

MATRIX, STAR_WARS, EMPIRE = "movie:2571", "movie:260", "movie:1196"
P95_LIMIT_MS = 200


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    return tmp_path_factory.mktemp("db") / "test.db"


@pytest.fixture(scope="module")
def client(db_path):
    with TestClient(create_app(db_path=db_path)) as c:
        yield c


def new_user() -> str:
    return str(uuid.uuid4())


def recommend(client, user, seeds=None, k=10):
    body = {"user_id": user, "k": k}
    if seeds is not None:
        body["seed_items"] = seeds
    r = client.post("/recommend/movies", json=body)
    assert r.status_code == 200, r.text
    return r.json()


# --- Her film uç noktası 200 (Faz 2 kriteri) ---------------------------------------------
def test_all_movie_endpoints_return_200(client):
    user = new_user()
    calls = [
        ("get", "/health", {}),
        ("get", "/search", {"params": {"q": "matrix"}}),
        ("post", "/recommend/movies", {"json": {"user_id": user}}),
        ("post", "/interact", {"json": {"user_id": user, "item_key": MATRIX, "kind": "like"}}),
        ("get", f"/items/{MATRIX}/similar", {"params": {"k": 5}}),
        ("get", f"/history/{user}", {}),
        ("get", "/metrics", {}),
        ("get", "/docs", {}),
        ("get", "/openapi.json", {}),
    ]
    for method, path, kw in calls:
        r = getattr(client, method)(path, **kw)
        assert r.status_code == 200, (path, r.status_code, r.text)


def test_openapi_lists_every_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    expected = {
        "/health",
        "/search",
        "/recommend/movies",
        "/recommend/books",
        "/items/{item_key}/similar",
        "/interact",
        "/history/{user_id}",
        "/metrics",
    }
    assert expected <= set(paths)


def test_book_endpoints_503_without_book_artifacts(db_path, tmp_path):
    app = create_app(db_path=db_path, books_dir=tmp_path / "yok")
    with TestClient(app) as c:
        assert c.get("/search", params={"q": "x", "type": "book"}).status_code == 503
        assert c.post("/recommend/books", json={"user_id": new_user()}).status_code == 503
        assert set(c.get("/health").json()["models"]) == {"movies"}


# --- Öneri ----------------------------------------------------------------------------------
def test_empty_history_returns_popularity(client):
    out = recommend(client, new_user(), k=5)
    assert out["strategy"] == "cold_start" and len(out["items"]) == 5
    for item in out["items"]:
        s = item["score"]
        assert (s["cf_source"], s["alpha_effective"], s["hybrid"]) == ("popularity", 0, 0)
        assert s["content_share"] == s["collab_share"] == 0
    cf = [i["score"]["cf_score"] for i in out["items"]]
    assert cf == sorted(cf, reverse=True)


def test_cold_start_recommendation_contract(client):
    seeds = [{"item_key": k} for k in (MATRIX, STAR_WARS, EMPIRE)]
    out = recommend(client, new_user(), seeds, k=20)
    assert out["strategy"] == "cold_start"
    assert out["model_version"].startswith("movies@")
    keys = [i["item_key"] for i in out["items"]]
    assert len(keys) == 20 and len(set(keys)) == 20
    assert not set(keys) & {MATRIX, STAR_WARS, EMPIRE}, "etkileşilen öğe önerilmemeli"
    hybrids = [i["score"]["hybrid"] for i in out["items"]]
    assert hybrids == sorted(hybrids, reverse=True)
    for item in out["items"]:
        s = item["score"]
        assert 0 <= s["hybrid"] <= 1 and 0 <= s["cb_score"] <= 1
        assert s["cf_source"] in {"fold_in", "popularity"}
        assert s["alpha_effective"] == pytest.approx(config.ALPHA * 3 / 5)
        assert s["content_share"] + s["collab_share"] == pytest.approx(1.0)
        assert item["title"] and item["subtitle"] is not None


def test_five_seeds_is_warm_with_full_alpha(client):
    seeds = [{"item_key": f"movie:{m}", "rating": 4.5} for m in (1, 2571, 260, 1196, 318)]
    out = recommend(client, new_user(), seeds)
    assert out["strategy"] == "warm"
    assert {i["score"]["alpha_effective"] for i in out["items"]} == {config.ALPHA}


def test_db_history_matches_seed_items_and_rating_wins(client):
    """DB yolu: açık puan seçimin önüne geçer (§8) ve seed_items ile aynı sonucu verir."""
    user = new_user()
    for key in (MATRIX, STAR_WARS, EMPIRE):
        body = {"user_id": user, "item_key": key, "kind": "select"}
        assert client.post("/interact", json=body).status_code == 200
    body = {"user_id": user, "item_key": MATRIX, "kind": "rating", "rating": 1.0}
    assert client.post("/interact", json=body).status_code == 200

    from_db = recommend(client, user)
    seeds = [
        {"item_key": MATRIX, "rating": 1.0},
        {"item_key": STAR_WARS},
        {"item_key": EMPIRE},
    ]
    from_seeds = recommend(client, new_user(), seeds)
    assert [i["item_key"] for i in from_db["items"]] == [i["item_key"] for i in from_seeds["items"]]
    assert from_db["items"][0]["score"] == pytest.approx(from_seeds["items"][0]["score"])


def test_duplicate_seeds_count_once(client):
    one = recommend(client, new_user(), [{"item_key": MATRIX}])
    triple = recommend(client, new_user(), [{"item_key": MATRIX}] * 3)
    assert one == {**triple, "model_version": one["model_version"]}
    assert {i["score"]["cf_source"] for i in one["items"]} == {"popularity"}  # |S| = 1 < 2


@pytest.mark.parametrize(
    "seed,status",
    [
        ({"item_key": "movie:999999999"}, 404),
        ({"item_key": "book:abc"}, 404),
        ({"item_key": MATRIX, "rating": 7}, 422),
    ],
)
def test_recommend_rejects_bad_seeds(client, seed, status):
    r = client.post("/recommend/movies", json={"user_id": new_user(), "seed_items": [seed]})
    assert r.status_code == status


def test_recommend_validates_request(client):
    assert client.post("/recommend/movies", json={"user_id": "not-a-uuid"}).status_code == 422
    assert (
        client.post("/recommend/movies", json={"user_id": new_user(), "k": 51}).status_code == 422
    )


# --- Sunulan model = değerlendirilen model (§3 tek kaynak) ---------------------------------
SEED_SETS = [
    [(MATRIX, None)],
    [(MATRIX, None), (STAR_WARS, None), (EMPIRE, 5.0)],
    [(MATRIX, 1.0), (STAR_WARS, 2.5), (EMPIRE, None), ("movie:1", 4.0)],
    [("movie:1", 4.5), ("movie:318", 5.0), ("movie:296", 3.0), ("movie:356", 0.5), (MATRIX, 4.0)],
    [(f"movie:{m}", r) for m, r in [(1, 4.0), (2, 2.0), (3, 3.5), (6, 5.0), (10, 1.0), (32, 4.5)]],
]


@pytest.mark.parametrize("seeds", SEED_SETS)
def test_served_scores_equal_evaluate_scores(client, seeds):
    """/recommend/movies, ml.evaluate.user_scores ile aynı skorları ve sırayı vermeli."""
    movies = client.app.state.models["movies"]
    body = [{"item_key": k, "rating": r} for k, r in seeds]
    out = recommend(client, new_user(), body, k=50)

    items = np.array([movies.index_of(k) for k, _ in seeds])
    ratings = np.array([config.MOVIE_DEFAULT_LIKE if r is None else r for _, r in seeds])
    cf = evaluate.CF(svd=movies.svd, popularity=movies.popularity)
    s = evaluate.user_scores(movies.X, cf, items, ratings, config.ALPHA)
    expected = scoring.top_k(s.hybrid, items, 50)
    assert [i["item_key"] for i in out["items"]] == [
        movies.summary(i)["item_key"] for i in expected
    ]
    for item, i in zip(out["items"], expected, strict=True):
        got = item["score"]
        assert got["hybrid"] == pytest.approx(s.hybrid[i], abs=1e-12)
        assert got["cb_score"] == pytest.approx(s.cb_score[i], abs=1e-12)
        assert got["alpha_effective"] == pytest.approx(s.alpha_effective[i], abs=1e-12)


def test_explicit_rating_changes_result(client):
    """Açık puan varsayılandan farklı sonuç verir; select + rating = yalnız rating."""
    base = [{"item_key": STAR_WARS}, {"item_key": EMPIRE}]
    liked = recommend(client, new_user(), [{"item_key": MATRIX}, *base], k=20)
    disliked = recommend(client, new_user(), [{"item_key": MATRIX, "rating": 1.0}, *base], k=20)
    assert liked["items"] != disliked["items"]

    user = new_user()
    for key in (MATRIX, STAR_WARS, EMPIRE):
        client.post("/interact", json={"user_id": user, "item_key": key, "kind": "select"})
    body = {"user_id": user, "item_key": MATRIX, "kind": "rating", "rating": 1.0}
    client.post("/interact", json=body)
    assert recommend(client, user, k=20)["items"] == disliked["items"]


def test_conflicting_seed_ratings_last_wins(client):
    seeds = [{"item_key": MATRIX, "rating": 1.0}, {"item_key": MATRIX, "rating": 5.0}]
    rest = [{"item_key": STAR_WARS}, {"item_key": EMPIRE}]
    both = recommend(client, new_user(), seeds + rest)
    last = recommend(client, new_user(), [seeds[1], *rest])
    assert both["items"] == last["items"]


def test_db_interactions_excluded_even_with_seed_items(client):
    """Karar (a): istekte olmayan ama DB'de etkileşilmiş filmler önerilmez."""
    seeds = [{"item_key": MATRIX}, {"item_key": STAR_WARS}, {"item_key": EMPIRE}]
    top = recommend(client, new_user(), seeds, k=5)["items"][0]["item_key"]
    user = new_user()
    client.post("/interact", json={"user_id": user, "item_key": top, "kind": "select"})
    keys = [i["item_key"] for i in recommend(client, user, seeds, k=50)["items"]]
    assert top not in keys and len(keys) == 50


def test_seed_items_limit(client):
    seeds = [{"item_key": MATRIX}] * (MAX_SEED_ITEMS + 1)
    r = client.post("/recommend/movies", json={"user_id": new_user(), "seed_items": seeds})
    assert r.status_code == 422


def test_rejects_artifact_config_mismatch(tmp_path):
    for f in config.MOVIES_DIR.iterdir():
        if f.is_file():
            shutil.copy(f, tmp_path / f.name)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    meta["alpha"] = config.ALPHA + 0.1
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="uyuşmuyor"):
        MovieRecommender(tmp_path)


# --- Etkileşim ve geçmiş ----------------------------------------------------------------
@pytest.mark.parametrize(
    "body,status",
    [
        ({"item_key": MATRIX, "kind": "select", "rating": 4.0}, 422),
        ({"item_key": MATRIX, "kind": "rating"}, 422),
        ({"item_key": MATRIX, "kind": "rating", "rating": 5.5}, 422),
        ({"item_key": MATRIX, "kind": "watch"}, 422),
        ({"item_key": "movie:999999999", "kind": "select"}, 404),
    ],
)
def test_interact_validation(client, body, status):
    assert client.post("/interact", json={"user_id": new_user(), **body}).status_code == status


def test_interact_upserts_and_history(client, db_path):
    user = new_user()
    for rating in (2.0, 4.5):
        body = {"user_id": user, "item_key": MATRIX, "kind": "rating", "rating": rating}
        assert client.post("/interact", json=body).json()["rating"] == rating
    client.post("/interact", json={"user_id": user, "item_key": STAR_WARS, "kind": "select"})
    items = client.get(f"/history/{user}").json()["items"]
    assert [(i["item_key"], i["kind"], i["rating"]) for i in items] == [
        (STAR_WARS, "select", None),
        (MATRIX, "rating", 4.5),
    ]
    assert items[1]["item"]["title"] == "The Matrix"
    with sqlite3.connect(db_path) as conn:
        n_users = conn.execute("SELECT COUNT(*) FROM users WHERE user_id=?", (user,)).fetchone()
    assert n_users == (1,)


def test_unknown_user_has_empty_history(client):
    assert client.get(f"/history/{new_user()}").json()["items"] == []


# --- Arama ve benzerler -------------------------------------------------------------------
@pytest.mark.parametrize(
    "query,title",
    [("matrix", "The Matrix"), ("the matrix 1999", "The Matrix"), ("AMÉLIE", "Amelie")],
)
def test_search_finds_title(client, query, title):
    hits = client.get("/search", params={"q": query}).json()
    assert hits and hits[0]["title"].startswith(title)


def test_search_is_fuzzy_and_logged(client, db_path):
    user = new_user()
    hits = client.get("/search", params={"q": "shawshenk redemtion", "user_id": user}).json()
    assert hits[0]["title"] == "The Shawshank Redemption"
    assert client.get("/search", params={"q": "  "}).json() == []
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT query, item_type FROM searches WHERE user_id=?", (user,)
        ).fetchall()
    assert rows == [("shawshenk redemtion", "movie")]


def test_similar_items(client):
    out = client.get(f"/items/{MATRIX}/similar", params={"k": 5}).json()
    assert len(out) == 5 and MATRIX not in {i["item_key"] for i in out}
    sims = [i["similarity"] for i in out]
    assert sims == sorted(sims, reverse=True) and all(0 < s <= 1 for s in sims)
    assert client.get("/items/movie:999999999/similar").status_code == 404


def test_cors_allows_frontend(client):
    r = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    r = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers


# --- §8: istek sırasında disk okuması yok ----------------------------------------------
def test_requests_do_not_read_artifacts(client, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("istek sırasında artefakt/CSV okundu")

    for target, name in [
        (pd, "read_parquet"),
        (pd, "read_csv"),
        (np, "load"),
        (sparse, "load_npz"),
        (joblib, "load"),
        (builtins, "open"),
        (pathlib.Path, "read_text"),
        (pathlib.Path, "read_bytes"),
    ]:
        monkeypatch.setattr(target, name, boom)
    user = new_user()
    recommend(client, user, [{"item_key": MATRIX}, {"item_key": STAR_WARS}, {"item_key": EMPIRE}])
    client.get("/search", params={"q": "toy story"})
    client.get(f"/items/{MATRIX}/similar")
    client.get("/metrics")
    client.get("/health")


# --- Gecikme: p95 < 200 ms (Faz 2 kriteri) ---------------------------------------------------
def test_recommend_p95_latency(client):
    popular = (
        pd.read_parquet(config.MOVIES_DIR / "items.parquet")
        .nlargest(300, "rating_count")["item_key"]
        .tolist()
    )
    rng = np.random.default_rng(config.SEED)
    recommend(client, new_user(), [{"item_key": MATRIX}])  # ısınma
    times = []
    for n in rng.integers(0, 8, size=200):
        seeds = [
            {"item_key": k, "rating": float(rng.integers(1, 11) / 2)}
            for k in rng.choice(popular, n, replace=False)
        ]
        start = time.perf_counter()
        recommend(client, new_user(), seeds)
        times.append((time.perf_counter() - start) * 1000)
    p95 = float(np.percentile(times, 95))
    print(f"\n/recommend/movies p50={np.percentile(times, 50):.1f} ms p95={p95:.1f} ms (n=200)")
    assert p95 < P95_LIMIT_MS


# --- Faz 3: frontend akışı (CLAUDE.md §10) -------------------------------------------------
def test_frontend_flow_three_selections(client, db_path):
    """Frontend'in yaptığı sıra: her seçim /interact, sonra seed_items boş /recommend (DB yolu)."""
    user = new_user()
    picks = [MATRIX, STAR_WARS, EMPIRE]
    for n, key in enumerate(picks, 1):
        body = {"user_id": user, "item_key": key, "kind": "select"}
        assert client.post("/interact", json=body).status_code == 200
        hist = client.get(f"/history/{user}").json()["items"]
        assert len(hist) == n
    out = recommend(client, user, k=20)
    assert out["strategy"] == "cold_start" and len(out["items"]) == 20
    assert {i["score"]["cf_source"] for i in out["items"]} <= {"fold_in", "popularity"}
    assert not {i["item_key"] for i in out["items"]} & set(picks)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT item_key, kind FROM interactions WHERE user_id=? ORDER BY id", (user,)
        ).fetchall()
    assert rows == [(k, "select") for k in picks]


def test_delete_interact_undoes_selection(client, db_path):
    user = new_user()
    for key in (MATRIX, STAR_WARS, EMPIRE, "movie:1"):
        client.post("/interact", json={"user_id": user, "item_key": key, "kind": "select"})
    client.post(
        "/interact", json={"user_id": user, "item_key": MATRIX, "kind": "rating", "rating": 1}
    )
    before = [i["item_key"] for i in recommend(client, user, k=50)["items"]]

    r = client.delete("/interact", params={"user_id": user, "item_key": MATRIX})
    assert r.status_code == 200 and r.json()["deleted"] == 2  # select + rating
    hist = client.get(f"/history/{user}").json()["items"]
    assert MATRIX not in {i["item_key"] for i in hist} and len(hist) == 3
    after = [i["item_key"] for i in recommend(client, user, k=50)["items"]]
    assert after != before
    # Artık dışlanmıyor ve skorlamaya girmiyor: tohumsuz eşdeğeriyle aynı sonuç.
    seeds = [{"item_key": k} for k in ("movie:1", EMPIRE, STAR_WARS)]
    assert after == [i["item_key"] for i in recommend(client, new_user(), seeds, k=50)["items"]]

    again = client.delete("/interact", params={"user_id": user, "item_key": MATRIX})
    assert again.status_code == 200 and again.json()["deleted"] == 0
    with sqlite3.connect(db_path) as conn:
        n = conn.execute(
            "SELECT COUNT(*) FROM interactions WHERE user_id=? AND item_key=?", (user, MATRIX)
        ).fetchone()
    assert n == (0,)


def test_delete_interact_validation(client):
    assert (
        client.delete("/interact", params={"user_id": "x", "item_key": MATRIX}).status_code == 422
    )
    assert client.delete("/interact", params={"user_id": new_user()}).status_code == 422
