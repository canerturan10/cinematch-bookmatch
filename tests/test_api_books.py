"""Faz 4: kitap API'si (CLAUDE.md §8). Gerçek artefaktlarla çalışır; yoksa atlanır."""

import time
import uuid

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from ml import config, evaluate, scoring

pytestmark = pytest.mark.skipif(
    not (config.BOOKS_DIR / "meta.json").exists() or not (config.MOVIES_DIR / "meta.json").exists(),
    reason="önce: .\\tasks.ps1 train",
)
P95_LIMIT_MS = 200


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "books.db"
    with TestClient(create_app(db_path=db)) as c:
        yield c


@pytest.fixture(scope="module")
def popular(client):
    items = client.app.state.models["books"].items
    return items[items["in_cf"]].nlargest(300, "rating_count")["item_key"].tolist()


def new_user() -> str:
    return str(uuid.uuid4())


def recommend(client, user, seeds=None, k=10):
    body = {"user_id": user, "k": k}
    if seeds is not None:
        body["seed_items"] = seeds
    r = client.post("/recommend/books", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_health_lists_books(client):
    models = client.get("/health").json()["models"]
    assert set(models) == {"movies", "books"}
    assert models["books"]["alpha"] == config.BOOK_ALPHA


def test_search_books_by_title_and_author(client):
    hits = client.get("/search", params={"q": "da vinci code", "type": "book"}).json()
    assert hits and hits[0]["title"] == "The Da Vinci Code"
    assert hits[0]["subtitle"] == "Dan Brown" and hits[0]["isbn"]
    by_author = client.get("/search", params={"q": "tolkien hobbit", "type": "book"}).json()
    assert any("Hobbit" in h["title"] for h in by_author[:5])
    assert all(h["item_key"].startswith("book:") for h in hits)


def test_cold_start_book_recommendation_contract(client, popular):
    seeds = [{"item_key": k} for k in popular[:3]]
    out = recommend(client, new_user(), seeds, k=20)
    assert out["strategy"] == "cold_start" and out["model_version"].startswith("books@")
    keys = [i["item_key"] for i in out["items"]]
    assert len(set(keys)) == 20 and all(k.startswith("book:") for k in keys)
    assert not set(keys) & set(popular[:3])
    for item in out["items"]:
        s = item["score"]
        assert 0 <= s["hybrid"] <= 1 and s["cf_source"] in {"fold_in", "popularity"}
        assert s["alpha_effective"] == pytest.approx(config.BOOK_ALPHA * 3 / 5)
        if s["hybrid"] > 0:
            assert s["content_share"] + s["collab_share"] == pytest.approx(1.0)


def test_books_outside_svd_use_popularity(client, popular):
    """§6.5: SVD'de olmayan kitaplarda cf_score = normalize popülerlik."""
    m = client.app.state.models["books"]
    seeds = [{"item_key": k} for k in popular[:5]]
    out = recommend(client, new_user(), seeds, k=50)
    for item in out["items"]:
        i = m.index_of(item["item_key"])
        expected = "fold_in" if m.svd.item_seen[i] else "popularity"
        assert item["score"]["cf_source"] == expected


@pytest.mark.parametrize("seeds_n", [1, 3, 6])
def test_served_book_scores_equal_evaluate_scores(client, popular, seeds_n):
    m = client.app.state.models["books"]
    rng = np.random.default_rng(seeds_n)
    keys = rng.choice(popular, seeds_n, replace=False).tolist()
    ratings = rng.integers(1, 11, seeds_n).astype(float)
    body = [{"item_key": k, "rating": r} for k, r in zip(keys, ratings, strict=True)]
    out = recommend(client, new_user(), body, k=30)
    items = np.array([m.index_of(k) for k in keys])
    cf = evaluate.CF(svd=m.svd, popularity=m.popularity)
    s = evaluate.user_scores(m.X, cf, items, ratings, config.BOOK_ALPHA, None, config.BOOKS)
    expected = scoring.top_k(s.hybrid, items, 30)
    assert [i["item_key"] for i in out["items"]] == [m.summary(i)["item_key"] for i in expected]
    for item, i in zip(out["items"], expected, strict=True):
        assert item["score"]["hybrid"] == pytest.approx(s.hybrid[i], abs=1e-12)


@pytest.mark.parametrize(
    "seed,status",
    [
        ({"rating": 0}, 422),  # 0 örtük etkileşimdir, açık puan değil
        ({"rating": 11}, 422),
        ({"item_key": "movie:2571"}, 404),  # başka alanın anahtarı
        ({"item_key": "book:000000000000"}, 404),
    ],
)
def test_book_seed_validation(client, popular, seed, status):
    body = {"item_key": popular[0], **seed}
    r = client.post("/recommend/books", json={"user_id": new_user(), "seed_items": [body]})
    assert r.status_code == status


def test_book_interact_history_and_similar(client, popular):
    user = new_user()
    body = {"user_id": user, "item_key": popular[0], "kind": "rating", "rating": 8}
    assert client.post("/interact", json=body).status_code == 200
    bad = {**body, "rating": 0}
    assert client.post("/interact", json=bad).status_code == 422
    client.post("/interact", json={"user_id": user, "item_key": "movie:2571", "kind": "select"})
    hist = client.get(f"/history/{user}").json()["items"]
    assert {h["item_key"][:5] for h in hist} == {"book:", "movie"}
    assert all(h["item"] is not None for h in hist)
    # Film geçmişi kitap önerisini etkilemez; kitap öğesi dışlanır.
    out = recommend(client, user, k=20)
    assert popular[0] not in {i["item_key"] for i in out["items"]}
    sim = client.get(f"/items/{popular[0]}/similar", params={"k": 5}).json()
    assert len(sim) == 5 and all(s["item_key"].startswith("book:") for s in sim)


def test_book_recommend_p95_latency(client, popular):
    rng = np.random.default_rng(config.SEED)
    recommend(client, new_user(), [{"item_key": popular[0]}])  # ısınma
    times = []
    for n in rng.integers(0, 8, size=100):
        seeds = [
            {"item_key": k, "rating": float(rng.integers(1, 11))}
            for k in rng.choice(popular, n, replace=False)
        ]
        start = time.perf_counter()
        recommend(client, new_user(), seeds)
        times.append((time.perf_counter() - start) * 1000)
    p95 = float(np.percentile(times, 95))
    print(f"\n/recommend/books p50={np.percentile(times, 50):.1f} ms p95={p95:.1f} ms (n=100)")
    assert p95 < P95_LIMIT_MS


def test_book_search_latency(client):
    times = []
    for q in ["harry potter", "king", "the lovely bones", "grisham", "pride prejudice"] * 4:
        start = time.perf_counter()
        client.get("/search", params={"q": q, "type": "book"})
        times.append((time.perf_counter() - start) * 1000)
    print(f"\n/search?type=book p95={np.percentile(times, 95):.1f} ms")
    assert np.percentile(times, 95) < 500


def test_items_parquet_not_reread(client, monkeypatch):
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    client.get("/search", params={"q": "dune", "type": "book"})
    recommend(client, new_user())


@pytest.mark.parametrize(
    "query,title,author",
    [
        ("dune", "Dune", "Frank Herbert"),  # eskiden hiç gelmiyordu (uzun başlık cezası)
        ("hobbit", "The Hobbit", "Tolkien"),  # eskiden 1 puanlı "Hobbit" ilk sıradaydı
        ("emma", "Emma", "Jane Austen"),  # başlık, yazarı Emma olan kitabın önünde
        ("1984", "1984", "George Orwell"),
        ("mockingbird", "To Kill a Mockingbird", "Harper Lee"),
        ("harry pot", "Harry Potter", "Rowling"),  # yazarken arama
        ("da vnci code", "The Da Vinci Code", "Dan Brown"),  # yazım hatası
    ],
)
def test_search_puts_well_known_book_first(client, query, title, author):
    top = client.get("/search", params={"q": query, "type": "book"}).json()[0]
    assert top["title"].startswith(title) and author.lower() in top["subtitle"].lower()
