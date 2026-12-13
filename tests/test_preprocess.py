"""Faz 1a: film ön işleme, TMDB zenginleştirme (ağsız) ve zamansal ayrım."""

import httpx
import pandas as pd
import pytest

from ml import config, enrich
from ml.preprocess_movies import build_items, make_search_title, normalize_title
from ml.splits import temporal_split
from ml.train_movies import movie_text


@pytest.mark.parametrize(
    "raw,title,year",
    [
        ("Matrix, The (1999)", "The Matrix", 1999),
        ("Toy Story (1995)", "Toy Story", 1995),
        ("Misérables, Les (1995)", "Les Misérables", 1995),
        ("Postman, The (Postino, Il) (1994)", "The Postman (Il Postino)", 1994),
        ("Crow, The: Wicked Prayer (2005)", "The Crow: Wicked Prayer", 2005),
        ("Avventura, L' (Adventure, The) (1960)", "L'Avventura (The Adventure)", 1960),
        ("I, Robot (2004)", "I, Robot", 2004),
        ("2001: A Space Odyssey (1968)", "2001: A Space Odyssey", 1968),
        ("Death Note (2006–2007)", "Death Note", 2006),
        ("Babylon 5", "Babylon 5", None),
        ("Heat (1995) ", "Heat", 1995),
    ],
)
def test_normalize_title(raw, title, year):
    assert normalize_title(raw) == (title, year)


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Les Misérables", "les miserables"),
        ("Ocean's Eleven", "oceans eleven"),
        ("Spider-Man: Far", "spider man far"),
        ("WALL·E", "wall e"),
    ],
)
def test_search_title(title, expected):
    assert make_search_title(title) == expected


def test_build_items():
    movies = pd.DataFrame(
        {
            "movieId": [2, 1],
            "title": ["B (2000)", "A, The (1999)"],
            "genres": ["(no genres listed)", "Action|Sci-Fi"],
        }
    )
    tags = pd.DataFrame({"movieId": [1, 1, 1], "tag": ["Space", "space", "alien"]})
    links = pd.DataFrame({"movieId": [1, 2], "imdbId": ["01", "02"], "tmdbId": ["5", None]})
    items = build_items(movies, tags, links)
    assert items["item_key"].tolist() == ["movie:1", "movie:2"]
    assert items["genres"].tolist() == ["Action, Sci-Fi", ""]
    assert items["tags"].tolist() == ["space alien", ""]
    text = movie_text(items.assign(overview=["Robots.", ""]))
    assert text[0].split() == ["Action", "SciFi", "space", "alien", "Robots."]


# --- TMDB (sahte ağ) --------------------------------------------------------------
def _client(handler):
    return enrich.make_client("SECRET", transport=httpx.MockTransport(handler))


def test_fetch_movie_by_tmdb_id():
    def handler(req):
        assert req.url.path == "/3/movie/603"
        return httpx.Response(200, json={"id": 603, "overview": " x ", "poster_path": "/p.jpg"})

    rec = enrich.fetch_movie(_client(handler), "603", "0133093")
    assert (rec["status"], rec["overview"], rec["poster_path"]) == ("ok", "x", "/p.jpg")


def test_fetch_movie_falls_back_to_imdb():
    def handler(req):
        if "/movie/" in req.url.path:
            return httpx.Response(404)
        assert req.url.path == "/3/find/tt0133093"
        return httpx.Response(200, json={"movie_results": [], "tv_results": [{"id": 9}]})

    rec = enrich.fetch_movie(_client(handler), "603", "0133093")
    assert (rec["source"], rec["tmdb_id"], rec["overview"]) == ("imdb_id", 9, "")


def test_transient_errors_are_not_cached_and_hide_key(tmp_path, monkeypatch):
    monkeypatch.setattr(enrich.time, "sleep", lambda _: None)
    monkeypatch.setattr(config, "TMDB_CACHE", tmp_path)
    items = pd.DataFrame({"movie_id": [1], "tmdb_id": ["5"], "imdb_id": ["01"]})

    def handler(req):
        raise httpx.ConnectError(f"failed {req.url}")

    stats = enrich.enrich_movies(_client(handler), items)
    assert list(tmp_path.iterdir()) == []
    assert "SECRET" not in str(stats) and "ConnectError" in str(stats)


def test_cache_prevents_second_request(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TMDB_CACHE", tmp_path)
    items = pd.DataFrame({"movie_id": [1], "tmdb_id": ["5"], "imdb_id": [None]})
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json={"id": 5, "overview": "o", "poster_path": "/p.jpg"})

    for _ in range(2):
        enrich.enrich_movies(_client(handler), items)
    assert len(calls) == 1
    row = enrich.load_cache().iloc[0]
    assert (row["movie_id"], row["overview"]) == (1, "o")
    assert row["cover_url"] == config.TMDB_POSTER_BASE + "/p.jpg"


# --- Ayrım -----------------------------------------------------------------------
def test_temporal_split_order_and_sizes():
    rows = [(u, f"movie:{t}", 4.0, 1000 - t) for u in (1, 2) for t in range(50)]
    df = pd.DataFrame(rows, columns=["user_id", "item_key", "rating", "timestamp"])
    train, val, test = temporal_split(df)
    assert (len(train), len(val), len(test)) == (72, 8, 20)
    assert sorted([*train.index, *val.index, *test.index]) == list(df.index)
    for u in (1, 2):
        a, b, c = (d.loc[d["user_id"] == u, "timestamp"] for d in (train, val, test))
        assert a.max() < b.min() and b.max() < c.min()


# --- Faz 4: OpenLibrary eşleştirmesi (ağ yok) --------------------------------------------
def test_openlibrary_match_docs_uses_isbn_intersection():
    from ml.enrich import match_docs

    works = {"w1": ["0385504209", "0739302043"], "w2": ["0670894605"], "w3": ["0000000000"]}
    docs = [
        {"key": "/works/A", "isbn": ["0385504209"], "subject": ["x"] * 5, "cover_i": 1},
        {"key": "/works/B", "isbn": ["0385504209", "0739302043"], "subject": ["y"], "cover_i": 2},
        {"key": "/works/C", "isbn": ["0670894605"], "first_sentence": ["Hi."]},
        {"key": "/works/junk", "isbn": ["1111111111"], "subject": ["z"]},
    ]
    out = match_docs(docs, works)
    assert set(out) == {"w1", "w2"}  # w3 eşleşmedi, junk yok sayıldı
    assert out["w1"]["ol_key"] == "/works/B"  # en çok ISBN örtüşmesi kazanır
    assert out["w2"] == {
        "status": "ok",
        "ol_key": "/works/C",
        "subjects": [],
        "first_sentence": "Hi.",
        "cover_id": None,
    }


def test_openlibrary_batches_respect_isbn_limit():
    from ml.enrich import OPENLIBRARY_BATCH_ISBNS, OPENLIBRARY_MAX_ISBNS_PER_WORK, batches

    works = {f"w{i}": [f"{i:09d}{j}" for j in range(i % 15 + 1)] for i in range(200)}
    out = list(batches(works))
    assert sorted(w for b in out for w in b) == sorted(works)
    for b in out:
        assert sum(len(v) for v in b.values()) <= OPENLIBRARY_BATCH_ISBNS
        assert all(len(v) <= OPENLIBRARY_MAX_ISBNS_PER_WORK for v in b.values())
