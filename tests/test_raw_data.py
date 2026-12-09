"""Faz 0: ham veri sözleşmesi (CLAUDE.md §5.1).

Eski src/ kodu bulunmadığı için "mevcut davranış" testleri yerine ham verinin
§5.1'de belgelenen biçimde olduğunu sabitleyen testler yazıldı.
"""

import pandas as pd
import pytest

from ml import config
from ml.inspect_raw import detect_encoding, detect_sep

MOVIE_COLUMNS = {
    "movies": ["movieId", "title", "genres"],
    "ratings": ["userId", "movieId", "rating", "timestamp"],
    "tags": ["userId", "movieId", "tag", "timestamp"],
    "links": ["movieId", "imdbId", "tmdbId"],
}
BOOK_COLUMNS = {
    "books": ["ISBN", "Title", "Author", "Year", "Publisher"],
    "ratings": ["User-ID", "ISBN", "Rating"],
    "users": ["User-ID", "Age"],
}

ML = [(k, config.MOVIELENS_RAW / f) for k, f in config.MOVIELENS_FILES.items()]
BX = [(k, config.BOOKCROSSING_RAW / f) for k, f in config.BOOKCROSSING_FILES.items()]


@pytest.mark.parametrize("key,path", ML + BX, ids=lambda x: str(x))
def test_raw_file_exists(key, path):
    assert path.is_file(), f"{path} yok — ham veriyi data/raw/ altına kopyalayın"


@pytest.mark.parametrize("key,path", ML)
def test_movielens_format(key, path):
    assert detect_encoding(path) == config.MOVIELENS_READ_KW["encoding"]
    assert detect_sep(path, "utf-8") == config.MOVIELENS_READ_KW["sep"]
    cols = pd.read_csv(path, nrows=0, **config.MOVIELENS_READ_KW).columns.tolist()
    assert cols == MOVIE_COLUMNS[key]


@pytest.mark.parametrize("key,path", BX)
def test_bookcrossing_format(key, path):
    assert detect_encoding(path) == config.BOOKCROSSING_READ_KW["encoding"]
    assert detect_sep(path, "utf-8") == config.BOOKCROSSING_READ_KW["sep"]
    cols = pd.read_csv(path, nrows=0, **config.BOOKCROSSING_READ_KW).columns.tolist()
    assert cols == BOOK_COLUMNS[key]


def test_movie_ratings_in_range():
    r = pd.read_csv(config.MOVIELENS_RAW / "ratings.csv", **config.MOVIELENS_READ_KW)
    assert r["rating"].between(config.MOVIE_RATING_MIN, config.MOVIE_RATING_MAX).all()
    # 0.5 adımlı puanlar
    assert ((r["rating"] * 2) % 1 == 0).all()


def test_book_ratings_zero_to_ten():
    r = pd.read_csv(
        config.BOOKCROSSING_RAW / "Ratings.csv", dtype={"ISBN": str}, **config.BOOKCROSSING_READ_KW
    )
    assert r["Rating"].between(0, 10).all()
    # §5.2: 0 = örtük etkileşim; veri setinde hem 0 hem açık puan bulunmalı
    assert (r["Rating"] == 0).any() and (r["Rating"] > 0).any()


def test_movie_ids_link_to_movies():
    movies = pd.read_csv(config.MOVIELENS_RAW / "movies.csv", **config.MOVIELENS_READ_KW)
    ratings = pd.read_csv(config.MOVIELENS_RAW / "ratings.csv", **config.MOVIELENS_READ_KW)
    assert ratings["movieId"].isin(movies["movieId"]).all()
    assert movies["movieId"].is_unique
