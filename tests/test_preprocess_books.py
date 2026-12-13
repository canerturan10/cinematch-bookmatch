"""Faz 4: Book-Crossing temizleme kuralları (CLAUDE.md §5.2, §5.3). Sentetik veriyle."""

import pandas as pd
import pytest

from ml import config
from ml.preprocess_books import (
    clean_books,
    core_title,
    normalize_isbn,
    preprocess,
    sparsity_filter,
    work_id,
)


def test_normalize_isbn():
    raw = pd.Series(["0-385-50420-9", "038550420x", " 9780385504201 ", "12345", "03855042AB", None])
    out = normalize_isbn(raw).tolist()
    assert out[:3] == ["0385504209", "038550420X", "9780385504201"]
    assert all(pd.isna(v) for v in out[3:])


def test_work_id_merges_editions_but_not_different_works():
    a = work_id("The Da Vinci Code", "Dan Brown")
    assert (
        a
        == work_id("the da vinci code", "DAN BROWN")
        == work_id("The Da-Vinci Code!", "Dan  Brown")
    )
    assert work_id("Harry Potter", "J. K. Rowling") == work_id("Harry Potter", "J.K. Rowling")
    assert a != work_id("The Da Vinci Code", "Someone Else")
    assert len(a) == 12


@pytest.mark.parametrize(
    "title,core",
    [
        ("The Lovely Bones: A Novel", "The Lovely Bones"),
        ("Harry Potter and the Sorcerer's Stone (Book 1)", "Harry Potter and the Sorcerer's Stone"),
        ("Emma (Penguin Classics)", "Emma"),
        ("Q (Star Trek: The Next Generation)", "Q"),  # iç içe parantez
        ("Sula: A Novel (Vintage International)", "Sula"),
        ("Bleachers: A Novel of Suspense", "Bleachers"),
        ("Dubliners: Stories", "Dubliners"),
        ("Hocus Pocus: A Faith Fairchild Mystery", "Hocus Pocus"),
        ("Le Petit Prince: Roman", "Le Petit Prince"),
        # Ayırt edici alt başlıklar korunur.
        ("London: A History", "London: A History"),
        ("Einstein: A Life", "Einstein: A Life"),
        ("Dune: House Atreides", "Dune: House Atreides"),
        ("Mars: A Novel of the Red Planet: Book 2", "Mars: A Novel of the Red Planet: Book 2"),
        (": A Novel", "A Novel"),  # baş kısım boş: alt başlık soyulmaz
        ("(Untitled)", "(Untitled)"),
    ],
)
def test_core_title(title, core):
    assert core_title(title) == core


def test_work_id_merges_subtitle_and_edition_variants():
    assert work_id("The Lovely Bones: A Novel", "Alice Sebold") == work_id(
        "The Lovely Bones", "Alice Sebold"
    )
    assert work_id("Emma (Penguin Classics)", "Jane Austen") == work_id("Emma", "Jane Austen")
    assert work_id("London: A History", "A. N. Wilson") != work_id("London", "A. N. Wilson")


def books_frame(rows):
    return pd.DataFrame(rows, columns=["ISBN", "Title", "Author", "Year", "Publisher"])


def ratings_frame(rows):
    return pd.DataFrame(rows, columns=["User-ID", "ISBN", "Rating"])


def test_clean_books_rules():
    b = clean_books(
        books_frame(
            [
                ["0385504209", "Tom &amp; Jerry", "A", "0", "P &amp; Q"],
                ["0385504209", "Duplicate", "A", "2001", "P"],  # tekrarlı ISBN: ilki kalır
                ["123", "Invalid", "A", "2001", "P"],
                ["0739302043", "Future", "B", "2050", "P"],
                ["0670894605", "Fine", "C", "1999", ""],
            ]
        )
    )
    assert b["isbn"].tolist() == ["0385504209", "0739302043", "0670894605"]
    assert b.loc[0, "title"] == "Tom & Jerry" and b.loc[0, "publisher"] == "P & Q"
    assert b["year"].isna().tolist() == [True, True, False]  # 0 ve > 2026 -> NaN


def test_sparsity_filter_is_iterative():
    # u3 yalnızca w1'i puanlıyor; w2'nin 2. puanı u3'ten -> u3 düşünce w2 de düşmeli.
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3],
            "work_id": ["w1", "w2", "w1", "w3", "w2"],
            "rating": [8.0] * 5,
        }
    )
    out = sparsity_filter(df, n_book=2, m_user=2)
    # tur 1: w3 (1 puan) düşer -> u2 tek puanla kalır ve düşer, u3 de tek -> düşer
    # tur 2: w1 ve w2 birer puana iner -> hepsi düşer
    assert out.empty
    stable = sparsity_filter(df[df["work_id"] != "w3"], n_book=1, m_user=1)
    assert len(stable) == 4


@pytest.fixture
def toy():
    books = books_frame(
        [
            ["0385504209", "The Da Vinci Code", "Dan Brown", "2003", "Doubleday"],
            ["0739302043", "The Da Vinci Code", "Dan Brown", "2004", "Random"],  # aynı eser
            ["0670894605", "Bees", "Sue Kidd", "2002", "Viking"],
            ["0142001740", "Unrated", "Nobody", "2001", "X"],  # yalnızca örtük
        ]
    )
    ratings = ratings_frame(
        [
            [1, "0385504209", 8],
            [1, "0739302043", 10],  # aynı kullanıcı, aynı eser -> ortalama 9
            [2, "0739302043", 6],
            [3, "0739302043", 0],  # örtük
            [2, "0670894605", 7],
            [4, "0142001740", 0],
            [5, "9999999999", 9],  # katalog dışı
        ]
    )
    return books, ratings


def test_preprocess_end_to_end(toy):
    items, ratings, stats = preprocess(*toy, n_book=2, m_user=1)
    da_vinci = "book:" + work_id("The Da Vinci Code", "Dan Brown")

    # Katalog: en az bir açık puanlı eserler; yalnızca örtük olan dışarıda.
    assert set(items["display_title"]) == {"The Da Vinci Code", "Bees"}
    row = items.set_index("item_key").loc[da_vinci]
    assert sorted(row["isbns"]) == ["0385504209", "0739302043"]
    assert row["cover_isbn"] == "0739302043"  # en çok açık puanlı baskı (2'ye 1)
    assert row["year"] == 2003  # baskıların en erken yılı
    assert row["rating_count"] == 2 and row["implicit_count"] == 1
    assert row["in_cf"]
    assert not items.set_index("display_title").loc["Bees", "in_cf"]  # 1 puan < N=2

    # Açık puanlar: 0 yok, aynı kullanıcı-eser ortalandı, katalog dışı atıldı.
    assert (ratings["rating"] >= 1).all()
    user1 = ratings[(ratings["user_id"] == 1) & (ratings["item_key"] == da_vinci)]
    assert user1["rating"].tolist() == [9.0]
    assert 5 not in set(ratings["user_id"])
    assert stats["ratings_not_in_catalog"] == 1 and stats["explicit_not_in_catalog"] == 1
    assert ratings["in_cf"].sum() == 2  # yalnızca Da Vinci'nin iki kullanıcısı


def test_config_thresholds_are_set():
    assert config.MIN_RATINGS_PER_BOOK == 10 and config.MIN_RATINGS_PER_USER == 5
    assert (config.MIN_RATINGS_PER_BOOK, config.MIN_RATINGS_PER_USER) in config.SPARSITY_GRID
