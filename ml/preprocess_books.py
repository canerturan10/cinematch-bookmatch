"""Book-Crossing temizleme (CLAUDE.md §5.2, §5.3). Çalıştırma: python -m ml.preprocess_books

Girdi : data/raw/book-crossing/{Books,Ratings}.csv (salt okunur)
Çıktı : data/processed/books/{items_clean,ratings_clean}.parquet

- Puan 0 örtük etkileşimdir: yalnızca açık puanlar (1–10) ratings_clean'e girer; örtükler
  yalnızca `implicit_count` (popülerlik sayımı) olarak tutulur.
- Baskılar work_id düzeyinde birleştirilir; aynı kullanıcının aynı esere birden çok açık puanı
  ortalanır.
- Katalog: en az bir açık puanı olan eserler (Faz 4 kararı). Seyreklik filtresi yalnızca
  işbirlikçi kısmı belirler (`in_cf`); filtre dışındaki eserler katalogda kalır.
"""

from __future__ import annotations

import hashlib
import html
import re

import pandas as pd

from ml import config
from ml.preprocess_movies import make_search_title

ISBN_RE = r"\d{9}[\dX]|\d{13}"
YEAR_MAX = 2026


def normalize_isbn(isbn: pd.Series) -> pd.Series:
    """Büyük harf, tire ve boşluksuz; 10 hane (son hane X olabilir) ya da 13 hane değilse <NA>."""
    s = isbn.astype("string").str.upper().str.replace(r"[\s-]", "", regex=True)
    return s.where(s.str.fullmatch(ISBN_RE).fillna(False))


_PAREN_RE = re.compile(r"\s*\([^()]*\)")
_GENRE = (
    r"(?:novel|novella|novelization|memoir|mystery|thriller|romance|story|biography|autobiography)"
)
_GENERIC_SUBTITLE_RE = re.compile(
    rf"^(?:(?:a|an|the)\s+(?:[\w'’.-]+\s+){{0,3}}?{_GENRE}(?:\s+of\s+.+)?"
    r"|novel, a|roman|stories|short stories|and other stories|poems|selected poems)$",
    re.IGNORECASE,
)


def core_title(title: str) -> str:
    """Faz 4 kararı (c): eser kimliği için baskıya özgü ekleri soyar.

    - Parantez içleri (iç içe dahil): "(Paperback)", "(Book 1)", "(Penguin Classics)".
    - Sondaki alt başlık yalnızca genel bir tür etiketiyse: ": A Novel", ": A Memoir",
      ": A Novel of Suspense", ": Stories". "A History", "A Life" gibi ayırt edebilecek
      alt başlıklar korunur. Soyunca başlık boş kalırsa özgün başlık kullanılır.
    """
    core = title
    while (stripped := _PAREN_RE.sub("", core)) != core:
        core = stripped
    head, sep, tail = core.rpartition(":")
    if sep and head.strip() and _GENERIC_SUBTITLE_RE.match(tail.strip()):
        core = head
    core = core.strip(" :;,-")
    return core or title


def work_id(title: str, author: str) -> str:
    """§5.2: sha1(normalize(core_title(title)) + "|" + normalize(author))[:12]."""
    key = f"{make_search_title(core_title(title))}|{make_search_title(author)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def clean_books(books: pd.DataFrame) -> pd.DataFrame:
    """Geçersiz ISBN'leri atar, HTML entity'lerini çözer, yılı temizler, work_id ekler."""
    b = books.rename(columns=str.lower).copy()
    b["isbn"] = normalize_isbn(b["isbn"])
    b = b.dropna(subset=["isbn"]).drop_duplicates("isbn", keep="first")
    for col in ("title", "author", "publisher"):
        b[col] = b[col].fillna("").astype(str).map(html.unescape).str.strip()
    year = pd.to_numeric(b["year"], errors="coerce")
    b["year"] = year.where((year > 0) & (year <= YEAR_MAX)).astype("Int64")
    b = b[b["title"] != ""]
    b["work_id"] = [work_id(t, a) for t, a in zip(b["title"], b["author"], strict=True)]
    return b[["isbn", "work_id", "title", "author", "year", "publisher"]].reset_index(drop=True)


def split_ratings(
    ratings: pd.DataFrame, books: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Puanları eserlere bağlar.

    Dönen: (user-work düzeyinde açık puanlar, eser başına örtük sayı, istatistik).
    """
    r = ratings.rename(columns={"User-ID": "user_id", "ISBN": "isbn", "Rating": "rating"}).copy()
    stats = {"ratings_raw": len(r)}
    r["isbn"] = normalize_isbn(r["isbn"])
    stats["ratings_invalid_isbn"] = int(r["isbn"].isna().sum())
    r = r.dropna(subset=["isbn"]).merge(books[["isbn", "work_id"]], on="isbn", how="left")
    missing = r["work_id"].isna()
    # Faz 4 kararı: Books.csv dışı ISBN puanları atılır (başlık/yazar yok -> work_id yok).
    stats["ratings_not_in_catalog"] = int(missing.sum())
    stats["explicit_not_in_catalog"] = int((missing & (r["rating"] > 0)).sum())
    r = r[~missing]
    explicit = r["rating"] > 0
    implicit_count = r.loc[~explicit].groupby("work_id").size()
    e = r.loc[explicit]
    stats["explicit_edition_rows"] = len(e)
    e = e.groupby(["user_id", "work_id"], as_index=False)["rating"].mean()
    stats["explicit_user_work"] = len(e)
    return e, implicit_count, stats


def sparsity_filter(df: pd.DataFrame, n_book: int, m_user: int) -> pd.DataFrame:
    """§5.3: kitap ve kullanıcı eşikleri sayılar sabitlenene kadar yinelemeli uygulanır."""
    while True:
        df = df[df["work_id"].map(df["work_id"].value_counts()) >= n_book]
        kept = df[df["user_id"].map(df["user_id"].value_counts()) >= m_user]
        if len(kept) == len(df):
            return kept
        df = kept


def sparsity_table(explicit: pd.DataFrame, grid=config.SPARSITY_GRID) -> pd.DataFrame:
    rows = []
    for n, m in grid:
        f = sparsity_filter(explicit, n, m)
        books, users = f["work_id"].nunique(), f["user_id"].nunique()
        density = 100 * len(f) / (books * users) if books and users else 0.0
        rows.append(
            {
                "N": n,
                "M": m,
                "books": books,
                "users": users,
                "ratings": len(f),
                "density_pct": round(density, 3),
            }
        )
    return pd.DataFrame(rows)


def edition_counts(ratings_raw: pd.DataFrame) -> pd.Series:
    """Baskı (ISBN) başına ham açık puan sayısı: temsilci baskı seçimi için."""
    r = ratings_raw.rename(columns={"ISBN": "isbn", "Rating": "rating"})
    isbn = normalize_isbn(r["isbn"])
    return isbn[r["rating"] > 0].value_counts()


def build_items(
    books: pd.DataFrame,
    explicit: pd.DataFrame,
    implicit_count: pd.Series,
    editions: pd.Series,
    cf_works: set[str],
) -> pd.DataFrame:
    """Eser başına tek satır. Katalog: en az bir açık puanlı eserler."""
    rated = books[books["work_id"].isin(explicit["work_id"])].copy()
    # VARSAYIM: §5.2'deki "ilk geçerli ISBN" için baskılar ham açık puan sayısına göre (çoktan aza,
    # eşitlikte ISBN sırası) sıralanır; en çok okunan baskının kapağı/başlığı esere temsilci olur.
    rated["edition_n"] = rated["isbn"].map(editions).fillna(0).astype(int)
    rated = rated.sort_values(["work_id", "edition_n", "isbn"], ascending=[True, False, True])
    g = rated.groupby("work_id", sort=True)
    items = g.first()[["title", "author", "publisher"]].rename(columns={"title": "display_title"})
    items["isbns"] = g["isbn"].agg(list)
    items["cover_isbn"] = items["isbns"].str[0]
    # VARSAYIM: Eserin yılı, baskılarındaki en erken geçerli yıldır (ilk yayın yılına en yakın).
    items["year"] = g["year"].min().astype("Int64")
    counts = explicit.groupby("work_id")["rating"]
    items["rating_count"] = counts.size().astype(int)
    items["rating_mean"] = counts.mean()
    items["implicit_count"] = implicit_count.reindex(items.index).fillna(0).astype(int)
    items["in_cf"] = items.index.isin(cf_works)
    items = items.reset_index()
    items.insert(0, "item_key", "book:" + items["work_id"])
    items["search_title"] = items["display_title"].map(make_search_title)
    items["search_author"] = items["author"].map(make_search_title)
    cols = [
        "item_key",
        "work_id",
        "display_title",
        "author",
        "year",
        "publisher",
        "isbns",
        "cover_isbn",
        "search_title",
        "search_author",
        "rating_count",
        "rating_mean",
        "implicit_count",
        "in_cf",
    ]
    return items[cols].sort_values("item_key").reset_index(drop=True)


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    kw = config.BOOKCROSSING_READ_KW
    raw = config.BOOKCROSSING_RAW
    books = pd.read_csv(
        raw / config.BOOKCROSSING_FILES["books"], dtype=str, keep_default_na=False, **kw
    )
    ratings = pd.read_csv(raw / config.BOOKCROSSING_FILES["ratings"], dtype={"ISBN": str}, **kw)
    return books, ratings


def preprocess(
    books_raw: pd.DataFrame,
    ratings_raw: pd.DataFrame,
    n_book: int = config.MIN_RATINGS_PER_BOOK,
    m_user: int = config.MIN_RATINGS_PER_USER,
):
    books = clean_books(books_raw)
    explicit, implicit_count, stats = split_ratings(ratings_raw, books)
    cf = sparsity_filter(explicit, n_book, m_user)
    editions = edition_counts(ratings_raw)
    items = build_items(books, explicit, implicit_count, editions, set(cf["work_id"]))
    ratings = explicit.assign(item_key="book:" + explicit["work_id"])
    ratings["in_cf"] = ratings.set_index(["user_id", "work_id"]).index.isin(
        cf.set_index(["user_id", "work_id"]).index
    )
    ratings = ratings[["user_id", "item_key", "rating", "in_cf"]].reset_index(drop=True)
    stats.update(
        works_total=int(books["work_id"].nunique()),
        catalog_items=len(items),
        cf_items=int(items["in_cf"].sum()),
        cf_users=int(cf["user_id"].nunique()),
        cf_ratings=len(cf),
    )
    return items, ratings, stats


def main() -> None:
    books_raw, ratings_raw = load_raw()
    items, ratings, stats = preprocess(books_raw, ratings_raw)
    explicit = ratings.rename(columns={"item_key": "work_id"})
    print("Seyreklik deneyi (§5.3) — yinelemeli filtre sonrası:")
    print(sparsity_table(explicit).to_string(index=False))
    print(f"\nSeçilen: N={config.MIN_RATINGS_PER_BOOK}, M={config.MIN_RATINGS_PER_USER}")
    for k, v in stats.items():
        print(f"  {k}: {v:,}")
    config.BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    items.to_parquet(config.BOOKS_DIR / "items_clean.parquet", index=False)
    ratings.to_parquet(config.BOOKS_DIR / "ratings_clean.parquet", index=False)
    print(f"\nYazıldı: {config.BOOKS_DIR}")


if __name__ == "__main__":
    main()
