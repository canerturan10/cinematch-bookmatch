"""MovieLens temizleme (CLAUDE.md §5.2). Çalıştırma: python -m ml.preprocess_movies

Girdi : data/raw/movielens/*.csv (salt okunur)
Çıktı : data/processed/movies/{items_clean,ratings_clean}.parquet
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

from ml import config

NO_GENRE = "(no genres listed)"

# Sona alınmış tanımlıklar: "Matrix, The" -> "The Matrix", "Crow, The: X" -> "The Crow: X".
_ARTICLES = "The|A|An|La|Le|Les|L'|El|Los|Las|Il|Lo|Gli|Der|Die|Das|Ein|Eine|Un|Une|Una|Det|Den"
_ARTICLE_RE = re.compile(rf"^(?P<main>.+), (?P<art>{_ARTICLES})(?P<tail>: .+)?$")
_YEAR_RE = re.compile(r"\s*\((\d{4})(?:\s*[-–]\s*\d{0,4})?\)\s*$")
_PAREN_RE = re.compile(r"\(([^()]*)\)")


def _move_article(text: str) -> str:
    m = _ARTICLE_RE.match(text)
    if not m:
        return text
    sep = "" if m["art"].endswith("'") else " "
    return f"{m['art']}{sep}{m['main']}{m['tail'] or ''}"


def normalize_title(raw: str) -> tuple[str, int | None]:
    """Ham başlık -> (display_title, year). Parantez içi alternatif başlıklar korunur."""
    title = raw.strip()
    year = None
    if m := _YEAR_RE.search(title):
        year = int(m.group(1))
        title = title[: m.start()].strip()
    main, paren, rest = title.partition(" (")
    main = _move_article(main.strip())
    if paren:
        rest = _PAREN_RE.sub(lambda g: f"({_move_article(g.group(1))})", "(" + rest)
        title = f"{main} {rest}"
    else:
        title = main
    return title, year


def make_search_title(title: str) -> str:
    """Küçük harf, aksansız, noktalamasız arama anahtarı."""
    text = unicodedata.normalize("NFKD", title)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = re.sub(r"['’]", "", text)
    return " ".join(re.sub(r"[^\w]+|_", " ", text).split())


def top_tags(tags: pd.DataFrame, n: int) -> pd.Series:
    """movieId -> en sık n etiket (boşlukla birleşik). Eşitlikte alfabetik sıra."""
    t = tags.dropna(subset=["tag"]).copy()
    t["tag"] = t["tag"].astype(str).str.strip().str.lower()
    counts = t.groupby(["movieId", "tag"]).size().reset_index(name="n")
    counts = counts.sort_values(["movieId", "n", "tag"], ascending=[True, False, True])
    return counts.groupby("movieId").head(n).groupby("movieId")["tag"].agg(" ".join)


def build_items(movies: pd.DataFrame, tags: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    items = movies.sort_values("movieId").reset_index(drop=True)
    parsed = items["title"].map(normalize_title)
    genres = items["genres"].where(items["genres"] != NO_GENRE, "")
    out = pd.DataFrame(
        {
            "item_key": "movie:" + items["movieId"].astype(str),
            "movie_id": items["movieId"],
            "display_title": [p[0] for p in parsed],
            "year": pd.array([p[1] for p in parsed], dtype="Int64"),
            "genres": genres.str.replace("|", ", ", regex=False),
            "tags": items["movieId"].map(top_tags(tags, config.MOVIE_TOP_TAGS)).fillna(""),
        }
    )
    out["search_title"] = out["display_title"].map(make_search_title)
    return out.merge(
        links.rename(columns={"movieId": "movie_id", "imdbId": "imdb_id", "tmdbId": "tmdb_id"}),
        on="movie_id",
        how="left",
        validate="one_to_one",
    )


def load_raw() -> dict[str, pd.DataFrame]:
    kw = config.MOVIELENS_READ_KW
    path = {k: config.MOVIELENS_RAW / f for k, f in config.MOVIELENS_FILES.items()}
    return {
        "movies": pd.read_csv(path["movies"], **kw),
        "ratings": pd.read_csv(path["ratings"], **kw),
        "tags": pd.read_csv(path["tags"], **kw),
        "links": pd.read_csv(path["links"], dtype={"imdbId": str, "tmdbId": str}, **kw),
    }


def main() -> None:
    raw = load_raw()
    items = build_items(raw["movies"], raw["tags"], raw["links"])
    ratings = raw["ratings"].rename(columns={"userId": "user_id"})
    ratings["item_key"] = "movie:" + ratings["movieId"].astype(str)
    ratings = ratings[["user_id", "item_key", "rating", "timestamp"]]
    if ratings.duplicated(["user_id", "item_key"]).any():
        raise ValueError("Aynı kullanıcı-film çifti birden fazla puanlanmış")

    config.MOVIES_DIR.mkdir(parents=True, exist_ok=True)
    items.to_parquet(config.MOVIES_DIR / "items_clean.parquet", index=False)
    ratings.to_parquet(config.MOVIES_DIR / "ratings_clean.parquet", index=False)
    print(
        f"Film: {len(items):,} | puan: {len(ratings):,} | yılı bilinmeyen: "
        f"{items['year'].isna().sum()} | türsüz: {(items['genres'] == '').sum()} | "
        f"etiketli: {(items['tags'] != '').sum()}"
    )


if __name__ == "__main__":
    main()
