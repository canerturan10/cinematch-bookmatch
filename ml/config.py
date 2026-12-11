"""Projenin tek yapılandırma kaynağı (CLAUDE.md §3, §5, §6).

Sayısal eşikler ve hiperparametreler burada tutulur. Deneyle belirlenecek
olanlar ilgili fazda doldurulur ve gerekçesi docs/decisions.md'ye yazılır.
"""

from pathlib import Path

SEED = 42

# --- Yollar ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EXTERNAL_DIR = DATA_DIR / "external"
PROCESSED_DIR = DATA_DIR / "processed"
MOVIES_DIR = PROCESSED_DIR / "movies"
BOOKS_DIR = PROCESSED_DIR / "books"
REPORTS_DIR = ROOT / "reports"
DB_PATH = ROOT / "recommender.db"

MOVIELENS_RAW = RAW_DIR / "movielens"
BOOKCROSSING_RAW = RAW_DIR / "book-crossing"

# --- TMDB (§6.2, offline zenginleştirme) ------------------------------------
TMDB_CACHE = EXTERNAL_DIR / "tmdb"
TMDB_POSTER_BASE = "https://image.tmdb.org/t/p/w342"

# --- Ham dosya formatları (Faz 0'da doğrulandı, bkz. CLAUDE.md §5.1) -------
MOVIELENS_FILES = {
    "movies": "movies.csv",
    "ratings": "ratings.csv",
    "tags": "tags.csv",
    "links": "links.csv",
}
MOVIELENS_READ_KW = {"sep": ",", "encoding": "utf-8"}

BOOKCROSSING_FILES = {
    "books": "Books.csv",
    "ratings": "Ratings.csv",
    "users": "Users.csv",
}
BOOKCROSSING_READ_KW = {"sep": ";", "encoding": "utf-8"}

# --- Puan aralıkları (§6.5) -----------------------------------------------
MOVIE_RATING_MIN, MOVIE_RATING_MAX = 0.5, 5.0
BOOK_RATING_MIN, BOOK_RATING_MAX = 1.0, 10.0

# "Beğendim" varsayılan puanı (§6.4)
MOVIE_DEFAULT_LIKE = 4.5
BOOK_DEFAULT_LIKE = 9.0

# İlgili öğe eşiği (§7)
MOVIE_RELEVANT_MIN = 4.0
BOOK_RELEVANT_MIN = 7.0

# --- İçerik tabanlı (§6.2) --------------------------------------------------
# stop_words: Faz 1b'de doğrulamada seçildi (None, "english" denendi; reports/metrics.json).
TFIDF_PARAMS = {"min_df": 2, "max_features": 50_000, "sublinear_tf": True, "stop_words": None}
TOP_K_NEIGHBORS = 50
MOVIE_TOP_TAGS = 20

# --- Hibrit / cold-start (§6.5) --------------------------------------------
COLD_START_THRESHOLD = 5
MIN_SVD_ITEMS_FOR_FOLD_IN = 2
# VARSAYIM: §6.4'teki IMDB formülünün m değeri belirtilmemiş; öğe başına puan sayısının
# 0.90 çeyrekliği alınır (yaygın IMDB uygulaması).
POPULARITY_M_QUANTILE = 0.90
# Film α'sı: Faz 1b'de doğrulama setinde hybrid P@10'a göre seçildi (python -m ml.evaluate).
# Elle değiştirilmez; tests/test_evaluate.py metrics.json ile eşleştiğini denetler.
ALPHA = 0.4

# --- Kitap seyreklik filtresi (§5.3) — Faz 4'te deneyle belirlenir ----------
MIN_RATINGS_PER_BOOK = None
MIN_RATINGS_PER_USER = None

# --- SVD (§6.3) — film; doğrulama setinde seçildi (docs/decisions.md, Faz 1a) ---
SVD_PARAMS = {"n_factors": 150, "lr": 0.01, "reg": 0.1, "n_epochs": 50}
FOLD_IN_LAMBDA = 2.0

# --- Değerlendirme (§7) ------------------------------------------------------
TEST_FRACTION = 0.2
VALIDATION_FRACTION = 0.1
