"""Ham veri denetimi (Faz 0): ayırıcı, kodlama, sütunlar, satır ve bozuk satır sayıları.

Çalıştırma: python -m ml.inspect_raw
Çıktı: konsol + reports/raw_data_report.md
data/raw/ salt okunur; bu betik yalnızca okur.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ml import config


@dataclass
class FileReport:
    dataset: str
    name: str
    size_mb: float
    encoding: str
    sep: str
    columns: list[str]
    rows: int
    bad_rows: int
    missing: dict[str, int]


def detect_encoding(path: Path) -> str:
    raw = path.read_bytes()
    try:
        raw.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "latin-1"


def detect_sep(path: Path, encoding: str) -> str:
    with path.open(encoding=encoding, newline="") as f:
        sample = f.read(64_000)
    return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter


def read_with_bad_count(path: Path, sep: str, encoding: str) -> tuple[pd.DataFrame, int]:
    bad: list[list[str]] = []

    def on_bad(line: list[str]) -> None:
        bad.append(line)
        return None  # satırı at

    df = pd.read_csv(
        path,
        sep=sep,
        encoding=encoding,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        on_bad_lines=on_bad,
        engine="python",
    )
    return df, len(bad)


def inspect_file(dataset: str, path: Path) -> tuple[FileReport, pd.DataFrame]:
    enc = detect_encoding(path)
    sep = detect_sep(path, enc)
    df, n_bad = read_with_bad_count(path, sep, enc)
    rep = FileReport(
        dataset=dataset,
        name=path.name,
        size_mb=round(path.stat().st_size / 1e6, 2),
        encoding=enc,
        sep=sep,
        columns=list(df.columns),
        rows=len(df),
        bad_rows=n_bad,
        missing={c: int(v) for c, v in df.isna().sum().items() if v},
    )
    return rep, df


def movie_stats(ratings: pd.DataFrame) -> dict[str, object]:
    r = ratings["rating"].astype(float)
    return {
        "Kullanıcı": ratings["userId"].nunique(),
        "Puanlanan film": ratings["movieId"].nunique(),
        "Puan": len(ratings),
        "Puan aralığı": f"{r.min()}–{r.max()}",
        "Ortalama puan": round(r.mean(), 3),
        "Yoğunluk (%)": round(
            100 * len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique()), 3
        ),
    }


def book_rating_distribution(ratings: pd.DataFrame) -> pd.DataFrame:
    r = pd.to_numeric(ratings["Rating"], errors="coerce")
    counts = r.value_counts().sort_index()
    total = len(r)
    out = pd.DataFrame({"puan": counts.index.astype(int), "adet": counts.values})
    out["yüzde"] = (100 * out["adet"] / total).round(2)
    return out


def book_stats(ratings: pd.DataFrame, books: pd.DataFrame) -> dict[str, object]:
    r = pd.to_numeric(ratings["Rating"], errors="coerce")
    explicit = ratings[r > 0]
    implicit = ratings[r == 0]
    in_catalog = ratings["ISBN"].isin(set(books["ISBN"]))
    return {
        "Toplam etkileşim": len(ratings),
        "Örtük (0)": len(implicit),
        "Açık (1–10)": len(explicit),
        "Açık puan veren kullanıcı": explicit["User-ID"].nunique(),
        "Açık puan alan ISBN": explicit["ISBN"].nunique(),
        "Katalogda olmayan ISBN'li etkileşim": int((~in_catalog).sum()),
        "Açık puan ortalaması": round(pd.to_numeric(explicit["Rating"]).mean(), 3),
    }


def fmt_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def main() -> None:
    files = [("MovieLens", config.MOVIELENS_RAW / f) for f in config.MOVIELENS_FILES.values()] + [
        ("Book-Crossing", config.BOOKCROSSING_RAW / f) for f in config.BOOKCROSSING_FILES.values()
    ]

    reports: list[FileReport] = []
    frames: dict[str, pd.DataFrame] = {}
    for dataset, path in files:
        rep, df = inspect_file(dataset, path)
        reports.append(rep)
        frames[f"{dataset}/{path.name}"] = df

    sep_name = {",": "virgül (,)", ";": "noktalı virgül (;)", "\t": "tab", "|": "dikey çizgi (|)"}
    file_table = fmt_table(
        [
            "Veri seti",
            "Dosya",
            "MB",
            "Kodlama",
            "Ayırıcı",
            "Satır",
            "Bozuk satır",
            "Sütunlar",
            "Eksik değer",
        ],
        [
            [
                r.dataset,
                r.name,
                r.size_mb,
                r.encoding,
                sep_name.get(r.sep, r.sep),
                f"{r.rows:,}",
                r.bad_rows,
                ", ".join(f"`{c}`" for c in r.columns),
                ", ".join(f"{k}: {v:,}" for k, v in r.missing.items()) or "—",
            ]
            for r in reports
        ],
    )

    ms = movie_stats(frames["MovieLens/ratings.csv"])
    bs = book_stats(frames["Book-Crossing/Ratings.csv"], frames["Book-Crossing/Books.csv"])
    summary = fmt_table(
        ["Ölçüt", "Değer"],
        [[f"Film — {k}", f"{v:,}" if isinstance(v, int) else v] for k, v in ms.items()]
        + [[f"Kitap — {k}", f"{v:,}" if isinstance(v, int) else v] for k, v in bs.items()],
    )
    dist = book_rating_distribution(frames["Book-Crossing/Ratings.csv"])
    dist_table = fmt_table(
        ["Kitap puanı", "Adet", "%"],
        [[int(p), f"{int(a):,}", y] for p, a, y in dist.itertuples(index=False)],
    )

    text = "\n\n".join(
        [
            "# Ham veri raporu (Faz 0)",
            "`python -m ml.inspect_raw` ile üretildi. Kaynak: `data/raw/`.",
            "## Dosyalar",
            file_table,
            "## Özet",
            summary,
            "## Kitap puan dağılımı (0 = örtük etkileşim)",
            dist_table,
        ]
    )
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS_DIR / "raw_data_report.md"
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nYazıldı: {out}")


if __name__ == "__main__":
    main()
