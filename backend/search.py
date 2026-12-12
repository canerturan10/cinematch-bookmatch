"""Normalize + bulanık arama (CLAUDE.md §8). Dizin açılışta bir kez kurulur."""

from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz, process

from ml.preprocess_movies import make_search_title

MIN_SCORE = 60.0
CANDIDATES = 50


class TitleSearch:
    def __init__(self, items: pd.DataFrame):
        years = items["year"].astype("object").where(items["year"].notna(), "")
        self.titles = items["search_title"].tolist()
        # Yıl da aranabilsin: "matrix 1999".
        self.choices = [f"{t} {y}".strip() for t, y in zip(self.titles, years, strict=True)]
        self.popularity = items["rating_count"].to_numpy(float)

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """(öğe indeksi, 0–100 skor). Sıra: tam eşleşme > başlık öneki > skor > puan sayısı."""
        q = make_search_title(query)
        if not q:
            return []
        hits = process.extract(
            q, self.choices, scorer=fuzz.WRatio, limit=CANDIDATES, score_cutoff=MIN_SCORE
        )

        def rank(hit):
            _, score, i = hit
            title = self.titles[i]
            return (title != q, not title.startswith(q), -round(score, 1), -self.popularity[i], i)

        return [(int(i), float(score)) for _, score, i in sorted(hits, key=rank)[:limit]]
