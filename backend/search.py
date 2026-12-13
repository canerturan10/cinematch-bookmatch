"""Normalize + bulanık arama (CLAUDE.md §8). Dizin açılışta bir kez kurulur."""

from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from ml.preprocess_movies import make_search_title

MIN_SCORE = 60.0
CANDIDATES = 50


class TitleSearch:
    def __init__(self, items: pd.DataFrame, extra: str | None = None):
        """extra: aranabilir ek sütun (kitapta `search_author`: "tolkien hobbit")."""
        years = items["year"].astype("object").where(items["year"].notna(), "")
        self.titles = items["search_title"].tolist()
        extras = items[extra].fillna("").tolist() if extra else [""] * len(items)
        # Yıl da aranabilsin: "matrix 1999".
        self.choices = [
            " ".join(p for p in (t, e, str(y)) if p)
            for t, e, y in zip(self.titles, extras, years, strict=True)
        ]
        self.popularity = items["rating_count"].to_numpy(float)

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """(öğe indeksi, 0–100 skor). Sıra: tam eşleşme > başlık öneki > skor > puan sayısı."""
        q = make_search_title(query)
        if not q:
            return []
        # Katalog satır, sorgu sütun: cdist satırlar üzerinde paralelleşir (136k kitapta ~1,4 sn ->
        # ~0,25 sn). Skorlar process.extract ile birebir aynıdır (WRatio simetrik; Faz 4 ölçümü).
        scores = process.cdist(
            self.choices, [q], scorer=fuzz.WRatio, workers=-1, score_cutoff=MIN_SCORE,
            dtype=np.float32,
        )[:, 0]  # fmt: skip
        idx = np.flatnonzero(scores >= MIN_SCORE)
        idx = idx[np.lexsort((idx, -scores[idx]))][:CANDIDATES]
        hits = [(self.choices[i], float(scores[i]), int(i)) for i in idx]

        def rank(hit):
            _, score, i = hit
            title = self.titles[i]
            return (title != q, not title.startswith(q), -round(score, 1), -self.popularity[i], i)

        return [(int(i), float(score)) for _, score, i in sorted(hits, key=rank)[:limit]]
