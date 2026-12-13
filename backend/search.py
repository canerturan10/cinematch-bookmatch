"""Normalize + bulanık arama (CLAUDE.md §8). Dizin açılışta bir kez kurulur."""

from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from ml.preprocess_movies import make_search_title

MIN_SCORE = 60.0
# Sorgunun bütün sözcüklerini içeren öğe en az bu skoru alır. WRatio kısa sorguyu uzun başlıkta
# cezalandırdığı için "dune", "Dune (Remembering Tomorrow) Frank Herbert"i eleyebiliyordu.
WORD_MATCH_SCORE = 90.0
# log10(puan sayısı) ölçeğinde ek puanlar: başlık sorguya eşit / sorguyla başlıyor / sözcüklerin
# hepsi başlıkta (yazar adında değil). "emma": Emma, yazarı Emma olan kitabın önünde.
# VARSAYIM: değerler elle seçildi, örnek sorgularla sınandı (tests/test_api_books.py).
EXACT_BONUS, PREFIX_BONUS, TITLE_BONUS = 1.5, 1.0, 0.5


def _no_article(title: str) -> str:
    head, _, rest = title.partition(" ")
    return rest if rest and head in {"the", "a", "an"} else title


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
        self._padded = [f" {c} " for c in self.choices]
        self.popularity = items["rating_count"].to_numpy(float)

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        """(öğe indeksi, 0–100 skor).

        Önce sorgunun bütün sözcüklerini içerenler: puan sayısının logaritması, başlık sorguya
        eşitse ya da sorguyla başlıyorsa artı puan. Sonra bulanık eşleşmeler: skor > puan sayısı.
        """
        q = make_search_title(query)
        if not q:
            return []
        # Katalog satır, sorgu sütun: cdist satırlar üzerinde paralelleşir (136k kitapta ~1,4 sn ->
        # ~0,25 sn). Skorlar process.extract ile birebir aynıdır (WRatio simetrik; Faz 4 ölçümü).
        scores = process.cdist(
            self.choices, [q], scorer=fuzz.WRatio, workers=-1, score_cutoff=MIN_SCORE,
            dtype=np.float32,
        )[:, 0]  # fmt: skip
        needles = self._needles(q)
        words = self._word_matches(needles)
        scores[words] = np.maximum(scores[words], WORD_MATCH_SCORE)

        bare = _no_article(q)

        def word_rank(i: int):
            title = _no_article(self.titles[i])
            if title == bare:
                bonus = EXACT_BONUS
            elif title.startswith(bare + " "):
                bonus = PREFIX_BONUS
            elif all(n in f" {self.titles[i]} " for n in needles):
                bonus = TITLE_BONUS
            else:
                bonus = 0.0
            return (-(np.log10(1 + self.popularity[i]) + bonus), i)

        # Yaygın sözcükte ("the") on binlerce eşleşme olur. En popüler `limit` öğenin sonuncusunu en
        # yüksek ek puanla bile geçemeyecekler sıralanmadan elenir; sonuç değişmez.
        ranked = words
        if len(words) > limit:
            base = np.log10(1 + self.popularity[words])
            floor = np.partition(base, -limit)[-limit]
            ranked = words[base + EXACT_BONUS >= floor]
        order = sorted(ranked.tolist(), key=word_rank)[:limit]
        if len(order) < limit:
            fuzzy = np.flatnonzero(scores >= MIN_SCORE)
            fuzzy = np.setdiff1d(fuzzy, words, assume_unique=True)
            keys = (fuzzy, -self.popularity[fuzzy], -np.round(scores[fuzzy], 1))
            order += fuzzy[np.lexsort(keys)][: limit - len(order)].tolist()
        return [(int(i), float(scores[i])) for i in order]

    @staticmethod
    def _needles(q: str) -> list[str]:
        """Aranacak sözcükler; son sözcük hâlâ yazılıyor olabileceği için önek sayılır."""
        *full, last = q.split()
        return sorted([f" {w} " for w in full] + [f" {last}"], key=len, reverse=True)

    def _word_matches(self, needles: list[str]) -> np.ndarray:
        """Bütün sözcükleri içeren öğelerin indeksleri."""
        idx = range(len(self._padded))
        for n in needles:
            idx = [i for i in idx if n in self._padded[i]]
        return np.asarray(idx, dtype=np.int64)
