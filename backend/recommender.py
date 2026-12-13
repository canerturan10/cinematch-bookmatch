"""Yüklü film/kitap artefaktları üzerinden öneri (CLAUDE.md §6, §8).

Artefaktlar bir kez yüklenir; skorlama yalnızca ml.scoring ile yapılır (tek kaynak kuralı).
α ve fold-in λ, değerlendirilen modelle aynı olsun diye meta.json'dan okunur.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ml import config, scoring


@dataclass
class Scored:
    index: int
    breakdown: dict


class Recommender:
    """Bir alanın (film/kitap) artefaktları. Alt sınıflar `domain` ve `subtitle_column` verir."""

    domain: config.Domain
    subtitle_column: str

    def __init__(self, directory: Path | None = None):
        dom = self.domain
        self.prefix, self.default_like = dom.prefix, dom.default_like
        self.r_min, self.r_max = dom.rating_min, dom.rating_max
        d = Path(directory or dom.directory)
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if self.meta.get("alpha") is None:
            raise RuntimeError("meta.json'da α yok; önce: .\\tasks.ps1 evaluate; train")
        self.items = pd.read_parquet(d / "items.parquet")
        index = pd.read_parquet(d / "item_index.parquet")
        if index["item_key"].tolist() != self.items["item_key"].tolist():
            raise RuntimeError("items.parquet ile item_index.parquet uyuşmuyor")
        self.key_to_index = dict(zip(index["item_key"], index["index"], strict=True))
        self.X = sparse.load_npz(d / "tfidf_matrix.npz").tocsr()
        self.svd, _ = scoring.SVDModel.load(d / "svd.npz")
        with np.load(d / "neighbors.npz") as z:
            self.nb_indices, self.nb_scores = z["indices"], z["scores"]
        self.popularity = self.items["popularity"].to_numpy(float)
        self.alpha = float(self.meta["alpha"])
        self.fold_in_lambda = float(self.meta["params"]["fold_in_lambda"])
        self._check_config()
        self.version = f"{dom.name}@{self.meta['trained_at']}"
        self._summaries = self._build_summaries()

    def _check_config(self) -> None:
        """Artefakt (meta.json) ile config ayrışmışsa başlatmayı reddeder: değerlendirilen ve
        sunulan model aynı ayarları kullanmalı (§3 tek kaynak). Çözüm: .\\tasks.ps1 train."""
        p, dom = self.meta["params"], self.domain
        pairs = {
            "alpha": (self.alpha, dom.alpha),
            "fold_in_lambda": (self.fold_in_lambda, dom.fold_in_lambda),
            "svd": (p["svd"], dom.svd_params),
            "tfidf": (p["tfidf"], dom.tfidf_params),
            "popularity_m_quantile": (p["popularity_m_quantile"], config.POPULARITY_M_QUANTILE),
        }
        bad = {k: v for k, v in pairs.items() if v[0] != v[1]}
        if bad:
            raise RuntimeError(f"meta.json ile ml/config.py uyuşmuyor (meta, config): {bad}")

    def __len__(self) -> int:
        return len(self.items)

    def _build_summaries(self) -> list[dict]:
        def nullable(col: str) -> list:
            if col not in self.items:
                return [None] * len(self.items)
            c = self.items[col].astype("object")
            return c.where(c.notna(), None).tolist()

        subtitles = self.items[self.subtitle_column].fillna("").astype(str)
        return [
            {
                "item_key": k,
                "title": t,
                "year": None if y is None else int(y),
                "subtitle": g,
                "cover_url": c,
                "isbn": i,
            }
            for k, t, y, g, c, i in zip(
                self.items["item_key"],
                self.items["display_title"],
                nullable("year"),
                subtitles,
                nullable("cover_url"),
                nullable("cover_isbn"),
                strict=True,
            )
        ]

    def index_of(self, item_key: str) -> int | None:
        return self.key_to_index.get(item_key)

    def use_local_covers(self, directory: Path, url_prefix: str) -> int:
        """İndirilmiş kapağı olan öğelerin cover_url'ünü yerel adrese çevirir (§10, offline demo).
        Klasör yalnızca başlangıçta bir kez taranır. Dönen: yerel kapaklı öğe sayısı."""
        found = 0
        for p in Path(directory).glob("*.jpg"):
            if (i := self.index_of(self.prefix + p.stem)) is not None:
                self._summaries[i]["cover_url"] = f"{url_prefix}/{p.name}"
                found += 1
        return found

    def summary(self, index: int) -> dict:
        return self._summaries[index]

    def collapse(self, entries: list[tuple[int, str, float | None]]) -> list[tuple[int, float]]:
        """(öğe, tür, puan) kayıtlarını öğe başına tek puana indirir (§8).

        `entries` en yeniden eskiye sıralı olmalı. Açık puan ('rating') varsa en yenisi
        kullanılır; yoksa seçim/beğeni için "beğendim" varsayılanı.
        """
        explicit: dict[int, float] = {}
        order: list[int] = []
        for index, kind, rating in entries:
            if index not in order:
                order.append(index)
            if kind == "rating" and rating is not None and index not in explicit:
                explicit[index] = float(rating)
        return [(i, explicit.get(i, self.default_like)) for i in order]

    def recommend(
        self, seeds: list[tuple[int, float]], k: int, also_exclude: list[int] = ()
    ) -> tuple[list[Scored], str]:
        """seeds: (öğe indeksi, puan), her öğe bir kez. also_exclude: skorlamaya girmeyen ama
        önerilmeyecek öğeler (DB geçmişi, §6.5). Dönen: (öneriler, strateji)."""
        extra = np.asarray(list(also_exclude), dtype=np.int64)
        if not seeds:
            # Geçmiş yok (§8): ağırlıklı popülerlik sırası; α_eff = 0, cf_source = popularity.
            s = scoring.popularity_only(self.popularity, self.r_min, self.r_max)
            order = scoring.top_k(s.cf_score, extra, k)
            return [Scored(int(i), self._breakdown(s, i)) for i in order], "cold_start"

        items = np.array([i for i, _ in seeds], dtype=np.int64)
        ratings = np.array([r for _, r in seeds], dtype=float)
        s = scoring.score_user(
            self.X,
            self.svd,
            self.popularity,
            items,
            ratings,
            alpha=self.alpha,
            r_min=self.r_min,
            r_max=self.r_max,
            fold_in_lambda=self.fold_in_lambda,
            cold_start_threshold=config.COLD_START_THRESHOLD,
            min_fold_in_items=config.MIN_SVD_ITEMS_FOR_FOLD_IN,
            like_min=self.domain.relevant_min,
        )
        order = scoring.top_k(s.hybrid, np.concatenate([items, extra]), k)
        strategy = "warm" if len(np.unique(items)) >= config.COLD_START_THRESHOLD else "cold_start"
        return [Scored(int(i), self._breakdown(s, i)) for i in order], strategy

    @staticmethod
    def _breakdown(s: scoring.HybridScores, i: int) -> dict:
        cf = s.cf_score[i]
        return {
            "hybrid": float(s.hybrid[i]),
            "cb_score": float(s.cb_score[i]),
            "cf_score": None if np.isnan(cf) else float(cf),
            "cf_source": scoring.CF_SOURCES[int(s.cf_source[i])],
            "alpha_effective": float(s.alpha_effective[i]),
            "content_share": float(s.content_share[i]),
            "collab_share": float(s.collab_share[i]),
        }

    def similar(self, index: int, k: int) -> list[tuple[int, float]]:
        idx, val = self.nb_indices[index], self.nb_scores[index]
        keep = idx >= 0
        return list(zip(idx[keep][:k].tolist(), val[keep][:k].tolist(), strict=True))


class MovieRecommender(Recommender):
    domain = config.MOVIES
    subtitle_column = "genres"


class BookRecommender(Recommender):
    domain = config.BOOKS
    subtitle_column = "author"
