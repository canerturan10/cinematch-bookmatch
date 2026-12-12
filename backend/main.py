"""FastAPI uygulaması (CLAUDE.md §8). Çalıştırma: uvicorn backend.main:app --port 8000

Artefaktlar ve metrics.json lifespan'de bir kez yüklenir; istek sırasında disk/CSV okunmaz,
model eğitilmez, dış API çağrılmaz. Kitap uç noktaları Faz 4'te eklenir.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from threadpoolctl import threadpool_limits

from backend.database import Database
from backend.recommender import MovieRecommender
from backend.schemas import (
    DeleteResult,
    Health,
    HistoryItem,
    HistoryResponse,
    Interaction,
    InteractRequest,
    Recommendation,
    RecommendRequest,
    RecommendResponse,
    SearchHit,
    SimilarItem,
)
from backend.search import TitleSearch
from ml import config

CORS_ORIGINS = ["http://localhost:5173"]


def create_app(
    movies_dir: Path = config.MOVIES_DIR,
    db_path: Path = config.DB_PATH,
    metrics_path: Path = config.REPORTS_DIR / "metrics.json",
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        movies = MovieRecommender(movies_dir)
        app.state.movies = movies
        app.state.movie_search = TitleSearch(movies.items)
        app.state.db = Database(db_path)
        app.state.db.init()
        app.state.metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
        )
        # Fold-in'deki küçük (150×150) çözümde OpenBLAS'ın çok iş parçacığı kullanması isteği
        # ~60 kat yavaşlatıyor (188 ms -> 3 ms). Sonuçlar değişmez; bkz. docs/decisions.md Faz 2.
        with threadpool_limits(limits=1, user_api="blas"):
            yield

    app = FastAPI(title="CineMatch & BookMatch", version="0.2.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def movie_index(request: Request, item_key: str) -> int:
        movies: MovieRecommender = request.app.state.movies
        index = movies.index_of(item_key) if item_key.startswith(movies.prefix) else None
        if index is None:
            raise HTTPException(404, f"Bilinmeyen film: {item_key}")
        return index

    def check_rating(rating: float | None) -> None:
        if rating is not None and not (
            config.MOVIE_RATING_MIN <= rating <= config.MOVIE_RATING_MAX
        ):
            raise HTTPException(
                422,
                f"Film puanı {config.MOVIE_RATING_MIN}–{config.MOVIE_RATING_MAX} arasında olmalı",
            )

    @app.get("/health", response_model=Health)
    def health(request: Request):
        m = request.app.state.movies.meta
        return {
            "status": "ok",
            "models": {
                "movies": {
                    "version": request.app.state.movies.version,
                    "trained_at": m["trained_at"],
                    "alpha": m["alpha"],
                    "sizes": m["sizes"],
                }
            },
        }

    @app.get("/search", response_model=list[SearchHit])
    def search(
        request: Request,
        q: str = Query(..., max_length=200),
        type: Literal["movie", "book"] = "movie",
        limit: int = Query(10, ge=1, le=50),
        user_id: UUID | None = None,
    ):
        if type == "book":
            raise HTTPException(501, "Kitap araması Faz 4'te eklenecek")
        if q.strip():
            request.app.state.db.log_search(str(user_id) if user_id else None, q, type)
        movies = request.app.state.movies
        return [
            {**movies.summary(i), "match": round(score, 1)}
            for i, score in request.app.state.movie_search.search(q, limit)
        ]

    @app.post("/recommend/movies", response_model=RecommendResponse)
    def recommend_movies(request: Request, body: RecommendRequest):
        movies: MovieRecommender = request.app.state.movies
        rows = request.app.state.db.interactions(str(body.user_id), movies.prefix)
        db_entries = [
            (movies.index_of(r["item_key"]), r["kind"], r["rating"])
            for r in rows
            if movies.index_of(r["item_key"]) is not None
        ]
        if body.seed_items:
            entries = []
            # İstekte sonra gelen daha yenidir; collapse en yeniden eskiye sıra bekler.
            for seed in reversed(body.seed_items):
                check_rating(seed.rating)
                kind = "select" if seed.rating is None else "rating"
                entries.append((movie_index(request, seed.item_key), kind, seed.rating))
        else:
            entries = db_entries
        # §6.5: DB'de etkileşilen filmler, istekte gönderilmese de önerilmez (Faz 2 kararı (a)).
        seen_in_db = [i for i, _, _ in db_entries]
        scored, strategy = movies.recommend(movies.collapse(entries), body.k, seen_in_db)
        return RecommendResponse(
            items=[Recommendation(**movies.summary(s.index), score=s.breakdown) for s in scored],
            model_version=movies.version,
            strategy=strategy,
        )

    @app.post("/recommend/books", status_code=501)
    def recommend_books():
        raise HTTPException(501, "Kitap önerisi Faz 4'te eklenecek")

    @app.get("/items/{item_key}/similar", response_model=list[SimilarItem])
    def similar(request: Request, item_key: str, k: int = Query(10, ge=1, le=50)):
        movies = request.app.state.movies
        return [
            {**movies.summary(i), "similarity": round(score, 6)}
            for i, score in movies.similar(movie_index(request, item_key), k)
        ]

    @app.post("/interact", response_model=Interaction)
    def interact(request: Request, body: InteractRequest):
        movie_index(request, body.item_key)  # yalnızca katalogdaki filmler (kitap: Faz 4)
        check_rating(body.rating)
        return request.app.state.db.upsert_interaction(
            str(body.user_id), body.item_key, body.kind, body.rating
        )

    @app.delete("/interact", response_model=DeleteResult)
    def undo_interaction(
        request: Request, user_id: UUID, item_key: str = Query(..., max_length=64)
    ):
        """Seçimi geri al: öğenin tüm kayıtları silinir; idempotent (yoksa deleted=0)."""
        deleted = request.app.state.db.delete_interactions(str(user_id), item_key)
        return {"user_id": user_id, "item_key": item_key, "deleted": deleted}

    @app.get("/history/{user_id}", response_model=HistoryResponse)
    def history(request: Request, user_id: UUID):
        movies = request.app.state.movies
        items = []
        for row in request.app.state.db.interactions(str(user_id)):
            index = movies.index_of(row["item_key"])
            summary = movies.summary(index) if index is not None else None
            items.append(HistoryItem(**row, item=summary))
        return {"user_id": user_id, "items": items}

    @app.get("/metrics")
    def metrics(request: Request):
        if request.app.state.metrics is None:
            raise HTTPException(404, "reports/metrics.json yok; önce: .\\tasks.ps1 evaluate")
        return request.app.state.metrics

    return app


app = create_app()
