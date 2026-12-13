"""FastAPI uygulaması (CLAUDE.md §8). Çalıştırma: uvicorn backend.main:app --port 8000

Artefaktlar ve metrics.json lifespan'de bir kez yüklenir; istek sırasında disk/CSV okunmaz,
model eğitilmez, dış API çağrılmaz. Kitap artefaktları yoksa kitap uçları 503 döner.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from threadpoolctl import threadpool_limits

from backend.database import Database
from backend.recommender import BookRecommender, MovieRecommender, Recommender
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
TYPE_TO_DOMAIN = {"movie": "movies", "book": "books"}
LABEL = {"movies": "film", "books": "kitap"}


def create_app(
    movies_dir: Path = config.MOVIES_DIR,
    db_path: Path = config.DB_PATH,
    metrics_path: Path = config.REPORTS_DIR / "metrics.json",
    books_dir: Path | None = config.BOOKS_DIR,
    covers_dir: Path = config.COVERS_DIR,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        models: dict[str, Recommender] = {"movies": MovieRecommender(movies_dir)}
        if books_dir is not None and (Path(books_dir) / "meta.json").exists():
            models["books"] = BookRecommender(books_dir)
        for name, m in models.items():
            m.use_local_covers(Path(covers_dir) / name, f"/covers/{name}")
        app.state.models = models
        app.state.search = {"movies": TitleSearch(models["movies"].items)}
        if "books" in models:
            app.state.search["books"] = TitleSearch(models["books"].items, "search_author")
        app.state.db = Database(db_path)
        app.state.db.init()
        app.state.metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
        )
        # Fold-in'deki küçük çözümde OpenBLAS'ın çok iş parçacığı kullanması isteği
        # ~60 kat yavaşlatıyor (188 ms -> 3 ms). Sonuçlar değişmez; bkz. docs/decisions.md Faz 2.
        with threadpool_limits(limits=1, user_api="blas"):
            yield

    app = FastAPI(title="CineMatch & BookMatch", version="0.5.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Offline demo (§10): `.\tasks.ps1 covers` ile indirilen kapaklar.
    app.mount("/covers", StaticFiles(directory=covers_dir, check_dir=False), name="covers")

    def model(request: Request, name: str) -> Recommender:
        m = request.app.state.models.get(name)
        if m is None:
            raise HTTPException(503, "Kitap modeli yüklü değil; önce: .\\tasks.ps1 train")
        return m

    def model_for_key(request: Request, item_key: str) -> tuple[Recommender, int]:
        for m in request.app.state.models.values():
            if item_key.startswith(m.prefix) and (index := m.index_of(item_key)) is not None:
                return m, index
        raise HTTPException(404, f"Bilinmeyen öğe: {item_key}")

    def index_in(request: Request, m: Recommender, item_key: str) -> int:
        index = m.index_of(item_key) if item_key.startswith(m.prefix) else None
        if index is None:
            raise HTTPException(404, f"Bilinmeyen {LABEL[m.domain.name]}: {item_key}")
        return index

    def check_rating(m: Recommender, rating: float | None) -> None:
        if rating is not None and not (m.r_min <= rating <= m.r_max):
            label = LABEL[m.domain.name].capitalize()
            raise HTTPException(422, f"{label} puanı {m.r_min}–{m.r_max} arasında olmalı")

    @app.get("/health", response_model=Health)
    def health(request: Request):
        return {
            "status": "ok",
            "models": {
                name: {
                    "version": m.version,
                    "trained_at": m.meta["trained_at"],
                    "alpha": m.meta["alpha"],
                    "sizes": m.meta["sizes"],
                }
                for name, m in request.app.state.models.items()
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
        name = TYPE_TO_DOMAIN[type]
        m = model(request, name)
        if q.strip():
            request.app.state.db.log_search(str(user_id) if user_id else None, q, type)
        return [
            {**m.summary(i), "match": round(score, 1)}
            for i, score in request.app.state.search[name].search(q, limit)
        ]

    def recommend(request: Request, m: Recommender, body: RecommendRequest) -> RecommendResponse:
        rows = request.app.state.db.interactions(str(body.user_id), m.prefix)
        db_entries = [
            (m.index_of(r["item_key"]), r["kind"], r["rating"])
            for r in rows
            if m.index_of(r["item_key"]) is not None
        ]
        if body.seed_items:
            entries = []
            # İstekte sonra gelen daha yenidir; collapse en yeniden eskiye sıra bekler.
            for seed in reversed(body.seed_items):
                check_rating(m, seed.rating)
                kind = "select" if seed.rating is None else "rating"
                entries.append((index_in(request, m, seed.item_key), kind, seed.rating))
        else:
            entries = db_entries
        # §6.5: DB'de etkileşilen öğeler, istekte gönderilmese de önerilmez (Faz 2 kararı (a)).
        seen_in_db = [i for i, _, _ in db_entries]
        scored, strategy = m.recommend(m.collapse(entries), body.k, seen_in_db)
        return RecommendResponse(
            items=[Recommendation(**m.summary(s.index), score=s.breakdown) for s in scored],
            model_version=m.version,
            strategy=strategy,
        )

    @app.post("/recommend/movies", response_model=RecommendResponse)
    def recommend_movies(request: Request, body: RecommendRequest):
        return recommend(request, model(request, "movies"), body)

    @app.post("/recommend/books", response_model=RecommendResponse)
    def recommend_books(request: Request, body: RecommendRequest):
        return recommend(request, model(request, "books"), body)

    @app.get("/items/{item_key}/similar", response_model=list[SimilarItem])
    def similar(request: Request, item_key: str, k: int = Query(10, ge=1, le=50)):
        m, index = model_for_key(request, item_key)
        return [{**m.summary(i), "similarity": round(score, 6)} for i, score in m.similar(index, k)]

    @app.post("/interact", response_model=Interaction)
    def interact(request: Request, body: InteractRequest):
        m, _ = model_for_key(request, body.item_key)  # yalnızca katalogdaki öğeler
        check_rating(m, body.rating)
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
        items = []
        for row in request.app.state.db.interactions(str(user_id)):
            summary = None
            for m in request.app.state.models.values():
                if (index := m.index_of(row["item_key"])) is not None:
                    summary = m.summary(index)
                    break
            items.append(HistoryItem(**row, item=summary))
        return {"user_id": user_id, "items": items}

    @app.get("/metrics")
    def metrics(request: Request):
        if request.app.state.metrics is None:
            raise HTTPException(404, "reports/metrics.json yok; önce: .\\tasks.ps1 evaluate")
        return request.app.state.metrics

    return app


app = create_app()
