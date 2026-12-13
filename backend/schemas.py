"""API şemaları (CLAUDE.md §8)."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

MAX_SEED_ITEMS = 200
CfSource = Literal["svd", "fold_in", "popularity", "none"]


class SeedItem(BaseModel):
    item_key: str
    rating: float | None = None


class RecommendRequest(BaseModel):
    user_id: UUID
    # Üst sınır: 9.000 tohum ~1 sn sürüyor (ml-denetci); 200, ciddi bir izleme geçmişine yeter.
    seed_items: list[SeedItem] = Field([], max_length=MAX_SEED_ITEMS)
    k: int = Field(10, ge=1, le=50)


class ScoreBreakdown(BaseModel):
    hybrid: float
    cb_score: float
    cf_score: float | None
    cf_source: CfSource
    alpha_effective: float
    content_share: float
    collab_share: float


class Recommendation(BaseModel):
    item_key: str
    title: str
    year: int | None
    subtitle: str
    cover_url: str | None
    isbn: str | None = None  # kitap: kapak yedek zinciri için (§10)
    score: ScoreBreakdown


class RecommendResponse(BaseModel):
    items: list[Recommendation]
    model_version: str
    strategy: Literal["warm", "cold_start"]


class ItemSummary(BaseModel):
    item_key: str
    title: str
    year: int | None
    subtitle: str
    cover_url: str | None
    isbn: str | None = None


class SearchHit(ItemSummary):
    match: float = Field(description="0–100 bulanık eşleşme skoru")


class SimilarItem(ItemSummary):
    similarity: float


class InteractRequest(BaseModel):
    user_id: UUID
    item_key: str
    kind: Literal["select", "rating", "like"]
    rating: float | None = None

    @model_validator(mode="after")
    def rating_matches_kind(self) -> InteractRequest:
        if (self.kind == "rating") != (self.rating is not None):
            raise ValueError(
                "rating yalnızca kind='rating' ise ve o durumda zorunlu olarak verilir"
            )
        return self


class Interaction(BaseModel):
    item_key: str
    kind: Literal["select", "rating", "like"]
    rating: float | None
    created_at: str


class DeleteResult(BaseModel):
    user_id: UUID
    item_key: str
    deleted: int


class HistoryItem(Interaction):
    item: ItemSummary | None


class HistoryResponse(BaseModel):
    user_id: UUID
    items: list[HistoryItem]


class Health(BaseModel):
    status: Literal["ok"]
    models: dict[str, dict]
