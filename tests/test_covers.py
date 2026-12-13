"""Faz 5: offline demo kapakları (§10): indirme, yerel adres ve statik sunum."""

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from ml import config, enrich

JPEG = b"\xff\xd8\xff\xe0test"
needs_models = pytest.mark.skipif(
    not (config.MOVIES_DIR / "meta.json").exists() or not (config.BOOKS_DIR / "meta.json").exists(),
    reason="önce: .\\tasks.ps1 train",
)


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_cover_saves_only_jpeg_and_uses_cache(tmp_path):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if "missing" in str(request.url):
            return httpx.Response(404)
        return httpx.Response(200, content=b"<html>" if "html" in str(request.url) else JPEG)

    with _client(handler) as c:
        ok = tmp_path / "1.jpg"
        assert enrich.download_cover(c, "https://x/ok", ok) == "ok"
        assert ok.read_bytes() == JPEG
        assert enrich.download_cover(c, "https://x/ok", ok) == "önbellek"
        assert len(calls) == 1
        for name in ("missing", "html"):
            path = tmp_path / f"{name}.jpg"
            assert enrich.download_cover(c, f"https://x/{name}", path) == "kapak yok"
            assert not path.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_download_cover_transient_error_is_not_cached(tmp_path):
    with _client(lambda r: httpx.Response(403)) as c:
        path = tmp_path / "1.jpg"
        assert enrich.download_cover(c, "https://x/a", path).startswith("hata")
        assert not path.exists()


@needs_models
def test_demo_books_is_a_small_set():
    """OpenLibrary kapak API'si toplu indirmeye kapalı: kitapta yalnızca demo kümesi."""
    books = enrich.demo_books()
    assert config.DEMO_BOOK_POPULAR <= len(books) < 500
    assert set(config.DEMO_BOOK_SEEDS) <= set(books["item_key"]), "demo kitabı değişmiş"


@needs_models
def test_local_cover_is_served_and_others_keep_remote_url(tmp_path):
    (tmp_path / "covers" / "movies").mkdir(parents=True)
    (tmp_path / "covers" / "movies" / "2571.jpg").write_bytes(JPEG)
    app = create_app(db_path=tmp_path / "t.db", covers_dir=tmp_path / "covers")
    with TestClient(app) as c:
        hits = c.get("/search", params={"q": "matrix"}).json()
        urls = {h["item_key"]: h["cover_url"] for h in hits}
        assert urls.pop("movie:2571") == "/covers/movies/2571.jpg"
        assert urls and all(u.startswith("https://") for u in urls.values())
        r = c.get("/covers/movies/2571.jpg")
        assert r.status_code == 200 and r.content == JPEG
        assert r.headers["content-type"] == "image/jpeg"
        assert c.get("/covers/movies/1.jpg").status_code == 404
        assert c.get("/covers/../../../.env").status_code == 404


@needs_models
def test_app_starts_without_covers_directory(tmp_path):
    app = create_app(db_path=tmp_path / "t.db", covers_dir=tmp_path / "yok", books_dir=None)
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/search", params={"q": "matrix"}).json()[0]["cover_url"].startswith("https")
