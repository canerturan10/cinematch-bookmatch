"""SQLite erişimi (CLAUDE.md §9). Her çağrı kısa ömürlü bir bağlantı açar; şema idempotenttir."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  user_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS interactions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL REFERENCES users(user_id),
  item_key TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('select','rating','like')),
  rating REAL,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  UNIQUE (user_id, item_key, kind)
);
CREATE TABLE IF NOT EXISTS searches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT, query TEXT NOT NULL, item_type TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions(user_id);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript(SCHEMA)

    def upsert_interaction(
        self, user_id: str, item_key: str, kind: str, rating: float | None
    ) -> dict:
        """Kullanıcıyı gerekirse oluşturur; aynı (kullanıcı, öğe, tür) tekrarında günceller."""
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT OR IGNORE INTO users(user_id) VALUES (?)", (user_id,))
            conn.execute(
                """INSERT INTO interactions(user_id, item_key, kind, rating)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(user_id, item_key, kind)
                   DO UPDATE SET rating = excluded.rating, created_at = datetime('now')""",
                (user_id, item_key, kind, rating),
            )
            row = conn.execute(
                "SELECT * FROM interactions WHERE user_id=? AND item_key=? AND kind=?",
                (user_id, item_key, kind),
            ).fetchone()
        return dict(row)

    def interactions(self, user_id: str, prefix: str = "") -> list[dict]:
        """Kullanıcının etkileşimleri, yeniden eskiye. prefix: 'movie:' gibi alan filtresi."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                # substr: LIKE ASCII'de büyük/küçük harfe duyarsız ve joker karakter içerir.
                """SELECT * FROM interactions WHERE user_id = ? AND substr(item_key, 1, ?) = ?
                   ORDER BY created_at DESC, id DESC""",
                (user_id, len(prefix), prefix),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_interactions(self, user_id: str, item_key: str) -> int:
        """Öğenin tüm kayıtlarını (select/rating/like) siler; silinen satır sayısını döner."""
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "DELETE FROM interactions WHERE user_id = ? AND item_key = ?", (user_id, item_key)
            )
        return cur.rowcount

    def log_search(self, user_id: str | None, query: str, item_type: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO searches(user_id, query, item_type) VALUES (?, ?, ?)",
                (user_id, query, item_type),
            )
