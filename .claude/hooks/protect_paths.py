"""PreToolUse hook: Edit/Write ile korunan dosyalara yazmayı engeller (CLAUDE.md §12)."""
import json
import sys
from pathlib import PurePath

PROTECTED_DIRS = ("data/raw/",)
PROTECTED_FILES = (".env",)
PROTECTED_SUFFIXES = (".db",)

try:
    data = json.load(sys.stdin)
    path = data.get("tool_input", {}).get("file_path", "") or ""
except Exception:
    print("Engellendi: hook girdisi okunamadı", file=sys.stderr)
    sys.exit(2)

norm = PurePath(path).as_posix()
name = PurePath(path).name

if any(f"/{d}" in f"/{norm}" for d in PROTECTED_DIRS):
    print(f"Engellendi: {path} — data/raw salt okunurdur (CLAUDE.md §12).", file=sys.stderr)
    sys.exit(2)
if name in PROTECTED_FILES:
    print(f"Engellendi: {path} — .env dosyasını kullanıcı düzenler. .env.example'ı güncelle.", file=sys.stderr)
    sys.exit(2)
if norm.endswith(PROTECTED_SUFFIXES):
    print(f"Engellendi: {path} — veritabanına dosya olarak yazılmaz, backend/database.py kullan.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
