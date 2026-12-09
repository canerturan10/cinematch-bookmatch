import sys
from pathlib import Path

# Proje kökü import yoluna eklenir (ml, backend paketleri için).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
