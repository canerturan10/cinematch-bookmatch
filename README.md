# CineMatch & BookMatch

Film (MovieLens `ml-latest-small`) ve kitap (Book-Crossing) için hibrit öneri sistemi.
Proje kuralları ve mimari için: [CLAUDE.md](CLAUDE.md). Kararlar: [docs/decisions.md](docs/decisions.md).

## Kurulum (Windows / PowerShell)

```powershell
.\tasks.ps1 setup      # .venv (Python 3.11) + pip install -r requirements.txt
.\tasks.ps1 inspect    # ham veri raporu -> reports/raw_data_report.md
.\tasks.ps1 test       # pytest -q
```

Ham veriler `data/raw/movielens/` ve `data/raw/book-crossing/` altına konur (git'e girmez).
`.env.example` dosyasını `.env` olarak kopyalayıp `TMDB_API_KEY` değerini girin.
