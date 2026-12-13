# CineMatch & BookMatch

Film (MovieLens `ml-latest-small`) ve kitap (Book-Crossing) için web tabanlı hibrit öneri sistemi.
3–5 seçimle, model yeniden eğitilmeden kişisel öneri verir ve her önerinin ne kadarının içerikten,
ne kadarının diğer kullanıcılardan geldiğini gösterir.

Proje kuralları ve mimari: [CLAUDE.md](CLAUDE.md). Kararlar ve gerekçeleri: [docs/decisions.md](docs/decisions.md).

## Nasıl çalışır?

`hibrit = α · işbirlikçi + (1 − α) · içerik`. İki skor da toplanmadan önce 0–1 aralığına getirilir.

- **İçerik:** TF-IDF profili ile öğeler arasındaki kosinüs benzerliği.
- **İşbirlikçi:** Projede yazılan bias'lı SVD. SVD'nin tanımadığı öğede ağırlıklı popülerlik kullanılır.
- **Yeni kullanıcı:** Kullanıcı vektörü fold-in (ridge regresyon) ile istek anında bulunur.
- **α:** Yalnızca doğrulama setinde seçilir. Az puanı olan kullanıcıda küçültülür.

## Gereksinimler

Windows ve PowerShell, Python 3.11 (ya da Miniconda), Node.js 22 veya üstü. Offline prova için Edge ya da Chrome.

## Kurulum ve eğitim

1. Ham verileri yerleştirin (git'e girmezler):
   - `data/raw/movielens/`: `movies.csv`, `ratings.csv`, `tags.csv`, `links.csv`
   - `data/raw/book-crossing/`: `Books.csv`, `Ratings.csv`, `Users.csv`
2. `.env.example` dosyasını `.env` olarak kopyalayıp `TMDB_API_KEY` değerini girin.
3. Sırayla çalıştırın:

```powershell
.\tasks.ps1 setup        # .venv + Python paketleri
cd frontend; npm ci; cd ..
.\tasks.ps1 preprocess   # ham veri -> temiz veri
.\tasks.ps1 enrich       # TMDB ve OpenLibrary bilgileri (internet gerekir, önbellekli)
.\tasks.ps1 train        # model dosyaları -> data/processed/
.\tasks.ps1 covers       # sunum kapakları (internet gerekir, önbellekli)
```

Yarıda kalan `enrich` ve `covers` yeniden çalıştırılınca kaldığı yerden sürer.
Film özetleri olmadan da eğitim yapılabilir. `covers` isteğe bağlıdır; kapağı olmayan öğede yer tutucu görünür.

## Çalıştırma

| Amaç | Komut |
|---|---|
| Sunum (internet gerekmez) | `.\tasks.ps1 demo`, sonra http://localhost:5173 |
| Geliştirme | `.\tasks.ps1 api` ve ayrı pencerede `.\tasks.ps1 web` |
| API belgeleri | http://localhost:8000/docs (bu sayfa internet ister) |

## Sunum öncesi kontrol

```powershell
.\tasks.ps1 rehearse
```

Arayüzü derler, backend'i geçici bir veritabanıyla başlatır, ağı hem tarayıcıda hem backend'de keser ve film,
kitap, geçmiş, geri alma ve jüri modu akışını gerçek tarayıcıda dener. 5173 ve 8000 portları boş olmalıdır.

Demo için önerilen kitaplar (kendi kapakları ve bunlardan üçü seçilince gelen önerilerin çoğunun kapağı yereldedir): The Da Vinci Code, The Lovely
Bones, Harry Potter and the Sorcerer's Stone, The Hobbit, Pride and Prejudice, To Kill a Mockingbird.

## Sonuçlar

Ölçümler `.\tasks.ps1 evaluate` ile üretilir (`reports/metrics.json`) ve arayüzdeki **Jüri modu** sekmesinde
tablo ve grafik olarak görünür. Test seti, Precision@10:

| Model | Film, geçmişi olan | Film, 3 seçim | Film, 5 seçim | Kitap, geçmişi olan | Kitap, 3 seçim | Kitap, 5 seçim |
|---|---|---|---|---|---|---|
| Popülerlik | 0,0570 | 0,0524 | 0,0524 | 0,0018 | 0,0020 | 0,0020 |
| İçerik | 0,0069 | 0,0056 | 0,0067 | 0,0302 | 0,0135 | 0,0170 |
| SVD | 0,0076 | 0,0034 | 0,0049 | 0,0011 | 0,0016 | 0,0014 |
| Hibrit | 0,0169 | 0,0089 | 0,0089 | 0,0309 | 0,0136 | 0,0166 |

- **Film:** Popülerlik sıralamada açık ara önde. Hibrit, bu ölçütte her senaryoda iki bileşeninden de iyi.
- **Kitap:** İçerik modeli popülerlik ve SVD'nin açık ara önünde. Hibrit içerikle başa baş.
  Sonuçlar tüm kullanıcıları değil, seyreklik filtresinden geçenleri temsil eder (en az 5 puan vermiş, 4.004 kişi).
- **SVD** satırı saf SVD değildir: modelin tanımadığı öğede ağırlıklı popülerlik kullanılır.
- **3 / 5 seçim:** Kullanıcının geçmişinden rastgele 3 ya da 5 öğe, gerçek puanlarıyla verilir.

Protokol, sızıntı önlemleri ve bilinen sınırlar: [docs/decisions.md](docs/decisions.md).

## Testler

```powershell
.\tasks.ps1 test    # pytest + vitest
.\tasks.ps1 lint    # ruff
```

Model dosyaları yoksa onlara bağlı testler atlanır.

## Klasörler

| Klasör | İçerik |
|---|---|
| `ml/` | Ön işleme, zenginleştirme, eğitim, değerlendirme. Skorlama yalnızca `ml/scoring.py` içindedir. |
| `backend/` | FastAPI uygulaması ve SQLite kaydı |
| `frontend/` | Vite + React + Tailwind arayüzü |
| `tests/` | pytest testleri |
| `reports/` | Ham veri raporu ve ölçümler |

## Kaynaklar

This product uses the TMDB API but is not endorsed or certified by TMDB.

Film puanları: [MovieLens](https://grouplens.org/datasets/movielens/) (GroupLens). Film özetleri ve posterler:
[TMDB](https://www.themoviedb.org). Kitap puanları: Book-Crossing. Kitap konuları ve kapakları:
[Open Library](https://openlibrary.org).
