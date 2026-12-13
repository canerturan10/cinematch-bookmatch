# CLAUDE.md — CineMatch & BookMatch

Bu dosya projenin anayasasıdır. Her göreve başlamadan önce baştan sona oku.
Buradaki bir kuralla çelişen bir şey yapman gerekiyorsa önce dur ve sor.

## 1. Proje özeti

Film (MovieLens) ve kitap (Book-Crossing) için web tabanlı hibrit öneri sistemi.
- **Film:** İçerik tabanlı (TF-IDF) + işbirlikçi (SVD) hibrit.
- **Kitap:** İçerik tabanlı + seyreklik filtresinden geçirilmiş işbirlikçi (SVD veya item-based CF).
- **Yeni kullanıcı:** 3–5 seçimle anında öneri (cold-start, bkz. §6.4).
- Bitirme projesidir: her sonuç **tekrarlanabilir** ve **açıklanabilir** olmalı.

## 2. Çalışma kuralları (ajan için)

1. **Bir seferde tek faz.** §11'deki sırayı izle. Bir fazın testleri geçmeden sonrakine başlama.
2. **Her faz kendi `pytest` testleriyle biter.** `pytest -q` tamamen yeşil olmadan faz bitmiş sayılmaz.
3. **Faz bitince** §11'deki durum tablosunu güncelle ve `docs/decisions.md`'ye aldığın kararları (eşikler, α değeri, kütüphane seçimi) gerekçesiyle yaz.
4. **Dosya silmeden veya mevcut kodu yeniden yazmadan önce sor.** Taşıma işlemleri `git mv` ile yapılır.
5. **Tüm rastgelelik `SEED = 42`** ile sabitlenir (`ml/config.py`).
6. Varsayım yapman gerekirse koda `# VARSAYIM:` yorumu ekle ve faz sonunda kullanıcıya listele.
7. Sayısal sonuç uydurma. Metrikler sadece `ml/evaluate.py` çıktısından raporlanır.

## 3. Klasör yapısı

```
cinematch-bookmatch/
├── CLAUDE.md
├── README.md
├── tasks.ps1                 # Tek komutla kurulum/eğitim/çalıştırma (Makefile yerine, Windows)
├── requirements.txt          # Sürümler sabitlenmiş (==)
├── .env.example              # TMDB_API_KEY=... (gerçek .env asla commit edilmez)
├── data/
│   ├── raw/                  # Ham CSV'ler — SALT OKUNUR, .gitignore'da
│   ├── external/             # TMDB/OpenLibrary önbelleği (json), .gitignore'da
│   └── processed/
│       ├── movies/           # Temiz veri + model artefaktları (§6.6)
│       └── books/
├── ml/
│   ├── config.py             # SEED, yollar, eşikler, hiperparametreler — tek kaynak
│   ├── preprocess_movies.py
│   ├── preprocess_books.py
│   ├── enrich.py             # TMDB özet/poster, OpenLibrary konu/kapak (offline, önbellekli)
│   ├── train_movies.py
│   ├── train_books.py
│   ├── splits.py             # Train/doğrulama/test ayrımı (§7) — train_* ve evaluate ortak kullanır
│   ├── scoring.py            # Normalizasyon, hibrit skor, fold-in — backend de BUNU import eder
│   └── evaluate.py
├── backend/
│   ├── main.py               # FastAPI, lifespan'de artefakt yükleme
│   ├── schemas.py            # Pydantic modelleri
│   ├── recommender.py        # Yüklü modeller üzerinden öneri (ml.scoring kullanır)
│   ├── search.py             # Normalize + bulanık arama
│   └── database.py           # SQLite
├── frontend/                 # Vite + React + Tailwind
├── tests/
│   ├── test_raw_data.py
│   ├── test_preprocess.py
│   ├── test_artifacts.py     # Üretilmiş artefaktlar (§6.6)
│   ├── test_scoring.py
│   ├── test_evaluate.py
│   └── test_api.py
├── reports/
│   └── metrics.json          # evaluate.py çıktısı
└── docs/
    └── decisions.md
```
> Eski `src/` kodu, arayüz ve `recommender.db` yoktu; `legacy/` klasörü oluşturulmadı (Faz 0).

**Tek kaynak kuralı:** Skorlama mantığı yalnızca `ml/scoring.py` içinde yazılır.
Backend ve `evaluate.py` aynı fonksiyonları çağırır. Değerlendirilen model ile sunulan model aynı kalmalıdır.

## 4. Ortam ve komutlar

- **Python 3.11** (sabit). `scikit-surprise` yeni Python ve NumPy 2 ile derleme sorunu çıkarabilir.
  Kurulamazsa SVD'yi `ml/scoring.py` içinde bias'lı basit bir SGD matris ayrışımı olarak yaz
  ve bunu `docs/decisions.md`'ye not et. Kütüphane yerine kendi SVD'ni yazmak kabul edilebilir.
- Ana bağımlılıklar: `pandas`, `numpy`, `scipy`, `scikit-learn`, `joblib`, `pyarrow`,
  `fastapi`, `uvicorn`, `pydantic>=2`, `rapidfuzz`, `httpx`, `python-dotenv`, `pytest`, `ruff`.
- Ortam: `.venv` (Miniconda ile `python=3.11`). Makinede `make` olmadığı için komutlar `tasks.ps1` ile çalışır.

```powershell
.\tasks.ps1 setup       # .venv + pip install -r requirements.txt
.\tasks.ps1 inspect     # python -m ml.inspect_raw -> reports/raw_data_report.md
.\tasks.ps1 preprocess  # python -m ml.preprocess_movies; python -m ml.preprocess_books
.\tasks.ps1 enrich      # python -m ml.enrich   (internet gerekir, önbelleğe yazar; tekrar çalışınca önbellekten okur)
.\tasks.ps1 train       # python -m ml.train_movies; python -m ml.train_books
.\tasks.ps1 covers      # python -m ml.enrich covers (eğitimden sonra; offline demo kapakları, §10)
.\tasks.ps1 evaluate    # python -m ml.evaluate  -> reports/metrics.json
.\tasks.ps1 api         # uvicorn backend.main:app --reload --port 8000
.\tasks.ps1 web         # cd frontend; npm run dev
.\tasks.ps1 demo        # sunum: derlenmiş arayüz + backend, internet gerekmez
.\tasks.ps1 rehearse    # offline demo provası: ağ kesikken uçtan uca akış (§10)
.\tasks.ps1 test        # pytest -q
.\tasks.ps1 lint        # ruff check + ruff format --check
```
Belgede geçen `make <hedef>` ifadeleri `.\tasks.ps1 <hedef>` anlamına gelir.

## 5. Veri sözleşmesi

### 5.1 Ham dosyalar (`data/raw/`)
> Faz 0'da doğrulandı (`python -m ml.inspect_raw` → `reports/raw_data_report.md`). Okuma parametreleri
> `ml/config.py` içindeki `MOVIELENS_READ_KW` / `BOOKCROSSING_READ_KW`'dan alınır; `tests/test_raw_data.py` sabitler.

**MovieLens** — sürüm: `ml-latest-small`, klasör `data/raw/movielens/`, `sep=','`, `encoding='utf-8'`, bozuk satır 0
- `movies.csv` (9.742 satır): `movieId, title, genres` (türler `|` ile ayrılır)
- `ratings.csv` (100.836 satır): `userId, movieId, rating (0.5–5.0, 0.5 adımlı), timestamp` — 610 kullanıcı, 9.724 film, yoğunluk %1,7
- `tags.csv` (3.683 satır): `userId, movieId, tag, timestamp`
- `links.csv` (9.742 satır): `movieId, imdbId, tmdbId` — 8 filmde `tmdbId` boş

**Book-Crossing** — temizlenmiş varyant (orijinal BX değil), klasör `data/raw/book-crossing/`,
`sep=';'`, `encoding='utf-8'`, bozuk satır 0
- `Books.csv` (271.379 satır): `ISBN, Title, Author, Year, Publisher`. **`Image-URL-*` sütunları yok** → kapaklar
  yalnızca OpenLibrary'den gelir. `Year=0`: 4.619 satır, `Year>2026`: 11 satır. 288 başlıkta `&amp;` var.
  1 tekrarlı ISBN. `Author` 1, `Publisher` 2 satırda boş.
- `Ratings.csv` (1.149.780 satır): `User-ID, ISBN, Rating (0–10)` — 0 (örtük): 716.109 (%62,3),
  1–10 (açık): 433.671. 118.605 etkileşimin ISBN'i `Books.csv`'de yok.
- `Users.csv` (278.859 satır): `User-ID, Age` — **`Location` sütunu yok**. `Age` 110.232 satırda boş.
- ISBN sütunu her zaman `dtype=str` okunmalı (baştaki sıfırlar ve `X`).

### 5.2 Temizleme kuralları
**Film**
- Başlık normalizasyonu: `"Matrix, The (1999)"` → `display_title="The Matrix"`, `year=1999`.
  `search_title` = küçük harf, aksansız, noktalama temizlenmiş hali.
- Türü `(no genres listed)` olan filmler içerik özelliği olarak etiket ve özete dayanır.

**Kitap (kritik)**
- **Puan 0 = örtük etkileşim, gerçek puan değil.** `explicit = rating > 0` ile ayır.
  SVD ve değerlendirme **yalnızca açık puanları (1–10)** kullanır.
  Örtük etkileşimler (0) en fazla popülerlik sayımında kullanılabilir.
- ISBN normalizasyonu: büyük harf, tire ve boşluk yok, 10/13 hane + `X` kontrolü. Geçersizleri at.
- **Baskı birleştirme:** Aynı eser farklı ISBN'lerle tekrar eder.
  `work_id = sha1(normalize(core_title(title)) + "|" + normalize(author))[:12]`.
  `core_title` (Faz 4 kararı (c)): parantez içleri soyulur ("(Paperback)", "(Book 1)"), sondaki
  alt başlık yalnızca genel bir tür etiketiyse soyulur (": A Novel", ": A Memoir", ": Stories").
  "A History", "A Life" gibi ayırt edici alt başlıklar korunur.
  Puanlar `work_id` düzeyinde birleştirilir. `isbns` listesi saklanır.
  Kapak için ilk geçerli ISBN kullanılır.
- HTML entity'lerini çöz (`&amp;` → `&`). `Year` 0 veya 2026'dan büyükse `NaN` yap.

### 5.3 Seyreklik filtresi (kitap)
- `MIN_RATINGS_PER_BOOK (N)` ve `MIN_RATINGS_PER_USER (M)` `ml/config.py`'de tanımlanır.
- **Değerleri tahmin etme, deneyle belirle.** `preprocess_books.py` birkaç (N, M) çifti için
  kalan kitap ve kullanıcı sayısını ve yoğunluğu (%) tablo olarak yazdırır.
  Seçilen değer ve gerekçe `docs/decisions.md`'ye yazılır.
- Filtre yinelemeli uygulanır: kitap filtresi kullanıcı sayılarını değiştirir, sayılar sabitlenene kadar tekrarla.
- Filtre dışında kalan kitaplar **katalogdan silinmez**. İçerik tabanlı öneride ve aramada yer almaya devam eder,
  yalnızca işbirlikçi skorları yoktur (`cf_score = None`).

## 6. ML kuralları

### 6.1 Öğe kimliği
Sistemin her yerinde tek kimlik biçimi kullanılır: **`item_key: str`**
- Film: `"movie:{movieId}"`, örn. `"movie:2571"`
- Kitap: `"book:{work_id}"`, örn. `"book:3f9a1c0b7d2e"`

Modeller içeride tamsayı indeks kullanır. Eşleme `item_index.parquet` dosyasında tutulur.

### 6.2 İçerik tabanlı
- **Film metni:** türler + en sık 20 etiket + TMDB özeti (varsa).
- **Kitap metni:** başlık + yazar (×2 ağırlık) + yayınevi + OpenLibrary konuları ve açıklaması (varsa).
- `TfidfVectorizer(min_df=2, max_features=50_000, sublinear_tf=True)` + L2 normalizasyon.
- **YASAK: Tam N×N kosinüs matrisi üretme veya kaydetme.** (20k öğe × 20k öğe float32 ≈ 1,6 GB.)
  - Kullanıcı profili → seyrek TF-IDF matrisiyle istek anında çarpılır (`X @ profile`).
  - "Benzer öğeler" için her öğenin en iyi `TOP_K_NEIGHBORS = 50` komşusu offline hesaplanıp `neighbors.npz` olarak saklanır.
- **Kullanıcı profili:** Kullanıcının beğendiği öğelerin TF-IDF vektörlerinin puan ağırlıklı ortalaması, ardından L2 normalizasyon.
  Ağırlık = puan − kullanıcı ortalaması. Negatif ağırlıklar 0'a kırpılır.
  Tüm ağırlıklar 0 çıkarsa (ör. bütün seçimler varsayılan "beğendim" puanındaysa) yalnızca "beğendim"
  eşiğindeki ve üstündeki öğeler (film ≥ 4.0, kitap ≥ 7; §7'deki ilgili öğe eşiği) eşit ağırlık alır.
  Hiçbiri eşiği geçmiyorsa profil boştur ve `cb_score = 0` olur. Sevilmeyen öğelerden profil kurulmaz.

### 6.3 İşbirlikçi (SVD)
- Bias'lı SVD: `r̂_ui = μ + b_u + b_i + p_u·q_i`.
- Hiperparametreler (`n_factors`, `lr`, `reg`, `n_epochs`) `config.py`'de tutulur.
  Doğrulama setinde küçük bir ızgara araması yapılır, seçim `decisions.md`'ye yazılır.
- Kaydedilecekler: `μ`, `b_i`, `Q` (öğe faktörleri), `user_index`, `P` ve `b_u` (değerlendirme için).

### 6.4 Cold-start: fold-in
Yeni kullanıcı (SVD eğitiminde olmayan) 3–5 öğe seçer veya puanlar:
1. Seçim puan içermiyorsa "beğendim" varsayılan puanı kullanılır: film 4.5, kitap 9.
2. Kullanıcı vektörü, öğe faktörleri sabit tutularak ridge regresyonla bulunur:
   `p_u = (Q_Sᵀ Q_S + λI)⁻¹ Q_Sᵀ (r_S − μ − b_S)`. Burada `S` = kullanıcının puanladığı ve SVD'de olan öğeler.
3. `S` içinde SVD'de olan öğe sayısı < 2 ise `cf_score` yerine **ağırlıklı popülerlik** kullanılır
   (IMDB formülü: `v/(v+m)·R + m/(v+m)·C`). Yanıtta `cf_source="popularity"` olarak işaretlenir.
   Bu skor puan ölçeğindedir; §6.5'teki `cf_score` normalizasyonuyla [0,1]'e çekilir.
4. Fold-in `ml/scoring.py` içindedir. Model yeniden eğitilmez.

### 6.5 Skor normalizasyonu ve hibrit (KRİTİK)
İki skor **toplanmadan önce [0,1] aralığına getirilir**:
- `cb_score` = kosinüs benzerliği. TF-IDF negatif olmadığı için zaten [0,1] aralığında.
- `cf_score` = `(r̂ − r_min) / (r_max − r_min)`. Film: 0.5–5.0, kitap: 1–10. Aralık dışına çıkan değerler kırpılır.
- `hybrid = α·cf_score + (1−α)·cb_score`
- **α sabit yazılmaz.**
  - `ALPHA` doğrulama setinde 0.0–1.0 arası 0.1 adımlarla Precision@10'a göre seçilir.
  - Kullanıcının puan sayısı `n < COLD_START_THRESHOLD (=5)` ise `α_eff = α · n/5`. Az veri varsa içeriğe daha çok güvenilir.
  - SVD'de olmayan öğelerde (ör. seyreklik filtresi dışındaki kitaplar) `cf_score` yerine normalize
    ağırlıklı popülerlik kullanılır ve `cf_source="popularity"` olur. Böylece tüm adaylar aynı formülle sıralanır.
  - Popülerlik de hesaplanamıyorsa (`cf_score is None`) `α_eff = 0`.
- **Açıklanabilirlik:** Her öneri için `content_share = (1−α_eff)·cb / hybrid` ve
  `collab_share = α_eff·cf / hybrid` hesaplanır. Toplamları 1'dir. `hybrid = 0` ise ikisi de 0'dır.
- Kullanıcının zaten etkileştiği öğeler sonuçtan çıkarılır.

### 6.6 Artefaktlar (`data/processed/{movies|books}/`)
| Dosya | İçerik |
|---|---|
| `items.parquet` | `item_key, display_title, year, genres/author, cover_url, popularity, ...` |
| `item_index.parquet` | `item_key ↔ int index` |
| `tfidf_vectorizer.joblib` | Eğitilmiş vektörleyici |
| `tfidf_matrix.npz` | Seyrek öğe × özellik matrisi |
| `neighbors.npz` | `indices[n, K]`, `scores[n, K]` |
| `svd.npz` | `mu, b_i, Q, (P, b_u)` |
| `meta.json` | Eğitim tarihi, parametreler, veri boyutları, ham veri dosyalarının sha1'i, α |

Backend **sadece bu dosyaları** okur. Ham CSV'ye asla dokunmaz.

## 7. Değerlendirme protokolü (`ml/evaluate.py`)

- **İlgili öğe:** Film `rating ≥ 4.0`, kitap `rating ≥ 7` (yalnızca açık puanlar).
- **Ayrım:**
  - Film: kullanıcı bazlı **zamansal** ayrım. Her kullanıcının son %20 puanı test setine gider.
  - Kitap: zaman damgası olmadığı için kullanıcı bazlı **rastgele** %20 ayrılır (`SEED`).
  - Train içinden ayrıca %10 doğrulama seti ayrılır. α ve hiperparametre seçimi yalnızca burada yapılır.
- **Etiket sızıntısı yasak:** Film içerik modeli değerlendirmede yalnızca train kesim zamanından önce
  yazılmış etiketlerle yeniden kurulur (TF-IDF, komşular). Sunulan modeldeki tüm etiketli `items.tags` kullanılmaz.
- **TF-IDF durak kelimeleri:** `stop_words=None` ve `"english"` doğrulama setinde α ile birlikte denenir;
  kazanan `TFIDF_PARAMS`'a yazılır.
- Testte en az 1 ilgili öğesi olmayan kullanıcılar Precision/Recall ortalamasından çıkarılır. Sayıları raporlanır.
- **Aday kümesi:** Train'de görülen öğeler hariç tüm katalog.
  Kitapta katalog ve OpenLibrary metni yalnızca o aşamanın eğitim puanlarıyla belirlenir (Faz 4 denetimi);
  katalog dışında kalan ilgili test eserleri recall/NDCG paydasında kalır.
- **Karşılaştırılacak modeller (zorunlu):** `popularity`, `content_only`, `svd_only`, `hybrid`.
- **Senaryolar:**
  1. `warm`: Normal kullanıcılar.
  2. `cold_start`: Test kullanıcılarının train geçmişinden yalnızca rastgele 3 ve 5 öğe görülür, fold-in uygulanır.
- **Metrikler:** `Precision@5/10`, `Recall@5/10`, `NDCG@10`, `catalog_coverage@10`, SVD için `RMSE` ve `MAE`.
- **Çıktı:** `reports/metrics.json`. Şema:
  ```json
  {"generated_at": "...", "seed": 42, "domain": {"movies": {"split": {...},
    "alpha": 0.6, "warm": {"hybrid": {"precision@10": 0.0, ...}, "popularity": {...}},
    "cold_start_3": {...}, "cold_start_5": {...}, "rmse": 0.0}}, "books": {...}}
  ```
  Ayrıca konsola tez/sunum için okunabilir bir tablo basılır.

## 8. Backend API sözleşmesi

- Artefaktlar FastAPI `lifespan` içinde **bir kez** yüklenir. İstek başına disk veya CSV okuması yapılmaz.
- CORS: `http://localhost:5173` izinli.
- Hedef gecikme: geliştirme makinesinde `/recommend/*` için p95 < 200 ms. `tests/test_api.py` içinde ölçülür.

| Metot | Yol | Açıklama |
|---|---|---|
| GET | `/health` | Yüklü model sürümleri (`meta.json`'dan) |
| GET | `/search?q=&type=movie\|book&limit=10` | Normalize edilmiş + `rapidfuzz` bulanık arama |
| POST | `/recommend/movies` | Hibrit öneri |
| POST | `/recommend/books` | Hibrit öneri |
| GET | `/items/{item_key}/similar?k=10` | `neighbors.npz`'den benzer öğeler |
| POST | `/interact` | Puan veya beğeni kaydı |
| DELETE | `/interact?user_id=&item_key=` | Seçimi geri alma: öğenin tüm kayıtları (select/rating/like) silinir, idempotent |
| GET | `/history/{user_id}` | Kullanıcı geçmişi |
| GET | `/metrics` | `reports/metrics.json` içeriği (jüri modu) |

**Öneri isteği / yanıtı (`schemas.py`):**
```python
class RecommendRequest(BaseModel):
    user_id: UUID
    seed_items: list[SeedItem] = []   # SeedItem(item_key: str, rating: float | None)
    k: int = Field(10, ge=1, le=50)

class ScoreBreakdown(BaseModel):
    hybrid: float          # 0–1
    cb_score: float        # 0–1
    cf_score: float | None
    cf_source: Literal["svd", "fold_in", "popularity", "none"]
    alpha_effective: float
    content_share: float   # 0–1, collab_share ile toplamı 1
    collab_share: float

class Recommendation(BaseModel):
    item_key: str
    title: str
    year: int | None
    subtitle: str          # film: türler, kitap: yazar
    cover_url: str | None
    isbn: str | None = None  # kitap: kapak yedek zinciri için (§10), filmde None
    score: ScoreBreakdown

class RecommendResponse(BaseModel):
    items: list[Recommendation]
    model_version: str
    strategy: Literal["warm", "cold_start"]
```
`seed_items` boşsa sunucu, `user_id`'nin veritabanındaki etkileşimlerini kullanır.
`seed_items` doluysa skorlama yalnızca onlarla yapılır, ama veritabanında etkileşilmiş öğeler yine de sonuçtan çıkarılır.
- **Geçmişi olmayan kullanıcı** (`seed_items` boş ve DB'de etkileşim yok): hibrit her yerde 0 çıkacağı için
  yanıt ağırlıklı popülerlik sırasıdır. Her öğede `cf_source="popularity"`, `alpha_effective=0`,
  `strategy="cold_start"`. Skorlar yine `ml/scoring.py` fonksiyonlarıyla üretilir.
- **Aynı öğe için birden çok kayıt:** `kind='rating'` varsa o puan kullanılır; yalnızca `select`/`like` varsa
  "beğendim" varsayılan puanı (film 4.5, kitap 9). Backend her öğeyi `score_user`'a tek kez verir;
  `scoring.dedupe`'daki ortalama yalnızca güvenlik ağıdır.

## 9. Veritabanı (`recommender.db`, SQLite)

```sql
CREATE TABLE IF NOT EXISTS users (
  user_id TEXT PRIMARY KEY,              -- frontend'in ürettiği UUID
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS interactions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL REFERENCES users(user_id),
  item_key TEXT NOT NULL,                -- "movie:..." | "book:..."
  kind TEXT NOT NULL CHECK (kind IN ('select','rating','like')),
  rating REAL,                           -- kind='rating' ise dolu
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  UNIQUE (user_id, item_key, kind)       -- tekrar puanlamada güncelle (UPSERT)
);
CREATE TABLE IF NOT EXISTS searches (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT, query TEXT NOT NULL, item_type TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
```
- Eski `recommender.db` yoktu (Faz 0); veritabanı bu şemayla sıfırdan oluşturulur, taşıma betiği gerekmez.
- Kimlik doğrulama yoktur. Kullanıcı = tarayıcı `localStorage`'ında saklanan UUID.
- Canlı etkileşimler modeli anında yeniden eğitmez. Fold-in ile hemen etkili olurlar. Toplu yeniden eğitim manuel olarak (`make train`) yapılır.

## 10. Frontend kuralları

- Vite + React + Tailwind. API adresi `import.meta.env.VITE_API_URL` değişkeninden okunur.
- **Tema:** Koyu tema (Netflix/Goodreads karışımı). Üstte **Film | Kitap** sekmeleri ve sağ üstte **Geçmişim / Beğendiklerim** paneli bulunur.
- **Kart:** Kapak, başlık, yıl, tür veya yazar etiketleri, hibrit eşleşme yüzdesi (`hybrid × 100`) ve
  **İçerik / İşbirlikçi** oranlarını gösteren iki renkli ince bir çubuk.
- **Akış:** Canlı arama (300 ms debounce) → seçim → 3. seçimden itibaren öneriler otomatik yenilenir → her seçim `/interact` ile kaydedilir.
- **Kapak yedek zinciri:** `cover_url` → OpenLibrary (`covers.openlibrary.org/b/isbn/{isbn}-M.jpg`) → yerel yer tutucu görsel.
  Kullanılan Book-Crossing varyantında kapak bağlantısı yok; boş görsel asla gösterilmez.
- **Jüri modu:** Ayrı bir sekme. `/metrics` verisinden karşılaştırma tablosu ve grafik, hibrit formülün kısa açıklaması ve cold-start akışının anlatımı yer alır.
- **Offline demo:** Sunumda internet olmayabilir. `make covers` ile kapaklar `data/external/covers/` altına indirilir ve backend bunları `/covers` altında statik dosya olarak sunar; kapağı yerelde olan öğenin `cover_url`'ü `/covers/...` olur.
  Filmde tüm posterler, kitapta yalnızca küçük bir demo kümesi indirilir (OpenLibrary kapak API'si toplu indirmeye kapalıdır, bkz. decisions.md Faz 5). Diğer kitaplar yer tutucuya düşer.
- **Kaynak bildirimi:** TMDB'nin zorunlu tuttuğu cümle sayfanın altında kalır.

## 11. Fazlar ve durum

Sıra dikeydir: önce film uçtan uca çalışır hale gelir, sonra kitap aynı yoldan eklenir.

| Faz | Görev | Bitti sayılma kriteri | Durum |
|---|---|---|---|
| 0 | `git init` ve ilk commit. Klasör yapısı, `requirements.txt`, `tasks.ps1`, `.env.example`. Ham CSV sütunlarını doğrulayıp §5.1'i güncelle, ham veri sözleşmesi testleri | `.\tasks.ps1 setup` ve `pytest -q` başarılı. Sütun raporu (`reports/raw_data_report.md`) yazıldı | ☑ |
| 1a | Film: `preprocess_movies`, `enrich` (TMDB), `train_movies`, `ml/scoring.py` | Artefaktlar §6.6'daki gibi oluştu. `test_scoring.py` normalizasyonu, share toplamının 1 olmasını ve fold-in'i test ediyor | ☑ |
| 1b | Film değerlendirmesi: 4 model × 2 senaryo, α seçimi | `reports/metrics.json` oluştu. Hibrit sonuç karşılaştırma modelleriyle aynı tabloda | ☑ |
| 2 | Backend (yalnızca film uç noktaları), SQLite şeması, arama | Swagger'da tüm film uç noktaları 200 dönüyor. p95 < 200 ms testi geçti | ☑ |
| 3 | Frontend (film sekmesi + geçmiş paneli) | 3 seçimde öneriler güncelleniyor ve DB'ye yazılıyor | ☑ |
| 4 | Kitap: `preprocess_books` (0 ayrımı, ISBN/work birleştirme, N/M deneyi), `enrich` (OpenLibrary), eğitim, değerlendirme, uç noktalar, arayüz sekmesi | Kitap için 1a–3 kriterlerinin tamamı | ☑ |
| 5 | Jüri modu, offline demo provası, README | İnternet kapalıyken uçtan uca demo çalışıyor | ☑ |

## 12. Yasaklar

- `data/raw/` altındaki dosyaları değiştirmek veya silmek.
- Tam N×N benzerlik matrisi üretmek veya kaydetmek.
- Kitap SVD'sine veya değerlendirmesine 0 puanlarını katmak.
- Normalize edilmemiş skorları toplamak.
- Backend'de ham CSV okumak ya da istek sırasında model eğitmek veya dış API çağırmak.
- Test setinde α veya hiperparametre ayarlamak.
- `.env`, `data/raw`, `data/external`, `*.db` dosyalarını commit etmek.
- Skorlama mantığını `ml/scoring.py` dışında ikinci kez yazmak.
