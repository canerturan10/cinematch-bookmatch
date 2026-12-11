# Kararlar

Her fazda alınan kararlar ve gerekçeleri. Sayısal sonuçlar yalnızca `ml/evaluate.py` çıktısından alınır.

## Faz 0 — Kurulum ve ham veri (2026-12-10)

- **Git:** Depo proje klasöründe açıldı (`main`). Kullanıcı ana dizininde (`C:\Users\Caner`) önceden var olan
  boş bir git deposu bulundu; ona dokunulmadı, proje ayrı depodur.
- **Eski kod:** `src/`, arayüz ve `recommender.db` yok. Bu yüzden `legacy/` klasörü, eski
  `/get-recommendations` uç noktası ve eski arama kayıtlarını taşıma betiği kapsamdan çıkarıldı.
  "Mevcut davranış" testleri yerine ham veri sözleşmesi testleri yazıldı (`tests/test_raw_data.py`).
- **Ortam:** Makinede Python 3.11 yoktu (3.13 / 3.14 vardı). `.venv`, Miniconda ile `python=3.11` olarak
  oluşturuldu. `make` olmadığı için Makefile yerine `tasks.ps1` kullanılır (aynı hedefler).
- **Veri sürümü:** MovieLens `ml-latest-small`. Book-Crossing'in temizlenmiş bir varyantı kullanılıyor
  (UTF-8, `;` ayırıcı, `Image-URL-*` ve `Location` sütunları yok). Kapaklar bu yüzden tamamen
  OpenLibrary (ISBN) üzerinden gelecek.
- **CLAUDE.md belirsizliklerinin çözümü** (kullanıcı onayıyla):
  1. §6.2 — Tüm profil ağırlıkları 0 çıkarsa (ör. tüm seçimler varsayılan "beğendim" puanında)
     eşit ağırlık kullanılır.
  2. §6.4 — Ağırlıklı popülerlik skoru da `(r − r_min)/(r_max − r_min)` ile [0,1]'e normalize edilir.
  3. §6.5 — `cf_score` olmayan (SVD dışı) öğelerde CF yerine normalize popülerlik kullanılır,
     `cf_source="popularity"`. Böylece tüm adaylar aynı formülle sıralanır.
- **SVD kütüphanesi:** `scikit-surprise==1.1.4` Python 3.11'de wheel bulamadı ve derleme
  "Microsoft Visual C++ 14.0 or greater is required" hatasıyla başarısız oldu. CLAUDE.md §4'teki yedek
  plan uygulanır: bias'lı SVD, Faz 1a'da `ml/scoring.py` içinde NumPy ile SGD matris ayrışımı olarak yazılacak.
  `scikit-surprise` requirements.txt'ye eklenmedi.
- **ruff** bağımlılıklara eklendi (format hook'u kullanıyor). Ayarlar `pyproject.toml`'da
  (satır uzunluğu 100). `.claude/` kullanıcının hook dosyalarını içerdiği için lint dışında tutuldu.
- **tasks.ps1** UTF-8 BOM ile kaydedildi: Windows PowerShell 5.1, BOM'suz UTF-8 betikteki Türkçe
  karakterleri bozuyordu.
- **Ham veri bulguları** (`reports/raw_data_report.md`): tüm dosyalarda bozuk satır 0. Kitap
  etkileşimlerinin %62,3'ü örtük (0), 433.671 açık puan. Açık puanlar yukarıya yığılı (7–10 ≈ %75).
  Faz 4'e devredilen açık konu: 118.605 puan satırının ISBN'i `Books.csv`'de yok. Başlık/yazar
  olmadan `work_id` üretilemeyeceği için bu satırların nasıl ele alınacağına Faz 4'te karar verilecek.
- **Eşik / hiperparametre:** Bu fazda seçilmedi. `ALPHA`, `SVD_PARAMS`, `FOLD_IN_LAMBDA`,
  `MIN_RATINGS_PER_BOOK/USER` `ml/config.py`'de `None` olarak duruyor; ilgili fazlarda deneyle belirlenecek.

## Faz 1a — Film verisi ve modeller (2026-12-11)

- **SVD:** Kendi uygulamamız, `ml/scoring.py::svd_fit` (kullanıcı onayı). Mini-batch SGD (256), gradyanlar
  batch içinde toplanır. Örnek örnek Python döngüsüne göre çok daha hızlıdır; Faz 4'teki 433 bin kitap
  puanı için de gereklidir.
- **SVD hiperparametreleri:** `n_factors=100, lr=0.02, reg=0.1, n_epochs=30`. Yalnızca doğrulama setinde
  seçildi (train 72.115 / doğrulama 8.304 puan; test 20.417 puan kapalı). Doğrulama RMSE 0,8704;
  yalnızca μ ile taban çizgi 1,0411. `python -m ml.train_movies --tune` ile yeniden üretilir.
  - Izgaranın en iyisi `n_factors=150, lr=0.01, n_epochs=50` (0,8687). Fark 0,0016 olduğu için
    daha yalın olan 100 faktör tercih edildi.
- **Fold-in λ = 2,0.** Doğrulama kullanıcılarının rastgele 3 ve 5 puanıyla seçildi: RMSE 0,9653.
  Kişiselleştirme kapalıyken (λ→∞) 0,9697. Yani fold-in'in puan tahminine katkısı **küçüktür**.
  Ölçüm iyimser olabilir: bu kullanıcıların puanları öğe faktörlerinin eğitiminde de vardı.
  Sıralamadaki asıl etki Faz 1b'de cold-start senaryosunda ölçülecek.
- **Doğrulama ayrımı (VARSAYIM):** §7 filmde doğrulamanın biçimini söylemiyor; kullanıcı bazlı zamansal
  ayrıldı (train'in son %10'u). Ayrım `ml/splits.py`'de; Faz 1b aynı fonksiyonu kullanacak.
- **Popülerlik m (VARSAYIM):** IMDB formülündeki `m`, öğe başına puan sayısının 0,90 çeyrekliği.
- **Sunulan model** tüm puanlarla eğitilir. Değerlendirme (Faz 1b) SVD'yi ve popülerliği yalnızca train
  ile yeniden hesaplamalıdır; `items.parquet`'teki `popularity` sütunu orada **kullanılamaz** (sızıntı).
- **TMDB:** İngilizce (`en-US`) özetler, etiket ve türlerle aynı dilde olsun diye. Silinmiş `tmdbId`
  için `imdbId` ile arama yapılır. Anahtar hata mesajlarına yazılmaz.
  Kapsam: 9.742 filmin 9.722'sinde özet, 9.720'sinde poster var.
- **Faz 1b için gözlem:** `cb_score` ve `cf_score` ikisi de [0,1]'de ama dağılımları çok farklı
  (örnek bir cold-start kullanıcısında ortalama cb 0,04, cf 0,65). Küçük α değerlerinde bile CF payı
  yüksek çıkıyor; arayüzdeki eşleşme yüzdesi de düşük görünebilir. Formül (§6.5) değiştirilmedi.
