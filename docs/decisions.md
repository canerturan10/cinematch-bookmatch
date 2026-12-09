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
