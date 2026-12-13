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
- **SVD hiperparametreleri:** `n_factors=150, lr=0.01, reg=0.1, n_epochs=50` — doğrulama ızgarasının
  en iyisi (36 ayar × 5'er epoch adımı). Train 72.115 / doğrulama 8.304 puan; test 20.417 puan kapalı.
  Doğrulama RMSE 0,8687; yalnızca μ ile taban çizgi 1,0411. Tümü `python -m ml.train_movies --tune` ile
  yeniden üretilir.
  - Tohum duyarlılığı (SEED 42 / 1 / 2): 150 faktör 0,8687 / 0,8716 / 0,8702; 100 faktör
    (`lr=0.02, n_epochs=30`) 0,8704 / 0,8759 / 0,8745. Fark her tohumda aynı yönde olduğu için
    ilk taslaktaki "daha yalın model" tercihi geri alındı (ml-denetci bulgusu).
  - 150, ızgaranın üst sınırı. Daha büyük faktör sayısı denenmedi; kazanç azalıyor (100→150: ≈0,002–0,004).
- **Fold-in λ:** seçilen SVD modelinin faktörleri üzerinde, doğrulama kullanıcılarının rastgele 3 ve 5
  train puanıyla seçilir. **λ = 2,0** → RMSE 0,9656; kişiselleştirme kapalıyken (λ→∞) 0,9697. Fark küçüktür;
  ölçüm iyimser olabilir, çünkü bu kullanıcıların puanları öğe faktörlerinin eğitiminde de vardı.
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
- **Tekrarlı öğeler (VARSAYIM):** `score_user` aynı öğeyi bir kez sayar (`scoring.dedupe`), birden çok
  puan varsa ortalamasını alır. Aksi halde `['movie:2571']×3` fold-in eşiğini ve α·n/5 kuralını aşıyordu.
- **Etiket metni:** Etiketlerdeki tire de kaldırılır ("sci-fi" → "scifi"), türdeki "Sci-Fi" ile aynı token olsun.

### ml-denetci kapanış denetimi — Faz 1b'ye devredilenler
- **Etiket sızıntısı (KRİTİK):** `items.tags` tüm `tags.csv`'den, zaman filtresi olmadan üretiliyor.
  3.683 etiket satırının 815'i bir test (kullanıcı, film) çiftine ait. Sunulan model için sorun değil,
  ama `evaluate.py` TF-IDF'i **yalnızca train kesim zamanından önceki etiketlerle** yeniden kurmalı;
  aksi halde `content_only` ve `hybrid` metrikleri şişer. **Kullanıcı onayladı (2026-12-11)**, §7'ye kural eklendi.
- **RMSE:** `evaluate.py`, `train_movies.rmse`'yi (kırpılmış) kullanmalı; ikinci kez yazılmamalı.
- **Geçmişi olmayan kullanıcı (n=0):** hybrid her yerde 0, `top_k` katalog sırasını döndürür. Backend
  (Faz 2) bu durumda popülerlik listesi göstermeli.
- **TF-IDF durak kelimeleri:** "the/and/of" ağırlığın %12,9'unu taşıyor. §6.2 `stop_words` belirtmiyor;
  **Kullanıcı onayladı:** Faz 1b'de `None` ve `"english"` doğrulama setinde α ile birlikte denenecek (§7).
- **Düşük puanlı profil:** Kullanıcı tüm seçimlerine aynı düşük puanı verirse §6.2'deki eşit ağırlık
  kuralı profili sevilmeyen filmlerden kurar. **Kullanıcı onayladı, uygulandı:** eşit ağırlık yalnızca
  "beğendim" eşiğini (film 4.0, kitap 7 = ilgili öğe eşiği) geçen öğelere verilir; yoksa `cb_score = 0`
  (`scoring.user_profile(..., like_min=)`, §6.2). Artefaktlar etkilenmez, kural istek anında uygulanır.

## Faz 1b — Film değerlendirmesi (2026-12-12)

Tüm sayılar `python -m ml.evaluate` → `reports/metrics.json` çıktısıdır.

- **Protokol:** Kullanıcı bazlı zamansal ayrım (`ml/splits.py`). Doğrulama adımında modeller yalnızca
  train ile kurulur; test adımında train+doğrulama ile. Test 593 kullanıcıyla ölçüldü; testte ilgili
  öğesi (≥ 4.0) olmayan 17 kullanıcı ortalamalardan çıkarıldı. Doğrulamada 555 kullanıcı ölçüldü,
  doğrulamada ilgili öğesi olmayan 55 kullanıcı çıkarıldı.
- **Etiket sızıntısı önlemi:** TF-IDF her adımda yeniden kurulur. Kullanıcının son train puanından
  sonra yazılan ve tutulan (kullanıcı, film) çiftlerine ait etiketler atılır (`evaluate.filter_tags`).
- **Cold-start:** Zamansal ayrımda her kullanıcı test kullanıcısı olduğu için kullanıcılar 5 gruba
  bölündü. Her grubun tüm puanları SVD ve popülerlik eğitiminden çıkarıldı; train geçmişinden rastgele
  3/5 öğe (gerçek puanlarıyla) fold-in'e verildi. Aday kümesi warm ile aynı (tüm train geçmişi hariç).
  - VARSAYIM yok ama sınırlama: grup kullanıcılarının train dönemi etiketleri içerik metninde kalır.
- **α = 0,4, stop_words = None.** Doğrulamada 2 × 11 ızgara, hybrid P@10: en iyi 0,0079 (None, 0,4).
  `"english"` en iyi 0,0072 (α 0,3/0,4). Fark 555 kullanıcıda ~4 isabet; anlamlı değil, eşitlikte
  ızgaradaki ilk (None) kalırdı. Durak kelimesi kaldırmak bu metrikte kazanç sağlamadı.
  α için keskin bir tepe yok: 0,3–0,5 arası düz (0,4 ile 0,5 arasındaki fark ~2 isabet). Tezde
  "α ≈ 0,3–0,5 bandı, 0,4 seçildi" diye raporlanmalı.
- **Sonuç tablosu (test P@10; warm / cold_start_3 / cold_start_5):**
  popularity 0,0570 / 0,0524 / 0,0524; content_only 0,0069 / 0,0056 / 0,0067;
  svd_only 0,0076 / 0,0034 / 0,0049; hybrid 0,0169 / 0,0089 / 0,0089.
  Warm NDCG@10: popularity 0,0694, content_only 0,0099, svd_only 0,0083, hybrid 0,0214.
  SVD test RMSE 0,8859, MAE 0,6786.
  - Sıra senaryoya göre değişir: warm'da svd_only, content_only'yi az farkla geçer; cold-start'ta
    content_only, svd_only'yi geçer (3 öğeyle fold-in zayıf). Popülerlik cold-start 3 ve 5'te özdeştir,
    çünkü seçilen öğelerden bağımsızdır.
  - `svd_only` tam saf değildir: SVD eğitiminde puanı olmayan öğelerde normalize popülerliğe düşer
    (§6.5). ml-denetci ölçümüne göre warm top-10'un %0,6'sı bu kaynaktan gelir. Tezde
    "svd_only = SVD + puansız öğelerde popülerlik yedeği" diye belirtilmeli.
- **Bulgu (kullanıcıya iletildi):** Popülerlik, sıralama metriklerinde diğer üç modeli açık ara geçiyor.
  Hibrit her senaryoda iki bileşeninden de iyi, ama oran senaryoya göre değişir (P@10): warm'da
  içeriğin 2,44, SVD'nin 2,22 katı; cold_start_3'te 1,61 ve 2,65; cold_start_5'te 1,33 ve 1,83 katı.
  Warm'da popülerliğin ~%30'unda kalır.
  Puan tahmini için eğitilmiş SVD'nin tüm katalog sıralamasında az puanlı öğeleri öne çıkardığı
  bilinen bir durumdur; katalog kapsamı ise popülerlikte %0,6, hibritte %6,7.
- **Karar (kullanıcı, 2026-12-12): A — bulgu olarak kabul.** §6.5 formülü değiştirilmedi; popülerlik
  hibrite eklenmedi. Tezde tartışılacak: hibrit her senaryoda bileşenlerinden iyi (warm'da ≈2,2–2,4
  kat, cold-start'ta içeriğe göre fark küçülür), popülerlik sıralamada güçlü ama katalog kapsamı çok
  düşük (warm'da %0,6'ya karşı %6,7).

### ml-denetci kapanış denetimi (Faz 1b)
- Değerlendirme kodunda sonuçları bozan kusur bulunmadı. evaluate iki kez çalıştırıldı; `generated_at`
  dışında çıktı birebir aynı. Faz 1a'daki 815 test çifti etiketinden filtre sonrası 0 kalıyor.
- **Popülerliğin önde olması hata değil:** Test ilgili öğelerinin ortalama sırası SVD ve popülerlikte
  aynı düzeyde. Fark ilk 10'da açılıyor: SVD'nin top-10 öğelerinin train'de medyan ~7 puanı var,
  popülerliğin ~170. Puan tahmini için eğitilmiş SVD'nin bilinen az puanlı öğe yanlılığı.
- Düzeltilenler: decisions.md'deki "cold-start'ta sıra aynı" ve "≈2,2 kat" ifadeleri yanlıştı ya da
  eksikti; yukarıda düzeltildi. Doğrulamada hariç tutulan kullanıcı sayısı metrics.json'a eklendi.
  Doğrulama kısayolu `evaluate.rescore` olarak ayrıldı ve `score_user` ile eşdeğerliği test ediliyor.
  Cold-start fold dışlaması, doğrulamanın test/doğrulama verisini görmemesi, warm aday dışlaması ve
  model saflığı için testler eklendi; her biri kasıtlı bir bozmayı yakalıyor.

## Faz 2 öncesi kararlar (kullanıcı onayı, 2026-12-12)

- **Geçmişi olmayan kullanıcı:** n=0'da α_eff=0 ve içerik profili boş olduğundan hibrit her yerde 0
  çıkıyor ve `top_k` katalog sırasını döndürüyordu (ml-denetci, Faz 1a). Backend bu durumda ağırlıklı
  popülerlik sırası döner, `cf_source="popularity"` (CLAUDE.md §8).
- **Aynı öğeye çok kayıt:** Açık puan (`rating`) önceliklidir; yalnızca seçim/beğeni varsa varsayılan
  "beğendim" puanı kullanılır. Bu sayede `scoring.dedupe`'daki ortalama varsayımı backend'de devreye girmez.

## Faz 2 — Film backend'i (2026-12-12)

- **Yapı:** `backend/main.py` bir `create_app(movies_dir, db_path, metrics_path)` fabrikası; testler geçici
  veritabanı kullanır. Artefaktlar ve `metrics.json` lifespan'de bir kez yüklenir. `test_api.py`, istek
  sırasında `read_parquet/read_csv/np.load/load_npz` çağrılırsa testi düşürür.
- **α ve λ kaynağı:** Backend α'yı ve fold-in λ'yı `meta.json`'dan okur (config'den değil). Böylece
  sunulan model, eğitilen artefaktla birebir aynı ayarları kullanır.
- **Strateji:** Web kullanıcıları SVD eğitiminde olmadığından her zaman fold-in uygulanır.
  `strategy="warm"` en az 5 farklı öğede, aksi halde `"cold_start"`.
- **Gecikme sorunu ve çözümü:** İlk ölçümde `/recommend/movies` p95 = 244 ms çıktı. Profil: fold-in'deki
  150×150 `np.linalg.solve` çağrısı OpenBLAS'ın 28 iş parçacığı açması yüzünden istek başına ~186 ms
  sürüyordu. Lifespan'de `threadpoolctl.threadpool_limits(1, "blas")` ile p95 = 12,2 ms
  (HTTP üzerinden, 200 istek, 0–7 tohum). Sıralama 300 vakanın hepsinde aynı; skorlarda en büyük fark 2,2e-16 (kayan nokta). `threadpoolctl` requirements'a
  sabitlendi (önceden sklearn bağımlılığı olarak kuruluydu).
  - `ml/evaluate.py` aynı düzeltmeyi Faz 4 başında aldı (aşağıya bakın).
- **Arama:** `make_search_title` ile normalize edilen sorgu, `rapidfuzz.WRatio` ile "başlık + yıl"
  metninde aranır (eşik 60). Sıra: tam eşleşme > başlık öneki > skor > puan sayısı. Her arama
  `searches` tablosuna yazılır (boş sorgu hariç).
- **Doğrulama:** Bilinmeyen/başka alana ait `item_key` → 404; film puanı 0,5–5,0 dışında → 422;
  `kind='rating'` ise `rating` zorunlu, değilse yasak → 422. Kitap uçları Faz 4'e kadar 501 döner.
- **Tohum sınırı:** `seed_items` en fazla 200 öğe (`MAX_SEED_ITEMS`); 9.000 tohum ~1 sn sürüyordu.
- **Çelişen puanlar:** İstekte aynı öğeye birden çok açık puan gelirse sonuncusu (en yenisi) geçerli;
  DB'de en yeni kayıt geçerli. Her ikisi de `collapse` içinde aynı kuralla işlenir.

### ml-denetci bulguları (Faz 2) ve sonuçları
- Sunulan = değerlendirilen model: 300 rastgele tohum kümesinde `recommend` ile `evaluate.user_scores`
  arasında top-50 farkı 0, skor farkı 0. Artık `test_served_scores_equal_evaluate_scores` ile korunuyor.
- **Düzeltildi — testler zayıftı:** Açık puanı yok sayma, kitap like_min'i, λ×50, çelişende ilk puanın
  kazanması ve istekte `meta.json` okuma mutasyonları testlerden geçiyordu. Yeni testlerle 6 mutasyonun
  6'sı da yakalanıyor (ilk/son puan, mutlak açık puan, evaluate eşitliği, `open/read_text/joblib.load`
  izleme, config uyumu).
- **Düzeltildi — iki yapılandırma kaynağı:** `MovieRecommender`, `meta.json` ile `ml/config.py`
  (α, λ, SVD, TF-IDF, popülerlik m) ayrışırsa açılışta hata verir.
- **Düzeltildi:** Boş geçmiş yolu `scoring.popularity_only` içine taşındı (tek kaynak);
  DB alan filtresi `LIKE` yerine `substr` (büyük/küçük harf ve joker güvenli).
- **Karar (a), kullanıcı onayı 2026-12-13:** `seed_items` verildiğinde skorlama yalnızca onlarla
  yapılır, ama DB'de etkileşilmiş filmler her durumda sonuçtan çıkarılır (§6.5, §8). Böylece dışlama
  kuralı frontend'in tam listeyi göndermesine bağlı kalmaz.

## Faz 3 — Frontend: film sekmesi ve geçmiş paneli (2026-12-13)

- **Yığın:** Vite 6 + React 18 + Tailwind 3.4, sürümler `package.json`'da sabit (`--save-exact`),
  `package-lock.json` commit edilir. Test: vitest + Testing Library (jsdom). `.\tasks.ps1 test`,
  `frontend/node_modules` varsa vitest'i de çalıştırır.
- **Tek doğruluk kaynağı DB:** Her seçim/puan/beğeni `/interact` ile yazılır, ardından `/history` ve
  (≥ 3 öğede) `seed_items` boş `/recommend/movies` çağrılır. Böylece açık puan önceliği (§8) ve DB
  dışlaması (karar a) sunucuda tek yerde uygulanır; frontend skor ya da kural hesaplamaz.
- **3. seçim eşiği:** `MIN_SELECTIONS = 3` (§10). Altında öneri isteği atılmaz, "x film daha seç" gösterilir.
- **Arama:** 300 ms debounce, eski istekler `AbortController` ile iptal edilir; Enter ilk sonucu seçer.
- **Kart:** `hybrid × 100` eşleşme yüzdesi; İçerik (sarı) / İşbirlikçi (kırmızı) payları iki renkli çubuk;
  üzerine gelince cf_source ve α_eff görünür.
- **Kapak zinciri:** `cover_url` → OpenLibrary (ISBN varsa; filmlerde yok) → `public/placeholder.svg`.
  `onError` ile sıradakine geçilir, boş görsel gösterilmez.
- **Kitap sekmesi:** Faz 4'e kadar devre dışı.
- **Varsayımlar:** tam yıldız puan (0,5 adımı yok); seçim geri alınamaz (silme uç noktası yok);
  sayfada 20 öneri.
- **Doğrulama:** vitest 7 test (3 seçim akışı, debounce tek istek, kapak zinciri, geçmiş birleştirme,
  UUID). pytest `test_frontend_flow_three_selections`. Gerçek backend + Vite ile tarayıcıda 3 seçim:
  öneriler 3. seçimde geldi, DB'de 3 `select` + 1 `rating` satırı; Matrix'e 1★ verilince Matrix
  benzeri öneriler listeden çıktı. Konsolda hata yok.

## Faz 3 sonrası kararlar (kullanıcı onayı 2026-12-13)

- **Seçimi geri alma — eklendi:** `DELETE /interact?user_id=&item_key=` öğenin tüm kayıtlarını
  (select/rating/like) siler, silinen satır sayısını döner; idempotenttir (yoksa `deleted=0`).
  Silinen öğe artık ne skorlamaya girer ne de dışlanır. Arayüzde her seçimin kapağında × butonu var;
  3'ün altına düşülürse öneriler gizlenir. CLAUDE.md §8 tablosuna eklendi. Testler:
  `test_delete_interact_undoes_selection`, `test_delete_interact_validation`, vitest kaldırma akışı.
  Tarayıcıda denendi: Amélie kaldırılınca DB'de yalnızca diğer iki seçim kaldı.
- **Yarım yıldız — eklenmeyecek:** Arayüz 1–5 tam yıldız olarak kalır (0,5 adımı API'de geçerli).
  Faz 3'teki ilgili `VARSAYIM` bu kararla kapandı.

## Faz 4 başı: `ml/evaluate.py` hızlandırması (2026-12-13, kullanıcı onayıyla)

- `main()` değerlendirmeyi `threadpool_limits(1, "blas")` içinde çalıştırır.
- Süre: ~10 dk → 3 dk 52 sn. `reports/metrics.json` önceki sürümle karşılaştırıldı: `generated_at`
  dışında **hiçbir alan değişmedi** (tüm metrikler bit düzeyinde aynı). Dosya bu yüzden yeniden
  commit edilmedi.

## Faz 4 — Kitap (2026-12-13)

### Veri (kullanıcı kararlarıyla)
- **Eser kimliği, karar (c):** `work_id = sha1(normalize(core_title(title)) | normalize(author))`.
  `core_title` parantez içlerini ("(Paperback)", "(Book 1)", "(Penguin Classics)") ve yalnızca genel
  tür etiketi olan son alt başlığı (": A Novel", ": A Memoir", ": A Novel of Suspense", ": Stories",
  ": Roman") soyar; "A History", "A Life" gibi ayırt edici alt başlıklar korunur. Gerekçe: ilk
  sürümde "The Lovely Bones: A Novel" (707 puan) ve "The Lovely Bones" (47 puan) ayrı eserdi ve
  biri diğerine öneriliyordu. Etki: 245.439 → 233.050 eser; 13.316 eser birden çok başlık
  varyantını birleştiriyor. Rastgele 25 grup elle incelendi, hepsi aynı kitap.
  **Bilinen sınır:** 46 eserde farklı cilt/seri numaralı parantezler birleşiyor
  ("The Notebooks of Leonardo Da Vinci (Volume 1/2)", Harlequin seri numaraları); katalogda ihmal
  edilebilir, kabul edildi. (b) seçeneği (tüm alt başlıkları soymak) "Seri: Cilt 2" gibi farklı
  kitapları birleştireceği için seçilmedi.
- **Seyreklik filtresi N=10, M=5** (`python -m ml.preprocess_books` tablosundan, kullanıcı onayı):
  3.607 eser, 6.071 kullanıcı, 95.605 açık puan, yoğunluk %0,437. Her eserin faktörü en az 10
  puanla öğrenilir. (N=5,M=5: 9.380 eser ama %0,187; N=10,M=10: yalnızca 2.521 kullanıcı.)
- **Katalog dışı ISBN'ler atıldı** (Faz 1'den ertelenen karar): 108.596 puan (45.236 açık) Books.csv'de
  olmayan ISBN'lere ait; başlık/yazar olmadan work_id üretilemez. Ayrıca 10.159 puan geçersiz ISBN'li.
- **Katalog = en az bir açık puanlı eserler:** 129.921 eser (toplam 233.050). Hiç puanlanmamış eserin
  popülerliği tanımsız, içeriği yalnızca başlık/yazar.
- Aynı kullanıcının aynı eserin birden çok baskısına verdiği puanlar ortalandı (383.801 → 382.165).
- VARSAYIM: temsilci baskı = en çok açık puanlı ISBN ("ilk geçerli ISBN" bu sıralamada ilk);
  eser yılı = baskıların en erken geçerli yılı.

### OpenLibrary (kullanıcı kararı: yalnızca SVD'deki eserler)
- Yönerge (openlibrary.org/developers/api, /dev/docs/api/covers): kimliksiz istemci 1 istek/sn,
  ISBN ile kapak 5 dk'da 100 istek, API ile toplu indirme yok. `search.json` ile istek başına ≤100
  ISBN; toplam ~120 istek (önbellekli). 3.607 eserin tamamı önbellekte, 3.595 konulu. Kapaklar
  sınırsız cover-ID adresiyle. User-Agent'ta kişisel bilgi yok.
- Eşleştirme ISBN kesişimiyle (sorgu sahte ISBN'lerle alakasız belgeler döndürebiliyor).
- VARSAYIM: eser açıklaması alınmadı (eser başına ayrı istek gerekir); yerine ilk cümle.

### Model (yalnızca doğrulama setinde)
- Ayrım: kullanıcı bazlı rastgele %20 test, kalanın %10'u doğrulama (`SEED`, `ml/splits.random_split`).
  Seyreklik filtresi değerlendirmede **train üzerinde yeniden kurulur** (test filtre üyeliğini etkilemez).
- SVD ızgarası (576 satır): seçilen `n_factors=10, lr=0.005, reg=0.1, n_epochs=30`, doğrulama RMSE
  1,4870 (3 tohumda 1,4870–1,4877; taban μ: 1,7277). (c) öncesi veride 50 faktör seçilmişti; yeni
  veride 50 faktör 1,4890–1,4925 verdi, fark tohum dalgalanmasından büyük olduğu için güncellendi.
- Fold-in λ = 5 (RMSE 1,6730). Kişiselleştirmesiz (λ→∞) 1,6741: 3–5 seçimden fold-in kazancı küçük.
- α = 0,4, stop_words = "english" (doğrulamada hybrid P@10 0,0142). Eğri 0,0–0,5 arasında neredeyse
  düz (0,0135–0,0142): α seçimi zayıf belirlenmiş, kesin bir optimum olarak sunulmamalı.

### Denetimde bulunan sızıntı ve düzeltmesi (ml-denetci, kullanıcı onayıyla)
Düzeltme `ml/evaluate.py`'dedir (`book_stage`); sunulan model tüm puanları kullanmaya devam eder, ancak α
değiştiği için kitap artefaktları yeniden üretildi ve sunulan sıralama da değişti.
- **K1:** OpenLibrary metnini yalnızca seyreklik filtresinden geçen eserler alıyordu ve filtre test
  puanlarını da içeriyordu (3.607 eserin 1.185'i bu sayede zengindi). Artık metin yalnızca aşamanın
  eğitim puanlarıyla kurulan filtreden geçen eserlerde kullanılır.
- **K2:** Katalog "≥1 açık puan" kuralıyla test dahil kuruluyordu; 26.808 eser (%20,6) yalnızca testte
  puanlıydı. Artık katalog = eğitimde ≥1 puanı olan eserler (103.113 eser). Katalog
  dışındaki ilgili test çiftleri (7.972/33.869, %23,5) paydada kalır: hiçbir model öneremez.
- **O1:** Cold-start'ta seyreklik filtresi fold kullanıcıları çıkarıldıktan sonra kurulur.
- Etki (warm P@10): content_only 0,0332 → 0,0302, hybrid 0,0338 → 0,0309; α 0,3 → 0,4.
  Düzeltme, eski test sonucu görüldükten sonra yapıldı; gerekçesi sonuç değil, protokol ihlalidir.
- **Kalan sınırlar:** (1) Temsilci baskı (başlık eki, yayınevi) tüm puanların sayımıyla seçiliyor:
  değerlendirme kataloğunun %1,6'sında metin test puanlarına bağlı, katalogdaki ilgili test çiftlerinin
  %5,3'ü bu eserlerde (doğrulama aşamasında %2,3 ve %6,1). (2) Cold-start'ta katalog ve metin, fold kullanıcılarının eğitim puanlarını içeren
  veriyle kurulur (test puanı değil). (3) Fold-in λ, SVD'de bulunan kullanıcılarda seçildi (O3,
  filmde de aynı). (4) N/M eşikleri tüm açık puanların tablosuna bakılarak seçildi.

### Sonuçlar (reports/metrics.json, test; 4004 kullanıcı, 115 ilgili öğesi olmadığı için hariç)
  | Model | warm P@10 | warm NDCG@10 | cold_3 P@10 | cold_5 P@10 | warm kapsam@10 |
  |---|---|---|---|---|---|
  | popularity | 0,0018 | 0,0021 | 0,0020 | 0,0020 | 0,0001 |
  | content_only | 0,0302 | 0,0519 | 0,0135 | 0,0170 | 0,1321 |
  | svd_only | 0,0011 | 0,0013 | 0,0016 | 0,0014 | 0,0010 |
  | hybrid | 0,0309 | 0,0522 | 0,0136 | 0,0166 | 0,1173 |
- SVD test RMSE 1,5109, MAE 1,1584 (14402 puan).
- **Bulgu:** İçerik, popülerlik ve SVD'nin açık ara önünde; hibrit içerikle başa baş (warm P@10'da biraz
  yukarıda, warm recall@10 ve cold_5'te biraz aşağıda). Denetimdeki tek seferlik kullanıcı bazlı
  bootstrap'ta warm farkların %95 aralığı 0'ı içeriyor (`evaluate.py` bunu hesaplamaz): "hibrit
  içerikten iyi" denmemeli. Muhtemel sebep: SVD yalnızca 2422 eseri biliyor, katalog 103.113 eser.
- **Popülerlik taban çizgisi notu (O2):** m, puan sayılarının 0,90 niceliğidir ve kitapta küçük çıkar
  (tam veride 5); üst sıraları az puanlı, yüksek ortalamalı eserler doldurur. Popülerliğin zayıflığı
  kısmen bu m seçiminin sonucudur.

### Performans ve doğruluk korumaları
- `scoring.top_k` ve `top_neighbors` kısmi sıralamaya geçti (136k'da top_k 15 → 2 ms); tam stabil
  sıralamayla eşdeğerliği testli, film komşuları bit düzeyinde aynı.
- `ml/evaluate.py` alan parametresi aldı; kitap eklenince **film bölümü bit düzeyinde aynı** kaldı.
- Kitap arama: `rapidfuzz.process.cdist` katalog satırları üzerinde paralel (1,4 sn → p95 ~0,25 sn),
  skorlar `extract` ile birebir aynı. `/recommend/books` p95 ~40 ms.
- Backend: `Recommender` alan bazlı (Movie/BookRecommender); kitap artefaktı yoksa kitap uçları 503.
  Yanıtlara isteğe bağlı `isbn` alanı eklendi (§10 kapak zinciri: cover_url → OpenLibrary ISBN).
- Arayüz: Kitap sekmesi; VARSAYIM: kitap puanı 1★ = 2 (tam yıldız kararıyla 2–10).

## Faz 5 — Jüri modu, offline demo, README (2026-12-13)

- **Jüri modu:** Ayrı sekme. Bütün sayılar `/metrics`'ten gelir; arayüzde metrik hesaplanmaz, özet cümlesi de
  ölçümden türetilir (model adı ya da sonuç sabit yazılmaz). Hibrit ile güçlü bileşeni arasındaki fark %5'ten
  küçükse "başa baş" denir. VARSAYIM: %5 bir anlatım eşiğidir, anlamlılık testi değildir.
- **Kapaklar (`.\tasks.ps1 covers`):** Eğitimden sonra çalışır (`items.parquet`, `neighbors.npz` gerekir), bu yüzden
  `enrich`'ten ayrı komuttur. Film: 9.720 posterin tamamı (460 MB, git'e girmez).
- **Kitap kapaklarında sınırlama:** OpenLibrary kapak API'si taranmamasını ve toplu indirme için
  kullanılmamasını istiyor (openlibrary.org/dev/docs/api/covers). Bu yüzden 3.609 kapağın tamamı yerine 408
  kapaklık demo kümesi ~1 istek/sn ile indirildi: en çok puanlanan 300 eser, 6 demo kitabı, bunların ilk 30
  komşusundan ve herhangi üçü seçilince sunulan önerilerden kapak adresi olanlar. Komşuların çoğunun
  kapak adresi yoktur (yalnızca SVD'deki eserler zenginleştirildi); internetsizken yer tutucu görünür.
- **TMDB kaynak bildirimi:** Zorunlu cümle sayfa altında ve README'de. Onaylı logo ("blue short")
  themoviedb.org/about/logos-attribution'dan değiştirilmeden alındı (`frontend/public/tmdb.svg`).
- **Offline prova (`.\tasks.ps1 rehearse`):** `frontend/scripts/offline-demo.mjs`. Ağ iki tarafta da kesilir:
  tarayıcıda localhost dışı ad çözümlemesi, backend'de loopback dışı soketler. Edge/Chrome ve Node'un
  yerleşik WebSocket'i kullanılır, yeni bağımlılık yoktur. Bilgisayarın ağ bağdaştırıcısı kapatılmadı.
- **Arama düzeltmesi:** Prova, aramada gerçek bir hatayı ortaya çıkardı: "dune" Frank Herbert'in kitabını hiç
  getirmiyor, "hobbit" ve "emma" tek puanlı baskıları öne koyuyordu. Sebep: WRatio'nun uzun başlık
  cezası ve 50 adaylık kesimin popülerliğe bakmaması. Artık önce sorgunun bütün sözcüklerini içeren
  öğeler gelir; sıra `log10(1 + puan sayısı)` + başlık eşleşmesi ek puanıdır (tam 1,5, başlangıç 1,0,
  başlıkta 0,5). Yazım hatalı sorgular eskisi gibi bulanık skorla bulunur. VARSAYIM: ek puanlar elle
  seçildi, örnek sorgularla sınandı. Öneri modeli ve metrikler etkilenmez.
- **Sunum:** `.\tasks.ps1 demo` derlenmiş arayüzü ve `--reload`'suz backend'i birlikte açar.

### ml-denetci kapanış denetimi (Faz 5)
- Kritik bulgu yok: skorlama, artefaktlar ve `metrics.json` değişmedi; TMDB anahtarı kapak isteklerine eklenmiyor.
- Düzeltilenler: jüri moduna kitapta kimlerin ölçüldüğü, RMSE'nin kapsamı, 3/5 seçim senaryosunun gerçek
  geçmişten kurulduğu, SVD satırındaki popülerlik yedeği ve α'nın kesin optimum olmadığı (en iyinin %10
  yakınındaki aralık ölçümden hesaplanır) eklendi. README'deki yerel kapak ifadesi düzeltildi.
- Aramada "the" gibi yaygın sözcükler 0,5 sn'yi geçiyordu; sonucu değiştirmeyen bir ön elemeyle ~0,2 sn'ye indi.
