# Ham veri raporu (Faz 0)

`python -m ml.inspect_raw` ile üretildi. Kaynak: `data/raw/`.

## Dosyalar

| Veri seti | Dosya | MB | Kodlama | Ayırıcı | Satır | Bozuk satır | Sütunlar | Eksik değer |
|---|---|---|---|---|---|---|---|---|
| MovieLens | movies.csv | 0.49 | utf-8 | virgül (,) | 9,742 | 0 | `movieId`, `title`, `genres` | — |
| MovieLens | ratings.csv | 2.48 | utf-8 | virgül (,) | 100,836 | 0 | `userId`, `movieId`, `rating`, `timestamp` | — |
| MovieLens | tags.csv | 0.12 | utf-8 | virgül (,) | 3,683 | 0 | `userId`, `movieId`, `tag`, `timestamp` | — |
| MovieLens | links.csv | 0.2 | utf-8 | virgül (,) | 9,742 | 0 | `movieId`, `imdbId`, `tmdbId` | tmdbId: 8 |
| Book-Crossing | Books.csv | 23.47 | utf-8 | noktalı virgül (;) | 271,379 | 0 | `ISBN`, `Title`, `Author`, `Year`, `Publisher` | Author: 1, Publisher: 2 |
| Book-Crossing | Ratings.csv | 22.63 | utf-8 | noktalı virgül (;) | 1,149,780 | 0 | `User-ID`, `ISBN`, `Rating` | — |
| Book-Crossing | Users.csv | 2.47 | utf-8 | noktalı virgül (;) | 278,859 | 0 | `User-ID`, `Age` | Age: 110,232 |

## Özet

| Ölçüt | Değer |
|---|---|
| Film — Kullanıcı | 610 |
| Film — Puanlanan film | 9,724 |
| Film — Puan | 100,836 |
| Film — Puan aralığı | 0.5–5.0 |
| Film — Ortalama puan | 3.502 |
| Film — Yoğunluk (%) | 1.7 |
| Kitap — Toplam etkileşim | 1,149,780 |
| Kitap — Örtük (0) | 716,109 |
| Kitap — Açık (1–10) | 433,671 |
| Kitap — Açık puan veren kullanıcı | 77,805 |
| Kitap — Açık puan alan ISBN | 185,973 |
| Kitap — Katalogda olmayan ISBN'li etkileşim | 118,605 |
| Kitap — Açık puan ortalaması | 7.601 |

## Kitap puan dağılımı (0 = örtük etkileşim)

| Kitap puanı | Adet | % |
|---|---|---|
| 0 | 716,109 | 62.28 |
| 1 | 1,770 | 0.15 |
| 2 | 2,759 | 0.24 |
| 3 | 5,996 | 0.52 |
| 4 | 8,904 | 0.77 |
| 5 | 50,974 | 4.43 |
| 6 | 36,924 | 3.21 |
| 7 | 76,457 | 6.65 |
| 8 | 103,736 | 9.02 |
| 9 | 67,541 | 5.87 |
| 10 | 78,610 | 6.84 |
