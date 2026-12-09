---
description: Bir fazı kapatır. Testleri çalıştırır, bitti kriterini CLAUDE.md §11'e göre denetler, durum tablosunu ve docs/decisions.md'yi günceller. Kullanıcı "fazı bitir" veya "/faz-bitir" dediğinde kullan.
argument-hint: [faz-no, örn. 1a]
disable-model-invocation: true
---

Faz $ARGUMENTS için kapanış kontrolü yap. Adımları sırayla izle; bir adım başarısızsa dur ve raporla, sonraki adıma geçme.

1. `CLAUDE.md` §11'de Faz $ARGUMENTS satırını oku ve "Bitti sayılma kriteri"ni madde madde listele.
2. `pytest -q` çalıştır. Kırmızı test varsa düzeltmeyi dene; en fazla 3 denemede geçmezse dur ve sorunu raporla.
3. Kriterlerin her biri için kanıt göster: çalıştırılan komut + ilgili çıktı satırı, ya da oluşan dosyanın yolu ve boyutu. Kanıtı olmayan kriteri "karşılanmadı" say.
4. Faz ML içeriyorsa `ml-denetci` alt ajanından bu fazın değişikliklerini denetlemesini iste ve bulgularını ekle.
5. Bu fazda kodda bırakılan `# VARSAYIM:` yorumlarını `grep -rn "VARSAYIM:"` ile topla.
6. Her şey yeşilse:
   - §11'deki durum hücresini ☐ → ☑ yap.
   - `docs/decisions.md`'ye tarihli bir "Faz $ARGUMENTS" başlığı ekle: alınan kararlar, seçilen eşik/hiperparametreler ve gerekçeleri.
   - Değişiklikleri `faz $ARGUMENTS: <kısa özet>` mesajıyla commit et.
7. Kullanıcıya kısa bir rapor ver: kriter tablosu (karşılandı/karşılanmadı), varsayımlar listesi, bir sonraki faza geçmeden kullanıcının onaylaması gereken kararlar.
