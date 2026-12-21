# Hasan Göktuğ Ekin İçin Teknik Geri Bildirim ve V3 İyileştirme Notu

Bu not, **ImageTrace V2** görüntü işleme hattının **260 görsellik dengeli pilot veri seti** (`100 clean + 60 splice + 60 copy_move + 40 resaved_clean`) ve **iki bağımsız dış internet doğrulama seti** (`external_eval_v1`, `external_eval_v2` — toplam 120 görsel, sıfır ID kesişimi) üzerinde test edilmesiyle hazırlanmıştır.

---

## 1. Çok Güçlü Çalışan Kısım (Emeğine Sağlık!)

**`ORB / SIFT + RANSAC` (`copy_move` kolu)** tüm sistemin en güçlü ve en kararlı sinyali oldu:

- **Eğitim tek-özellik ayrımı (`copy_move` vs `none`):**
  - `sift_inlier_ratio`: **`ROC-AUC = 0.9209`**
  - `sift_inlier_count`: **`ROC-AUC = 0.9066`**
  - `orb_inlier_ratio`: **`ROC-AUC = 0.8923`**
  - `orb_inlier_count`: **`ROC-AUC = 0.8904`**
- **Model karar ağırlığı (Feature Importance):** İlk 5 özelliğin **5'i de** `ORB / SIFT` özelliklerinden oluştu (`SIFT %26.8 + ORB %24.1 = %50.9`).
- **Gerçek dış testlerde `copy_move` yakalama oranı (Recall):** **`%82 – %87`** aralığında (dönük ve ölçeklenmiş yamalar dahil!).
- **`resaved_clean` stres testi sağlamlığı:** Yalnızca yeniden JPEG kaydedilmiş temiz fotoğraflardaki yanlış alarmlar **ELA Baseline `%100.0`** → **RF V1 `%62.5`** → **RF V2 `%22.5`** seviyesine düştü.

---

## 2. Veri Destekli 3 Somut V3 İyileştirme Önerisi

### Öneri 1 (En Yüksek Etki): Yumuşak `splice` Tespiti Sinyali
Temiz ve manipüle fotoğraflar aynı JPEG kalitesiyle (`Q=78–94`) dışa aktarıldığında mevcut V1 özellikleri (`ELA`, `gürültü`, `yapısal`) tek başına **`splice` vs `none`** ayrımında **`ROC-AUC ≈ 0.50–0.59`** bandında kalıyor. Bu yüzden held-out testteki kaçırılan örneklerin neredeyse tamamı yumuşak kenarlı `splice` vakaları oldu:
- **Örnek FN `image_id` listesi:** `img_153`, `img_156`, `img_161`, `img_170`, `img_173`, `img_174`, `img_177`, `img_179`, `img_181`, `img_184`, `img_189`, `img_194` (neredeyse tümünde `orb_inl ≤ 4, sift_inl ≤ 4` ve `ela_max` temiz sınıf dağılımıyla örtüşüyor).

**Önerilen V3 özellikleri:**
1. **Krominans (`Cb / Cr` veya `HSV`) ELA:** İnsan gözüne görünmez ama farklı sıkıştırma/renk kaynağından gelen yamalar renk kanallarında parlaklıktan (`Y`) daha net iz bırakır.
2. **Çoklu Kalite ELA Farkı (ör. `Q=75` vs `Q=90`):** Tek kalite (`Q=90`) hedef görsel zaten `Q≈90` kaydedildiğinde düzleşebiliyor; iki farklı kalitenin farkını almak kontrastı artırır.
3. **Yerel Blok Kenar/Renk/DCT Tutarsızlığı:** 16×16 bloklarda JPEG blok-ızgara gücü (*blocking artifact grid*) veya yerel parlaklık/renk histogramı sapması.
4. **Dış/İç Kenar Gürültü Kontrastı:** Yalnızca yüksek gradyanlı sınır piksellerinin içindeki ve dışındaki gürültü kalıntısı farkı.

---

### Öneri 2 (Hızlı ve Güvenli): `noise_block_var_ratio` Sayısal Ölçek Düzeltmesi
- Şu anki formül: `max_var / (min_var + 1e-6)`.
- Düz gökyüzü, duvar veya tek renkli bloklarda `min_var` neredeyse `0` olduğu için oran **`10^8 – 10^9`** mertebesine patlıyor (ör. `img_189`: `3.61e9`, `img_156`: `1.78e9`).
- **Öneri:** `p95 / (p10 + 1.0)` gibi aykırı değerden etkilenmeyen yüzdelik oranı **veya** `log1p(...)` ölçeği kullanmak. *(ML tarafında geçici olarak `noise_log_ratio` türettik ama kaynağında düzeltilmesi ısı haritasını da çok rahatlatır!)*

---

### Öneri 3: Doğal Tekrar Dokularında Sahte `ORB / SIFT` Eşleşmeleri
Temiz fotoğraflardaki düzenli dokular (tuğla, çit, yaprak, pencere ızgarası) `RANSAC` sonrasında bile yüksek `inlier_count` üretebiliyor:
- **Örnek FP `image_id` listesi:**
  - `img_011` (`none`, **RF skoru `0.786`**): `orb_inl=36`, `sift_inl=17`
  - `img_111` (`resaved_clean`, **RF skoru `0.837`**): `orb_inl=41`, `sift_inl=18`
  - `img_114` (`resaved_clean`, **RF skoru `0.674`**): `orb_inl=50`, `sift_inl=4`
  - `img_054` (`none`): `orb_inl=9`, `sift_inl=0`

**Önerilen V3 kontrolleri:**
1. **Eşleşme Uzamsal Yayılımı (*Spatial Spread* / Bounding Box):** Gerçek bir `copy_move` yaması genellikle 2 kompakt küme halinde durur; doğal tekrarlar ise tüm görüntüye şerit/ızgara gibi dağılır. `source` ve `target` kümelerinin ayrı ayrı yayılım alanı veya kompaktlık oranı eklenebilir.
2. **Dönüşüm Tutarlılığı (Saf `translation` vs ölçek/dönme + minimum küme sayısı):** Sadece kaydırma/dönme açısından uyumlu nokta çiftlerinin **minimum `4` değil `6–8` veya doku entropisine göre dinamik** eşiklenmesi test edilebilir.

---

## 3. Sözleşme Koruma Hatırlatması (`V2 → V3`)
- Mevcut **21 anahtarın adı, sırası ve hesabı bozulmadan** korunursa eski modeller ve karşılaştırma ablasyonları birebir çalışmaya devam eder.
- Yeni V3 özellikleri `FEATURE_NAMES` listesinin **sonuna** eklenip `FEATURE_SCHEMA_VERSION = "3.0"` olarak işaretlenebilir; Emir tarafındaki `vision_bridge.py` ve `feature_cache.py` sürüm değişimini otomatik algılayıp önbelleği yeniden kuracaktır.
