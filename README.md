# ImageTrace

**Görüntü İşleme ve Makine Öğrenmesi Tabanlı Dijital Görüntü Manipülasyonu İnceleme Sistemi**

**Ekip:** Hasan Göktuğ Ekin & Emir Furkan Altınbaş

ImageTrace, yüklenen JPEG görüntülerdeki sıkıştırma (ELA), gürültü, yapısal ve anahtar nokta (ORB/SIFT) izlerini analiz ederek hem açıklanabilir görsel paneller (Orijinal Görüntü, ELA Analizi, Şüpheli Bölgeler) hem de Random Forest ile manipülasyon şüphesi skoru üreten bir analiz prototipidir. Deney aşamasında tek bir ELA skoruna dayanan eşik yöntemi (`ela_max_block > T`), Random Forest V1 (13 özellik) ve Random Forest V2 (21 özellik — ORB/SIFT dahil) aynı kilitli test seti üzerinde karşılaştırılır.

---

## Klasör Düzeni ve İş Bölümü

```text
imagetrace/
  app.py                  # Emir   — Streamlit kullanıcı arayüzü
  ENTEGRASYON.md          # Göktuğ — V2 entegrasyon sözleşmesi
  test_features_v2.py     # Göktuğ — V2 özellik birim testleri
  src/
    __init__.py
    vision_bridge.py      # Emir   — V2 sözleşme doğrulama, JPEG kalkanı ve modül köprüsü
    ip_pipeline.py        # Göktuğ — Ortak okuyucu, ELA (Q=90), 16×16 gürültü ve yapısal analiz
    features.py           # Göktuğ — extract_features (21) ve extract_features_v1 (13)
    keypoint_features.py  # Göktuğ — ORB + SIFT + RANSAC copy-move ölçümleri
    heatmap.py            # Göktuğ — generate_visuals(image_path) (RGB uint8 paneller)
    dataset_prep.py       # Emir   — Manifest oluşturma ve grup korumalı train/test bölmesi
    baseline_ip.py        # Emir   — ELA eşik yöntemi (baseline) ve özellik önbelleği
    train_rf.py           # Emir   — Random Forest V1/V2 eğitimi, ayarlama ve final test kıyası
  data/                   # Yerel veri seti, manifest.csv, features_*.csv (.gitignore)
  models/                 # Eğitilen rf_model.joblib (.gitignore)
  demo_samples/           # Sunum ve hızlı doğrulama için örnek JPEG dosyaları
  reports/                # Karşılaştırma tabloları, karışıklık matrisleri, ROC/PR ve hata analizi
  requirements.txt
  README.md
  .gitignore
```

---

## Ortak Kod Sözleşmesi (V2)

Göktuğ'un gerçek V2 görüntü işleme hattı (`src/ip_pipeline.py`, `src/features.py`, `src/keypoint_features.py`, `src/heatmap.py`) entegre edilmiştir. `src/vision_bridge.py`, bu modülleri otomatik algılar, `strict_jpeg=True` ile JPEG SOI (`\xff\xd8\xff`) başlığını doğrular ve tüm çıktıların sonluluğunu / boyut uyumunu garanti altına alır.

| Fonksiyon | Beklenen Çıktı |
| :--- | :--- |
| `extract_features(image_path)` | `FEATURE_NAMES` sırasındaki **21** anahtar için sonlu `float` değerler sözlüğü (13 V1 + 4 ORB + 4 SIFT) |
| `extract_features_v1(image_path)` | `FEATURE_NAMES_V1` sırasındaki ilk **13** anahtar için sonlu `float` değerler sözlüğü (ablation / karşılaştırma için) |
| `generate_visuals(image_path)` | `original`, `ela`, `heatmap_overlay` anahtarlı, üçü de aynı `H × W × 3` boyutunda `uint8` RGB NumPy dizileri |

**Görüntü işleme parametre özeti (V2):**
* ELA: JPEG kalite `90` yeniden sıkıştırma, model özellikleri ham mutlak farktan; görsel panel `12×` güçlendirilmiş RGB.
* Bölgesel analiz: Örtüşmeyen **`16 × 16`** piksel bloklar (kenarlarda kısmi bloklar dahil).
* Yapısal kol: En uzun kenar ≤ `512` px, `5 × 5` Gaussian Blur (`σ = 1.0`), Canny `(50, 150)`, Otsu, `3 × 3` açma/kapama ve `%0,1` alan eşiği.
* Isı haritası: `%65` ELA + `%35` gürültü → `5 × 5` Gaussian Blur → JET → `%60` orijinal + `%40` renkli harita.

**Sıralı `FEATURE_NAMES` (21 özellik):**
* **V1 (ilk 13):** `ela_mean`, `ela_std`, `ela_p95`, `ela_block_std`, `ela_max_block`, `ela_max_minus_median`, `noise_var`, `noise_block_var_std`, `noise_block_var_ratio`, `edge_density`, `white_ratio`, `contour_count`, `largest_contour_ratio`
* **V2 eklemeleri (son 8):** `orb_keypoint_count`, `orb_match_count`, `orb_inlier_count`, `orb_inlier_ratio`, `sift_keypoint_count`, `sift_match_count`, `sift_inlier_count`, `sift_inlier_ratio`

---

## Kurulum, Test ve Çalıştırma (Windows)

Repo kökünden (`imagetrace/`) sanal ortamı oluşturup bağımlılıkları kurun (`py` başlatıcısı kuruluysa `python` yerine `py` de kullanılabilir):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Göktuğ'un V2 özellik birim testlerini çalıştırmak için:

```powershell
.venv\Scripts\python.exe -B -m unittest -v test_features_v2
```

Streamlit arayüzünü başlatmak için:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Planlanan komut satırı deney sırası (Faz 1–3 tamamlandıkça aktif olur):

```powershell
.venv\Scripts\python.exe -m src.dataset_prep
.venv\Scripts\python.exe -m src.baseline_ip
.venv\Scripts\python.exe -m src.train_rf
```

---

## Doğrulanmış Ortam Sürümleri

* **Python:** `3.12.10`
* **numpy:** `2.5.5`
* **opencv-python:** `5.1.0.95` *(SIFT destekli)*
* **pandas:** `3.1.2`
* **scikit-learn:** `1.10.0`
* **matplotlib:** `3.11.2`
* **streamlit:** `1.68.0`
* **joblib:** `1.6.0`
