# ImageTrace V5.0 — Yerel Adli Görüntü Manipülasyon Analiz Sistemi

**ImageTrace V5.0**, fotoğraflardaki dijital manipülasyonları, kopyala-yapıştır (copy-move) işlemlerini, bölgesel rötuşları ve yapay zekâ üretim izlerini **tamamen yerel olarak** (görüntüleri buluta göndermeden) analiz eden bir **Görüntü İşleme & Makine Öğrenmesi** uygulamasıdır.

> **Ekip:** Hasan Göktuğ Ekin · Emir Furkan Altınbaş  
> **Kurum:** OSTİM Teknik Üniversitesi · Mühendislik Fakültesi  
> **Danışman:** Dr. Öğr. Üyesi Ramin ABBASZADİ

---

## Öne Çıkan Özellikler (V5.0)

- **50 Adli Görüntü İşleme Özelliği (`src/`):**
  - Kromatik ELA (`Cb/Cr`), Çoklu-Kalite ELA (`Q75 / Q90`), SRM `3×3` yüksek geçiren sensör gürültü oranları (`p95/p10`), Hann pencereli 2D FFT frekans analizi, JPEG Blok Izgarası (`BAG`) ve `ORB + SIFT + RANSAC` anahtar nokta kopyalama eşleştirmesi.
- **Klasik Makine Öğrenmesi Çekirdeği & Çoklu Uzman Karar Politikası:**
  - 900 ağaçlı ağırlıklı **Soft Voting Ensemble** (`300 Random Forest + 300 ExtraTrees + 300 HistGradientBoosting`, ağırlık `1:1:2`), kopyalama taraması (`motor/imagetrace_plus.py`) ve bölgesel lokalizasyon/sentetik üretim için yardımcı ön-eğitimli görsel modüller tek bir 3 kademeli karar politikasında (*Alarm yok · İncelenmesi Önerilir · Şüpheli / Yapay Zekâ Üretimi*) birleşir.
- **Çoklu Format Desteği & 12 MP Otomatik Ölçekleme:**
  - **JPEG/JPG** (ham bayt korunur), **PNG** (beyaz zeminli RGBA dönüştürme), **WebP** ve iPhone **HEIC/HEIF** (tek geçişli Windows WIC dönüştürme) desteklenir. Yüksek çözünürlüklü fotoğraflarda kopyalama motoru `>1600 px` otomatik ölçekleme ile zaman aşımını önler.
- **Etkileşimli Adli Laboratuvar Arayüzü (`forensic_lab.py`):**
  - **Bulgular & Isı haritası:** `1×–6×` yakınlaştırma, kaydırma ve yeşil ayırıcılı canlı karşılaştırma görünümü.
  - **Sinyal ve köken:** EXIF / XMP / C2PA köken incelemesi, `8×8` JPEG parlaklık kuantizasyon matrisi (`DQT`), 2D FFT spektrumu, SRM `3×3` gürültü haritası ve 6 temel ML özellik göstergesi.
  - **Dayanıklılık testi:** Canlı JPEG kalite düşürme, WhatsApp benzeri yeniden kayıt ve Gauss gürültüsü altında **PSNR / SSIM** ile model karar eşiği değişim grafiği.
  - **Model metrikleri:** Eğitimli V5 modelinden canlı **XAI (Top-12 özellik önemi)**, Tek-ELA Baseline vs. V5 kıyaslaması ve 10 kategorili bağımsız test özeti.
- **Raporlama (`pdf_report.py`):** Dosya kökeni, karar özeti ve tam kadraj ısı haritasını içeren indirilebilir **PDF** ve metin raporu.

---

## Deneysel Sonuçlar (`reports/`)

| Değerlendirme Katmanı | Örnek Sayısı | Temel Metrikler |
| :--- | :---: | :--- |
| **5-Kat Çapraz Doğrulama (Klasik ML · Soft Voting)** | `14.989` | Kesinlik: **`%92,8`** · ROC-AUC: **`0,841`** · Yeniden-Kayıt FP: **`%4,62`** *(Tek-ELA Baseline'a göre `+35,4` puan F1, `+45,3` puan Kesinlik)* |
| **Ayrılmış Test Seti (`10K Hold-out`)** | `1.050` | Klasik ML ROC-AUC: **`0,913`** (Kesinlik: **`%92,2`**) · Yapay Zekâ Uzmanı ROC-AUC: **`0,972`** |
| **Dış Veri Seti (`IMD2020`) & Stres Testi** | `485` + `200` | Sıfır veri sızıntısıyla dış genelleme + yeniden sıkıştırma (WhatsApp) yanlış alarm kontrolü |
| **Uçtan Uca 10-Kategori Bağımsız Sistem Testi** | `200` *(10 × 20)* | Geniş Doğruluk: **`%86,5`** · Kesinlik (`Precision`): **`%97,6`** · Temiz Yanlış Alarm (`FP`): **`%7,5`** |

---

## Hızlı Başlangıç (Windows 64-bit · Python 3.13)

Model ağırlıkları pakete dahildir; ayrıca eğitim gerekmez.

1. Depoyu kısa bir klasör yoluna klonlayın veya çıkarın.
2. `Baslat.cmd` dosyasını çalıştırın *(ilk açılışta bağımlılıklar `.venv` içine kurulur)*.
3. Tarayıcı otomatik açılmazsa `http://127.0.0.1:8550` adresine gidin.
4. Üst menüden **Model metrikleri** penceresini açabilir veya **Örnekler** menüsündeki hazır test görselleriyle hemen deneme yapabilirsiniz.

### PowerShell ile Elle Çalıştırma

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:IMAGETRACE_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8550
```

### Birim Testlerini Çalıştırma

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover
```

---

## Proje Yapısı

- `app.py` — Ana Streamlit uygulaması ve sonuç ekranı
- `forensic_lab.py` — *Sinyal ve köken*, *Dayanıklılık testi* (PSNR/SSIM) ve *Model metrikleri* (XAI) modülü
- `landing.py` / `web/` — Giriş sayfası ve derlenmiş React/Vite ön yüzü (`web/dist` hazır gelir; Node.js yalnızca React kodunu düzenlerken gerekir)
- `site_ui.py`, `site.css`, `scan_ui.py` — Arayüz bileşenleri ve 6 aşamalı tarama ekranı
- `src/` — 50 adli özellik çıkarımı (`features_v2.py`) ve karar politikası (`decision_pipeline.py`)
- `motor/` — Kopyala-yapıştır (copy-move) eşleştirme motoru (`imagetrace_plus.py`)
- `yerel/` — Bölgesel ısı haritası ve sürüklemeli karşılaştırma bileşenleri
- `alarm_trace.py`, `pdf_report.py` — Oturum içi karar izleme ve PDF rapor üretimi
- `models/`, `reports/`, `demo_samples/` — Eğitilmiş V5 model dosyaları, değerlendirme JSON raporları ve 12 hazır demo örneği

---

## Notlar ve Sorumluluk Sınırı

- Analiz tamamen yerel çalışır; yalnızca ana sayfadaki 3B Spline sahnesi internet erişimi varsa yüklenir, çevrimdışı durumda alternatif arka plan kullanılır.
- Model kararı ve ısı haritası teknik incelemeye yardımcı olur; tek başına kesin hukuki veya adli sahtecilik kanıtı sayılmaz.
