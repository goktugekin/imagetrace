# ImageTrace entegrasyonu

Ana uygulama için [README](README.md) ve [JPEG Plus](JPEG_PLUS.md) belgelerini kullanın.
Güncel `extract_features` V3 şemasındaki 33 özelliği verir. Aşağıdaki eski 21 özellikli sözleşmeye `extract_features_v2` ile ulaşılır. V2 ölçüm ve eğitim ayrıntıları arşiv amaçlıdır.

# ImageTrace · Hasan ve Emir için entegrasyon sözleşmesi

İki fonksiyon da tek bir yerel dosya yolu (`image_path: str`) alır. `ip_pipeline.py`, `features.py`, `keypoint_features.py` ve `heatmap.py` dosyalarını birlikte `src/` klasöründe tutun. Python 3.10+, SIFT destekli OpenCV ve NumPy yeterlidir. Deneme betiklerine bağımlılık yoktur.

## Emir için kurulum ve model geçişi

1. ZIP'i boş bir klasöre aç. Bu klasörde NumPy ve SIFT destekli OpenCV kurulu bir Python ortamıyla `python -B -m unittest -v test_features_v2` çalıştır. Gerekirse `python -m pip install numpy opencv-python` ile bağımlılıkları kur. Ortamında SIFT destekli OpenCV zaten varsa ikinci bir OpenCV paketi kurma.
2. Dört Python modülünü mevcut projenin `src/` klasörüne birlikte ekle. Aynı isimli dosyalarda yerel değişikliklerin varsa önce karşılaştır. Örnek komutları proje kökünden çalıştır. Aşağıdaki `ornek.jpg` yolunu kendi görselinle değiştir.
3. V2 için özellik CSV'lerini yeniden üret. Modelle birlikte `list(FEATURE_NAMES_V2)` sırasını kaydet. Tahminde modelin beklediği adları ve sırayı doğrula. V1 karşılaştırması için aynı veri ayrımında ilk 13 sütunu seçebilirsin.
4. Streamlit'ten yüklenen dosyanın özgün baytlarını koru. İki fonksiyona da aynı yerel yolu ver. Görseller zaten RGB döner. ORB ve SIFT sayısal özelliklere katılır. Isı haritası ELA ve gürültüyü gösterir.
5. İlk eğitimden sonra özellik önemlerini ve yanlış sınıflanan örnekleri Hasan'la birlikte incele.

## `src/ip_pipeline.py` → ortak görüntü işleme

`run_pipeline(image_path)` dosyayı bir kez okur ve iki sonuç döndürür.

- `raw` özgün BGR görüntüsünü, üç kanallı ham ELA farkını ve 16×16 blok varyanslarını içerir.
- `structure` yapısal analiz boyutundaki Canny kenarlarını, Otsu maskesini ve morfoloji sonrası belirgin dış konturların alanlarını içerir.

`extract_features` her iki sonucu kullanır. `generate_visuals` yalnızca `analyze_raw` kolunu çağırır ve çıktılarını RGB'ye çevirir. Bu iki fonksiyonu ayrı çağırırsanız her biri görüntüyü yeniden okur.

Yerel bir fotoğrafla boyutları ve kontur sayısını kontrol etmek için proje kökünde `python -m src.ip_pipeline ornek.jpg` çalıştırın. Bu komut diske sonuç yazmaz.

## `src/features.py` → `extract_features_v2(image_path)`

**V2 artık 21 özellik döndürür.** İlk 13 sütunun adı, sırası ve hesabı korunur. Sona dört ORB ve dört SIFT ölçümü eklenir. Fonksiyon görüntüyü bir kez okur, diske yazmaz. Sayımlar `int`, diğer değerler sonlu `float` türündedir. Okunamayan dosyalarda `ValueError` verir.

Emir, V2 için eğitim ve tahmin tablolarını aynı `FEATURE_NAMES_V2` sırasıyla yeniden çıkarıp modeli 21 sütunla eğitmeli. Eski 13 sütunlu modele veri verirken `extract_features_v1` ve `FEATURE_NAMES_V1` kullanın. Eksik sütunları sıfırla doldurmayın.

```python
from src.features import FEATURE_NAMES_V2, extract_features_v2

features = extract_features_v2("ornek.jpg")
row = [features[name] for name in FEATURE_NAMES_V2]
```

ELA ve gürültü özgün boyutta hesaplanır. ELA piksel değeri, JPEG kalite 90 ile yeniden sıkıştırma sonrası üç kanalın **ham mutlak farklarının ortalamasıdır**. Gürültü kalıntısı gri görüntüden 3×3 medyan sonucunun çıkarılmasıyla bulunur. Bölgesel ölçülerde sol üstten başlayan, örtüşmeyen 16×16 piksel bloklar ve kenardaki kısmi bloklar kullanılır.

Yapısal analizde uzun kenar en fazla 512 pikseldir. En-boy oranı korunur. Canny (50, 150) ve Otsu, 5×5 Gauss filtresi (σ = 1) uygulanmış gri görüntüyü kullanır. Beyaz oranı doğrudan Otsu maskesinden alınır. Yalnız kontur hesabında sınırın çoğu beyazsa maske ters çevrilir. 3×3 açma ve kapama sonrası görüntü alanının en az %0,1’ini kaplayan dış konturlar sayılır. Kontur yoksa son iki değer sıfırdır.

| Anahtar (sırasıyla) | Anlamı |
|---|---|
| `ela_mean` | ELA piksel değerlerinin ortalaması |
| `ela_std` | ELA piksel değerlerinin standart sapması |
| `ela_p95` | ELA piksel değerlerinin 95. yüzdeliği |
| `ela_block_std` | Blok ELA ortalamalarının standart sapması |
| `ela_max_block` | En yüksek blok ELA ortalaması |
| `ela_max_minus_median` | En yüksek blok ortalaması ile blok ortalamalarının medyanı arasındaki fark |
| `noise_var` | Bloklardaki gürültü kalıntısı varyanslarının ortalaması |
| `noise_block_var_std` | Bu varyansların standart sapması |
| `noise_block_var_ratio` | En yüksek blok varyansı / (en düşük blok varyansı + 10⁻⁶) |
| `edge_density` | Canny kenar pikseli sayısı / toplam piksel sayısı |
| `white_ratio` | Eşiklemeden sonraki beyaz piksel oranı |
| `contour_count` | Morfolojik işlem sonrası belirgin kontur sayısı |
| `largest_contour_ratio` | En büyük belirgin konturun alanı / incelenen görüntü alanı |
| `orb_keypoint_count` | ORB'nin bulduğu anahtar nokta sayısı |
| `orb_match_count` | ORB uzaklık ve benzerlik süzgeçlerinden geçen tekil nokta çifti sayısı |
| `orb_inlier_count` | Aynı geometrik dönüşüme uyan, konum tekrarı elenmiş ORB çifti sayısı |
| `orb_inlier_ratio` | Tutarlı ORB çifti sayısı / aday ORB çifti sayısı |
| `sift_keypoint_count` | SIFT'in bulduğu anahtar nokta sayısı |
| `sift_match_count` | SIFT uzaklık ve benzerlik süzgeçlerinden geçen tekil nokta çifti sayısı |
| `sift_inlier_count` | Aynı geometrik dönüşüme uyan, konum tekrarı elenmiş SIFT çifti sayısı |
| `sift_inlier_ratio` | Tutarlı SIFT çifti sayısı / aday SIFT çifti sayısı |

ORB ve SIFT aynı fotoğrafın özgün boyutlu gri görüntüsünde, en az 40 piksel uzaklıktaki noktaları karşılaştırır. ORB için Hamming uzaklığı en fazla 58 ve oran eşiği 0,84, SIFT için L2 uzaklığı en fazla 300 ve oran eşiği 0,78'dir. RANSAC ile aynı dönüşümü destekleyen, 5×5 hücrelerde tekrar etmeyen en az dört çift aranır. Dört çift bulunamazsa tutarlı çift sayısı sıfırdır. Aday yoksa oran 0,0 alınır. SIFT desteği eksikse hata verilir. Doğal tekrarlar da eşleşebilir. Bu oranlar manipülasyon olasılığı değildir.

Sözleşme testi kendi görsellerini üretir. Veri seti gerektirmez.

## `src/heatmap.py` → `generate_visuals(image_path)`

Fonksiyon diske yazmadan tam olarak aşağıdaki üç anahtarı döndürür. Her değer orijinal boyutta `(H, W, 3)`, RGB kanallı, 0–255 aralığında bir `numpy.ndarray` (`uint8`) dizisidir. Okunamayan dosyalar `ValueError` verir.

| Anahtar | Anlamı |
|---|---|
| `original` | Girişin RGB görüntüsü |
| `ela` | Gösterim için güçlendirilmiş RGB farkı. Sayısal özellikler ham farktan hesaplanır. |
| `heatmap_overlay` | Orijinal üzerine yarı saydam bindirilmiş, görüntüye göre ölçeklenen inceleme haritası |

```python
from src.heatmap import generate_visuals

visuals = generate_visuals("ornek.jpg")
original = visuals["original"]
ela = visuals["ela"]
overlay = visuals["heatmap_overlay"]
```

Harita, ham ELA kanal ortalamasını ve 16×16 bloklardaki gürültü kalıntısı varyansını ayrı ayrı 0–1 aralığına getirir. Başlangıç ağırlıkları %65 ELA ve %35 gürültüdür. Birleşim 5×5 Gauss filtresiyle (σ = 1) yumuşatılır, yeniden ölçeklenir ve JET ile renklendirilir. Bindirme %60 orijinal ve %40 renkli haritadan oluşur. Birleşik harita sabitse orijinal görünüm korunur.

Sıcak renkler aynı görüntü içinde daha yüksek değerleri gösterir. Bu renklerden manipülasyon olasılığı okunamaz. Kenarlar, yazılar ve doğal dokular da yüksek değer üretebilir.

Üç paneli proje klasöründen `python -m src.heatmap ornek.jpg` komutuyla `heatmap_ciktilari/` altına kaydedebilirsiniz.
