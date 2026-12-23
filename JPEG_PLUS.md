# ImageTrace JPEG Plus

Birleşik uygulama için [ana kurulum adımlarını](README.md) izleyin. Bu sayfa yalnızca JPEG Plus motorunu çalıştırmayı anlatır.
Önceki 21 özellikli arayüz [ENTEGRASYON.md](ENTEGRASYON.md) içinde tanımlıdır.
JPEG Plus, uygulamanın sınıflandırıcısından ayrı bir kopyala-yapıştır kontrolü sağlar.

## Kurulum ve çalıştırma

Python 3.13 ile test edildi. Depo kökünde etkin bir sanal ortamdan çalıştırın.

```shell
python -m pip install -r requirements-plus.txt
python -B -m unittest test_features_v2 motor.test_jpeg_destek
python -m streamlit run motor/plus_demo.py
```

Panelde bir fotoğraf yükleyin. Varsayılan yükleme seçeneği dosyayı olduğu gibi kullanır.
Sıkıştırma testi seçilirse görüntü bellekte bir kez JPEG olarak kodlanır.
Gerçek maske isteğe bağlıdır ve yalnızca karşılaştırmada kullanılır.

## Python kullanımı

```python
from pathlib import Path
from motor.imagetrace_plus import analyze_bytes

result = analyze_bytes(Path("foto.jpg").read_bytes())
decision = result["decision"]
mask = result["heat"] > 0
overlay_rgb = result["heatmap_overlay"]
print(decision["alert"], decision["region_quality"], decision["filter_mode"])
```

- Standart RGB JPEG 75, 85 ve 95 tablolarında ek bölge ağı çalışabilir. PNG ve diğer tablolarda önceki motor korunur.
- `quality` ilk aday üretim yolunun 75 veya 85 bilgisini korur. `region_quality` ek ağ için 95 değerini de tanır. `refined` ağ sonucunun uygulandığını gösterir.
- `old` ilk kararı, `raw_alert` filtre öncesindeki kararı, `alert` son kararı verir. Son alarm yoksa son maske boştur.
- `combined` filtresi 25 bölge ölçümü ve 25 fotometrik özellik kullanır. Yeterli hizalama yoksa `base` filtresi yalnızca bölge ölçümlerini kullanır. Aday yoksa filtre atlanır.
- `fallback` doğruysa ek ağ kullanılamamış ve önceki sonuç korunmuştur. Motor ve PyTorch ayrı ortamlardaysa `IMAGETRACE_PYTHON` ve `IMAGETRACE_GPU` ile ilgili Python çalıştırıcıları seçilebilir.

Ağ ağırlıkları ve filtre eşikleri pakete dahildir. Veri setleri gerekmez.
İşaretlenen alan hem kaynak hem hedef bölgeyi kapsayabilir. Doğal tekrarlar yanlış alarm oluşturabilir.
