# ImageTrace

**Hasan Göktuğ Ekin ve Emir Furkan Altınbaş**

ImageTrace, JPEG fotoğraflarda düzenleme izlerini ve kopyalanan bölgeleri inceler. Streamlit uygulaması aynı dosyayı iki motora gönderir ve tek karar gösterir. Model ağırlıkları depoya dahildir. Uygulamayı çalıştırmak için veri seti indirmeniz veya modeli eğitmeniz gerekmez.

## Kurulum

Python 3.13 ile doğrulandı. Depo kökünde bir sanal ortam oluşturup etkinleştirin.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Linux ve macOS üzerinde Python yolu `.venv/bin/python` olur. Yükleme sınırı 10 MB ve 20 megapikseldir. Paneldeki iki örneği de kullanabilirsiniz.

## Ortak karar

Ana kararı JPEG Plus verir. Bölge skoru, ilgili filtrenin karar eşiğine en fazla 0,02 uzaklıktaysa düzenleme modelinin kararı belirleyici olur. Bölge skoru yoksa JPEG Plus kararı korunur. Isı haritası yalnızca JPEG Plus tarafından işaretlenen bölgeleri gösterir.

Ek ağ önceki sonuca geri dönerse uygulama inceleme ister. Bir motor çalışmazsa eksik analizle kesin sonuç verilmez. İki skorun ortalaması alınmaz. Tek başına bu sonuç adli kanıt oluşturmaz.

- `src/features.py` güncel V3 şemasında 33 özellik çıkarır. `src/train_rf.py` türetilen ölçüleri kayıtlı 50 sütun sırasına göre hazırlar. `models/rf_model.joblib` içindeki sınıflandırıcı Histogram Gradient Boosting modelidir.
- `motor/imagetrace_plus.py` kopyalama izlerini inceler. Standart JPEG 75, 85 ve 95 için ek bölge ağını ve fotometrik filtreyi kullanır. Kaynak ve yapıştırılan alan birlikte işaretlenebilir. [Motorun ayrıntıları](JPEG_PLUS.md)
- `src/joint_decision.py` iki kararı birleştirir. `app.py` ısı haritasını, orijinali, büyüteci ve bulguları gösterir. Geri bildirim düğmeleri yerel `reports/user_feedback.jsonl` dosyasına yazar.

## Kontrol

```shell
python -B -m unittest test_features_v2 motor.test_jpeg_destek test_joint_decision
```

`reports/` altındaki önceki deneyler ilgili modelleri ayrı ayrı değerlendirir. Ortak kararın başarı oranı bu raporlardan çıkarılamaz. Eski 13 ve 21 özellikli arayüzler `extract_features_v1` ve `extract_features_v2` ile kullanılabilir.
