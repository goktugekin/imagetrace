# ImageTrace — Final Test ve Hata Analizi Raporu (Faz 5)

Bu rapor, **tek seferlik held-out `test` bölmesi** ve **`resaved_clean` stres testi** üzerinde üretilmiştir. Hiçbir eşik veya hiperparametre bu görsellere bakılarak ayarlanmamıştır.

- **Şema Sürümü:** `v2.0` | **Görüntü İşleme Modu:** `real`
- **Manifest SHA-256:** `2f3f36fa4604411f97c122c34c66580adbf6e31747fbd262c9c9f98ad76a8457`
- **Test Örnek Sayısı:** `44` (`pozitif=24`, `negatif=20`)
- **Baseline Eşiği (Kilitli CV):** `ela_max_block > 0.333984`
- **RF V2 Karar Eşiği (Kilitli OOF):** `score >= 0.46`

## 1. Yöntem Karşılaştırması (Held-Out `test`)

| Yöntem | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ELA Eşiği (T=0.334)** | `0.5455` | `0.5500` | `0.9167` | **`0.6875`** | `0.4969` | `0.5330` | `2 / 18 / 2 / 22` |
| **Tuned RF V1 (13)** | `0.5455` | `0.5625` | `0.7500` | **`0.6429`** | `0.5177` | `0.5822` | `6 / 14 / 6 / 18` |
| **Tuned ET V2+Eng (31)** | `0.6364` | `0.6667` | `0.6667` | **`0.6667`** | `0.7458` | `0.8390` | `12 / 8 / 8 / 16` |

## 2. Düzenleme Türü (`edit_type`) Kırılımı — Held-Out `test`

| Yöntem | `none` Specificity (FP) | `splice` Recall (FN) | `copy_move` Recall (FN) |
| :--- | :---: | :---: | :---: |
| **ELA Eşiği (T=0.334)** | `0.100` (FP=18/20) | `0.923` (FN=1/13) | `0.909` (FN=1/11) |
| **Tuned RF V1 (13)** | `0.300` (FP=14/20) | `0.692` (FN=4/13) | `0.818` (FN=2/11) |
| **Tuned ET V2+Eng (31)** | `0.600` (FP=8/20) | `0.462` (FN=7/13) | `0.909` (FN=1/11) |

## 3. `resaved_clean` Stres Testi (Yeniden Kaydedilmiş Temiz Fotoğraflar)

| Yöntem | Toplam | Doğru Temiz (TN) | Yanlış Alarm (FP) | Yanlış Alarm Oranı | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ELA Eşiği (T=0.334)** | `40` | `0` | `40` | `100.0%` | `0.0%` |
| **Tuned RF V1 (13)** | `40` | `15` | `25` | `62.5%` | `37.5%` |
| **Tuned ET V2+Eng (31)** | `40` | `25` | `15` | `37.5%` | `62.5%` |

## 4. Göktuğ İçin FP / FN Hata Listesi (Tuned RF V2 — 21 Özellik)

### 4.1 Held-Out `test` Hataları (16 adet)

| Hata | `image_id` | Grup | Tür | RF Skor | `ela_max` | `noise_ratio` | `orb_inl` | `sift_inl` | Olası Neden |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP** | `img_011` | `g011` | `none` | `0.593` | `2.978` | `1019185302.7` | `36` | `17` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_030` | `g030` | `none` | `0.553` | `2.329` | `77969665.5` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_039` | `g039` | `none` | `0.573` | `0.966` | `238251815.8` | `11` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_054` | `g054` | `none` | `0.533` | `1.568` | `53279052.7` | `9` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_062` | `g062` | `none` | `0.513` | `2.783` | `717285156.2` | `4` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_084` | `g084` | `none` | `0.567` | `1.729` | `85541.7` | `4` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_094` | `g094` | `none` | `0.507` | `2.477` | `534064392.1` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_096` | `g096` | `none` | `0.520` | `2.526` | `824968856.8` | `7` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FN** | `img_153` | `g013` | `splice` | `0.293` | `2.154` | `432.2` | `4` | `0` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_156` | `g016` | `splice` | `0.420` | `3.217` | `1777584411.6` | `0` | `4` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_161` | `g021` | `splice` | `0.167` | `1.159` | `251864242.6` | `4` | `0` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_173` | `g033` | `splice` | `0.333` | `1.730` | `105310974.1` | `0` | `4` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_174` | `g034` | `splice` | `0.173` | `0.137` | `1147527099.6` | `0` | `6` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_177` | `g037` | `splice` | `0.447` | `2.499` | `343593750.0` | `0` | `0` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_181` | `g041` | `splice` | `0.267` | `1.926` | `1620486755.4` | `0` | `4` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_204` | `g044` | `copy_move` | `0.387` | `0.943` | `205.3` | `9` | `0` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |

### 4.2 `resaved_clean` Stres Testi Yanlış Alarmları (15 adet)

| Hata | `image_id` | Grup | RF Skor | `ela_max` | `noise_ratio` | `orb_inl` | `sift_inl` | Olası Neden |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP** | `img_101` | `g001` | `0.647` | `2.492` | `14674.9` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_102` | `g002` | `0.693` | `2.824` | `677687439.0` | `12` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_103` | `g003` | `0.493` | `2.156` | `1073463363.6` | `5` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_107` | `g007` | `0.507` | `2.172` | `1030988998.4` | `5` | `4` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_109` | `g009` | `0.660` | `2.258` | `970.8` | `4` | `4` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_111` | `g011` | `0.720` | `3.384` | `934316406.2` | `41` | `18` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_112` | `g012` | `0.687` | `3.882` | `421485458.4` | `5` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_114` | `g014` | `0.847` | `1.010` | `25896911.6` | `50` | `4` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_122` | `g022` | `0.553` | `1.766` | `296920639.0` | `7` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_124` | `g024` | `0.520` | `3.245` | `452973251.3` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_126` | `g026` | `0.460` | `2.900` | `167627182.0` | `7` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_128` | `g028` | `0.500` | `2.837` | `504810165.4` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_131` | `g031` | `0.520` | `1.590` | `1553204834.0` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_138` | `g038` | `0.660` | `2.625` | `783822006.2` | `14` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `img_139` | `g039` | `0.507` | `1.172` | `255258529.7` | `14` | `4` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
