# ImageTrace — Final Test ve Hata Analizi Raporu (Faz 5)

Bu rapor, **tek seferlik held-out `test` bölmesi** ve **`resaved_clean` stres testi** üzerinde üretilmiştir. Hiçbir eşik veya hiperparametre bu görsellere bakılarak ayarlanmamıştır.

- **Şema Sürümü:** `v3.0` | **Görüntü İşleme Modu:** `real`
- **Manifest SHA-256:** `f82f2ebb548da1b5fe3395d787c9958590d7bd52adc9327233c16d7297edcca2`
- **Test Örnek Sayısı:** `1640` (`pozitif=182`, `negatif=1458`)
- **Baseline Eşiği (Kilitli CV):** `ela_max_block > 3.527344`
- **Kazanan Model (Tuned HGB V3+Eng (50)) Karar Eşiği (Kilitli OOF):** `score >= 0.36`

## 1. Yöntem Karşılaştırması (Held-Out `test`)

| Yöntem | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ELA Eşiği (T=3.527)** | `0.8573` | `0.4139` | `0.6868` | **`0.5165`** | `0.8254` | `0.3638` | `1281 / 177 / 57 / 125` |
| **Tuned RF V1 (13)** | `0.8671` | `0.4412` | `0.7418` | **`0.5533`** | `0.9194` | `0.6360` | `1287 / 171 / 47 / 135` |
| **Tuned HGB V3+Eng (50)** | `0.9091` | `0.5591` | `0.8571` | **`0.6768`** | `0.9594` | `0.7797` | `1335 / 123 / 26 / 156` |

## 2. Düzenleme Türü (`edit_type`) Kırılımı — Held-Out `test`

| Yöntem | `none` Specificity (FP) | `splice` Recall (FN) | `copy_move` Recall (FN) |
| :--- | :---: | :---: | :---: |
| **ELA Eşiği (T=3.527)** | `0.879` (FP=177/1458) | `0.885` (FN=3/26) | `0.654` (FN=54/156) |
| **Tuned RF V1 (13)** | `0.883` (FP=171/1458) | `0.885` (FN=3/26) | `0.718` (FN=44/156) |
| **Tuned HGB V3+Eng (50)** | `0.916` (FP=123/1458) | `0.923` (FN=2/26) | `0.846` (FN=24/156) |

## 3. `resaved_clean` Stres Testi (Yeniden Kaydedilmiş Temiz Fotoğraflar)

| Yöntem | Toplam | Doğru Temiz (TN) | Yanlış Alarm (FP) | Yanlış Alarm Oranı | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ELA Eşiği (T=3.527)** | `200` | `182` | `18` | `9.0%` | `91.0%` |
| **Tuned RF V1 (13)** | `200` | `177` | `23` | `11.5%` | `88.5%` |
| **Tuned HGB V3+Eng (50)** | `200` | `183` | `17` | `8.5%` | `91.5%` |

## 4. Göktuğ İçin FP / FN Hata Listesi (Tuned HGB V3+Eng (50))

### 4.1 Held-Out `test` Hataları (149 adet)

| Hata | `image_id` | Grup | Tür | RF Skor | `ela_max` | `noise_ratio` | `orb_inl` | `sift_inl` | Olası Neden |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP** | `img_120` | `ani_10115` | `none` | `0.851` | `3.243` | `552.8` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_129` | `ani_10125` | `none` | `0.854` | `2.411` | `757316833.5` | `11` | `6` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_145` | `ani_10141` | `none` | `0.982` | `2.823` | `19887.1` | `5` | `35` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_158` | `ani_10154` | `none` | `0.891` | `2.885` | `216762924.2` | `18` | `11` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_221` | `ani_10217` | `none` | `0.376` | `4.565` | `7094.7` | `0` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_453` | `ani_30224` | `none` | `0.599` | `2.990` | `99392.0` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_615` | `ani_30386` | `none` | `0.610` | `3.294` | `5023.3` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_620` | `ani_30391` | `none` | `0.673` | `3.534` | `5203.9` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_1111` | `arc_00086` | `none` | `0.914` | `3.621` | `3191155700.7` | `8` | `5` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1150` | `arc_20005` | `none` | `0.361` | `4.668` | `1042.5` | `7` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1203` | `arc_20058` | `none` | `0.893` | `6.033` | `855581039.4` | `13` | `6` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1205` | `arc_20060` | `none` | `0.803` | `6.520` | `901558349.6` | `17` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1211` | `arc_20066` | `none` | `0.574` | `2.243` | `2534254745.5` | `65` | `62` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1227` | `arc_20082` | `none` | `0.949` | `9.198` | `2679496200.6` | `12` | `10` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1229` | `arc_20084` | `none` | `0.524` | `6.964` | `1790795837.4` | `0` | `5` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1231` | `arc_20086` | `none` | `0.691` | `8.988` | `2356775000.0` | `4` | `5` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1240` | `arc_20095` | `none` | `0.559` | `9.743` | `2290769287.1` | `12` | `33` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1614` | `arc_30370` | `none` | `0.516` | `3.174` | `647736923.2` | `8` | `9` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1631` | `arc_30387` | `none` | `0.554` | `3.501` | `18771.1` | `0` | `6` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1639` | `arc_30395` | `none` | `0.953` | `4.616` | `2351157959.0` | `12` | `9` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1882` | `arc_30640` | `none` | `0.387` | `2.945` | `23232.8` | `0` | `8` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_1982` | `arc_30740` | `none` | `0.634` | `2.477` | `470000000.0` | `6` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2180` | `art_00095` | `none` | `0.597` | `3.368` | `129.6` | `20` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2202` | `art_10017` | `none` | `0.385` | `1.837` | `119224548.3` | `5` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2221` | `art_20002` | `none` | `0.871` | `4.646` | `514.1` | `5` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2229` | `art_20010` | `none` | `0.783` | `7.811` | `231624.5` | `12` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2245` | `art_20026` | `none` | `0.646` | `5.935` | `100369491.6` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_2247` | `art_20028` | `none` | `0.524` | `8.147` | `105550.9` | `0` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2265` | `art_20046` | `none` | `0.563` | `9.477` | `10358.5` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_2268` | `art_20049` | `none` | `0.969` | `4.697` | `417991.5` | `28` | `16` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2277` | `art_20058` | `none` | `0.535` | `4.470` | `842910751.3` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_2282` | `art_20063` | `none` | `0.417` | `10.116` | `1182.5` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_2304` | `art_20085` | `none` | `0.525` | `8.647` | `386.6` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_2310` | `art_20091` | `none` | `0.473` | `10.026` | `523472656.2` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_2328` | `art_30015` | `none` | `0.500` | `2.971` | `795261581.4` | `57` | `35` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2468` | `art_30160` | `none` | `0.407` | `3.314` | `2164653259.3` | `4` | `6` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2531` | `art_30223` | `none` | `0.390` | `4.279` | `1425.0` | `10` | `6` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_2851` | `art_30543` | `none` | `0.508` | `2.746` | `856750427.2` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3012` | `cha_00019` | `none` | `0.442` | `3.000` | `30930.6` | `8` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3057` | `cha_00064` | `none` | `0.835` | `5.044` | `3994.0` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3066` | `cha_00073` | `none` | `0.377` | `3.430` | `46767.2` | `6` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3099` | `cha_10104` | `none` | `0.368` | `9.510` | `14772.5` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3102` | `cha_10106` | `none` | `0.774` | `4.206` | `531745346.1` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3127` | `cha_10132` | `none` | `0.588` | `3.967` | `1002072250.4` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3147` | `cha_10152` | `none` | `0.671` | `6.911` | `1460597106.9` | `14` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3156` | `cha_10161` | `none` | `0.885` | `4.753` | `1039460800.2` | `0` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3201` | `cha_10167` | `none` | `0.492` | `10.398` | `137875.6` | `12` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3203` | `cha_10167` | `none` | `0.733` | `8.983` | `225110.6` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3205` | `cha_10167` | `none` | `0.819` | `7.684` | `8416.1` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3207` | `cha_20046` | `none` | `0.789` | `11.102` | `6681.1` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3235` | `cha_30028` | `none` | `0.378` | `3.772` | `90243.2` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3236` | `cha_30029` | `none` | `0.574` | `4.142` | `1193695785.5` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3239` | `cha_30032` | `none` | `0.793` | `3.564` | `38785.1` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3254` | `cha_30047` | `none` | `0.757` | `3.641` | `34190.0` | `5` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3263` | `cha_30056` | `none` | `0.989` | `3.809` | `15885.7` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3282` | `cha_30075` | `none` | `0.800` | `2.948` | `9950.8` | `0` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3286` | `cha_30079` | `none` | `0.435` | `3.471` | `68940.6` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3293` | `cha_30086` | `none` | `0.695` | `3.124` | `598694320.7` | `57` | `34` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3357` | `cha_30150` | `none` | `0.813` | `3.479` | `40610.3` | `25` | `17` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3363` | `cha_30156` | `none` | `0.625` | `4.560` | `1157472656.2` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3366` | `cha_30159` | `none` | `0.703` | `3.592` | `32120.7` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3395` | `cha_30188` | `none` | `0.768` | `3.199` | `25755.6` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3432` | `cha_30225` | `none` | `0.477` | `3.266` | `36423.3` | `7` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_3434` | `cha_30227` | `none` | `0.489` | `3.187` | `9490.0` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3481` | `cha_30275` | `none` | `0.618` | `2.996` | `436528305.1` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_3949` | `ind_00025` | `none` | `0.518` | `2.719` | `333253906.2` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4035` | `ind_20016` | `none` | `0.753` | `5.221` | `530942733.8` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4069` | `ind_20050` | `none` | `0.653` | `11.867` | `969522399.9` | `7` | `6` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_4070` | `ind_20051` | `none` | `0.838` | `10.376` | `3607711776.7` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4391` | `nat_20005` | `none` | `0.645` | `7.303` | `225.0` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4415` | `nat_20029` | `none` | `0.570` | `4.342` | `479644287.1` | `8` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_4429` | `nat_20043` | `none` | `0.702` | `2.160` | `410663024.9` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4431` | `nat_20045` | `none` | `0.976` | `2.653` | `525.6` | `0` | `6` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_4435` | `nat_20049` | `none` | `0.709` | `8.180` | `698530014.0` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4437` | `nat_20051` | `none` | `0.902` | `6.361` | `213933578.5` | `6` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_4442` | `nat_20056` | `none` | `0.529` | `8.004` | `130033.3` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4449` | `nat_20063` | `none` | `0.598` | `6.799` | `942423584.0` | `0` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_4452` | `nat_20066` | `none` | `0.679` | `6.010` | `1229186874.4` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4457` | `nat_20071` | `none` | `0.608` | `8.917` | `1103.4` | `4` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_4460` | `nat_20074` | `none` | `0.535` | `7.367` | `1154516540.5` | `11` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_4482` | `nat_20096` | `none` | `0.578` | `4.882` | `934705620.7` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_4484` | `nat_20098` | `none` | `0.548` | `3.231` | `544527694.7` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_5261` | `pla_00073` | `none` | `0.867` | `3.191` | `3599.2` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_5289` | `pla_10001` | `none` | `0.856` | `4.977` | `1759.2` | `4` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_5321` | `pla_20005` | `none` | `0.765` | `8.520` | `2728.4` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_5331` | `pla_20015` | `none` | `0.763` | `6.956` | `453.3` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_5350` | `pla_20034` | `none` | `0.425` | `5.095` | `527111434.9` | `8` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_5352` | `pla_20036` | `none` | `0.826` | `4.828` | `535225585.9` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_5377` | `pla_20061` | `none` | `0.614` | `4.891` | `18380.7` | `0` | `5` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_5378` | `pla_20062` | `none` | `0.860` | `6.025` | `411.9` | `4` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_5381` | `pla_20065` | `none` | `0.819` | `3.568` | `416438583.4` | `0` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_5409` | `pla_20093` | `none` | `0.758` | `5.221` | `1792.7` | `0` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_5410` | `pla_20094` | `none` | `0.660` | `3.513` | `14759.8` | `5` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_5780` | `pla_30369` | `none` | `0.701` | `4.057` | `5471.9` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_5781` | `pla_30370` | `none` | `0.994` | `3.806` | `10532.4` | `20` | `21` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_5880` | `pla_30469` | `none` | `0.542` | `3.092` | `14824.6` | `12` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6043` | `pla_30632` | `none` | `0.456` | `2.495` | `358373764.0` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6265` | `sec_10111` | `none` | `0.407` | `6.354` | `6351.5` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6292` | `sec_20023` | `none` | `0.941` | `3.824` | `752473571.8` | `7` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6295` | `sec_20026` | `none` | `0.666` | `4.212` | `1670159722.2` | `7` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6300` | `sec_20031` | `none` | `0.946` | `4.510` | `18808.2` | `4` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6303` | `sec_20034` | `none` | `0.697` | `3.908` | `1034182235.7` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6308` | `sec_20039` | `none` | `0.899` | `3.917` | `7790.9` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6314` | `sec_20045` | `none` | `0.569` | `4.935` | `280624.2` | `6` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6325` | `sec_20056` | `none` | `0.582` | `6.738` | `632420898.4` | `0` | `7` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6326` | `sec_20057` | `none` | `0.545` | `2.805` | `221.1` | `42` | `81` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6336` | `sec_20067` | `none` | `0.500` | `6.461` | `547047348.0` | `6` | `13` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6635` | `sec_30267` | `none` | `0.361` | `3.566` | `877653671.3` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6697` | `sec_30334` | `none` | `0.976` | `3.796` | `1502023193.4` | `0` | `7` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6739` | `sec_30376` | `none` | `0.790` | `3.776` | `4510.2` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6778` | `sec_30415` | `none` | `0.393` | `3.341` | `7045.4` | `6` | `4` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6794` | `sec_30431` | `none` | `0.545` | `3.264` | `468142440.8` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6795` | `sec_30432` | `none` | `0.555` | `3.704` | `1373.3` | `19` | `10` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6797` | `sec_30434` | `none` | `0.931` | `4.365` | `563948669.4` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6800` | `sec_30437` | `none` | `0.528` | `3.552` | `190720.2` | `5` | `6` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6839` | `sec_30476` | `none` | `0.712` | `3.647` | `30562.9` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6854` | `sec_30491` | `none` | `0.815` | `3.577` | `127033.1` | `5` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6860` | `sec_30497` | `none` | `0.662` | `3.177` | `664073974.6` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6866` | `sec_30503` | `none` | `0.718` | `3.845` | `54074.7` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6867` | `sec_30504` | `none` | `0.493` | `3.237` | `503716735.8` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FP** | `img_6871` | `sec_30508` | `none` | `0.853` | `3.708` | `25342.4` | `4` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_6899` | `sec_30536` | `none` | `0.904` | `3.318` | `25644.9` | `6` | `0` | Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir. |
| **FP** | `img_7093` | `sec_30732` | `none` | `0.866` | `3.690` | `1086820312.5` | `0` | `0` | Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi. |
| **FN** | `img_7984` | `arc_00018` | `splice` | `0.154` | `2.938` | `291815.4` | `0` | `6` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_8321` | `txt_00088` | `splice` | `0.290` | `2.721` | `7933.6` | `4` | `0` | Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı. |
| **FN** | `img_8342` | `nat_00057` | `copy_move` | `0.003` | `1.905` | `306260192.9` | `12` | `0` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_8371` | `nat_00051` | `copy_move` | `0.094` | `2.685` | `267108261.1` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8387` | `nat_00081` | `copy_move` | `0.082` | `2.914` | `3018.5` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8412` | `pla_10116` | `copy_move` | `0.088` | `2.654` | `717.2` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8423` | `txt_00020` | `copy_move` | `0.022` | `1.488` | `1545.5` | `7` | `0` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_8429` | `txt_00077` | `copy_move` | `0.122` | `2.915` | `20.7` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8460` | `arc_10104` | `copy_move` | `0.233` | `4.676` | `1137490661.6` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8530` | `sec_00083` | `copy_move` | `0.068` | `2.234` | `478.3` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8546` | `txt_00020` | `copy_move` | `0.069` | `1.937` | `1639.5` | `6` | `0` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_8594` | `txt_00007` | `copy_move` | `0.052` | `2.960` | `47.2` | `4` | `0` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_8656` | `cha_10167` | `copy_move` | `0.218` | `7.389` | `32084.9` | `0` | `5` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_8764` | `nat_00017` | `copy_move` | `0.054` | `2.712` | `1125570251.5` | `5` | `7` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_8767` | `nat_00058` | `copy_move` | `0.108` | `2.142` | `38830.9` | `10` | `7` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_8780` | `ani_00013` | `copy_move` | `0.006` | `2.879` | `565.2` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8822` | `nat_10002` | `copy_move` | `0.100` | `8.069` | `969.7` | `15` | `9` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_8832` | `sec_00083` | `copy_move` | `0.080` | `2.234` | `478.3` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8835` | `sec_10002` | `copy_move` | `0.150` | `12.111` | `8101419375.0` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_8871` | `arc_10001` | `copy_move` | `0.169` | `8.688` | `8351.2` | `12` | `14` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_9102` | `arc_00002` | `copy_move` | `0.224` | `2.086` | `648895736.7` | `5` | `14` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_9190` | `cha_10167` | `copy_move` | `0.203` | `7.389` | `32084.9` | `6` | `7` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_9223` | `ind_00060` | `copy_move` | `0.057` | `2.970` | `410.0` | `0` | `0` | Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir). |
| **FN** | `img_9228` | `ind_00072` | `copy_move` | `0.132` | `2.543` | `1065607162.5` | `9` | `7` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_9241` | `nat_00017` | `copy_move` | `0.161` | `2.712` | `1125570251.5` | `5` | `4` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |
| **FN** | `img_9262` | `pla_00018` | `copy_move` | `0.355` | `2.621` | `1179.9` | `5` | `0` | Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü. |

### 4.2 `resaved_clean` Stres Testi Yanlış Alarmları (17 adet)

| Hata | `image_id` | Grup | RF Skor | `ela_max` | `noise_ratio` | `orb_inl` | `sift_inl` | Olası Neden |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP** | `stress_010` | `arc_20084` | `0.699` | `3.083` | `113881.0` | `5` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_014` | `ani_10125` | `0.782` | `2.171` | `696193298.3` | `9` | `5` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_042` | `art_20010` | `0.752` | `5.128` | `228747.4` | `9` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_045` | `art_20062` | `0.440` | `3.876` | `1553025985.7` | `0` | `4` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_062` | `art_30374` | `0.920` | `3.217` | `94776.2` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_070` | `cha_00099` | `0.959` | `3.609` | `753.9` | `6` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_074` | `cha_30095` | `0.886` | `2.661` | `652955017.1` | `5` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_078` | `cha_30204` | `0.450` | `3.292` | `32513.9` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_094` | `cha_30650` | `0.648` | `2.500` | `60918.2` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_098` | `ind_00083` | `0.650` | `2.365` | `10340.5` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_108` | `nat_20074` | `0.626` | `4.246` | `1153296875.0` | `10` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_118` | `nat_30384` | `0.831` | `2.642` | `164544.3` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_131` | `pla_20048` | `0.790` | `5.495` | `968045898.4` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_158` | `ani_30386` | `0.956` | `3.384` | `2678.7` | `0` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_174` | `sec_30334` | `0.946` | `3.393` | `1455579040.5` | `6` | `6` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_178` | `sec_30503` | `0.899` | `3.865` | `57851.5` | `6` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
| **FP** | `stress_182` | `sec_30628` | `0.745` | `2.583` | `11886.3` | `9` | `0` | Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı. |
