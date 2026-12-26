# ImageTrace V4 | Site ve modeller

Windows 64 bit ve Python 3.13 için CPU sürümü. Model ağırlıkları pakete dahildir. Eğitim gerekmez.

1. Arşivin tamamını kısa bir klasör yoluna çıkar. Klasör yapısını koru.
2. Baslat.cmd dosyasını çalıştır. İlk açılışta internet gerekir. Bağımlılıklar .venv içine kurulur.
3. Tarayıcı otomatik açılmazsa http://127.0.0.1:8550 adresine git.
4. Örnekler menüsünden Düzenlenmiş · Montaj seçeneğiyle kontrol edebilirsin. Durdurmak için terminalde Ctrl+C kullan.

## Elle çalıştırma

PowerShell'de app.py dosyasının bulunduğu klasörde sırayla çalıştır.

    py -3.13 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    $env:IMAGETRACE_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
    .\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8550

## İçerik

app.py arayüzü açar. models, src, motor ve yerel klasörlerini bir arada tut.
demo_samples içinde 12 örnek vardır. Eğitim ve değerlendirme veri setleri dahil değildir.
Testleri çalıştırmak için kurulumdan sonra .\.venv\Scripts\python.exe -B -m unittest discover komutunu kullan.
Model kararı ve ısı haritası incelemeye yardımcı olur. Tek başına sahtecilik kanıtı sayılmaz.

## Sonuç ekranı

Isı haritası sekmesinde kaynak seç. Karşılaştır görünümünde yeşil ayırıcıyı sürükle.
+ ve − düğmeleri ile 1×–6× arasında yakınlaştırabilirsin. Yakınlaştırdıktan sonra
görüntüyü sürükle. Ortala ayırıcıyı ortaya getirir. Sıfırla ölçeği de geri alır.
PDF raporunu indir düğmesi orijinal görüntüyü ve seçili haritayı tam kadraj verir.
Teknik izler ve JPEG farkı temiz görüntülerde de görülebilir.

## Geliştirme

Bu paket uygulamayı tek başına çalıştırmak için hazırlanmıştır. Kendi model
değişikliklerin varsa önce ayrı klasörde dene. Projenin tamamını üzerine kopyalama.
Giriş ekranı landing.py ve web/ altında, sonuç ekranı app.py, site_ui.py ve site.css
dosyalarında bulunur. scan_ui.py analiz ilerlemesini, alarm_trace.py oturum içi
karar incelemesini ve pdf_report.py raporu yönetir. Harita bileşenleri yerel/arayuz.py,
yerel/karsilastir.py ve yerel/karsilastir.html dosyalarındadır.
web/dist derlenmiş olarak gelir. Siteyi açmak için Node.js gerekmez.
React kodunu değiştirirsen Node.js 22.12+ ile web klasöründe npm ci ve ardından
npx vite build çalıştır. Ana sayfadaki 3B Spline sahnesi internet kullanır.
Bağlantı olmadığında alternatif arka plan gösterilir. Analiz yerel çalışır.
