# Çok Katmanlı Algılayıcılarda Analitik Geriye Yayılımın Doğrulanması ve Ağ Derinliğinin Gradyan Akışına Etkisi

**Serdar Topuz** · Sakarya Üniversitesi · ISE 521 · Konu 05

Bu depoda NumPy ile analitik geriye yayılımın merkezi fark yöntemiyle doğrulanması, XOR eğitimi ve 2, 4, 8, 12 gizli katmanda başlangıç gradyanlarının karşılaştırılması için gereken kodlar ve referans çıktılar yer alır.

**Araştırma sorusu** — Ağ derinleştikçe ilk katmandaki gradyanı korumak için Sigmoid yerine ReLU kullanmak yeterli mi?

## Çalışma ortamı

 Python 3.12.16 ile Linux CPU üzerinde sınandı. Veri indirilmez. Autograd veya GPU gerekmez.

## Windows PowerShell kurulumu

GitHub’da **Code → Download ZIP** seçeneğiyle dosyaları indirip arşivi çıkarın ve run.py dosyasının bulunduğu klasörde çalışın.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Tüm deneyler ve şekiller tek komutla yeniden üretilir.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 run.py > results_log.txt
~~~

## Linux ve macOS

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py > results_log.txt
~~~

## Sonuçların kontrolü

Betik aynı adlı çıktıları yeniler. Deneyleri aynı ortamda tekrarlamak için NumPy ve Matplotlib sürümleri sabitlenmiştir. Farklı sistemlerde yazı tipi ve kayan nokta işlemleri küçük farklara yol açabilir.

- results_log.txt içinde ilk örneğin kaybı 0,10500815 değerinden 0,09445224 değerine düşer. Tek ve çift örnekli hata sinyalleri aynı kayıttadır.
- results/activation.pdf ek görseldir. Tablo I ile aynı işlevleri kullanır.
- results/check.csv Tablo II’yi verir. Tohum 0, dört aktivasyon, dokuz parametre, merkezi fark adımı 1e-5. Bağıl fark için seçilen sınır 1e-7.
- results/xor.csv ve xor.pdf Şekil 1’i verir. Tohum 0, Sigmoid, sıfır sabit terimler ve 10.000 tam yığın güncellemesi kullanılır.
- results/norms.csv, Şekil 2 için 1.800 ham ölçüm içerir. Her derinlikte 0–19 tohumları için her defasında 16 × 32 girdi ve 32 ikili hedef üretilir. Aynı derinlik ve tohumda 3 koşul aynı veriyi ve ağırlık yönlerini paylaşır. ReLU-He yalnızca gizli ağırlıkları √2 ile çarpar. (18) ve ReLU maskeleri betikte sınanır.
- results/summary.csv, Tablo III için ilk katman normlarının çeyrekliklerini, ayrıca çıktı medyanını ve ilk/son oranı medyanını verir. results/paired.csv Tablo IV için her derinlikte aynı tohumun ilk katman normlarını oranlar. 12 katmanda 44,36 elde edilir.
- Tablo değerleri yuvarlanmıştır. Eğitim başarısı ve ilk geri geçiş ölçümleri ayrı deneylerden gelir.

## Ek kontroller


results/pairs.pdf (Şekil 3) 12 gizli katmanlı ağların her tohumdaki oranlarını gösterir. results/scale_check.csv dosyasında 4 derinlik × 20 tohum için fixed_ratio sütunu ortak ReLU ağının çıktı hatası korunurken hesaplanan oranı, actual_ratio sütunu ise iki ağın kendi çıktı hatalarını kullanan oranı verir. İlk kontrol yapaydır. Ana deneyin 240 koşuluna dahil edilmez.

Etkin ortamda python verify.py komutu ana deneyi yeniden çalıştırır. Ayrıca (13) için skaler ileri geçişle bileşik Jakobiyeni ve dört aktivasyonun 1e-4, 1e-5, 1e-6 adımlarındaki türevlerini sınar. Denetim sırasında Python optimizasyon bayrağı kullanmayın. Referans çıktı verify_log.txt içindedir.

## Yeniden Üretilebilirlik ve Sayısal Hassasiyet

Referans deneyler Linux işletim sisteminde Python 3.12.16
kullanılarak gerçekleştirilmiştir. Deneylerde kullanılan
rastgelelik tohumları ve temel kütüphane sürümleri
sabitlenmiştir.

Çalışmanın farklı ortamlarda yeniden üretilebilirliğini
değerlendirmek amacıyla Windows işletim sisteminde Python 3.14
kullanılarak ek doğrulama deneyleri gerçekleştirilmiştir.

Her iki çalışma ortamında da deneylerin aynı koşullar altında
tekrar çalıştırılması sonucunda üretilen 10 çıktı dosyasının
tamamının kendi ortamı içerisinde bayt düzeyinde birebir aynı
olduğu dosya özetleri (SHA-256) karşılaştırılarak doğrulanmıştır.

Farklı çalışma ortamları arasında gerçekleştirilen sayısal
karşılaştırmalarda XOR eğitim kayıpları, katman bazlı gradyan
normları ve ağırlık başlatma yöntemlerine ilişkin deney
sonuçlarının sayısal olarak uyumlu olduğu gözlenmiştir.

Merkezi sonlu fark yöntemiyle gerçekleştirilen gradyan
kontrollerinde ortamlar arasında küçük sayısal farklılıklar
gözlenmekle birlikte, her iki ortamda da dört aktivasyon
fonksiyonunun tamamı için hesaplanan bağıl hatalar belirlenen
1e-7 kabul eşiğinin altında kalmıştır.

Farklı işletim sistemleri, işlemci mimarileri ve yazılım
ortamlarında kayan noktalı aritmetik işlemlerinden kaynaklanan
küçük sayısal farklılıklar oluşabilir. Bu farklılıkların
çalışmada raporlanan temel deneysel bulguları ve çıkarımları
değiştirmediği gözlenmiştir.

Depoda yer alan sonuç dosyaları, akademik bildiride esas alınan
Linux tabanlı referans deney ortamına aittir.
