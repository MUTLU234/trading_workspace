# 🤖 RL Trading Bot - Forex AI Aracısı

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Aktif-success.svg)

**Pekiştirmeli Öğrenme (PPO) kullanarak otomatik EUR/USD forex ticareti yapan akıllı bir ticaret botu**

[Özellikler](#-özellikler) • [Mimari](#-sistem-mimarisi) • [Kurulum](#-kurulum) • [Kullanım](#-kullanım) • [Sonuçlar](#-performans-sonuçları) • [Yazar](#-yazar-hakkında)

</div>

---

## 📋 Genel Bakış

Bu proje, EUR/USD döviz çiftlerinde otomatik forex ticareti için **Proximal Policy Optimization (PPO)** tabanlı bir pekiştirmeli öğrenme aracısı uygulamaktadır. Sistem, teknik göstergeler, özel ticaret ortamları ve gelişmiş sinir ağları kullanarak dinamik stop-loss ve take-profit stratejileriyle akıllı ticaret kararları almaktadır.

### 🎯 Temel Özellikler

- ✨ **Son Teknoloji RL**: Stable-Baselines3 kullanarak PPO algoritması implementasyonu
- 📊 **Teknik Analiz**: RSI, Hareketli Ortalamalar, ATR ve özel göstergeler entegrasyonu
- 🎮 **Özel Gym Ortamı**: Gerçekçi piyasa simülasyonu ile tamamen özelleştirilebilir ticaret ortamı
- 📈 **Kapsamlı Metrikler**: Sharpe oranı, maksimum düşüş, kazanma oranı, kar faktörü ve daha fazlası
- 🖼️ **Zengin Görselleştirmeler**: Performans panoları, sermaye eğrileri ve ticaret analitiği
- ⚙️ **Modüler Mimari**: Endişelerin ayrılması ile temiz, sürdürülebilir kod

---

## 🌟 Özellikler

### Temel Yetenekler
- **Pekiştirmeli Öğrenme Aracısı**: Tarihsel EUR/USD verisi üzerinde eğitilmiş PPO tabanlı sinir ağı
- **Dinamik Pozisyon Boyutlandırma**: Akıllı stop-loss ve take-profit optimizasyonu
- **Çoklu Gösterge Analizi**: Sağlam sinyal üretimi için birden fazla teknik göstergenin kombinasyonu
- **Risk Yönetimi**: Yerleşik düşüş kontrolü ve pozisyon yönetimi
- **Geriye Dönük Test Çerçevesi**: Görülmemiş test verileri üzerinde stratejileri değerlendirme
- **Performans Analitiği**: Kapsamlı metrikler ve görselleştirmeler

### Teknik Özellikler
- Özel OpenAI Gym ticaret ortamı
- Yapılandırılabilir hiperparametreler ve ticaret parametreleri
- Eğitim izleme için TensorBoard entegrasyonu
- İleri analiz için JSON tabanlı metrik export
- Otomatik görselleştirme üretimi

---

## 🏗️ Sistem Mimarisi

![Sistem Mimarisi](images/architecture/system_architecture.png)

Sistem beş ana bileşenden oluşmaktadır:

1. **Veri Katmanı**: Ön işleme pipeline'ı ile tarihsel OHLC verileri
2. **Özellik Mühendisliği**: Teknik göstergeler (RSI, MA, ATR) ve türev özellikler
3. **Ticaret Ortamı**: Forex piyasasını simüle eden özel Gym ortamı
4. **RL Aracısı**: Policy ve value ağları ile PPO sinir ağı
5. **Değerlendirme Modülü**: Performans metrikleri, görselleştirmeler ve ticaret analizi

---

## 🚀 Kurulum

### Gereksinimler
- Python 3.8 veya üzeri
- pip paket yöneticisi
- Sanal ortam (önerilir)

### Kurulum Adımları

1. **Repository'yi klonlayın**
```bash
git clone https://github.com/MUTLU234/trading_workspace.git
cd trading_workspace
```

2. **Sanal ortam oluşturun**
```bash
python -m venv venv
source venv/bin/activate  # Windows'ta: venv\Scripts\activate
```

3. **Bağımlılıkları yükleyin**
```bash
pip install -r requirements.txt
```

4. **Verilerinizi hazırlayın**
   - EUR/USD tarihsel veri CSV dosyalarınızı `data/` dizinine yerleştirin
   - Beklenen format: `Gmt time, Open, High, Low, Close, Volume`

---

## 💻 Kullanım

### Aracıyı Eğitme

Tarihsel verileriniz üzerinde yeni bir RL aracısı eğitin:

```bash
python train_agent.py
```

**Eğitim Yapılandırması** (`config.py` dosyasında):
- `TOTAL_TIMESTEPS`: Eğitim adım sayısı (varsayılan: 10,100)
- `WINDOW_SIZE`: Tarihsel bakış periyodu (varsayılan: 30 bar)
- `SL_OPTIONS`: Pip cinsinden stop-loss mesafeleri (varsayılan: [30, 60, 80])
- `TP_OPTIONS`: Pip cinsinden take-profit mesafeleri (varsayılan: [30, 60, 80])

### Aracıyı Test Etme

Eğitilmiş modeli test verileri üzerinde değerlendirin:

```bash
python test_agent.py
```

Bu işlem:
- Eğitilmiş modeli yükler
- Test veri seti üzerinde değerlendirme yapar
- Kapsamlı performans metrikleri oluşturur
- Görselleştirme panoları oluşturur
- Ticaret geçmişini ve analitiği export eder

### Yapılandırma

`config.py` dosyasında ayarları özelleştirin:

```python
# Ortam Parametreleri
WINDOW_SIZE = 30
SL_OPTIONS = [30, 60, 80]
TP_OPTIONS = [30, 60, 80]
INITIAL_EQUITY = 10000

# Eğitim Parametreleri
TOTAL_TIMESTEPS = 10100
POLICY_TYPE = "MlpPolicy"
```

---

## 📊 Performans Sonuçları

### Test Seti Değerlendirmesi

Eğitilmiş aracı, görülmemiş test verileri (Şubat 2023 - Şubat 2025) üzerinde değerlendirilmiştir:

#### Temel Metrikler

| Metrik | Değer |
|--------|-------|
| **Toplam Getiri** | *Test sonuçlarına bakınız* |
| **Kazanma Oranı** | *İşlem geçmişinden hesaplanır* |
| **Sharpe Oranı** | *Riske göre ayarlanmış performans* |
| **Maks. Düşüş** | *Zirve-dip düşüşü* |
| **Kar Faktörü** | *Brüt kar / Brüt zarar* |
| **Toplam İşlem** | *Gerçekleştirilen işlem sayısı* |

### Sermaye Eğrisi

<div align="center">

**Eğitim Verisi Performansı**

![Eğitim Sermayesi](images/results/training_equity.png)

**Test Verisi Performansı**

![Test Sermayesi](images/results/test_equity.png)

</div>

### Ticaret Analitiği

Sistem aşağıdakiler dahil detaylı ticaret analitiği sağlar:
- Kar/Zarar dağılımı
- Zaman içinde kümülatif getiriler
- Kazanma/kayıp oranı dökümü
- Düşüş analizi
- Riske göre ayarlanmış performans metrikleri

*Not: Tam performans raporları ve görselleştirmeleri oluşturmak için `test_agent.py` çalıştırın*

---

## 📁 Proje Yapısı

```
RL-Trading-Bot/
├── config.py                 # Yapılandırma ve hiperparametreler
├── trading_env.py           # Özel Gym ticaret ortamı
├── indicators.py            # Teknik göstergeler ve özellik mühendisliği
├── train_agent.py           # Model eğitim scripti
├── test_agent.py            # Model değerlendirme scripti
├── metrics.py               # Performans metrik hesaplamaları
├── visualizations.py        # Grafik ve pano oluşturma
├── requirements.txt         # Python bağımlılıkları
├── LICENSE                  # MIT Lisansı
├── .gitignore              # Git ignore kuralları
├── data/                    # Tarihsel piyasa verileri (izlenmiyor)
├── images/                  # Görselleştirmeler ve diyagramlar
│   ├── architecture/        # Sistem mimarisi diyagramları
│   ├── results/            # Performans grafikleri
│   └── screenshots/        # Demo ekran görüntüleri
└── outputs/                 # Oluşturulan metrikler ve loglar
```

---

## 🛠️ Kullanılan Teknolojiler

<div align="center">

| Kategori | Teknolojiler |
|----------|-------------|
| **Derin Öğrenme** | TensorFlow, PyTorch, Stable-Baselines3 |
| **Veri Bilimi** | NumPy, Pandas, Pandas-TA |
| **Görselleştirme** | Matplotlib, Seaborn |
| **Ortam** | OpenAI Gym |
| **İzleme** | TensorBoard |

</div>

---

## 🔬 Metodoloji

### Eğitim Süreci

1. **Veri Ön İşleme**: Tarihsel OHLC verisini yükle ve teknik göstergeleri hesapla
2. **Ortam Kurulumu**: Forex piyasa dinamikleri ile özel Gym ortamını başlat
3. **Aracı Eğitimi**: Policy gradient optimizasyonu ile PPO aracısını eğit
4. **Model Checkpoint**: Çıkarım için eğitilmiş model ağırlıklarını kaydet
5. **Değerlendirme**: Görülmemiş veri üzerinde test et ve performans analitiği oluştur

### Teknik Göstergeler

- **RSI (14)**: Momentum analizi için Göreceli Güç Endeksi
- **SMA (20, 50)**: Trend belirleme için Basit Hareketli Ortalamalar
- **ATR (14)**: Volatilite ölçümü için Ortalama Gerçek Aralık
- **MA Eğimi**: Trend gücü için hareketli ortalama türevi

### Ödül Fonksiyonu

Aracı, işlemler stop-loss veya take-profit seviyelerine ulaştığında gerçekleşen kar/zarara dayalı ödüller alır, bu da riski yönetirken karlı ticaret stratejilerini teşvik eder.

---

## 🎯 Gelecek Geliştirmeler

- [ ] Çoklu döviz çifti desteği (GBP/USD, USD/JPY, vb.)
- [ ] Gelişmiş risk yönetimi stratejileri
- [ ] Broker API'leri ile gerçek zamanlı ticaret entegrasyonu
- [ ] Birden fazla RL algoritmasını birleştiren ensemble modeller
- [ ] Daha iyi özellik çıkarımı için attention tabanlı sinir mimarileri
- [ ] Birden fazla ticaret stratejisinde portföy optimizasyonu
- [ ] Canlı piyasa verisi entegrasyonu
- [ ] Web tabanlı izleme panosu

---

## 📝 Lisans

Bu proje MIT Lisansı altında lisanslanmıştır - detaylar için [LICENSE](LICENSE) dosyasına bakın.

---

## 👨‍💻 Yazar Hakkında

**Nurettin Mutlu Tüver** - Yapay Zeka ve Veri Bilimi Uzmanı

Derin öğrenme, pekiştirmeli öğrenme, siber güvenlik ve nicel ticaret sistemleri konusunda uzmanlaşmış tutkulu bir yapay zeka mühendisiyim. Bu proje aşağıdaki alanlardaki uzmanlığımı göstermektedir:

- **Yapay Zeka**: Gelişmiş RL algoritmaları ve sinir ağı mimarileri
- **Makine Öğrenmesi**: Derin öğrenme, bilgisayarla görme ve NLP uygulamaları
- **Siber Güvenlik ve Kriptoloji**: Güvenli sistem tasarımı ve kriptografik implementasyonlar
- **Yazılım Mühendisliği**: Temiz kod, modüler tasarım ve en iyi uygulamalar
- **Finansal Teknoloji**: Algoritmik ticaret ve nicel analiz
- **Veri Bilimi**: İstatistiksel analiz, görselleştirme ve gelişmiş analitik

### 🔗 Benimle İletişime Geçin

- 🌐 [GitHub Portfolio](https://github.com/MUTLU234)
- 💼 [LinkedIn](https://www.linkedin.com/in/nurettin-mutlu-tüver)
- 📧 [E-posta](mailto:mutlutuver@gmail.com)

---

## 🙏 Teşekkürler

- Sağlam RL implementasyonları için **Stable-Baselines3**
- Ortam çerçevesi için **OpenAI Gym**
- Teknik analiz araçları için **Pandas-TA**
- Derin öğrenme yetenekleri için **TensorFlow/PyTorch**

---

## ⚠️ Sorumluluk Reddi

**Bu proje yalnızca eğitim ve araştırma amaçlıdır.** Finansal enstrümanlarla ticaret önemli risk taşır. Bu repository'deki stratejiler ve modeller, kapsamlı test, risk yönetimi ve profesyonel finansal tavsiye olmadan canlı ticaret için kullanılmamalıdır. Geçmiş performans gelecekteki sonuçları garanti etmez.

---

<div align="center">

**⭐ Bu projeyi faydalı bulduysanız, lütfen yıldız vermeyi düşünün!**

❤️ ve 🤖 ile Nurettin Mutlu Tüver tarafından yapılmıştır

</div>
