# Sinir Ağlarıyla Döviz Kuru Tahmini

Euro/dolar ve euro/yen kurunun bir sonraki iş günündeki değerini iki farklı sinir ağıyla tahmin eden ve sonuçlarını karşılaştıran Python projesi.

![Euro/dolar tahminleri](docs/usd-tahmin.png)

![Euro/yen tahminleri](docs/jpy-tahmin.png)

## Modeller

| Model | Yapı |
|---|---|
| Geri yayılımlı ağ (BP) | 64 ve 32 nöronlu iki gizli katman |
| LSTM | 64 ve 32 birimli iki LSTM katmanı |

İki model de günün kurunu alıp ertesi iş gününün kurunu tahmin eder. Ayrıca yen kurunun 5 iş günü sonra %0,5'ten fazla artıp artmayacağını tahmin eden bir sınıflandırma modeli var. Bu model hareketli ortalama, momentum, oynaklık ve geçmiş günlerin kurunu kullanır, sınıf dengesizliğini SMOTE ile azaltır.

## Veri

Avrupa Merkez Bankası'nın (ECB) günlük referans kurları: 2 Ocak 2020 - 9 Mayıs 2025, her kur için 1.372 iş günü.

## Sonuçlar

Son 275 iş günündeki ortalama hata. "Bugünün kuru" satırı, yarınki kuru bugünkü kurla aynı kabul eden basit yöntemdir ve karşılaştırma için eklenmiştir.

| Yöntem | Euro/dolar | Euro/yen |
|---|---|---|
| Geri yayılımlı ağ | %0,33 | %0,51 |
| LSTM | %0,33 | %0,82 |
| Bugünün kuru | %0,33 | %0,50 |

Geri yayılımlı ağ ilk %80'lik bölümle, LSTM verinin tamamıyla eğitildi.

## Dosyalar

| Dosya | Ne yapar? |
|---|---|
| `main.py` | Modelleri eğitir, karşılaştırır ve grafikleri çizer |
| `models/bp_model.py` | Geri yayılımlı ağ |
| `models/advanced_model.py` | LSTM |
| `models/*.keras` | Eğitilmiş modeller |
| `utils/preprocessing.py` | Veri hazırlığı ve 5 günlük sınıflandırma modeli |
| `dataset/` | Kur verileri |

## Kullanılan teknolojiler

Python, TensorFlow/Keras, scikit-learn, imbalanced-learn, Pandas, NumPy, Matplotlib

## Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

Grafikler sırayla açılır, program her grafik penceresi kapatılınca devam eder.
