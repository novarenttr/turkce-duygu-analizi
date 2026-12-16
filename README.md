# Türkçe E-Ticaret Yorumlarında Duygu Analizi

İşletme Analitiği dönem projesi (2026-2027 Güz) · Proje 2: Doğal Dil İşleme (NLP)

Türkçe ürün yorumlarını **olumlu / nötr / olumsuz** olarak sınıflandıran bir makine öğrenmesi
projesi ve bunu kullanan bir web sitesi (Streamlit).

## Veri seti
**TRSAv1**: Türk e-ticaret sitelerinden toplanmış 150.000 ürün yorumu (50 bin olumlu, 50 bin olumsuz, 50 bin nötr).

- Kaynak: https://github.com/maydogan23/TRSAv1-Dataset
- Makale: Aydoğan, M., & Kocaman, V. (2023). TRSAv1: A new benchmark dataset for classifying user reviews
  on Turkish e-commerce websites. *Journal of Information Science, 49*(6), 1711–1725.
  https://doi.org/10.1177/01655515221074328

## Sonuçlar (test verisi, 27.324 yorum)
| Temsil | Model | Accuracy | Macro F1 |
|---|---|---|---|
| **TF-IDF** | **Lojistik Regresyon** | **0.797** | **0.795** |
| TF-IDF | SVM (LinearSVC) | 0.796 | 0.794 |
| TF-IDF | Naive Bayes | 0.794 | 0.792 |
| BoW | Naive Bayes | 0.793 | 0.792 |
| BoW | Lojistik Regresyon | 0.782 | 0.780 |
| BoW | SVM (LinearSVC) | 0.780 | 0.778 |

## Klasör yapısı
```
veri/TRSAv1.csv              ham veri
kodlar/on_isleme.py             temizleme, tokenization, stop words, stemming
kodlar/kesifsel_analiz.py                   veri temizliği + keşifsel veri analizi (grafikler)
kodlar/model_egitimi.py         BoW / TF-IDF x 3 algoritma = 6 model, karşılaştırma, kaydetme
kodlar/tahmin.py                yeni metinlerde tahmin
app.py                       web sitesi (Streamlit)
modeller/                      kaydedilmiş 6 model + model_bilgisi.json (en iyisi hangisi)
ciktilar/grafikler/             grafikler
ciktilar/sonuclar/             tablolar ve özetler
```

## Çalıştırma
```bash
pip install -r requirements.txt
python kodlar/kesifsel_analiz.py               # 1) temizleme + EDA          (~1 dk)
python kodlar/model_egitimi.py     # 2) model eğitimi             (~5 dk)
python kodlar/rapor_grafikleri.py  # 3) rapordaki ek grafikler
python kodlar/tahmin.py            # 4) örnek yeni yorumlar
python kodlar/tahmin.py "kargo geç geldi ama ürün güzel"
streamlit run app.py            # 5) web sitesi -> http://localhost:8501
```

## Ücretsiz siteye yükleme (Streamlit Community Cloud)
1. https://share.streamlit.io adresine GitHub hesabıyla giriş yap.
2. **Create app** → bu depoyu seç → Branch: `main` → Main file path: `app.py` → **Deploy**.
3. Birkaç dakika sonra `https://<isim>.streamlit.app` adresinde site açılır.
