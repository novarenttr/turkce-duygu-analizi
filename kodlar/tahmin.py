"""
tahmin.py  -  Eğitilmiş modelle YENİ metinlerin duygusunu tahmin etme
=====================================================================

Kullanım (proje klasöründen):
    python kodlar/tahmin.py                          -> hazır örnek cümleleri dener
    python kodlar/tahmin.py "kargo çok geç geldi"    -> kendi cümleni dener

Sunumda hoca "yeni bir cümleyle dene" derse bu dosya ya da web sitesi kullanılır.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from on_isleme import on_isle

KOK = Path(__file__).resolve().parent.parent
# Hangi modelin en iyi olduğu model_egitimi.py tarafından bu dosyaya yazılır
BILGI = json.loads((KOK / "modeller" / "model_bilgisi.json").read_text(encoding="utf-8"))

# Veri setinde OLMAYAN, bizim yazdığımız yeni örnek yorumlar
ORNEKLER = [
    "Ürün harika, paketleme çok özenliydi, herkese tavsiye ederim",
    "Bir haftada bozuldu, param çöpe gitti, kesinlikle almayın",
    "Fiyatına göre idare eder, ne çok iyi ne çok kötü",
    "Kargo hızlıydı ama ürün fotoğraftakinden biraz küçük",
    "Rengi soldu, iade etmek istiyorum",
    "Kokusu güzel ama kalıcılığı pek yok",
    "Beklediğimden çok daha kaliteli çıktı, bayıldım",
    "Hiç beğenmedim, kumaşı çok ince",
]


def modeli_yukle(dosya=None):
    """dosya verilmezse en iyi model yüklenir. Diğerleri için modeller/ klasörüne bakın,
    örn: modeli_yukle("bow_naive_bayes.joblib")"""
    return joblib.load(KOK / "modeller" / (dosya or BILGI["en_iyi"]["dosya"]))


def tahmin_et(model, metinler):
    """Her metin için tahmin edilen duygu + her sınıfın olasılığını döndürür."""
    islenmis = [on_isle(m) for m in metinler]
    etiketler = model.predict(islenmis)
    olasiliklar = model.predict_proba(islenmis)
    tablo = pd.DataFrame(olasiliklar, columns=model.classes_).round(3)
    tablo.insert(0, "tahmin", etiketler)
    tablo.insert(0, "metin", metinler)
    return tablo


if __name__ == "__main__":
    metinler = sys.argv[1:] or ORNEKLER
    model = modeli_yukle()
    print(f"Model: {BILGI['en_iyi']['temsil']} + {BILGI['en_iyi']['model']}\n")
    sonuc = tahmin_et(model, metinler)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 70)
    print(sonuc.to_string(index=False))
    if not sys.argv[1:]:
        cikti = KOK / "ciktilar" / "sonuclar" / "yeni_metin_tahminleri.csv"
        sonuc.to_csv(cikti, index=False, encoding="utf-8-sig")
        print(f"\nKaydedildi: {cikti}")
