"""
model_egitimi.py  -  Metin temsili + model eğitimi + karşılaştırma
==================================================================

Çalıştırma (önce kesifsel_analiz.py çalışmış olmalı):   python kodlar/model_egitimi.py

Ne yapar?
1. veri/temiz_veri.csv dosyasını okur (kesifsel_analiz.py üretir).
2. Veriyi %80 eğitim / %20 test olarak böler (sınıf oranları korunur).
3. Metinleri sayıya çevirmek için 2 yöntem dener:
     - Bag of Words (BoW)  : kelime kaç kez geçti?
     - TF-IDF              : kelime bu yorumda sık ama tüm veride nadir mi?
4. Her temsille 3 algoritma eğitir:
     - Multinomial Naive Bayes  (olasılık tabanlı, çok hızlı)
     - Lojistik Regresyon       (doğrusal, olasılık verir)
     - Doğrusal SVM (LinearSVC) (sınıfları en geniş marjla ayıran doğru)
   Toplam 2 x 3 = 6 model.
5. Ek deney: en iyi model stemming OLMADAN da eğitilir (stemming işe yarıyor mu?).
6. Accuracy, Precision, Recall, F1 hesaplar, tabloları ve grafikleri kaydeder.
7. 6 modelin hepsini modeller/ klasörüne kaydeder (web sitesinde seçilebilsinler);
   en iyisi modeller/model_bilgisi.json içinde belirtilir.
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             precision_recall_curve, recall_score, roc_curve,
                             average_precision_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

KOK = Path(__file__).resolve().parent.parent
TEMIZ_VERI = KOK / "veri" / "temiz_veri.csv"
GRAFIK = KOK / "ciktilar" / "grafikler"
SONUC = KOK / "ciktilar" / "sonuclar"
MODEL_KLASORU = KOK / "modeller"


def dosya_adi(temsil, model_adi):
    """Örn: ('TF-IDF', 'Lojistik Regresyon') -> 'tfidf_lojistik_regresyon.joblib'"""
    kisa = {"Naive Bayes": "naive_bayes", "Lojistik Regresyon": "lojistik_regresyon",
            "SVM (LinearSVC)": "svm"}
    return f"{temsil.lower().replace('-', '')}_{kisa[model_adi]}.joblib"

SIRA = ["olumlu", "notr", "olumsuz"]
RASTGELE = 42  # aynı sonuçları tekrar alabilmek için sabit tohum (seed)


# ---------------------------------------------------------------- Temsiller
# ngram_range=(1, 2): tek kelimeler + ikili kelime grupları ("değil güzel",
#   "hiç beğen" gibi). İkili gruplar olumsuzluğu yakalamaya yardım eder.
# min_df=3: 3'ten az yorumda geçen kelimeler atılır (yazım hataları, gürültü).
# max_features=100000: en sık 100 bin özellik tutulur (bellek/hız için).
def temsil_olustur(ad):
    ortak = dict(ngram_range=(1, 2), min_df=3, max_features=100_000)
    if ad == "BoW":
        return CountVectorizer(**ortak)
    return TfidfVectorizer(sublinear_tf=True, **ortak)


# ---------------------------------------------------------------- Modeller
def model_olustur(ad):
    if ad == "Naive Bayes":
        return MultinomialNB(alpha=0.5)
    if ad == "Lojistik Regresyon":
        return LogisticRegression(C=2.0, max_iter=2000)
    return LinearSVC(C=0.3)


TEMSILLER = ["BoW", "TF-IDF"]
MODELLER = ["Naive Bayes", "Lojistik Regresyon", "SVM (LinearSVC)"]


def roc_hesapla(y_gercek, skorlar, siniflar):
    """
    Çok sınıflı ROC: her sınıf için 'bu sınıf mı, değil mi?' (one-vs-rest) eğrisi.
    Site için eğri 60 noktaya indirilir. AUC = eğrinin altındaki alan (1 = mükemmel, 0,5 = yazı-tura).
    """
    sonuc = {}
    izgara = np.linspace(0, 1, 60)
    for i, sinif in enumerate(siniflar):
        fpr, tpr, _ = roc_curve((np.asarray(y_gercek) == sinif).astype(int), skorlar[:, i])
        y_ikili = (np.asarray(y_gercek) == sinif).astype(int)
        prec, rec, _ = precision_recall_curve(y_ikili, skorlar[:, i])
        # recall azalan sırada geldiği için çeviriyoruz; her recall için en iyi precision
        prec_izgara = [float(prec[rec >= r].max()) for r in izgara]
        sonuc[sinif] = {"auc": round(float(auc(fpr, tpr)), 4),
                        "fpr": izgara.round(3).tolist(),
                        "tpr": np.interp(izgara, fpr, tpr).round(4).tolist(),
                        "ap": round(float(average_precision_score(y_ikili, skorlar[:, i])), 4),
                        "recall": izgara.round(3).tolist(),
                        "precision": np.round(prec_izgara, 4).tolist()}
    return sonuc


def ogrenme_egrisi(anahtar, egitim, test):
    """
    Öğrenme eğrisi: model eğitim verisinin %5, %10, ... %100'ü ile eğitilince
    test başarısı nasıl değişiyor? Eğri düzleşiyorsa daha fazla veri az fayda sağlar.
    """
    sonuc = []
    for oran in [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
        parca = egitim.sample(frac=oran, random_state=RASTGELE) if oran < 1 else egitim
        pipe = Pipeline([("temsil", temsil_olustur(anahtar[0])), ("model", model_olustur(anahtar[1]))])
        pipe.fit(parca["islenmis"], parca["etiket"])
        sonuc.append({"oran": oran, "yorum_sayisi": len(parca),
                      "egitim_f1": round(f1_score(parca["etiket"], pipe.predict(parca["islenmis"]), average="macro"), 4),
                      "test_f1": round(f1_score(test["etiket"], pipe.predict(test["islenmis"]), average="macro"), 4)})
        print(f"  öğrenme eğrisi %{oran * 100:.0f}: test F1 = {sonuc[-1]['test_f1']}")
    return sonuc


def guven_histogrami(pipe, test):
    olas = pipe.predict_proba(test["islenmis"])
    tahmin = np.array(pipe.classes_)[olas.argmax(axis=1)]
    guven = olas.max(axis=1)
    dogru = tahmin == test["etiket"].values
    araliklar = np.linspace(1 / 3, 1, 21)
    return {"araliklar": araliklar.round(3).tolist(),
            "dogru": np.histogram(guven[dogru], araliklar)[0].tolist(),
            "yanlis": np.histogram(guven[~dogru], araliklar)[0].tolist()}


def degerlendir(y_gercek, y_tahmin):
    """Çok sınıflı problemde 'macro' ortalama: 3 sınıfın skorlarının düz ortalaması."""
    return {
        "Accuracy": accuracy_score(y_gercek, y_tahmin),
        "Precision": precision_score(y_gercek, y_tahmin, average="macro"),
        "Recall": recall_score(y_gercek, y_tahmin, average="macro"),
        "F1": f1_score(y_gercek, y_tahmin, average="macro"),
    }


def main():
    GRAFIK.mkdir(parents=True, exist_ok=True)
    SONUC.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TEMIZ_VERI, encoding="utf-8-sig").dropna(subset=["islenmis"])
    print(f"Veri: {len(df)} yorum")

    # Eğitim / test bölmesi (stratify: her iki parçada sınıf oranları aynı)
    egitim, test = train_test_split(df, test_size=0.2, random_state=RASTGELE,
                                    stratify=df["etiket"])
    print(f"Eğitim: {len(egitim)}  Test: {len(test)}")

    # ------------------------------------------------ 6 modeli eğit ve ölç
    satirlar, pipeline_lar, roc_bilgi = [], {}, {}
    for temsil in TEMSILLER:
        for model_adi in MODELLER:
            pipe = Pipeline([("temsil", temsil_olustur(temsil)),
                             ("model", model_olustur(model_adi))])
            bas = time.time()
            pipe.fit(egitim["islenmis"], egitim["etiket"])
            sure = time.time() - bas
            tahmin = pipe.predict(test["islenmis"])
            skor = degerlendir(test["etiket"], tahmin)
            satirlar.append({"Temsil": temsil, "Model": model_adi, **skor,
                             "Eğitim süresi (sn)": round(sure, 1)})
            pipeline_lar[(temsil, model_adi)] = (pipe, tahmin)
            # ROC eğrisi için her sınıfın skoru (olasılık ya da SVM karar skoru)
            skorlar = (pipe.predict_proba(test["islenmis"]) if hasattr(pipe, "predict_proba")
                       else pipe.decision_function(test["islenmis"]))
            roc_bilgi[(temsil, model_adi)] = roc_hesapla(test["etiket"], skorlar, list(pipe.classes_))
            print(f"{temsil:7s} + {model_adi:20s}  F1={skor['F1']:.4f}  "
                  f"Acc={skor['Accuracy']:.4f}  ({sure:.1f} sn)")

    tablo = pd.DataFrame(satirlar).sort_values("F1", ascending=False)
    tablo.to_csv(SONUC / "model_karsilastirma.csv", index=False, encoding="utf-8-sig")
    print("\n", tablo.round(4).to_string(index=False))

    en_iyi = tablo.iloc[0]
    en_iyi_anahtar = (en_iyi["Temsil"], en_iyi["Model"])
    en_iyi_pipe, en_iyi_tahmin = pipeline_lar[en_iyi_anahtar]
    print(f"\nEn iyi model: {en_iyi_anahtar}  (macro F1 = {en_iyi['F1']:.4f})")

    # Sınıf bazında ayrıntılı rapor
    rapor = classification_report(test["etiket"], en_iyi_tahmin, labels=SIRA, digits=4)
    print(rapor)
    (SONUC / "en_iyi_model_raporu.txt").write_text(
        f"En iyi model: {en_iyi_anahtar[0]} + {en_iyi_anahtar[1]}\n\n{rapor}",
        encoding="utf-8")

    # ------------------------------------------------ Grafik: karşılaştırma
    # Skorlar birbirine çok yakın olduğu için eksen 0.75'ten başlatıldı
    # (farklar görünsün diye). Her çubuğun ucuna değer yazılır.
    sirali = tablo.sort_values("F1")
    etiketler = sirali["Temsil"] + " + " + sirali["Model"]
    renkler = ["#264653" if i == len(sirali) - 1 else "#a8b5bf" for i in range(len(sirali))]
    plt.figure(figsize=(9, 4.5))
    plt.barh(etiketler, sirali["F1"], color=renkler)
    for y, (f1, acc) in enumerate(zip(sirali["F1"], sirali["Accuracy"])):
        plt.text(f1 + 0.0007, y, f"F1={f1:.3f}  Acc={acc:.3f}", va="center", fontsize=9)
    plt.xlim(0.75, 0.82)
    plt.xlabel("Macro F1 (test verisi)  -  eksen 0.75'ten başlıyor")
    plt.title("Model karşılaştırması (koyu renk = en iyi model)")
    plt.tight_layout()
    plt.savefig(GRAFIK / "5_model_karsilastirma.png", dpi=150)
    plt.close()

    # Sitedeki "rastgele gerçek yorum" butonu için: en iyi modelin TEST verisinden
    # 1500 yorum için tahmini (model bu yorumları eğitimde görmedi, sonuç dürüst)
    olas = en_iyi_pipe.predict_proba(test["islenmis"])
    test_ornek = test[["yorum", "etiket"]].assign(
        tahmin=en_iyi_tahmin, **{f"p_{s}": olas[:, i].round(3) for i, s in enumerate(en_iyi_pipe.classes_)})
    test_ornek.sample(1500, random_state=5).to_csv(SONUC / "test_ornekleri.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------ Grafik: karışıklık matrisi
    cm = confusion_matrix(test["etiket"], en_iyi_tahmin, labels=SIRA)
    fig, eks = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SIRA,
                yticklabels=SIRA, ax=eks[0], cbar=False)
    eks[0].set_title("Karışıklık matrisi (adet)")
    cm_oran = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_oran, annot=True, fmt=".2f", cmap="Blues", xticklabels=SIRA,
                yticklabels=SIRA, ax=eks[1], cbar=False)
    eks[1].set_title("Karışıklık matrisi (satır oranı = recall)")
    for ax in eks:
        ax.set_xlabel("Tahmin edilen")
        ax.set_ylabel("Gerçek")
    fig.suptitle(f"En iyi model: {en_iyi_anahtar[0]} + {en_iyi_anahtar[1]}")
    plt.tight_layout()
    plt.savefig(GRAFIK / "6_karisiklik_matrisi.png", dpi=150)
    plt.close()

    # ------------------------------------------------ Ek deney: stemming etkisi
    pipe_kok_yok = Pipeline([("temsil", temsil_olustur(en_iyi_anahtar[0])),
                             ("model", model_olustur(en_iyi_anahtar[1]))])
    egitim_ky = egitim.dropna(subset=["islenmis_kok_yok"])
    test_ky = test.dropna(subset=["islenmis_kok_yok"])
    pipe_kok_yok.fit(egitim_ky["islenmis_kok_yok"], egitim_ky["etiket"])
    skor_ky = degerlendir(test_ky["etiket"], pipe_kok_yok.predict(test_ky["islenmis_kok_yok"]))
    stem_tablo = pd.DataFrame([
        {"Ön işleme": "Stemming VAR", **{k: en_iyi[k] for k in skor_ky}},
        {"Ön işleme": "Stemming YOK", **skor_ky},
    ])
    stem_tablo.to_csv(SONUC / "stemming_deneyi.csv", index=False, encoding="utf-8-sig")
    print("Stemming deneyi:\n", stem_tablo.round(4).to_string(index=False))

    # ------------------------------------------------ En etkili kelimeler
    # Doğrusal modellerde her kelimenin her sınıf için bir ağırlığı vardır.
    # Büyük pozitif ağırlık = o kelime o sınıfa doğru iter.
    model = en_iyi_pipe.named_steps["model"]
    kelimeler = np.array(en_iyi_pipe.named_steps["temsil"].get_feature_names_out())
    agirlik = model.coef_ if hasattr(model, "coef_") else model.feature_log_prob_
    if not hasattr(model, "coef_"):
        agirlik = agirlik - agirlik.mean(axis=0)  # NB için sınıflar arası fark
    etkili, etkili_agirlik = {}, {}
    fig, eks = plt.subplots(1, 3, figsize=(15, 5))
    renk = {"olumlu": "#2a9d8f", "notr": "#8d99ae", "olumsuz": "#e76f51"}
    for ax, sinif in zip(eks, SIRA):
        i = list(model.classes_).index(sinif)
        en_ust = np.argsort(agirlik[i])[-15:]
        etkili[sinif] = kelimeler[en_ust][::-1].tolist()
        en_ust25 = np.argsort(agirlik[i])[-25:][::-1]
        etkili_agirlik[sinif] = [[kelimeler[j], round(float(agirlik[i][j]), 3)] for j in en_ust25]
        ax.barh(kelimeler[en_ust], agirlik[i][en_ust], color=renk[sinif])
        ax.set_title(f"'{sinif}' sınıfını en çok belirleyen 15 ifade")
        ax.set_xlabel("Model ağırlığı")
    plt.tight_layout()
    plt.savefig(GRAFIK / "7_etkili_kelimeler.png", dpi=150)
    plt.close()

    # ------------------------------------------------ 6 modeli de kaydet
    # Web sitesinde 6 modelden biri seçilip yeni metin denenebilsin diye her
    # model TÜM veriyle (eğitim + test) yeniden eğitilip kaydedilir.
    # LinearSVC olasılık (yüzde) vermez; CalibratedClassifierCV ile sarılır.
    # Bu, tahmin edilen sınıfı neredeyse hiç değiştirmez, skoru olasılığa çevirir.
    MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
    modeller_bilgi = []
    for _, satir in tablo.iterrows():
        temsil, model_adi = satir["Temsil"], satir["Model"]
        son_model = model_olustur(model_adi)
        if not hasattr(son_model, "predict_proba"):
            son_model = CalibratedClassifierCV(son_model, cv=3)
        son_pipe = Pipeline([("temsil", temsil_olustur(temsil)), ("model", son_model)])
        son_pipe.fit(df["islenmis"], df["etiket"])
        dosya = MODEL_KLASORU / dosya_adi(temsil, model_adi)
        joblib.dump(son_pipe, dosya, compress=3)
        # Bu modelin TEST verisindeki karışıklık matrisi (site için)
        _, test_tahmin = pipeline_lar[(temsil, model_adi)]
        cm_m = confusion_matrix(test["etiket"], test_tahmin, labels=SIRA).tolist()
        modeller_bilgi.append({
            "temsil": temsil, "model": model_adi, "dosya": dosya.name,
            "test_skorlari": {k: round(float(satir[k]), 4)
                              for k in ["Accuracy", "Precision", "Recall", "F1"]},
            "karisiklik_matrisi": cm_m,
            "egitim_suresi": float(satir["Eğitim süresi (sn)"]),
            "roc": roc_bilgi[(temsil, model_adi)],
            # Sınıf bazında precision / recall / f1
            "sinif_skorlari": {k: {o: round(v[o], 4) for o in ["precision", "recall", "f1-score"]}
                               for k, v in classification_report(
                                   test["etiket"], test_tahmin, labels=SIRA,
                                   output_dict=True).items() if k in SIRA},
        })
        print(f"Kaydedildi: {dosya.name} ({dosya.stat().st_size / 1e6:.1f} MB)")

    bilgi = {
        "en_iyi": {"temsil": en_iyi_anahtar[0], "model": en_iyi_anahtar[1],
                   "dosya": dosya_adi(*en_iyi_anahtar)},
        "egitim_boyutu": len(egitim), "test_boyutu": len(test),
        "siniflar": SIRA,
        "modeller": modeller_bilgi,           # F1'e göre büyükten küçüğe sıralı
        "etkili_kelimeler": etkili,
        "etkili_agirlik": etkili_agirlik,
        # En iyi modelin test verisindeki "emin olma" (en yüksek olasılık) dağılımı:
        # doğru ve yanlış tahminler için ayrı ayrı 20 aralıklı histogram
        "guven_hist": guven_histogrami(en_iyi_pipe, test),
        "ogrenme_egrisi": ogrenme_egrisi(en_iyi_anahtar, egitim, test),
        # En iyi modelin test verisinde YANLIŞ bildiği örnekler (hata analizi için)
        "hatali_ornekler": test.assign(tahmin=en_iyi_tahmin)
            .query("tahmin != etiket").sample(60, random_state=1)
            [["yorum", "etiket", "tahmin"]].to_dict("records"),
        "stemming_deneyi": stem_tablo.round(4).to_dict("records"),
    }
    (KOK / "modeller" / "model_bilgisi.json").write_text(
        json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
