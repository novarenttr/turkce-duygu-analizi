"""
kesifsel_analiz.py  -  Veri temizleme + Keşifsel Veri Analizi (EDA)
=======================================================

Çalıştırma (proje klasöründen):   python kodlar/kesifsel_analiz.py

Ne yapar?
1. Ham veriyi (veri/TRSAv1.csv) okur.
2. Eksik, boş ve tekrar eden yorumları inceler ve temizler.
3. Ön işleme uygular (on_isleme.py) ve sonucu veri/temiz_veri.csv olarak kaydeder.
4. Grafikler çizer (ciktilar/grafikler/):
   - sınıf dağılımı, metin uzunlukları, en sık kelimeler, kelime bulutları
5. Sayısal özeti ciktilar/sonuclar/kesifsel_analiz_ozeti.txt dosyasına yazar.
"""

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # ekran olmadan grafik kaydetmek için
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

from on_isleme import on_isle, stop_word_cikar, temizle, tokenize

KOK = Path(__file__).resolve().parent.parent      # proje ana klasörü
HAM_VERI = KOK / "veri" / "TRSAv1.csv"
TEMIZ_VERI = KOK / "veri" / "temiz_veri.csv"
GRAFIK = KOK / "ciktilar" / "grafikler"
SONUC = KOK / "ciktilar" / "sonuclar"

# İngilizce etiketleri Türkçeye çeviriyoruz
ETIKET = {"Positive": "olumlu", "Negative": "olumsuz", "Neutral": "notr"}
RENK = {"olumlu": "#2a9d8f", "notr": "#8d99ae", "olumsuz": "#e76f51"}
SIRA = ["olumlu", "notr", "olumsuz"]

ozet = []  # rapora girecek satırlar


def yaz(satir=""):
    print(satir)
    ozet.append(str(satir))


def main():
    GRAFIK.mkdir(parents=True, exist_ok=True)
    SONUC.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1. Okuma
    df = pd.read_csv(HAM_VERI, encoding="utf-8-sig")
    yaz(f"Ham veri boyutu: {df.shape[0]} satır, {df.shape[1]} sütun {list(df.columns)}")
    df = df.rename(columns={"review": "yorum", "score": "etiket"})
    df["etiket"] = df["etiket"].map(ETIKET)

    # --------------------------------------------- 2. Eksik / hatalı / tekrar
    yaz(f"Eksik değer sayısı:\n{df.isna().sum().to_string()}")
    df = df.dropna(subset=["yorum", "etiket"])

    df["temiz"] = df["yorum"].apply(temizle)
    bos = (df["temiz"].str.len() == 0).sum()
    yaz(f"Temizlik sonrası boş kalan yorum (sadece emoji/sayı vb.): {bos}")
    df = df[df["temiz"].str.len() > 0]

    # Aynı (temizlenmiş) yorum birden fazla kez geçiyorsa:
    #  - etiketi hep aynıysa  -> tek kopya bırakılır
    #  - farklı etiketlerle geçiyorsa -> çelişkili olduğu için tamamen atılır
    etiket_sayisi = df.groupby("temiz")["etiket"].nunique()
    celiskili = etiket_sayisi[etiket_sayisi > 1].index
    yaz(f"Farklı etiketlerle tekrar eden (çelişkili) metin sayısı: {len(celiskili)}")
    df = df[~df["temiz"].isin(celiskili)]
    once = len(df)
    df = df.drop_duplicates(subset=["temiz"])
    yaz(f"Silinen tekrar eden yorum sayısı: {once - len(df)}")
    yaz(f"Temiz veri boyutu: {len(df)} yorum")

    # ------------------------------------------------------ 3. Ön işleme
    print("Ön işleme uygulanıyor (stemming dahil), biraz sürebilir...")
    df["islenmis"] = df["yorum"].apply(on_isle)              # stemming var
    df["islenmis_kok_yok"] = df["yorum"].apply(lambda m: on_isle(m, stemming=False))
    df = df[df["islenmis"].str.len() > 0]
    df[["yorum", "etiket", "temiz", "islenmis", "islenmis_kok_yok"]].to_csv(
        TEMIZ_VERI, index=False, encoding="utf-8-sig")
    yaz(f"Ön işleme sonrası kalan yorum: {len(df)}  -> {TEMIZ_VERI.name} kaydedildi")

    # ------------------------------------------------------ 4. Sınıf dağılımı
    dagilim = df["etiket"].value_counts().reindex(SIRA)
    yaz(f"Sınıf dağılımı:\n{dagilim.to_string()}")
    yaz(f"Sınıf oranları (%):\n{(dagilim / len(df) * 100).round(1).to_string()}")

    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="etiket", order=SIRA, hue="etiket",
                       palette=RENK, legend=False)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    plt.title("Sınıf dağılımı")
    plt.xlabel("Duygu")
    plt.ylabel("Yorum sayısı")
    plt.tight_layout()
    plt.savefig(GRAFIK / "1_sinif_dagilimi.png", dpi=150)
    plt.close()

    # ------------------------------------------------------ 5. Metin uzunlukları
    df["kelime_sayisi"] = df["temiz"].str.split().str.len()
    df["karakter_sayisi"] = df["yorum"].str.len()
    yaz("Kelime sayısı istatistikleri (sınıfa göre):")
    yaz(df.groupby("etiket")["kelime_sayisi"].describe().reindex(SIRA).round(1).to_string())
    yaz("Karakter sayısı istatistikleri (sınıfa göre):")
    yaz(df.groupby("etiket")["karakter_sayisi"].describe().reindex(SIRA).round(1).to_string())

    fig, eks = plt.subplots(1, 2, figsize=(11, 4))
    for etiket in SIRA:
        sns.histplot(df.loc[df["etiket"] == etiket, "kelime_sayisi"].clip(upper=80),
                     bins=40, ax=eks[0], color=RENK[etiket], label=etiket,
                     element="step", fill=False)
    eks[0].set_title("Kelime sayısı dağılımı (80+ kırpıldı)")
    eks[0].set_xlabel("Kelime sayısı")
    eks[0].set_ylabel("Yorum sayısı")
    eks[0].legend()
    sns.boxplot(data=df, x="etiket", y="kelime_sayisi", order=SIRA, hue="etiket",
                palette=RENK, legend=False, showfliers=False, ax=eks[1])
    eks[1].set_title("Sınıflara göre kelime sayısı (aykırılar gizli)")
    eks[1].set_xlabel("Duygu")
    eks[1].set_ylabel("Kelime sayısı")
    plt.tight_layout()
    plt.savefig(GRAFIK / "2_metin_uzunlugu.png", dpi=150)
    plt.close()

    # ------------------------------------------------------ 6. Kelime sıklıkları
    # Burada stemming uygulanmamış (okunabilir) kelimeleri sayıyoruz.
    tum_sayac = Counter()
    sinif_sayac = {}
    for etiket in SIRA:
        sayac = Counter()
        for metin in df.loc[df["etiket"] == etiket, "temiz"]:
            sayac.update(stop_word_cikar(tokenize(metin)))
        sinif_sayac[etiket] = sayac
        tum_sayac.update(sayac)
    yaz(f"Farklı kelime (kelime dağarcığı) sayısı: {len(tum_sayac)}")
    yaz("Tüm veride en sık 20 kelime: " +
        ", ".join(f"{k}({v})" for k, v in tum_sayac.most_common(20)))

    fig, eks = plt.subplots(1, 3, figsize=(15, 5))
    for ax, etiket in zip(eks, SIRA):
        en_sik = sinif_sayac[etiket].most_common(15)
        kelimeler, sayilar = zip(*en_sik)
        ax.barh(kelimeler[::-1], sayilar[::-1], color=RENK[etiket])
        ax.set_title(f"{etiket}: en sık 15 kelime")
        ax.set_xlabel("Frekans")
        yaz(f"{etiket} en sık 15: " + ", ".join(f"{k}({v})" for k, v in en_sik))
    plt.tight_layout()
    plt.savefig(GRAFIK / "3_en_sik_kelimeler.png", dpi=150)
    plt.close()

    # ------------------------------------------------------ 7. Kelime bulutları
    fig, eks = plt.subplots(1, 3, figsize=(16, 5))
    for ax, etiket in zip(eks, SIRA):
        bulut = WordCloud(width=600, height=400, background_color="white",
                          max_words=80, colormap="viridis", random_state=42)
        bulut.generate_from_frequencies(sinif_sayac[etiket])
        ax.imshow(bulut, interpolation="bilinear")
        ax.set_title(etiket, fontsize=14)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(GRAFIK / "4_kelime_bulutlari.png", dpi=150)
    plt.close()

    # ------------------------------------------------------ 8. Site için özet veri
    # Web sitesi 47 MB'lık temiz veriyi yüklemesin diye grafikler için gereken
    # özet bilgiler küçük bir JSON dosyasına yazılır.
    kok_sayac = Counter()
    for metin in df["islenmis"]:
        kok_sayac.update(metin.split())
    ham_kelime = Counter()
    for metin in df["temiz"]:
        ham_kelime.update(tokenize(metin))
    ornekler = {e: df[df["etiket"] == e].sample(150, random_state=1)[
        ["yorum", "temiz", "islenmis"]].to_dict("records") for e in SIRA}
    uzunluk_hist = {e: df.loc[df["etiket"] == e, "kelime_sayisi"].clip(upper=60)
                    .value_counts().sort_index().to_dict() for e in SIRA}
    # İkili kelime grupları (bigram): stop word'ler çıkarıldıktan sonra yan yana gelen kelimeler
    bigram = {}
    for e in SIRA:
        sayac = Counter()
        for metin in df.loc[df["etiket"] == e, "temiz"]:
            t = stop_word_cikar(tokenize(metin))
            sayac.update(" ".join(ikili) for ikili in zip(t, t[1:]))
        bigram[e] = sayac.most_common(30)

    # Sitedeki "yorum gezgini" için her sınıftan 3000 rastgele yorum
    df.groupby("etiket").sample(3000, random_state=7)[["etiket", "yorum", "kelime_sayisi"]] \
        .to_csv(SONUC / "ornek_yorumlar.csv", index=False, encoding="utf-8-sig")

    site = {
        "bigram": bigram,
        "ham_satir": 150000, "temiz_satir": int(len(df)),
        "temizlik": {"eksik": 0, "bos": int(bos), "celiskili": int(len(celiskili)),
                     "tekrar": int(once - len(df))},
        "sinif_sayilari": {e: int(dagilim[e]) for e in SIRA},
        "uzunluk_ozet": {e: {
            "ort_kelime": round(float(g["kelime_sayisi"].mean()), 1),
            "medyan_kelime": float(g["kelime_sayisi"].median()),
            "maks_kelime": int(g["kelime_sayisi"].max()),
            "ort_karakter": round(float(g["karakter_sayisi"].mean()), 1)}
            for e, g in df.groupby("etiket")},
        "uzunluk_hist": {e: {int(k): int(v) for k, v in h.items()} for e, h in uzunluk_hist.items()},
        "sozluk": {"ham": len(ham_kelime), "stopword_sonrasi": len(tum_sayac),
                   "stemming_sonrasi": len(kok_sayac)},
        "toplam_token": {"ham": int(sum(ham_kelime.values())),
                         "stopword_sonrasi": int(sum(tum_sayac.values()))},
        "en_sik_ham": ham_kelime.most_common(20),
        "en_sik": {e: sinif_sayac[e].most_common(40) for e in SIRA},
        # Sık 300 kelimenin her sınıftaki sayısı (kelime karşılaştırma grafiği için)
        "kelime_sinif": [[k, sinif_sayac["olumlu"][k], sinif_sayac["notr"][k], sinif_sayac["olumsuz"][k]]
                         for k, _ in tum_sayac.most_common(300)],
        "ornekler": ornekler,
    }
    import json
    (SONUC / "ozet_veriler.json").write_text(json.dumps(
        site, ensure_ascii=False, default=str), encoding="utf-8")

    (SONUC / "kesifsel_analiz_ozeti.txt").write_text("\n".join(ozet), encoding="utf-8")
    print("\nEDA tamamlandı. Grafikler:", GRAFIK)


if __name__ == "__main__":
    main()
