"""
app.py  -  Duygu analizi web arayüzü (Streamlit)
================================================

Bilgisayarda çalıştırma (proje klasöründen):
    streamlit run app.py
Tarayıcıda http://localhost:8501 açılır.

Streamlit Cloud'a yüklenince aynı dosya internette bir site olarak çalışır.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

KOK = Path(__file__).resolve().parent
sys.path.append(str(KOK / "src"))          # src klasöründeki kodları kullanabilmek için
from on_isleme import on_isle, stop_word_cikar, temizle, tokenize  # noqa: E402

GRAFIK = KOK / "outputs" / "figures"
SONUC = KOK / "outputs" / "results"
EMOJI = {"olumlu": "😊", "notr": "😐", "olumsuz": "😞"}
RENK = {"olumlu": "#2a9d8f", "notr": "#8d99ae", "olumsuz": "#e76f51"}

st.set_page_config(page_title="Türkçe Duygu Analizi", page_icon="💬", layout="wide")


@st.cache_resource  # model bir kere yüklenir, her tıklamada tekrar yüklenmez
def modeli_yukle():
    model = joblib.load(KOK / "models" / "duygu_modeli.joblib")
    bilgi = json.loads((KOK / "models" / "model_bilgisi.json").read_text(encoding="utf-8"))
    return model, bilgi


model, bilgi = modeli_yukle()

st.title("💬 Türkçe E-Ticaret Yorumlarında Duygu Analizi")
st.caption(f"Model: {bilgi['temsil']} + {bilgi['model']}  ·  "
           f"Test doğruluğu: %{bilgi['test_skorlari']['Accuracy'] * 100:.1f}  ·  "
           f"Macro F1: {bilgi['test_skorlari']['F1']:.3f}")

sekme1, sekme2, sekme3 = st.tabs(["🔍 Yorum analiz et", "📋 Toplu analiz", "📊 Proje sonuçları"])

# ------------------------------------------------------------- Sekme 1
with sekme1:
    yorum = st.text_area("Bir ürün yorumu yazın:",
                         "Ürün güzel ama kargo çok geç geldi",
                         height=100)
    if st.button("Analiz et", type="primary") and yorum.strip():
        islenmis = on_isle(yorum)
        if not islenmis:
            st.warning("Yorumda analiz edilecek kelime kalmadı. Biraz daha uzun bir yorum deneyin.")
        else:
            olasilik = model.predict_proba([islenmis])[0]
            sonuc = pd.Series(olasilik, index=model.classes_).reindex(["olumlu", "notr", "olumsuz"])
            tahmin = sonuc.idxmax()
            st.markdown(f"## {EMOJI[tahmin]} Tahmin: **{tahmin.upper()}** "
                        f"(%{sonuc.max() * 100:.1f} olasılık)")
            k1, k2, k3 = st.columns(3)
            for kolon, sinif in zip((k1, k2, k3), sonuc.index):
                kolon.metric(f"{EMOJI[sinif]} {sinif}", f"%{sonuc[sinif] * 100:.1f}")
            st.bar_chart(sonuc, color="#264653", horizontal=True)

            with st.expander("Ön işleme adımlarını göster (model metni nasıl görüyor?)"):
                temiz = temizle(yorum)
                st.write("**1-2. Küçük harf + temizleme:**", temiz)
                st.write("**3. Tokenization:**", tokenize(temiz))
                st.write("**4. Stop word çıkarma:**", stop_word_cikar(tokenize(temiz)))
                st.write("**5. Stemming (modele giden metin):**", islenmis)

# ------------------------------------------------------------- Sekme 2
with sekme2:
    st.write("Her satıra bir yorum yazın ya da `yorum` sütunu olan bir CSV yükleyin.")
    metin = st.text_area("Yorumlar (her satıra bir tane):",
                         "Harika ürün, çok memnunum\nİdare eder\nBir daha asla almam",
                         height=130)
    dosya = st.file_uploader("veya CSV yükleyin", type="csv")
    if st.button("Toplu analiz et"):
        if dosya is not None:
            yorumlar = pd.read_csv(dosya)["yorum"].dropna().astype(str).tolist()
        else:
            yorumlar = [s for s in metin.splitlines() if s.strip()]
        islenmis = [on_isle(y) for y in yorumlar]
        tablo = pd.DataFrame(model.predict_proba(islenmis), columns=model.classes_).round(3)
        tablo.insert(0, "tahmin", model.predict(islenmis))
        tablo.insert(0, "yorum", yorumlar)
        st.dataframe(tablo, width="stretch")
        st.bar_chart(tablo["tahmin"].value_counts())
        st.download_button("Sonuçları indir (CSV)", tablo.to_csv(index=False).encode("utf-8"),
                           "tahminler.csv", "text/csv")

# ------------------------------------------------------------- Sekme 3
with sekme3:
    st.subheader("Veri seti")
    st.markdown("**TRSAv1**: Türk e-ticaret sitelerinden 150.000 ürün yorumu "
                "(olumlu / olumsuz / nötr). Kaynak: "
                "[github.com/maydogan23/TRSAv1-Dataset](https://github.com/maydogan23/TRSAv1-Dataset)")
    st.subheader("Model karşılaştırması (test verisi)")
    st.dataframe(pd.read_csv(SONUC / "model_karsilastirma.csv").round(4),
                 width="stretch", hide_index=True)
    grafikler = sorted(GRAFIK.glob("*.png"))
    for g in grafikler:
        st.image(str(g), caption=g.stem.split("_", 1)[1].replace("_", " "))
