"""
app.py  -  Duygu analizi projesinin web sitesi (Streamlit)
==========================================================

Bilgisayarda çalıştırma (proje klasöründen):
    streamlit run app.py          -> tarayıcıda http://localhost:8501 açılır

Sayfa düzeni: en üstte tanıtım alanı ve "hemen deneyin" kutusu, altında sekmeler.
Sekmelerde projenin 10 adımı sırayla anlatılır (problem, veri, temizleme, EDA,
ön işleme, temsil, algoritmalar, performans, yeni metin testi, sonuçlar).
Her bölüm bir fonksiyondur (bolum_1, bolum_2 ...); en alttaki SAYFA DÜZENİ
kısmı hangi bölümün hangi sekmede görüneceğini belirler.

Site, ağır hesapları kendisi yapmaz. kodlar/kesifsel_analiz.py ve kodlar/model_egitimi.py
çalışınca ürettikleri dosyaları okur:
  ciktilar/sonuclar/ozet_veriler.json   (EDA özetleri, örnek yorumlar)
  modeller/model_bilgisi.json          (6 modelin skorları, hatalı örnekler)
  modeller/*.joblib                    (eğitilmiş 6 model)
"""

import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

KOK = Path(__file__).resolve().parent
sys.path.append(str(KOK / "kodlar"))   # kodlar klasöründeki kodları kullanabilmek için
from on_isleme import STOP_WORDS, kok_bul, on_isle, stop_word_cikar, temizle, tokenize  # noqa: E402

GRAFIK = KOK / "ciktilar" / "grafikler"
SONUC = KOK / "ciktilar" / "sonuclar"
SIRA = ["olumlu", "notr", "olumsuz"]
EMOJI = {"olumlu": "😊", "notr": "😐", "olumsuz": "😞"}
RENK = {"olumlu": "#2a9d8f", "notr": "#8d99ae", "olumsuz": "#e76f51"}
RENK_OLCEGI = alt.Scale(domain=SIRA, range=[RENK[s] for s in SIRA])

st.set_page_config(page_title="Türkçe Duygu Analizi", page_icon="💬", layout="wide",
                   initial_sidebar_state="collapsed")


# --------------------------------------------------------------- Yükleme
@st.cache_data
def bilgileri_yukle():
    bilgi = json.loads((KOK / "modeller" / "model_bilgisi.json").read_text(encoding="utf-8"))
    site = json.loads((SONUC / "ozet_veriler.json").read_text(encoding="utf-8"))
    tablo = pd.read_csv(SONUC / "model_karsilastirma.csv", encoding="utf-8-sig")
    return bilgi, site, tablo


@st.cache_data
def ornek_yorumlari_yukle():
    return pd.read_csv(SONUC / "ornek_yorumlar.csv", encoding="utf-8-sig")


@st.cache_resource   # her model bir kere yüklenir, her tıklamada tekrar yüklenmez
def modeli_yukle(dosya):
    return joblib.load(KOK / "modeller" / dosya)


bilgi, site, tablo = bilgileri_yukle()
en_iyi = bilgi["en_iyi"]
en_iyi_skor = bilgi["modeller"][0]["test_skorlari"]
MODEL_ADLARI = [f"{m['temsil']} + {m['model']}" for m in bilgi["modeller"]]


def grafik(dosya, aciklama):
    st.image(str(GRAFIK / dosya), caption=aciklama)


def tahmin_tablosu(model, metinler):
    islenmis = [on_isle(m) for m in metinler]
    olas = pd.DataFrame(model.predict_proba(islenmis), columns=model.classes_)[SIRA]
    olas.insert(0, "tahmin", olas.idxmax(axis=1))
    return olas



def kelime_katkilari(metin):
    """
    Her kelimenin, en iyi modelin (TF-IDF + Lojistik Regresyon) kararına katkısı.
    Katkı = kelimenin TF-IDF değeri x modelin o kelimeye verdiği ağırlık.
    Ağırlıklardan üç sınıfın ortalaması çıkarılır; böylece kelimenin hangi sınıfa
    DİĞERLERİNE GÖRE daha çok ittiği bulunur. İkili gruplarda ("hiç beğenmedik")
    katkı iki kelimeye eşit bölünür.
    Döndürür: [(kelime, sınıf ya da None, güç), ...]
    """
    pipe = modeli_yukle(en_iyi["dosya"])
    vekt, model = pipe.named_steps["temsil"], pipe.named_steps["model"]
    agirlik = model.coef_ - model.coef_.mean(axis=0)          # (3 sınıf x özellik)
    siniflar = list(model.classes_)

    ham = tokenize(temizle(metin))
    # her orijinal kelimenin modele giden hâli (stop word ise None)
    islenmis = []
    for i, t in enumerate(ham):
        if t in STOP_WORDS or len(t) <= 1:
            continue
        islenmis.append((i, kok_bul([t])[0]))
    katki = [[0.0, 0.0, 0.0] for _ in ham]
    if islenmis:
        x = vekt.transform([" ".join(k for _, k in islenmis)])
        sozluk = vekt.vocabulary_
        parcalar = [([i], k) for i, k in islenmis]
        parcalar += [([a[0], b[0]], f"{a[1]} {b[1]}") for a, b in zip(islenmis, islenmis[1:])]
        for indeksler, ifade in parcalar:
            j = sozluk.get(ifade)
            if j is None:
                continue
            for c in range(3):
                deger = x[0, j] * agirlik[c, j] / len(indeksler)
                for i in indeksler:
                    katki[i][c] += deger
    sonuc = []
    for t, k in zip(ham, katki):
        c = max(range(3), key=lambda c: k[c])
        sonuc.append((t, siniflar[c] if k[c] > 0.02 else None, k[c]))
    return sonuc


def renkli_metin(metin):
    """Kelimeleri, modeli ittikleri sınıfın rengiyle boyayan HTML."""
    parcalar = kelime_katkilari(metin)
    en_buyuk = max([g for _, s, g in parcalar if s] or [1])
    rgb = {"olumlu": "42,157,143", "notr": "141,153,174", "olumsuz": "231,111,81"}
    html = []
    for kelime, sinif, guc in parcalar:
        if sinif is None:
            html.append(f'<span class="kelime" style="color:#8a949c">{kelime}</span>')
        else:
            opak = 0.25 + 0.75 * min(guc / en_buyuk, 1)
            html.append(f'<span class="kelime" style="background:rgba({rgb[sinif]},{opak:.2f});'
                        f'color:{"white" if opak > .55 else "#1d2b36"}" title="{sinif} yönüne itiyor">{kelime}</span>')
    aciklama = ('<div class="renk-aciklama"><span style="background:#2a9d8f"></span>olumluya iten '
                '<span style="background:#8d99ae"></span>nötre iten <span style="background:#e76f51"></span>olumsuza iten '
                '<span style="background:#e5e8eb"></span>etkisiz (stop word ya da modelin bilmediği kelime) · '
                'renk koyulaştıkça etki artar</div>')
    return f'<div class="renkli-metin">{" ".join(html)}</div>{aciklama}'


@st.cache_data
def test_ornekleri_yukle():
    return pd.read_csv(SONUC / "test_ornekleri.csv", encoding="utf-8-sig")


def ozet_kartlari(kartlar):
    """Sekme başındaki özet kartları: [(büyük değer, açıklama), ...]"""
    icerik = "".join(f'<div class="ozet"><b>{d}</b><span>{a}</span></div>' for d, a in kartlar)
    st.markdown(f'<div class="ozetler">{icerik}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------- Görünüm (CSS)
st.markdown("""
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display: none;}
.block-container {padding-top: 3.2rem; max-width: 1250px;}
.hero {background: linear-gradient(135deg, #264653 0%, #2a9d8f 100%); color: white;
       padding: 2.4rem 2.6rem; border-radius: 18px; margin-bottom: 1.2rem;}
.hero h1 {color: white; font-size: 2.4rem; margin: 0 0 .4rem 0; padding: 0;}
.hero p {color: #e6f4f1; font-size: 1.1rem; margin: 0;}
.hero .etiket {display: inline-block; background: rgba(255,255,255,.18); padding: .2rem .7rem;
               border-radius: 99px; font-size: .85rem; margin-bottom: .8rem;}
.kartlar {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1.4rem 0 0 0;}
.kart {background: rgba(255,255,255,.12); border-radius: 14px; padding: 1rem 1.2rem;}
.kart b {display: block; font-size: 1.9rem; color: white;}
.kart span {font-size: .9rem; color: #d7efea;}
.demo {background: #f3f6f8; border-radius: 16px; padding: 1.4rem 1.6rem 0.6rem 1.6rem; margin-bottom: 1rem;}
.sonuc {border-radius: 14px; padding: 1.1rem 1.4rem; color: white; font-size: 1.5rem; font-weight: 700;}
.stTabs [data-baseweb="tab-list"] {gap: .3rem; flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {background: #f3f6f8; border-radius: 10px 10px 0 0; padding: .6rem 1rem;
                              font-weight: 600;}
.stTabs [aria-selected="true"] {background: #2a9d8f; color: white;}
[data-testid="stMetric"] {background: #f3f6f8; border-radius: 12px; padding: .8rem 1rem;}
footer {visibility: hidden;}
html, body, [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {font-size: 1.04rem;}
h2 {font-size: 1.9rem !important;} h3 {font-size: 1.35rem !important;}
.ozetler {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .8rem; margin: .3rem 0 1.2rem 0;}
.ozet {background: #f3f6f8; border-left: 5px solid #2a9d8f; border-radius: 12px; padding: .8rem 1rem;}
.ozet b {display: block; font-size: 1.55rem; color: #264653;}
.ozet span {font-size: .88rem; color: #5b6b77;}
.renkli-metin {font-size: 1.25rem; line-height: 2.3rem; padding: .6rem .2rem;}
.kelime {padding: .15rem .45rem; border-radius: 7px; margin-right: .1rem; white-space: nowrap;}
.renk-aciklama {font-size: .8rem; color: #5b6b77; margin-top: .2rem;}
.renk-aciklama span {display: inline-block; width: .8rem; height: .8rem; border-radius: 3px; margin: 0 .25rem 0 .6rem;
                     vertical-align: middle;}
.rastgele {background: #f3f6f8; border-radius: 14px; padding: 1rem 1.3rem; font-size: 1.15rem;}
@media (max-width: 800px) {.kartlar {grid-template-columns: repeat(2, 1fr);} .hero h1 {font-size: 1.6rem;}
  .hero {padding: 1.4rem 1.3rem;} .kart b {font-size: 1.4rem;} .renkli-metin {font-size: 1.05rem;}
  .stTabs [data-baseweb="tab"] {padding: .45rem .6rem; font-size: .85rem;}}
</style>
""", unsafe_allow_html=True)


def ust_kisim():
    """Sayfanın en üstü: tanıtım alanı (hero) + hemen deneme kutusu."""
    st.markdown(f"""
<div class="hero">
  <div class="etiket">Doğal Dil İşleme · Makine Öğrenmesi</div>
  <h1>💬 Türkçe Yorumlarda Duygu Analizi</h1>
  <p>E-ticaret ürün yorumlarını makine öğrenmesiyle <b>olumlu 😊</b>, <b>nötr 😐</b> ve
     <b>olumsuz 😞</b> olarak otomatik sınıflandırır.</p>
  <div class="kartlar">
    <div class="kart"><b>150.000</b><span>Türkçe ürün yorumu</span></div>
    <div class="kart"><b>6</b><span>model karşılaştırıldı</span></div>
    <div class="kart"><b>%{en_iyi_skor['Accuracy'] * 100:.1f}</b><span>en iyi doğruluk</span></div>
    <div class="kart"><b>{en_iyi_skor['F1']:.3f}</b><span>macro F1 skoru</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("✍️ Hemen deneyin: bir ürün yorumu yazın")
        c1, c2 = st.columns([3, 2], vertical_alignment="center")
        with c1:
            yorum = st.text_input("Yorum", "Ürün güzel ama kargo çok geç geldi",
                                  label_visibility="collapsed", key="hizli_yorum")
            st.caption(f"Model: {en_iyi['temsil']} + {en_iyi['model']} (en iyi model) · "
                       "Enter'a basınca sonuç güncellenir · 6 modelle denemek için 'Yeni metin testi' sekmesi")
        with c2:
            if yorum.strip():
                s = tahmin_tablosu(modeli_yukle(en_iyi["dosya"]), [yorum]).iloc[0]
                t = s["tahmin"]
                st.markdown(f'<div class="sonuc" style="background:{RENK[t]}">{EMOJI[t]} {t.upper()} '
                            f'<span style="font-weight:400;font-size:1rem">· %{s[t] * 100:.0f} olasılık</span></div>',
                            unsafe_allow_html=True)
                st.caption(" · ".join(f"{EMOJI[k]} {k} %{s[k] * 100:.0f}" for k in SIRA))
        if yorum.strip():
            st.markdown("**Model hangi kelimeye baktı?**")
            st.markdown(renkli_metin(yorum), unsafe_allow_html=True)

# ================================================================ ANA SAYFA
# ================================================================ 1
def bolum_1():
    st.header("1. Problem ve amaç")
    ozet_kartlari([("150.000", "Türkçe ürün yorumu"), ("3 sınıf", "olumlu · nötr · olumsuz"), ("Denetimli", "öğrenme türü"), ("Saniyeler", "binlerce yorumun analiz süresi")])
    sol, sag = st.columns([3, 2])
    with sol:
        st.subheader("Problem")
        st.write("E-ticaret sitelerinde her gün binlerce ürün yorumu yazılıyor. Bir işletmenin "
                 "bunların hepsini tek tek okuyup hangi ürünün beğenildiğini, hangisinde sorun "
                 "olduğunu anlaması mümkün değil. Okunmayan bir şikâyet, kaybedilen bir müşteri demek.")
        st.subheader("Amaç")
        st.write("Türkçe ürün yorumlarını **doğal dil işleme (NLP)** ve **makine öğrenmesi** ile "
                 "otomatik olarak **olumlu**, **nötr** ve **olumsuz** olarak sınıflandırmak; farklı "
                 "yöntemleri karşılaştırıp en iyisini seçmek ve yeni yorumlarda kullanmak.")
        st.subheader("Bu bir sınıflandırma problemidir")
        st.write("Girdi: yorum metni → Çıktı: 3 sınıftan biri. Etiketli veriyle eğitildiği için "
                 "**denetimli öğrenme (supervised learning)** kullanılır.")
    with sag:
        st.subheader("İşletme için önemi")
        st.markdown("""
- 🚨 **Hızlı müdahale:** olumsuz yorumlar otomatik ayrılıp müşteri hizmetlerine gider.
- 📉 **Takip:** ürün bazında olumsuz yorum oranı bir KPI olarak izlenir.
- 🛠️ **Ürün geliştirme:** şikâyetlerde sık geçen kelimeler (beden, kalıp, kumaş, iade) sorunu gösterir.
- ⏱️ **Zaman ve maliyet:** binlerce yorum saniyeler içinde sınıflandırılır.
""")
        st.subheader("Örnek")
        for e, ornek in [("olumlu", "Ürün harika, herkese tavsiye ederim"),
                         ("notr", "Fiyatına göre idare eder"),
                         ("olumsuz", "Bir haftada bozuldu, almayın")]:
            st.write(f"{EMOJI[e]} *“{ornek}”* → **{e}**")

# ================================================================ 2
def bolum_2():
    st.header("2. Veri seti")
    ozet_kartlari([("150.000", "toplam yorum"), ("50.000", "her sınıftan eşit"), ("3", "sütun: id, etiket, yorum"), ("2023", "yayın yılı (J. of Inf. Science)")])
    k = st.columns(4)
    k[0].metric("Toplam yorum", "150.000")
    k[1].metric("😊 Olumlu", "50.000")
    k[2].metric("😐 Nötr", "50.000")
    k[3].metric("😞 Olumsuz", "50.000")
    st.markdown("""
**TRSAv1 (Turkish Sentiment Analysis Version 1)** veri seti: Türk e-ticaret sitelerinden toplanmış,
elle etiketlenmiş ürün yorumları. Türkçe NLP çalışmaları için akademik amaçla yayımlanmıştır.

- 🔗 **Kaynak bağlantısı:** [github.com/maydogan23/TRSAv1-Dataset](https://github.com/maydogan23/TRSAv1-Dataset)
- 📄 **Makale:** Aydoğan, M., & Kocaman, V. (2023). TRSAv1: A new benchmark dataset for classifying user
  reviews on Turkish e-commerce websites. *Journal of Information Science, 49*(6), 1711–1725.
  [doi.org/10.1177/01655515221074328](https://doi.org/10.1177/01655515221074328)

**Neden bu veri seti?** Türkçe, gerçek müşteri yorumu, 3 sınıflı (olumlu / nötr / olumsuz) ve
sınıflar dengeli (her sınıftan eşit sayıda), bu yüzden model bir sınıfa kayırmacılık yapmaz.
""")
    st.subheader("Değişkenler")
    st.table(pd.DataFrame({
        "Değişken": ["id", "score", "review"],
        "Tür": ["Tam sayı", "Kategorik (hedef değişken)", "Metin (girdi)"],
        "Açıklama": ["Satır numarası (modelde kullanılmaz)",
                     "Positive / Negative / Neutral → olumlu / olumsuz / notr olarak çevrildi",
                     "Kullanıcının yazdığı ürün yorumu"]}))
    st.subheader("Veriden örnek yorumlar")
    sinif = st.radio("Sınıf seçin:", SIRA, horizontal=True,
                     format_func=lambda s: f"{EMOJI[s]} {s}")
    adet = st.slider("Kaç örnek gösterilsin?", 5, 30, 10)
    ornek_df = pd.DataFrame(site["ornekler"][sinif])[["yorum"]].head(adet)
    st.dataframe(ornek_df, hide_index=True, width="stretch")
    st.info("Not: Veride yorumun hangi siteden ya da hangi ürün kategorisinden geldiği bilgisi yoktur. "
            "Kelimelerden yorumların çoğunun kozmetik/kişisel bakım ve giyim ürünlerine ait olduğu anlaşılıyor.")

# ================================================================ 3
def bolum_3():
    st.header("3. Metin temizleme ve ön işleme")
    ozet_kartlari([("13.381", "silinen yorum"), ("136.619", "kalan temiz yorum"), ("1.050", "çelişkili etiketli metin"), ("5 adım", "metin temizleme")])
    t = site["temizlik"]
    st.subheader("A) Eksik, hatalı ve tekrar eden veriler")
    k = st.columns(5)
    k[0].metric("Ham veri", "150.000")
    k[1].metric("Eksik değer", t["eksik"])
    k[2].metric("Boş kalan", f"-{t['bos']}")
    k[3].metric("Çelişkili + tekrar", f"-{150000 - t['bos'] - site['temiz_satir']:,}".replace(",", "."))
    k[4].metric("Temiz veri", f"{site['temiz_satir']:,}".replace(",", "."))
    st.markdown(f"""
| Kontrol | Ne bulundu? | Ne yapıldı? | Neden? |
|---|---|---|---|
| Eksik değer | {t['eksik']} | — | Veri eksiksiz |
| Boş kalan yorum | {t['bos']} | Silindi | Sadece emoji/sayıdan oluşuyordu, temizlikten sonra hiç kelime kalmadı |
| Çelişkili tekrar | {t['celiskili']:,} farklı metin | Tüm kopyaları silindi | Aynı yorum farklı etiketlerle geçiyordu (ör. “idare eder” bazen nötr bazen olumlu). Model iki farklı doğru cevap öğrenemez |
| Aynı etiketle tekrar | {t['tekrar']:,} kopya | Tek kopya bırakıldı | Aynı yorum hem eğitimde hem testte olursa başarı yapay olarak yüksek çıkar |
""".replace(",", "."))
    st.subheader("B) Metin temizleme adımları")
    st.markdown("""
1. **Küçük harfe çevirme**: Türkçeye özel fonksiyon (`I → ı`, `İ → i`); Python'un `lower()` fonksiyonu bunu yanlış yapar.
2. **Link ve kullanıcı adı (@...) silme**
3. **Sayıları silme**: duygu taşımaz.
4. **Emoji ve noktalama silme**: sadece Türkçe harfler ve boşluk kalır.
5. **Fazla boşlukları tek boşluğa indirme**
""")
    ornek = st.text_input("✍️ Kendi cümlenizle deneyin:",
                          "Ürün ÇOK güzel!!! ama kargo 5 gün sürdü 😡 www.ornek.com @magaza")
    c1, c2 = st.columns(2)
    c1.markdown("**Önce**"); c1.code(ornek, language=None)
    c2.markdown("**Sonra**"); c2.code(temizle(ornek), language=None)
    st.subheader("Veriden gerçek örnekler (önce → sonra)")
    ornekler = pd.concat([pd.DataFrame(site["ornekler"][s]).head(4) for s in SIRA])
    st.dataframe(ornekler.rename(columns={"yorum": "Orijinal yorum", "temiz": "Temizlenmiş",
                                          "islenmis": "Modele giden (ön işlenmiş)"}),
                 hide_index=True, width="stretch")

# ================================================================ 4
def bolum_4():
    st.header("4. Kelime sıklıkları, metin uzunlukları ve dağılımlar")
    ozet_kartlari([(f"{site['sozluk']['ham']:,}".replace(",", "."), "farklı kelime"), ("9-11", "medyan kelime sayısı"), ("“çok”", "en sık kelime"), ("%32-35", "sınıf oranları (dengeli)")])
    yorumlar_df = ornek_yorumlari_yukle()

    # ---------------- Filtre çubuğu (tüm bölümü etkiler)
    with st.container(border=True):
        st.markdown("**🔎 Filtreler** (aşağıdaki grafikler seçimlere göre güncellenir)")
        f1, f2 = st.columns([2, 3])
        secili = f1.multiselect("Sınıf", SIRA, default=SIRA, key="eda_sinif",
                                format_func=lambda s: f"{EMOJI[s]} {s}")
        uz_min, uz_maks = f2.slider("Yorum uzunluğu (kelime)", 1, 60, (1, 60), key="eda_uzunluk")
    secili = secili or SIRA

    st.subheader("A) Veri dağılımı")
    dag = pd.DataFrame({"sınıf": SIRA, "yorum": [site["sinif_sayilari"][s] for s in SIRA]})
    dag = dag[dag["sınıf"].isin(secili)]
    c1, c2, c3 = st.columns([2, 2, 1.3])
    c1.plotly_chart(px.pie(dag, names="sınıf", values="yorum", hole=.55, color="sınıf",
                           color_discrete_map=RENK, title="Sınıf oranları")
                    .update_layout(height=320, margin=dict(t=50, b=10)), width="stretch")
    c2.plotly_chart(px.bar(dag, x="sınıf", y="yorum", color="sınıf", color_discrete_map=RENK,
                           text_auto=True, title="Sınıf başına yorum sayısı")
                    .update_layout(height=320, showlegend=False, margin=dict(t=50, b=10)), width="stretch")
    with c3:
        st.metric("Temiz veri", f"{site['temiz_satir']:,}".replace(",", "."))
        st.metric("En büyük / en küçük sınıf", f"{dag['yorum'].max() / dag['yorum'].min():.2f}x")
        st.caption("Oran 1'e yakın → sınıflar dengeli, ek dengeleme gerekmez.")

    st.subheader("B) Metin uzunlukları")
    hist = pd.DataFrame([{"sınıf": s, "kelime sayısı": int(k), "yorum": v}
                         for s in SIRA for k, v in site["uzunluk_hist"][s].items()])
    hist = hist[hist["sınıf"].isin(secili) & hist["kelime sayısı"].between(uz_min, uz_maks)]
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.area(hist, x="kelime sayısı", y="yorum", color="sınıf", color_discrete_map=RENK,
                            title="Uzunluk dağılımı (60+ birleştirildi)")
                    .update_layout(height=340, margin=dict(t=50, b=10)), width="stretch")
    ornek_f = yorumlar_df[yorumlar_df["etiket"].isin(secili)
                          & yorumlar_df["kelime_sayisi"].between(uz_min, uz_maks)]
    c2.plotly_chart(px.box(ornek_f, x="etiket", y="kelime_sayisi", color="etiket", color_discrete_map=RENK,
                           points=False, category_orders={"etiket": SIRA},
                           title="Sınıflara göre uzunluk (kutu grafiği)",
                           labels={"etiket": "sınıf", "kelime_sayisi": "kelime sayısı"})
                    .update_layout(height=340, showlegend=False, margin=dict(t=50, b=10)), width="stretch")
    uz = pd.DataFrame(site["uzunluk_ozet"]).T.reindex(secili)
    uz.columns = ["Ort. kelime", "Medyan kelime", "Maks. kelime", "Ort. karakter"]
    st.dataframe(uz, width="stretch")
    st.write("👉 Yorumlar **kısa** (medyan 9-11 kelime), dağılım **sağa çarpık**. **Olumlu** yorumlar biraz "
             "daha uzun: insanlar beğendikleri ürünü daha ayrıntılı anlatıyor.")

    st.subheader("C) Kelime sıklıkları")
    k = st.columns(3)
    k[0].metric("Toplam kelime (token)", f"{site['toplam_token']['ham']:,}".replace(",", "."))
    k[1].metric("Farklı kelime", f"{site['sozluk']['ham']:,}".replace(",", "."))
    k[2].metric("Yorum başına ort. kelime", f"{site['toplam_token']['ham'] / site['temiz_satir']:.1f}")
    n = st.slider("Her sınıf için kaç kelime gösterilsin?", 5, 40, 15, key="eda_n")
    kolonlar = st.columns(len(secili))
    for kol, s in zip(kolonlar, secili):
        df_k = pd.DataFrame(site["en_sik"][s][:n], columns=["kelime", "frekans"])
        kol.plotly_chart(px.bar(df_k[::-1], x="frekans", y="kelime", orientation="h",
                                color_discrete_sequence=[RENK[s]], title=f"{EMOJI[s]} {s}")
                         .update_layout(height=26 * n + 80, margin=dict(t=50, b=10)), width="stretch")

    st.markdown("**Ağaç harita: en sık kelimelerin sınıflara göre payı**")
    agac = pd.DataFrame([{"sınıf": s, "kelime": w, "frekans": c}
                         for s in secili for w, c in site["en_sik"][s][:25]])
    st.plotly_chart(px.treemap(agac, path=["sınıf", "kelime"], values="frekans", color="sınıf",
                               color_discrete_map=RENK)
                    .update_layout(height=450, margin=dict(t=10, b=10, l=10, r=10)), width="stretch")

    st.markdown("**Kelime karşılaştırma: olumlu mu olumsuz mu?**")
    ks = pd.DataFrame(site["kelime_sinif"], columns=["kelime", "olumlu", "notr", "olumsuz"])
    ks["toplam"] = ks[["olumlu", "notr", "olumsuz"]].sum(axis=1)
    ks["eğilim"] = ((ks["olumlu"] - ks["olumsuz"]) / ks["toplam"]).round(2)
    st.plotly_chart(px.scatter(ks, x="olumlu", y="olumsuz", size="toplam", color="eğilim", text="kelime",
                               hover_data=["notr"], log_x=True, log_y=True,
                               color_continuous_scale=[[0, RENK["olumsuz"]], [.5, "#d9dde1"], [1, RENK["olumlu"]]],
                               range_color=[-1, 1])
                    .update_traces(textposition="top center", textfont_size=9)
                    .update_layout(height=560, margin=dict(t=10, b=10)), width="stretch")
    st.caption("En sık 300 kelime. Sağ altta olanlar olumlu yorumlarda, sol üstte olanlar olumsuz yorumlarda "
               "daha sık. Köşegene yakın olanlar ('ürün', 'çok') duygu taşımıyor.")

    st.markdown("**🔍 Kelime ara: bir kelime hangi sınıfta ne kadar geçiyor?**")
    aranan = st.text_input("Kelime (küçük harfle):", "tavsiye", key="eda_ara").strip().lower()
    satir = ks[ks["kelime"] == aranan]
    if aranan and len(satir):
        r = satir.iloc[0]
        dag_k = pd.DataFrame({"sınıf": SIRA, "geçme": [r[s] for s in SIRA]})
        c1, c2 = st.columns([2, 1])
        c1.plotly_chart(px.bar(dag_k, x="sınıf", y="geçme", color="sınıf", color_discrete_map=RENK,
                               text_auto=True).update_layout(height=260, showlegend=False,
                                                             margin=dict(t=10, b=10)), width="stretch")
        c2.metric("Toplam geçme", int(r["toplam"]))
        c2.metric("Baskın sınıf", max(SIRA, key=lambda s: r[s]))
    elif aranan:
        st.info("Bu kelime en sık 300 kelime arasında yok. Aşağıdaki yorum gezgininde arayabilirsiniz.")

    st.subheader("D) İkili kelime grupları (bigram)")
    nb = st.slider("Kaç ikili grup?", 5, 30, 12, key="eda_bigram")
    kolonlar = st.columns(len(secili))
    for kol, s in zip(kolonlar, secili):
        df_b = pd.DataFrame(site["bigram"][s][:nb], columns=["ikili", "frekans"])
        kol.plotly_chart(px.bar(df_b[::-1], x="frekans", y="ikili", orientation="h",
                                color_discrete_sequence=[RENK[s]], title=f"{EMOJI[s]} {s}")
                         .update_layout(height=26 * nb + 80, margin=dict(t=50, b=10)), width="stretch")
    st.write("👉 İkili gruplar tek kelimeden çok daha net: **‘tavsiye ederim’** olumlu, **‘tavsiye etmem’**, "
             "**‘hiç beğenmedim’** olumsuz. Bu yüzden modellerde tek kelime + ikili gruplar birlikte kullanıldı.")

    st.subheader("E) Kelime bulutları")
    grafik("4_kelime_bulutlari.png", "Kelime ne kadar büyükse o sınıfta o kadar sık geçiyor")

    st.subheader("F) Yorum gezgini")
    st.caption("Her sınıftan 3.000 rastgele yorum. Yukarıdaki sınıf ve uzunluk filtreleri burada da geçerli.")
    ara = st.text_input("Yorumlarda ara (ör. kargo, beden, koku):", "", key="eda_yorum_ara").strip().lower()
    goster = ornek_f
    if ara:
        goster = goster[goster["yorum"].str.lower().str.contains(ara, regex=False)]
    c1, c2 = st.columns([3, 1])
    c1.dataframe(goster.rename(columns={"etiket": "sınıf", "yorum": "yorum", "kelime_sayisi": "kelime"}),
                 hide_index=True, width="stretch", height=360)
    if len(goster):
        oran = goster["etiket"].value_counts(normalize=True).reindex(SIRA).fillna(0).reset_index()
        oran.columns = ["sınıf", "oran"]
        c2.metric("Bulunan yorum", len(goster))
        c2.plotly_chart(px.pie(oran, names="sınıf", values="oran", color="sınıf", color_discrete_map=RENK,
                               hole=.5).update_layout(height=230, showlegend=False, margin=dict(t=0, b=0, l=0, r=0)),
                        width="stretch")
        if ara:
            c2.caption(f"‘{ara}’ geçen yorumların duygu dağılımı")


# ================================================================ 5
def bolum_5():
    st.header("5. Tokenization, stop words, stemming")
    ozet_kartlari([(str(len(STOP_WORDS)), "stop word"), (f"%{(1 - site['sozluk']['stemming_sonrasi'] / site['sozluk']['ham']) * 100:.0f}", "stemming ile küçülen sözlük"), ("5+ harf", "kök bulma uygulanan kelimeler"), ("Korundu", "değil · yok · hiç · ama")])
    c = st.columns(3)
    with c[0]:
        st.subheader("✂️ Tokenization")
        st.write("Temiz metni boşluklardan bölüp kelimelere (token) ayırma. Model her token'ı ayrı bir özellik olarak görür.")
        st.code('"ürün çok güzel"\n→ ["ürün", "çok", "güzel"]', language=None)
    with c[1]:
        st.subheader("🚫 Stop words")
        st.write("‘ve, bir, bu, için, gibi’ gibi çok sık geçen ama duygu taşımayan kelimeleri atma. "
                 f"Kendi hazırladığımız {len(STOP_WORDS)} kelimelik Türkçe liste kullanıldı.")
        st.warning("**Önemli karar:** ‘değil, yok, hiç, ama, fakat’ hazır listelerde stop word sayılır, "
                   "ama duyguyu tersine çevirdikleri için **bilerek silinmedi**. "
                   "(‘güzel’ ≠ ‘güzel değil’)")
    with c[2]:
        st.subheader("🌱 Stemming")
        st.write("Kelimeyi köküne indirme (Snowball Türkçe kök bulucu). Türkçe eklemeli bir dil: "
                 "‘beğendim, beğenmedim, beğendiğim’ gibi binlerce biçim birleşir.")
        st.write("Snowball kısa kelimeleri bozduğu için (‘ürün → ür’, ‘ama → am’) **yalnızca 5+ harfli** "
                 "kelimelere uygulandı.")
        st.caption("Lemmatization (sözlük tabanlı kök bulma) Türkçe için ağır kütüphaneler gerektirdiğinden "
                   "stemming tercih edildi.")

    st.subheader("✍️ Kendi cümlenizle adım adım görün")
    ornek = st.text_input("Yorum:", "Kargo çok hızlıydı ama ürünün kumaşı hiç beğenmediğim kalitedeydi")
    t1 = tokenize(temizle(ornek))
    t2 = stop_word_cikar(t1)
    t3 = kok_bul(t2)
    st.table(pd.DataFrame({
        "Adım": ["1. Tokenization", "2. Stop word çıkarma", "3. Stemming (modele giden)"],
        "Sonuç": [" | ".join(t1), " | ".join(t2), " | ".join(t3)],
        "Token sayısı": [len(t1), len(t2), len(t3)]}))

    st.subheader("Bu adımların tüm veriye etkisi")
    sz = site["sozluk"]
    sozluk = pd.DataFrame({"aşama": ["Ham (temizlenmiş)", "Stop word sonrası", "Stemming sonrası"],
                           "farklı kelime": [sz["ham"], sz["stopword_sonrasi"], sz["stemming_sonrasi"]]})
    c1, c2 = st.columns([2, 1])
    c1.altair_chart(alt.Chart(sozluk).mark_bar(color="#264653").encode(
        x=alt.X("aşama", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("farklı kelime", title="Sözlük büyüklüğü"),
        tooltip=["aşama", "farklı kelime"]).properties(height=260), width="stretch")
    azalma = (1 - sz["stemming_sonrasi"] / sz["ham"]) * 100
    c2.metric("Stemming ile sözlük küçülmesi", f"%{azalma:.0f}")
    c2.metric("Stop word ile atılan token", f"{site['toplam_token']['ham'] - site['toplam_token']['stopword_sonrasi']:,}".replace(",", "."))

    st.subheader("Deney: Stemming başarıyı artırdı mı?")
    st.dataframe(pd.DataFrame(bilgi["stemming_deneyi"]), hide_index=True)
    st.write("👉 Fark yok denecek kadar küçük (0,0001). Veri büyük olduğu için model kelimelerin ekli "
             "biçimlerini zaten ayrı ayrı öğrenebiliyor. Stemming sözlüğü ~%44 küçülttüğü için modeli "
             "sadeleştiriyor; bu yüzden kullanıldı. Küçük veri setlerinde etkisi daha büyük olur.")
    with st.expander(f"Kullanılan stop word listesi ({len(STOP_WORDS)} kelime)"):
        st.write(", ".join(sorted(STOP_WORDS)))

# ================================================================ 6
def bolum_6():
    st.header("6. Metinlerin sayısal temsili (BoW / TF-IDF)")
    ozet_kartlari([("2", "temsil: BoW ve TF-IDF"), ("100.000", "özellik (kelime + ikili)"), ("(1, 2)", "n-gram aralığı"), ("min_df=3", "nadir ifadeler atıldı")])
    st.write("Makine öğrenmesi modelleri metni değil **sayıyı** anlar. Her yorum, sözlükteki her kelime "
             "için bir sayı içeren uzun bir vektöre dönüştürülür. İki yöntem karşılaştırıldı:")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🎒 Bag of Words (BoW)")
        st.write("Her kelimenin yorumda **kaç kez geçtiğini** sayar. Kelime sırası dikkate alınmaz "
                 "(kelimeler bir torbaya atılmış gibi).")
        st.latex(r"x_{kelime} = \text{yorumdaki tekrar sayısı}")
    with c2:
        st.subheader("⚖️ TF-IDF")
        st.write("Kelime bu yorumda **sık** ama tüm veride **nadir** ise ağırlığı yüksek olur. Her yerde "
                 "geçen ‘ürün’ gibi kelimelerin etkisi düşer, ‘berbat’ gibi ayırt edicilerin etkisi artar.")
        st.latex(r"\text{TF-IDF} = TF \times \log\frac{N}{df}")
        st.caption("N: toplam yorum sayısı, df: kelimenin geçtiği yorum sayısı")
    st.subheader("Kullanılan ayarlar")
    st.table(pd.DataFrame({
        "Ayar": ["ngram_range=(1, 2)", "min_df=3", "max_features=100.000", "sublinear_tf=True (TF-IDF)"],
        "Anlamı": ["Tek kelimeler + ikili kelime grupları (‘kötü değil’, ‘tavsiye etmiyor’)",
                   "3'ten az yorumda geçen ifadeler atılır (yazım hatası, gürültü)",
                   "En sık 100 bin ifade tutulur (hız ve bellek)",
                   "Tekrar sayısının logaritması alınır (10 kez geçen kelime 10 kat ağır olmaz)"]}))

    st.subheader("✍️ Deneyin: kendi yorumlarınızın BoW ve TF-IDF matrisi")
    girdi = st.text_area("Her satıra bir yorum:", "ürün çok güzel\nürün hiç güzel değil\nkargo çok hızlı ürün güzel")
    cumleler = [on_isle(s) for s in girdi.splitlines() if s.strip()]
    if len(cumleler) >= 2:
        c1, c2 = st.columns(2)
        bow = CountVectorizer(token_pattern=r"\S+")
        c1.markdown("**Bag of Words**")
        c1.dataframe(pd.DataFrame(bow.fit_transform(cumleler).toarray(), columns=bow.get_feature_names_out(),
                                  index=[f"yorum {i + 1}" for i in range(len(cumleler))]), width="stretch")
        tf = TfidfVectorizer(token_pattern=r"\S+")
        c2.markdown("**TF-IDF**")
        c2.dataframe(pd.DataFrame(tf.fit_transform(cumleler).toarray(), columns=tf.get_feature_names_out(),
                                  index=[f"yorum {i + 1}" for i in range(len(cumleler))]).round(2)
                     .style.background_gradient(cmap="Greens", axis=None), width="stretch")
        st.caption("Her yorumda geçen kelimelerin TF-IDF değeri düşük, sadece bir yorumda geçenlerin yüksek.")
    st.info("**Embedding** (Word2Vec, BERT vb.) kelimeleri anlam taşıyan yoğun vektörlerle temsil eder. "
            "Burada daha hızlı ve yorumlanabilir oldukları için BoW ve TF-IDF seçildi; "
            "embedding tabanlı BERTurk gelecek çalışma olarak önerildi.")

# ================================================================ 7
def bolum_7():
    st.header("7. Algoritmalar")
    ozet_kartlari([("3", "algoritma"), ("6", "model (2 × 3)"), ("109.295", "eğitim yorumu (%80)"), ("27.324", "test yorumu (%20)")])
    k = st.columns(3)
    k[0].metric("Eğitim verisi (%80)", f"{bilgi['egitim_boyutu']:,}".replace(",", "."))
    k[1].metric("Test verisi (%20)", f"{bilgi['test_boyutu']:,}".replace(",", "."))
    k[2].metric("Model sayısı", "2 temsil × 3 algoritma = 6")
    st.write("Veri, sınıf oranları korunarak (**stratified**) bölündü. Model eğitimde test verisini hiç "
             "görmez; test skoru modelin **yeni** yorumlardaki başarısını ölçer.")
    c = st.columns(3)
    with c[0]:
        st.subheader("🎲 Naive Bayes")
        st.write("Bayes teoremi: bir yorumun bir sınıfta olma olasılığını, kelimelerin o sınıfta görülme "
                 "olasılıklarından hesaplar. Kelimeleri birbirinden bağımsız varsayar (‘naive’).")
        st.latex(r"P(sınıf|yorum) \propto P(sınıf)\prod P(kelime|sınıf)")
        st.markdown("➕ çok hızlı, az veriyle iyi  \n➖ kelime ilişkilerini görmez  \n⚙️ `alpha = 0,5`")
    with c[1]:
        st.subheader("📈 Lojistik Regresyon")
        st.write("Her kelimeye her sınıf için bir **ağırlık** öğrenir. Ağırlıkların toplamı softmax "
                 "fonksiyonuyla olasılığa çevrilir.")
        st.latex(r"P(sınıf) = \frac{e^{w \cdot x}}{\sum e^{w' \cdot x}}")
        st.markdown("➕ olasılık verir, yorumlanabilir  \n➖ doğrusal sınır  \n⚙️ `C = 2,0`")
    with c[2]:
        st.subheader("📐 Doğrusal SVM")
        st.write("Sınıfları birbirinden **en geniş boşlukla (marj)** ayıran düzlemi bulur. Yüksek "
                 "boyutlu ve seyrek metin verisinde çok güçlüdür.")
        st.latex(r"\min \tfrac{1}{2}\|w\|^2 + C\sum \xi_i")
        st.markdown("➕ metinde çok başarılı  \n➖ doğrudan olasılık vermez  \n⚙️ `C = 0,3`")
    st.subheader("Uygulama süreci")
    st.code("""Pipeline([
    ("temsil", TfidfVectorizer(ngram_range=(1, 2), min_df=3)),   # veya CountVectorizer (BoW)
    ("model",  LogisticRegression(C=2.0)),                        # veya MultinomialNB / LinearSVC
])
pipe.fit(egitim_metinleri, egitim_etiketleri)     # eğitim
tahmin = pipe.predict(test_metinleri)             # test""", language="python")
    st.subheader("Eğitim süreleri")
    sure = tablo.assign(model=tablo["Temsil"] + " + " + tablo["Model"])
    st.altair_chart(alt.Chart(sure).mark_bar(color="#e9c46a").encode(
        x=alt.X("Eğitim süresi (sn)", title="Saniye"), y=alt.Y("model", sort="-x", title=None),
        tooltip=["model", "Eğitim süresi (sn)"]).properties(height=230), width="stretch")

# ================================================================ 8
def bolum_8():
    st.header("8. Performans ölçütleri ve model karşılaştırması")
    ozet_kartlari([(f"%{en_iyi_skor['Accuracy'] * 100:.1f}", "en iyi doğruluk"), (f"{en_iyi_skor['F1']:.3f}", "en iyi macro F1"), (f"{sum(v['auc'] for v in bilgi['modeller'][0]['roc'].values()) / 3:.3f}", "ortalama ROC-AUC"), ("Nötr", "en zor sınıf")])
    with st.expander("📖 Ölçütler ne anlama geliyor?"):
        st.markdown("""
| Ölçüt | Formül | Soru |
|---|---|---|
| **Accuracy** | doğru / tümü | Yorumların yüzde kaçını doğru bildik? |
| **Precision** | TP / (TP + FP) | “Olumsuz” dediklerimizin ne kadarı gerçekten olumsuz? |
| **Recall** | TP / (TP + FN) | Gerçek olumsuz yorumların ne kadarını yakalayabildik? |
| **F1** | 2·P·R / (P + R) | Precision ve recall'un dengeli ortalaması |
| **Macro ortalama** | 3 sınıfın düz ortalaması | Her sınıfa eşit önem verir |
| **ROC-AUC** | ROC eğrisinin altındaki alan | Model sınıfı diğerlerinden ne kadar iyi ayırıyor? (1 = mükemmel, 0,5 = yazı-tura) |
""")
    k = st.columns(4)
    for kol, olcut in zip(k, ["Accuracy", "Precision", "Recall", "F1"]):
        kol.metric(f"En iyi {olcut}", f"{tablo[olcut].max():.3f}",
                   f"{tablo[olcut].max() - tablo[olcut].min():+.3f} en kötüye göre")

    st.subheader("A) 6 modelin karşılaştırması (test verisi)")
    f1, f2 = st.columns(2)
    temsil_f = f1.multiselect("Temsil", ["TF-IDF", "BoW"], default=["TF-IDF", "BoW"], key="p_temsil")
    algo_f = f2.multiselect("Algoritma", sorted(tablo["Model"].unique()), default=sorted(tablo["Model"].unique()),
                            key="p_algo")
    t = tablo[tablo["Temsil"].isin(temsil_f) & tablo["Model"].isin(algo_f)].copy()
    t.insert(0, "Sıra", range(1, len(t) + 1))
    st.dataframe(t.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1"], color="#cdeee9")
                 .format({"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}",
                          "Eğitim süresi (sn)": "{:.1f}"}), hide_index=True, width="stretch")
    t["model"] = t["Temsil"] + " + " + t["Model"]
    uzun = t.melt(id_vars="model", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                  var_name="ölçüt", value_name="skor")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(px.bar(uzun, x="model", y="skor", color="ölçüt", barmode="group",
                           title="Ölçütlere göre karşılaştırma", range_y=[0.76, 0.80])
                    .update_layout(height=380, margin=dict(t=50, b=10), legend_title=None), width="stretch")
    c2.plotly_chart(px.scatter(t, x="Eğitim süresi (sn)", y="F1", color="Temsil", symbol="Model", size=[14] * len(t),
                               title="Başarı mı hız mı?", hover_name="model")
                    .update_layout(height=380, margin=dict(t=50, b=10)), width="stretch")
    st.write("👉 **TF-IDF + Lojistik Regresyon** en iyi. TF-IDF her algoritmada BoW'dan iyi ya da eşit. "
             "İlk 4 model arasındaki fark çok küçük (< 0,004); **Naive Bayes** birkaç saniyede eğitilip neredeyse "
             "aynı başarıya ulaşıyor (sağdaki grafikte sol üst köşe = hem hızlı hem başarılı).")

    st.markdown("**Sınıf bazında F1: hangi model hangi sınıfta iyi?**")
    isi = pd.DataFrame({f"{m['temsil']} + {m['model']}": {s: m["sinif_skorlari"][s]["f1-score"] for s in SIRA}
                        for m in bilgi["modeller"]}).T
    st.plotly_chart(px.imshow(isi, text_auto=".3f", color_continuous_scale="Teal", aspect="auto")
                    .update_layout(height=340, margin=dict(t=10, b=10), coloraxis_showscale=False), width="stretch")
    st.caption("Her modelde en zor sınıf nötr (F1 ≈ 0,70); olumlu ve olumsuz 0,83 civarında.")

    st.subheader("B) Seçilen modelin ayrıntısı")
    secim = st.selectbox("Model seçin:", MODEL_ADLARI, index=0, key="model_8")
    m = bilgi["modeller"][MODEL_ADLARI.index(secim)]
    c1, c2 = st.columns(2)
    with c1:
        oran = st.toggle("Oran olarak göster (satır yüzdesi = recall)", key="cm_oran")
        cm = pd.DataFrame(m["karisiklik_matrisi"], index=SIRA, columns=SIRA)
        if oran:
            cm = (cm.T / cm.sum(axis=1)).T
        st.plotly_chart(px.imshow(cm, text_auto=".2f" if oran else "d", color_continuous_scale="Blues",
                                  labels=dict(x="Modelin tahmini", y="Gerçek sınıf", color="adet"),
                                  title="Karışıklık matrisi")
                        .update_layout(height=380, margin=dict(t=50, b=10), coloraxis_showscale=False),
                        width="stretch")
    with c2:
        ss = pd.DataFrame(m["sinif_skorlari"]).T.reindex(SIRA).reset_index()
        ss.columns = ["sınıf", "Precision", "Recall", "F1"]
        st.plotly_chart(px.bar(ss.melt(id_vars="sınıf", var_name="ölçüt", value_name="skor"), x="sınıf", y="skor",
                               color="ölçüt", barmode="group", text_auto=".2f", range_y=[0.5, 1],
                               title="Sınıf bazında skorlar")
                        .update_layout(height=380, margin=dict(t=50, b=10), legend_title=None), width="stretch")

    c1, c2 = st.columns(2)
    roc = pd.DataFrame([{"sınıf": f"{s} (AUC {m['roc'][s]['auc']:.3f})", "FPR": x, "TPR": y}
                        for s in SIRA for x, y in zip(m["roc"][s]["fpr"], m["roc"][s]["tpr"])])
    fig = px.line(roc, x="FPR", y="TPR", color="sınıf", title="ROC eğrileri (her sınıf diğerlerine karşı)",
                  color_discrete_sequence=[RENK[s] for s in SIRA],
                  labels={"FPR": "Yanlış pozitif oranı", "TPR": "Doğru pozitif oranı (recall)"})
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
    c1.plotly_chart(fig.update_layout(height=400, margin=dict(t=50, b=10), legend_title=None), width="stretch")
    pr = pd.DataFrame([{"sınıf": f"{s} (AP {m['roc'][s]['ap']:.3f})", "Recall": x, "Precision": y}
                       for s in SIRA for x, y in zip(m["roc"][s]["recall"], m["roc"][s]["precision"])])
    c2.plotly_chart(px.line(pr, x="Recall", y="Precision", color="sınıf", title="Precision-Recall eğrileri",
                            color_discrete_sequence=[RENK[s] for s in SIRA], range_y=[0.3, 1.02])
                    .update_layout(height=400, margin=dict(t=50, b=10), legend_title=None), width="stretch")
    st.caption("ROC eğrisi sol üst köşeye ne kadar yakınsa model o kadar iyi. Kesikli çizgi = rastgele tahmin.")

    st.markdown("**6 modelin ROC-AUC değerleri**")
    auc_t = pd.DataFrame({ad: {s: mm["roc"][s]["auc"] for s in SIRA} for ad, mm in zip(MODEL_ADLARI, bilgi["modeller"])}).T
    auc_t["ortalama"] = auc_t.mean(axis=1)
    st.dataframe(auc_t.style.format("{:.4f}").background_gradient(cmap="Greens", axis=None), width="stretch")

    st.subheader("C) En iyi model: daha fazla veri işe yarar mı?")
    c1, c2 = st.columns(2)
    oe = pd.DataFrame(bilgi["ogrenme_egrisi"])
    oe_u = oe.melt(id_vars="yorum_sayisi", value_vars=["egitim_f1", "test_f1"], var_name="küme", value_name="F1")
    oe_u["küme"] = oe_u["küme"].map({"egitim_f1": "eğitim verisi", "test_f1": "test verisi"})
    c1.plotly_chart(px.line(oe_u, x="yorum_sayisi", y="F1", color="küme", markers=True,
                            title="Öğrenme eğrisi", labels={"yorum_sayisi": "Eğitimde kullanılan yorum sayısı"})
                    .update_layout(height=380, margin=dict(t=50, b=10), legend_title=None), width="stretch")
    c1.caption("Test başarısı veri arttıkça yükseliyor ama eğri düzleşiyor: daha fazla veri küçük katkı sağlar. "
               "Eğitim ile test arasındaki boşluk modelin eğitim verisini kısmen ezberlediğini gösterir.")
    gh = bilgi["guven_hist"]
    orta = [(a + b) / 2 for a, b in zip(gh["araliklar"][:-1], gh["araliklar"][1:])]
    gdf = pd.DataFrame({"güven": orta * 2, "yorum": gh["dogru"] + gh["yanlis"],
                        "tahmin": ["doğru"] * len(orta) + ["yanlış"] * len(orta)})
    c2.plotly_chart(px.bar(gdf, x="güven", y="yorum", color="tahmin", barmode="stack",
                           color_discrete_map={"doğru": "#2a9d8f", "yanlış": "#e76f51"},
                           title="Model ne kadar emin? (en yüksek olasılık)",
                           labels={"güven": "Modelin olasılığı"})
                    .update_layout(height=380, margin=dict(t=50, b=10), legend_title=None), width="stretch")
    c2.caption("Model %90+ emin olduğunda neredeyse hep doğru; hatalar çoğunlukla %40-60 arasındaki "
               "kararsız tahminlerde. Yani olasılık, tahminin güvenilirliği için iyi bir gösterge.")


# ================================================================ 9
def bolum_9():
    st.header("9. Yeni metinlerde test")
    ozet_kartlari([("6", "seçilebilir model"), ("1.500", "rastgele test yorumu"), ("Renkli", "kelime etkileri"), ("Anında", "tahmin")])
    st.write("Aşağıya veri setinde **olmayan** yeni yorumlar yazın. Model önce metni aynı ön işleme "
             "adımlarından geçirir, sonra her sınıfın olasılığını hesaplar.")
    hazir = {
        "Karışık örnekler": "Ürün güzel ama kargo çok geç geldi\nHarika bir ürün, herkese tavsiye ederim\nBir haftada bozuldu, kesinlikle almayın",
        "Olumsuzluk ekleri": "Güzel değil\nKötü değil\nHiç beğenmedim\nBeğenmemezlik edemedim",
        "Nötr örnekler": "Fiyatına göre idare eder\nKokusu güzel ama kalıcılığı pek yok\nNe iyi ne kötü, ortalama bir ürün",
    }
    secili = st.radio("Hazır örnek seçin ya da kutuya kendiniz yazın:", list(hazir), horizontal=True)
    yorumlar = st.text_area("Yorum(lar), her satıra bir tane:", hazir[secili], height=120)
    metinler = [s for s in yorumlar.splitlines() if s.strip()]

    sekme1, sekme2, sekme3 = st.tabs(["🎯 Tek model ile tahmin", "⚖️ 6 modeli karşılaştır",
                                      "🎲 Rastgele gerçek yorum"])
    with sekme1:
        secim = st.selectbox("Model (varsayılan: en iyi model):", MODEL_ADLARI, index=0, key="model_9")
        m = bilgi["modeller"][MODEL_ADLARI.index(secim)]
        st.caption(f"Bu modelin test sonucu: Accuracy {m['test_skorlari']['Accuracy']:.3f} · "
                   f"Macro F1 {m['test_skorlari']['F1']:.3f}")
        if metinler:
            sonuc = tahmin_tablosu(modeli_yukle(m["dosya"]), metinler)
            for metin, (_, s) in zip(metinler, sonuc.iterrows()):
                c1, c2 = st.columns([2, 3])
                c1.markdown(f"**“{metin}”**  \n### {EMOJI[s['tahmin']]} {s['tahmin'].upper()} "
                            f"%{s[s['tahmin']] * 100:.0f}")
                olas = pd.DataFrame({"sınıf": SIRA, "olasılık": [s[k] for k in SIRA]})
                c2.altair_chart(alt.Chart(olas).mark_bar().encode(
                    x=alt.X("olasılık", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
                    y=alt.Y("sınıf", sort=SIRA, title=None),
                    color=alt.Color("sınıf", scale=RENK_OLCEGI, legend=None),
                    tooltip=["sınıf", alt.Tooltip("olasılık", format=".1%")]).properties(height=110),
                    width="stretch")
                if m["dosya"] == en_iyi["dosya"]:
                    st.markdown(renkli_metin(metin), unsafe_allow_html=True)
                with st.expander("Model bu yorumu nasıl gördü?"):
                    st.write("Modele giden metin:", on_isle(metin) or "(boş)")
                st.divider()
    with sekme2:
        if metinler:
            satirlar = []
            for ad, m in zip(MODEL_ADLARI, bilgi["modeller"]):
                sonuc = tahmin_tablosu(modeli_yukle(m["dosya"]), metinler)
                for metin, (_, s) in zip(metinler, sonuc.iterrows()):
                    satirlar.append({"yorum": metin, "model": ad,
                                     "tahmin": f"{EMOJI[s['tahmin']]} {s['tahmin']} (%{s[s['tahmin']] * 100:.0f})"})
            pivot = pd.DataFrame(satirlar).pivot(index="yorum", columns="model", values="tahmin")
            st.dataframe(pivot[MODEL_ADLARI].reindex(metinler), width="stretch")
            st.caption("Sütunlar test başarısına göre soldan sağa sıralı.")
    with sekme3:
        rastgele_yorum()

def rastgele_yorum():
    """Test verisinden (modelin eğitimde görmediği) rastgele bir yorum çeker."""
    ornekler = test_ornekleri_yukle()
    st.write("Veri setinin **test kısmından** rastgele bir gerçek müşteri yorumu çekilir. Model bu yorumu "
             "eğitimde hiç görmedi; tahmini, yorumun gerçek etiketiyle karşılaştırılır.")
    c1, c2 = st.columns([1, 3])
    sinif_f = c1.selectbox("Sınıf", ["hepsi"] + SIRA, key="rast_sinif",
                           format_func=lambda s: "🎲 hepsi" if s == "hepsi" else f"{EMOJI[s]} {s}")
    if c1.button("🎲 Yeni yorum getir", type="primary", key="rast_btn") or "rast_i" not in st.session_state:
        havuz = ornekler if sinif_f == "hepsi" else ornekler[ornekler["etiket"] == sinif_f]
        st.session_state["rast_i"] = int(havuz.sample(1).index[0])
        yeni = ornekler.loc[st.session_state["rast_i"]]
        skor = st.session_state.setdefault("rast_skor", [0, 0])   # [doğru, toplam]
        skor[0] += int(yeni["etiket"] == yeni["tahmin"])
        skor[1] += 1
    r = ornekler.loc[st.session_state["rast_i"]]
    dogru = r["etiket"] == r["tahmin"]
    with c2:
        st.markdown(f'<div class="rastgele">“{r["yorum"]}”</div>', unsafe_allow_html=True)
        k = st.columns(3)
        k[0].metric("Gerçek etiket", f"{EMOJI[r['etiket']]} {r['etiket']}")
        k[1].metric("Modelin tahmini", f"{EMOJI[r['tahmin']]} {r['tahmin']}",
                    f"%{r['p_' + r['tahmin']] * 100:.0f} olasılık")
        k[2].metric("Sonuç", "✅ Doğru" if dogru else "❌ Yanlış")
        st.markdown(renkli_metin(r["yorum"]), unsafe_allow_html=True)
    d, t = st.session_state.get("rast_skor", [0, 0])
    if t:
        c1.metric("Bu oturumdaki skor", f"{d} / {t}", f"%{d / t * 100:.0f}")


# ================================================================ 10
def bolum_10():
    st.header("10. Sonuçların görselleştirilmesi ve yorumlanması")
    ozet_kartlari([("TF-IDF + LR", "en iyi model"), (f"%{en_iyi_skor['Accuracy'] * 100:.1f}", "doğruluk"), ("%2-3", "olumlu ↔ olumsuz karışma"), ("%90+", "eminse neredeyse hep doğru")])
    st.subheader("A) Model hangi kelimelere bakıyor?")
    c1, c2 = st.columns([1, 3])
    sinif = c1.radio("Sınıf", SIRA, key="etkili_sinif", format_func=lambda s: f"{EMOJI[s]} {s}")
    n = c1.slider("Kaç ifade?", 5, 25, 15, key="etkili_n")
    ea = pd.DataFrame(bilgi["etkili_agirlik"][sinif][:n], columns=["ifade", "ağırlık"])
    c2.plotly_chart(px.bar(ea[::-1], x="ağırlık", y="ifade", orientation="h", color_discrete_sequence=[RENK[sinif]],
                           title=f"‘{sinif}’ sınıfını en çok belirleyen ifadeler (lojistik regresyon ağırlıkları)")
                    .update_layout(height=26 * n + 90, margin=dict(t=50, b=10)), width="stretch")
    st.caption("Kelimeler kök hâlindedir (stemming): ‘harik’ = harika, ‘tavsi etmiyor’ = tavsiye etmiyorum.")
    st.write("👉 Model mantıklı kelimeler öğrenmiş: **olumlu** → harika, mükemmel, çok güzel; **olumsuz** → "
             "beğenmedi, iade, berbat, tavsiye etmiyor, almayın; **nötr** → ama, fakat, biraz, idare. "
             "**İkili kelime grupları işe yaradı:** ‘küçük değil’ olumlu, ‘kötü değil’ nötr sınıfını belirliyor.")
    with st.expander("Üç sınıf yan yana (statik grafik)"):
        grafik("7_etkili_kelimeler.png", "Her sınıfı en çok belirleyen 15 ifade")

    st.subheader("B) Hangi sınıflar karışıyor?")
    cm = pd.DataFrame(bilgi["modeller"][0]["karisiklik_matrisi"], index=SIRA, columns=SIRA)
    akis = [(g, t, int(cm.loc[g, t])) for g in SIRA for t in SIRA]
    etiketler = [f"gerçek: {s}" for s in SIRA] + [f"tahmin: {s}" for s in SIRA]
    renk_a = {"olumlu": "rgba(42,157,143,.45)", "notr": "rgba(141,153,174,.45)", "olumsuz": "rgba(231,111,81,.45)"}
    fig = go.Figure(go.Sankey(
        node=dict(label=etiketler, color=[RENK[s] for s in SIRA] * 2, pad=18, thickness=18),
        link=dict(source=[SIRA.index(g) for g, _, _ in akis], target=[3 + SIRA.index(t) for _, t, _ in akis],
                  value=[v for _, _, v in akis], color=[renk_a[g] for g, _, _ in akis])))
    st.plotly_chart(fig.update_layout(height=380, margin=dict(t=10, b=10), title=None), width="stretch")
    st.caption("Soldaki gerçek sınıflardan sağdaki tahminlere akış (en iyi model, test verisi). Çizgi kalınlığı = yorum sayısı.")
    st.write("👉 Olumlu ve olumsuz yorumlar **neredeyse hiç karışmıyor** (%2-3). Hataların çoğu **nötr** "
             "sınıfta: nötr yorumlar hem olumlu hem olumsuz ifade içeriyor. Bu, insanların bile "
             "zorlandığı bir ayrım (veride 1.050 çelişkili etiket bulunması da bunu gösteriyor).")

    st.subheader("C) Hata analizi: modelin yanlış bildiği gerçek test yorumları")
    hata = pd.DataFrame(bilgi["hatali_ornekler"])
    f1, f2 = st.columns(2)
    g_f = f1.multiselect("Gerçek sınıf", SIRA, default=SIRA, key="hata_g")
    t_f = f2.multiselect("Modelin tahmini", SIRA, default=SIRA, key="hata_t")
    hata = hata[hata["etiket"].isin(g_f) & hata["tahmin"].isin(t_f)]
    st.dataframe(hata.rename(columns={"yorum": "Yorum", "etiket": "Gerçek", "tahmin": "Modelin tahmini"}),
                 hide_index=True, width="stretch", height=300)
    st.write("👉 Hataların çoğu ya **etiketin kendisinin tartışmalı** olduğu yorumlar ya da yazım hatası, "
             "ironi veya bağlam gerektiren cümleler (‘cildim hassas olduğu için sivilce yaptı’).")

    st.subheader("D) Sonuç")
    k = st.columns(4)
    k[0].metric("En iyi model", "TF-IDF + LR")
    k[1].metric("Doğruluk", f"%{en_iyi_skor['Accuracy'] * 100:.1f}")
    k[2].metric("Macro F1", f"{en_iyi_skor['F1']:.3f}")
    k[3].metric("Ort. ROC-AUC", f"{sum(v['auc'] for v in bilgi['modeller'][0]['roc'].values()) / 3:.3f}")
    st.markdown(f"""
- En iyi model **{en_iyi['temsil']} + {en_iyi['model']}**: 10 yorumdan yaklaşık 8'i doğru sınıflandırılıyor.
- Basit ve hızlı yöntemler (TF-IDF + doğrusal model) bu veri setinde güçlü sonuç veriyor.
- Model emin olduğunda (olasılık %90+) neredeyse hiç yanılmıyor; kararsız tahminler insan kontrolüne bırakılabilir.
""")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("💼 İşletmeye öneriler")
        st.markdown("""
- Gelen yorumlar otomatik etiketlenip **olumsuzlar** anında müşteri hizmetlerine yönlendirilmeli.
- Ürün bazında **olumsuz yorum oranı** haftalık KPI olarak izlenmeli.
- Olumsuzlarda öne çıkan **beden, kalıp, kumaş, iade**: giyimde beden tabloları ve ürün açıklamaları iyileştirilmeli.
- **Nötr** (‘güzel ama…’) yorumlar ürünün geliştirilecek yönünü en net anlatan yorumlar; ürün ekibine raporlanmalı.
""")
    with c2:
        st.subheader("🔭 Gelecek çalışmalar")
        st.markdown("BERTurk gibi Türkçe **transformer** modelleri (embedding tabanlı) ile özellikle nötr "
                    "sınıfta iyileşme beklenir.")


# ================================================================ 11: KENDİ VERİN
# Kullanıcı kendi CSV dosyasını yükler. İki kullanım:
#  a) Etiketli veri (metin + duygu sütunu): tüm süreç (temizleme, EDA, 6 model,
#     karşılaştırma, tahmin) bu veriyle baştan çalışır.
#  b) Etiketsiz veri (sadece metin): hazır en iyi modelle toplu tahmin yapılır.
MAKS_SATIR = 30_000   # Streamlit Cloud'un belleği sınırlı; büyük dosyalardan örneklem alınır


def csv_oku(icerik: bytes) -> pd.DataFrame:
    """Ayırıcıyı (virgül, noktalı virgül, sekme) ve kodlamayı otomatik bulur."""
    for kodlama in ["utf-8-sig", "cp1254", "latin-1"]:
        try:
            return pd.read_csv(io.BytesIO(icerik), sep=None, engine="python", encoding=kodlama)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError("Dosya okunamadı")


@st.cache_resource(max_entries=2, show_spinner=False)
def yuklenen_veriyi_isle(icerik: bytes, metin_sut: str, etiket_sut: str, n: int):
    """Yüklenen veriyle tüm süreci çalıştırır: temizlik, EDA özetleri, 6 model."""
    df = csv_oku(icerik)[[metin_sut, etiket_sut]].dropna()
    df.columns = ["yorum", "etiket"]
    df["etiket"] = df["etiket"].astype(str).str.strip()
    rapor = {"ham": len(df)}
    if len(df) > n:
        df = df.groupby("etiket").sample(frac=n / len(df), random_state=42)  # sınıf oranları korunur
    rapor["orneklem"] = len(df)
    df["temiz"] = df["yorum"].astype(str).apply(temizle)
    df["islenmis"] = df["yorum"].astype(str).apply(on_isle)
    df = df[df["islenmis"].str.len() > 0]
    rapor["bos"] = rapor["orneklem"] - len(df)
    once = len(df)
    df = df.drop_duplicates(subset=["temiz"])
    rapor["tekrar"] = once - len(df)
    # en az 10 örneği olan sınıflar tutulur
    say = df["etiket"].value_counts()
    df = df[df["etiket"].isin(say[say >= 10].index)]
    rapor["son"] = len(df)
    df["kelime_sayisi"] = df["temiz"].str.split().str.len()

    siniflar = sorted(df["etiket"].unique())
    sik = {}
    for s in siniflar:
        c = Counter()
        for m in df.loc[df["etiket"] == s, "temiz"]:
            c.update(stop_word_cikar(tokenize(m)))
        sik[s] = c.most_common(20)

    egitim, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["etiket"])
    temsiller = {"BoW": lambda: CountVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000),
                 "TF-IDF": lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)}
    algoritmalar = {"Naive Bayes": lambda: MultinomialNB(alpha=0.5),
                    "Lojistik Regresyon": lambda: LogisticRegression(C=2.0, max_iter=2000),
                    "SVM (LinearSVC)": lambda: LinearSVC(C=0.3)}
    sonuclar, modeller = [], {}
    for tad, tf in temsiller.items():
        for aad, af in algoritmalar.items():
            pipe = Pipeline([("temsil", tf()), ("model", af())])
            bas = time.time()
            pipe.fit(egitim["islenmis"], egitim["etiket"])
            sure = time.time() - bas
            tahmin = pipe.predict(test["islenmis"])
            ad = f"{tad} + {aad}"
            sonuclar.append({"Model": ad, "Accuracy": accuracy_score(test["etiket"], tahmin),
                             "Precision": precision_score(test["etiket"], tahmin, average="macro", zero_division=0),
                             "Recall": recall_score(test["etiket"], tahmin, average="macro", zero_division=0),
                             "F1": f1_score(test["etiket"], tahmin, average="macro", zero_division=0),
                             "Süre (sn)": round(sure, 2)})
            modeller[ad] = (pipe, confusion_matrix(test["etiket"], tahmin, labels=siniflar))
    sonuc_df = pd.DataFrame(sonuclar).sort_values("F1", ascending=False).reset_index(drop=True)
    return df, rapor, siniflar, sik, sonuc_df, modeller, len(egitim), len(test)


def bolum_11():
    st.header("Kendi verinle dene")
    st.write("Başka bir metin veri seti yükleyin (CSV). Site, **temizleme → keşifsel analiz → 6 model → "
             "karşılaştırma → tahmin** adımlarının hepsini bu veriyle baştan çalıştırır.")
    ornek = pd.DataFrame({"yorum": ["Ürün harika, çok memnunum", "Fena değil, idare eder", "Berbat, iade ettim"],
                          "duygu": ["olumlu", "notr", "olumsuz"]})
    c1, c2 = st.columns([3, 1])
    dosya = c1.file_uploader("CSV dosyası (bir metin sütunu ve isteğe bağlı bir etiket sütunu)", type=["csv", "txt"],
                             key="kendi_csv")
    c2.download_button("📄 Örnek CSV indir", ornek.to_csv(index=False).encode("utf-8-sig"), "ornek_veri.csv", "text/csv")
    c2.caption("Etiketler herhangi bir şey olabilir: olumlu/olumsuz, 1-5 yıldız, spam/normal ...")
    if dosya is None:
        st.info("Dosya yüklenmedi. Denemek için sağdaki örnek CSV'yi indirip yükleyebilirsiniz.")
        return
    icerik = dosya.getvalue()
    try:
        ham = csv_oku(icerik)
    except ValueError:
        st.error("Dosya okunamadı. Virgül veya noktalı virgülle ayrılmış bir CSV yükleyin.")
        return
    st.markdown(f"**Yüklenen dosya:** {dosya.name} · {len(ham):,} satır · {ham.shape[1]} sütun".replace(",", "."))
    st.dataframe(ham.head(5), hide_index=True, width="stretch")
    sutunlar = list(ham.columns)
    metin_tahmini = max(sutunlar, key=lambda c: ham[c].astype(str).str.len().mean())
    c1, c2, c3 = st.columns(3)
    metin_sut = c1.selectbox("Metin sütunu", sutunlar, index=sutunlar.index(metin_tahmini), key="k_metin")
    etiket_secenek = ["(etiket yok: sadece tahmin)"] + [c for c in sutunlar if c != metin_sut]
    etiket_sut = c2.selectbox("Etiket (duygu) sütunu", etiket_secenek,
                              index=1 if len(etiket_secenek) > 1 else 0, key="k_etiket")
    n = c3.slider("En fazla kaç satır kullanılsın?", 1000, MAKS_SATIR, min(20_000, max(1000, len(ham))),
                  step=1000, key="k_n", help="Büyük dosyalarda sınıf oranları korunarak örneklem alınır.")

    # ---------------- (b) Etiketsiz: hazır modelle toplu tahmin
    if etiket_sut == etiket_secenek[0]:
        st.subheader("Toplu tahmin (hazır en iyi model ile)")
        metinler = ham[metin_sut].dropna().astype(str).head(n).tolist()
        with st.spinner("Tahmin ediliyor..."):
            sonuc = tahmin_tablosu(modeli_yukle(en_iyi["dosya"]), metinler)
        sonuc.insert(0, "yorum", metinler)
        dag = sonuc["tahmin"].value_counts().reindex(SIRA).fillna(0).reset_index()
        dag.columns = ["sınıf", "yorum"]
        k = st.columns(4)
        k[0].metric("Tahmin edilen yorum", len(sonuc))
        for kol, s in zip(k[1:], SIRA):
            kol.metric(f"{EMOJI[s]} {s}", f"%{(sonuc['tahmin'] == s).mean() * 100:.1f}")
        c1, c2 = st.columns([1, 2])
        c1.plotly_chart(px.pie(dag, names="sınıf", values="yorum", hole=.55, color="sınıf", color_discrete_map=RENK)
                        .update_layout(height=320, margin=dict(t=10, b=10)), width="stretch")
        filtre = c2.multiselect("Göster", SIRA, default=SIRA, key="k_tahmin_f")
        c2.dataframe(sonuc[sonuc["tahmin"].isin(filtre)].round(3), hide_index=True, width="stretch", height=280)
        st.download_button("⬇️ Sonuçları indir (CSV)", sonuc.to_csv(index=False).encode("utf-8-sig"),
                           "tahminler.csv", "text/csv")
        return

    # ---------------- (a) Etiketli: tüm süreç bu veriyle
    if not st.button("🚀 Bu veriyle analiz et ve modelleri eğit", type="primary", key="k_baslat") \
            and not st.session_state.get("k_calisti"):
        return
    st.session_state["k_calisti"] = True
    with st.spinner("Temizleniyor, analiz ediliyor ve 6 model eğitiliyor (veri boyutuna göre 10-60 sn)..."):
        try:
            df, rapor, siniflar, sik, sonuc_df, modeller, n_eg, n_te = yuklenen_veriyi_isle(
                icerik, metin_sut, etiket_sut, n)
        except ValueError as hata:
            st.error(f"Model eğitilemedi: {hata}. En az 2 sınıf ve her sınıfta en az 10 yorum olmalı.")
            return
    if len(siniflar) < 2:
        st.error("Etiket sütununda en az 2 farklı sınıf olmalı.")
        return
    palet = px.colors.qualitative.Set2
    renk = {s: RENK.get(s, palet[i % len(palet)]) for i, s in enumerate(siniflar)}

    st.subheader("1. Temizleme")
    k = st.columns(5)
    k[0].metric("Dosyadaki satır", f"{rapor['ham']:,}".replace(",", "."))
    k[1].metric("Kullanılan (örneklem)", f"{rapor['orneklem']:,}".replace(",", "."))
    k[2].metric("Boş kalan", f"-{rapor['bos']}")
    k[3].metric("Tekrar eden", f"-{rapor['tekrar']}")
    k[4].metric("Temiz veri", f"{rapor['son']:,}".replace(",", "."))

    st.subheader("2. Keşifsel analiz")
    dag = df["etiket"].value_counts().reset_index()
    dag.columns = ["sınıf", "yorum"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.pie(dag, names="sınıf", values="yorum", hole=.55, color="sınıf", color_discrete_map=renk,
                           title="Sınıf dağılımı").update_layout(height=340, margin=dict(t=50, b=10)), width="stretch")
    c2.plotly_chart(px.box(df, x="etiket", y="kelime_sayisi", color="etiket", color_discrete_map=renk, points=False,
                           title="Sınıflara göre yorum uzunluğu", labels={"etiket": "sınıf", "kelime_sayisi": "kelime"})
                    .update_layout(height=340, showlegend=False, margin=dict(t=50, b=10)), width="stretch")
    kolonlar = st.columns(min(len(siniflar), 4))
    for i, s in enumerate(siniflar[:8]):
        kd = pd.DataFrame(sik[s][:12], columns=["kelime", "frekans"])
        kolonlar[i % len(kolonlar)].plotly_chart(
            px.bar(kd[::-1], x="frekans", y="kelime", orientation="h", color_discrete_sequence=[renk[s]],
                   title=f"‘{s}’: en sık kelimeler").update_layout(height=380, margin=dict(t=50, b=10)),
            width="stretch")

    st.subheader("3. Modeller ve karşılaştırma")
    st.caption(f"Eğitim: {n_eg:,} · Test: {n_te:,} yorum (%80 / %20, sınıf oranları korunarak)".replace(",", "."))
    st.dataframe(sonuc_df.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1"], color="#cdeee9")
                 .format({"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}"}),
                 hide_index=True, width="stretch")
    c1, c2 = st.columns([3, 2])
    uzun = sonuc_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                         var_name="ölçüt", value_name="skor")
    c1.plotly_chart(px.bar(uzun, x="Model", y="skor", color="ölçüt", barmode="group",
                           title="6 modelin karşılaştırması")
                    .update_layout(height=400, margin=dict(t=50, b=10), legend_title=None), width="stretch")
    sec = c2.selectbox("Karışıklık matrisi için model", list(sonuc_df["Model"]), key="k_cm")
    c2.plotly_chart(px.imshow(pd.DataFrame(modeller[sec][1], index=siniflar, columns=siniflar), text_auto="d",
                              color_continuous_scale="Blues", labels=dict(x="Tahmin", y="Gerçek"))
                    .update_layout(height=340, margin=dict(t=10, b=10), coloraxis_showscale=False), width="stretch")

    st.subheader("4. Yeni metinde tahmin (bu veriyle eğitilen modellerle)")
    c1, c2 = st.columns([2, 1])
    metin = c1.text_input("Bir metin yazın:", str(df["yorum"].iloc[0])[:200], key="k_yeni")
    ad = c2.selectbox("Model", list(sonuc_df["Model"]), key="k_model")
    if metin.strip():
        pipe = modeller[ad][0]
        tahmin = pipe.predict([on_isle(metin)])[0]
        st.markdown(f'<div class="sonuc" style="background:{renk[tahmin]}">Tahmin: {tahmin}</div>',
                    unsafe_allow_html=True)
        if hasattr(pipe, "predict_proba"):
            olas = pd.DataFrame({"sınıf": pipe.classes_, "olasılık": pipe.predict_proba([on_isle(metin)])[0]})
            st.plotly_chart(px.bar(olas, x="olasılık", y="sınıf", orientation="h", color="sınıf",
                                   color_discrete_map=renk, range_x=[0, 1])
                            .update_layout(height=60 + 40 * len(siniflar), showlegend=False,
                                           margin=dict(t=10, b=10)), width="stretch")


# ================================================================ SAYFA DÜZENİ
ust_kisim()
SEKMELER = st.tabs(["🏠 Hakkında", "📚 Veri seti", "🧹 Ön işleme", "📊 Keşifsel analiz",
                    "🔢 Temsil ve modeller", "📏 Performans", "🆕 Yeni metin testi", "💡 Sonuçlar", "📂 Kendi verinle dene"])
with SEKMELER[0]:
    bolum_1()
with SEKMELER[1]:
    bolum_2()
with SEKMELER[2]:
    bolum_3()
    st.divider()
    bolum_5()
with SEKMELER[3]:
    bolum_4()
with SEKMELER[4]:
    bolum_6()
    st.divider()
    bolum_7()
with SEKMELER[5]:
    bolum_8()
with SEKMELER[6]:
    bolum_9()
with SEKMELER[7]:
    bolum_10()
with SEKMELER[8]:
    bolum_11()

st.divider()
st.caption("Veri: TRSAv1 (Aydoğan & Kocaman, 2023) · Kod: github.com/novarenttr/turkce-duygu-analizi · "
           "Python, scikit-learn, Streamlit")
