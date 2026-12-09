"""
app.py  -  Duygu analizi projesinin web sitesi (Streamlit)
==========================================================

Bilgisayarda çalıştırma (proje klasöründen):
    streamlit run app.py          -> tarayıcıda http://localhost:8501 açılır

Sayfa düzeni: en üstte tanıtım alanı ve "hemen deneyin" kutusu, altında sekmeler.
Sekmelerdeki 10 bölüm, hocanın proje dosyasındaki "Proje kapsamında yapılması
beklenen çalışmalar" maddeleriyle birebir aynıdır. Her bölümün başında
karşıladığı madde yazar. "Proje" sekmesinde tüm maddelerin kontrol listesi var.
Her bölüm bir fonksiyondur (bolum_1, bolum_2 ...); en alttaki SAYFA DÜZENİ
kısmı hangi bölümün hangi sekmede görüneceğini belirler.

Site, ağır hesapları kendisi yapmaz. src/eda.py ve src/model_egitimi.py
çalışınca ürettikleri dosyaları okur:
  outputs/results/site_verisi.json   (EDA özetleri, örnek yorumlar)
  models/model_bilgisi.json          (6 modelin skorları, hatalı örnekler)
  models/*.joblib                    (eğitilmiş 6 model)
"""

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

KOK = Path(__file__).resolve().parent
sys.path.append(str(KOK / "src"))   # src klasöründeki kodları kullanabilmek için
from on_isleme import STOP_WORDS, kok_bul, on_isle, stop_word_cikar, temizle, tokenize  # noqa: E402

GRAFIK = KOK / "outputs" / "figures"
SONUC = KOK / "outputs" / "results"
SIRA = ["olumlu", "notr", "olumsuz"]
EMOJI = {"olumlu": "😊", "notr": "😐", "olumsuz": "😞"}
RENK = {"olumlu": "#2a9d8f", "notr": "#8d99ae", "olumsuz": "#e76f51"}
RENK_OLCEGI = alt.Scale(domain=SIRA, range=[RENK[s] for s in SIRA])

st.set_page_config(page_title="Türkçe Duygu Analizi", page_icon="💬", layout="wide",
                   initial_sidebar_state="collapsed")


# --------------------------------------------------------------- Yükleme
@st.cache_data
def bilgileri_yukle():
    bilgi = json.loads((KOK / "models" / "model_bilgisi.json").read_text(encoding="utf-8"))
    site = json.loads((SONUC / "site_verisi.json").read_text(encoding="utf-8"))
    tablo = pd.read_csv(SONUC / "model_karsilastirma.csv")
    return bilgi, site, tablo


@st.cache_resource   # her model bir kere yüklenir, her tıklamada tekrar yüklenmez
def modeli_yukle(dosya):
    return joblib.load(KOK / "models" / dosya)


bilgi, site, tablo = bilgileri_yukle()
en_iyi = bilgi["en_iyi"]
en_iyi_skor = bilgi["modeller"][0]["test_skorlari"]
MODEL_ADLARI = [f"{m['temsil']} + {m['model']}" for m in bilgi["modeller"]]


def madde(metin):
    """Bölümün hocanın hangi maddesini karşıladığını gösteren kutu."""
    st.success(f"📌 **Hocanın maddesi:** {metin}")


def grafik(dosya, aciklama):
    st.image(str(GRAFIK / dosya), caption=aciklama)


def tahmin_tablosu(model, metinler):
    islenmis = [on_isle(m) for m in metinler]
    olas = pd.DataFrame(model.predict_proba(islenmis), columns=model.classes_)[SIRA]
    olas.insert(0, "tahmin", olas.idxmax(axis=1))
    return olas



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
@media (max-width: 800px) {.kartlar {grid-template-columns: repeat(2, 1fr);} .hero h1 {font-size: 1.7rem;}}
</style>
""", unsafe_allow_html=True)


def ust_kisim():
    """Sayfanın en üstü: tanıtım alanı (hero) + hemen deneme kutusu."""
    st.markdown(f"""
<div class="hero">
  <div class="etiket">İşletme Analitiği · 2026-2027 Güz · Proje 2: Doğal Dil İşleme</div>
  <h1>💬 Türkçe Yorumlarda Duygu Analizi</h1>
  <p>E-ticaret ürün yorumlarını makine öğrenmesiyle <b>olumlu 😊</b>, <b>nötr 😐</b> ve
     <b>olumsuz 😞</b> olarak otomatik sınıflandıran bir proje.</p>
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

# ================================================================ ANA SAYFA
def bolum_0():
    st.subheader("Hocanın istediği çalışmalar: kontrol listesi")
    st.caption("Proje dosyası, Proje 2 (NLP) › 'Proje kapsamında yapılması beklenen çalışmalar'. "
               "Yukarıdaki sekmelerden ilgili bölüme gidebilirsiniz.")
    st.table(pd.DataFrame({
        "Hocanın maddesi": [
            "Problemin ve proje amacının tanımlanması",
            "Uygun bir metinsel veri setinin bulunması",
            "Metin temizleme ve veri ön işleme işlemlerinin gerçekleştirilmesi",
            "Kelime sıklıkları, metin uzunlukları ve veri dağılımlarının incelenmesi",
            "Tokenization, stop words, stemming veya lemmatization",
            "TF-IDF, Bag of Words veya Embedding ile sayısal temsil",
            "Tercihe bağlı bir algoritmanın veya model yaklaşımının uygulanması",
            "Performans ölçütlerinin hesaplanması ve modellerin karşılaştırılması",
            "Yeni metinler üzerinde modelin test edilmesi",
            "Sonuçların görselleştirilmesi ve yorumlanması",
        ],
        "Projede ne yapıldı?": [
            "E-ticaret yorumlarını 3 duygu sınıfına ayırma; işletme için önemi",
            "TRSAv1: 150.000 Türkçe e-ticaret yorumu, kaynak linki ve makalesiyle",
            "Eksik/boş/çelişkili/tekrar eden veri temizliği; link, emoji, sayı, noktalama silme",
            "Sınıf dağılımı, kelime/karakter uzunlukları, en sık kelimeler, kelime bulutları",
            "Tokenization + Türkçe stop word listesi + Snowball stemming (+ stemming deneyi)",
            "Bag of Words ve TF-IDF (tek kelime + ikili kelime grupları)",
            "Naive Bayes, Lojistik Regresyon, Doğrusal SVM (2 temsil × 3 = 6 model)",
            "Accuracy, Precision, Recall, F1, karışıklık matrisi; 6 model karşılaştırıldı",
            "Yazılan her yeni yorum 6 modelden biriyle ya da hepsiyle test ediliyor",
            "Grafikler, etkili kelimeler, hata analizi, işletme önerileri, sınırlılıklar",
        ],
        "Sitedeki sekme": ["Proje", "Veri seti", "Ön işleme", "Keşifsel analiz", "Ön işleme",
                           "Temsil ve modeller", "Temsil ve modeller", "Performans", "Yeni metin testi",
                           "Sonuçlar"],
        "Durum": ["✅"] * 10,
    }))

# ================================================================ 1
def bolum_1():
    st.header("1. Problem ve amaç")
    madde("Problemin ve proje amacının tanımlanması")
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
    madde("Uygun bir metinsel veri setinin bulunması")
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

**Neden bu veri seti?** Türkçe, gerçek müşteri yorumu, 3 sınıflı (hocanın tanımıyla birebir) ve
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
    madde("Metin temizleme ve veri ön işleme işlemlerinin gerçekleştirilmesi")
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
    madde("Kelime sıklıkları, metin uzunlukları ve veri dağılımlarının incelenmesi")

    st.subheader("A) Veri dağılımı: sınıflar dengeli mi?")
    dag = pd.DataFrame({"sınıf": SIRA, "yorum": [site["sinif_sayilari"][s] for s in SIRA]})
    dag["oran"] = (dag["yorum"] / dag["yorum"].sum() * 100).round(1)
    c1, c2 = st.columns([2, 1])
    c1.altair_chart(alt.Chart(dag).mark_bar().encode(
        x=alt.X("sınıf", sort=SIRA, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("yorum", title="Yorum sayısı"),
        color=alt.Color("sınıf", scale=RENK_OLCEGI, legend=None),
        tooltip=["sınıf", "yorum", "oran"]).properties(height=280), width="stretch")
    c2.dataframe(dag, hide_index=True)
    c2.write("Sınıflar yaklaşık eşit (%32-35). Bu yüzden ek bir dengeleme yöntemine gerek yok "
             "ve accuracy yanıltıcı olmaz.")

    st.subheader("B) Metin uzunlukları")
    uz = pd.DataFrame(site["uzunluk_ozet"]).T.reindex(SIRA)
    uz.columns = ["Ort. kelime", "Medyan kelime", "Maks. kelime", "Ort. karakter"]
    st.dataframe(uz, width="stretch")
    hist = pd.DataFrame([{"sınıf": s, "kelime sayısı": int(k), "yorum": v}
                         for s in SIRA for k, v in site["uzunluk_hist"][s].items()])
    st.altair_chart(alt.Chart(hist).mark_line(point=False, strokeWidth=2.5).encode(
        x=alt.X("kelime sayısı", title="Yorumdaki kelime sayısı (60+ birleştirildi)"),
        y=alt.Y("yorum", title="Yorum sayısı"),
        color=alt.Color("sınıf", scale=RENK_OLCEGI),
        tooltip=["sınıf", "kelime sayısı", "yorum"]).properties(height=300),
        width="stretch")
    st.write("👉 Yorumlar **kısa**: yarısı 9-11 kelimeden az. Dağılım **sağa çarpık** (az sayıda çok "
             "uzun yorum var). **Olumlu** yorumlar biraz daha uzun; insanlar beğendikleri ürünü "
             "daha ayrıntılı anlatıyor.")

    st.subheader("C) Kelime sıklıkları")
    k = st.columns(3)
    k[0].metric("Toplam kelime (token)", f"{site['toplam_token']['ham']:,}".replace(",", "."))
    k[1].metric("Farklı kelime", f"{site['sozluk']['ham']:,}".replace(",", "."))
    k[2].metric("Yorum başına ort. kelime",
                f"{site['toplam_token']['ham'] / site['temiz_satir']:.1f}")
    n = st.slider("Her sınıf için kaç kelime gösterilsin?", 5, 40, 15)
    kolonlar = st.columns(3)
    for kol, s in zip(kolonlar, SIRA):
        df_k = pd.DataFrame(site["en_sik"][s][:n], columns=["kelime", "frekans"])
        kol.markdown(f"**{EMOJI[s]} {s}**")
        kol.altair_chart(alt.Chart(df_k).mark_bar(color=RENK[s]).encode(
            x=alt.X("frekans", title="Frekans"), y=alt.Y("kelime", sort="-x", title=None),
            tooltip=["kelime", "frekans"]).properties(height=22 * n), width="stretch")
    st.write("👉 'çok, güzel, ürün' her sınıfta sık. **Olumlu:** tavsiye, harika, gayet. "
             "**Olumsuz:** hiç, değil, kötü, beğenmedim, iade, almayın. **Nötr:** ama, fakat, biraz, pek. "
             "Nötr yorumlar çoğunlukla “güzel **ama** …” kalıbında, hem iyi hem kötü yön içeriyor.")
    st.subheader("D) Kelime bulutları")
    grafik("4_kelime_bulutlari.png", "Kelime ne kadar büyükse o sınıfta o kadar sık geçiyor")

# ================================================================ 5
def bolum_5():
    st.header("5. Tokenization, stop words, stemming")
    madde("Tokenization, stop words, stemming veya lemmatization gibi probleme uygun tekniklerin kullanılması")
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
    madde("TF-IDF, Bag of Words veya Embedding gibi yöntemlerle metinlerin sayısal olarak temsil edilmesi")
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
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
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
            "Hoca ‘TF-IDF, BoW veya Embedding’ dediği için bu projede BoW ve TF-IDF seçildi; "
            "embedding tabanlı BERTurk gelecek çalışma olarak önerildi.")

# ================================================================ 7
def bolum_7():
    st.header("7. Algoritmalar")
    madde("Tercihe bağlı bir algoritmanın veya model yaklaşımının uygulanması")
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
    madde("Probleme uygun performans ölçütlerinin hesaplanması ve modellerin karşılaştırılması")
    with st.expander("📖 Ölçütler ne anlama geliyor?", expanded=True):
        st.markdown("""
| Ölçüt | Formül | Soru |
|---|---|---|
| **Accuracy** | doğru / tümü | Yorumların yüzde kaçını doğru bildik? |
| **Precision** | TP / (TP + FP) | “Olumsuz” dediklerimizin ne kadarı gerçekten olumsuz? |
| **Recall** | TP / (TP + FN) | Gerçek olumsuz yorumların ne kadarını yakalayabildik? |
| **F1** | 2·P·R / (P + R) | Precision ve recall'un dengeli ortalaması |
| **Macro ortalama** | 3 sınıfın düz ortalaması | Her sınıfa eşit önem verir |
""")
    st.subheader("6 modelin karşılaştırması (test verisi)")
    goster = tablo.copy()
    goster.insert(0, "Sıra", range(1, len(goster) + 1))
    st.dataframe(goster.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1"], color="#cdeee9")
                 .format({"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}",
                          "Eğitim süresi (sn)": "{:.1f}"}), hide_index=True, width="stretch")
    uzun = tablo.assign(model=tablo["Temsil"] + " + " + tablo["Model"]).melt(
        id_vars="model", value_vars=["Accuracy", "Precision", "Recall", "F1"], var_name="ölçüt", value_name="skor")
    sira_modeller = list(goster["Temsil"] + " + " + goster["Model"])
    st.altair_chart(alt.Chart(uzun).mark_bar(clip=True).encode(
        x=alt.X("model", sort=sira_modeller, title=None, axis=alt.Axis(labelAngle=0, labelLimit=150)),
        xOffset=alt.XOffset("ölçüt", sort=["Accuracy", "Precision", "Recall", "F1"]),
        y=alt.Y("skor", scale=alt.Scale(domain=[0.76, 0.80]), title="Skor (eksen 0,76'dan başlıyor)"),
        color=alt.Color("ölçüt", sort=["Accuracy", "Precision", "Recall", "F1"],
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["model", "ölçüt", alt.Tooltip("skor", format=".4f")]).properties(height=340),
        width="stretch")
    st.write("👉 **TF-IDF + Lojistik Regresyon** en iyi. TF-IDF her algoritmada BoW'dan iyi ya da eşit. "
             "İlk 4 model arasındaki fark çok küçük (< 0,004); **Naive Bayes** 3 saniyede eğitilip neredeyse "
             "aynı başarıya ulaşıyor.")

    st.subheader("Seçilen modelin ayrıntısı")
    secim = st.selectbox("Model seçin:", MODEL_ADLARI, index=0, key="model_8")
    m = bilgi["modeller"][MODEL_ADLARI.index(secim)]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Sınıf bazında skorlar**")
        ss = pd.DataFrame(m["sinif_skorlari"]).T.reindex(SIRA)
        ss.columns = ["Precision", "Recall", "F1"]
        st.dataframe(ss, width="stretch")
        st.caption("Nötr sınıf her modelde en zor sınıf.")
    with c2:
        st.markdown("**Karışıklık matrisi**")
        cm = pd.DataFrame([{"gerçek": g, "tahmin": t, "adet": m["karisiklik_matrisi"][i][j]}
                           for i, g in enumerate(SIRA) for j, t in enumerate(SIRA)])
        taban = alt.Chart(cm).encode(x=alt.X("tahmin", sort=SIRA, title="Modelin tahmini"),
                                     y=alt.Y("gerçek", sort=SIRA, title="Gerçek sınıf"))
        st.altair_chart((taban.mark_rect().encode(color=alt.Color("adet", scale=alt.Scale(scheme="blues"), legend=None))
                         + taban.mark_text(fontSize=16).encode(
                             text="adet", color=alt.condition("datum.adet > 4000", alt.value("white"), alt.value("black"))))
                        .properties(height=280), width="stretch")
        st.caption("Köşegen (sol üstten sağ alta) = doğru tahminler.")

# ================================================================ 9
def bolum_9():
    st.header("9. Yeni metinlerde test")
    madde("Yeni metinler üzerinde modelin test edilmesi")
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

    sekme1, sekme2 = st.tabs(["🎯 Tek model ile tahmin", "⚖️ 6 modeli karşılaştır"])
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

# ================================================================ 10
def bolum_10():
    st.header("10. Sonuçların görselleştirilmesi ve yorumlanması")
    madde("Elde edilen sonuçların görselleştirilmesi ve yorumlanması")
    st.subheader("A) Model hangi kelimelere bakıyor?")
    grafik("7_etkili_kelimeler.png", "Lojistik regresyonda her sınıfı en çok belirleyen 15 ifade (model ağırlıkları)")
    st.write("👉 Model mantıklı kelimeler öğrenmiş: **olumlu** → harika, mükemmel, çok güzel; **olumsuz** → "
             "beğenmedi, iade, berbat, tavsiye etmiyor, almayın; **nötr** → ama, fakat, biraz, idare. "
             "**İkili kelime grupları işe yaradı:** ‘küçük değil’ olumlu, ‘kötü değil’ nötr sınıfını belirliyor.")
    st.subheader("B) Hangi sınıflar karışıyor?")
    grafik("6_karisiklik_matrisi.png", "En iyi modelin karışıklık matrisi (sağdaki: oranlar)")
    st.write("👉 Olumlu ve olumsuz yorumlar **neredeyse hiç karışmıyor** (%2-3). Hataların çoğu **nötr** "
             "sınıfta: nötr yorumlar hem olumlu hem olumsuz ifade içeriyor. Bu, insanların bile "
             "zorlandığı bir ayrım (veride 1.050 çelişkili etiket bulunması da bunu gösteriyor).")
    st.subheader("C) Hata analizi: modelin yanlış bildiği gerçek test yorumları")
    hata = pd.DataFrame(bilgi["hatali_ornekler"]).rename(
        columns={"yorum": "Yorum", "etiket": "Gerçek", "tahmin": "Modelin tahmini"})
    n = st.slider("Kaç örnek?", 5, 60, 12)
    st.dataframe(hata.head(n), hide_index=True, width="stretch")
    st.write("👉 Hataların çoğu ya **etiketin kendisinin tartışmalı** olduğu yorumlar ya da yazım hatası, "
             "ironi veya bağlam gerektiren cümleler (‘cildim hassas olduğu için sivilce yaptı’).")
    st.subheader("D) Sonuç")
    st.markdown(f"""
- En iyi model **{en_iyi['temsil']} + {en_iyi['model']}**: doğruluk **%{en_iyi_skor['Accuracy'] * 100:.1f}**,
  macro F1 **{en_iyi_skor['F1']:.3f}**. 10 yorumdan yaklaşık 8'i doğru sınıflandırılıyor.
- Basit ve hızlı yöntemler (TF-IDF + doğrusal model) bu veri setinde güçlü sonuç veriyor.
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
        st.subheader("⚠️ Sınırlılıklar")
        st.markdown("""
- Veride site / ürün kategorisi bilgisi yok.
- Yorumlar ağırlıklı kozmetik ve giyim; başka alanlarda başarı düşebilir.
- BoW/TF-IDF kelime sırasını ve bağlamı sınırlı yakalar; ironi anlaşılmaz.
- Nötr sınıfın etiketleri tutarsız olabiliyor.
""")
        st.subheader("🔭 Gelecek çalışmalar")
        st.markdown("BERTurk gibi Türkçe **transformer** modelleri (embedding tabanlı) ile özellikle nötr "
                    "sınıfta iyileşme beklenir.")


# ================================================================ SAYFA DÜZENİ
ust_kisim()
SEKMELER = st.tabs(["🏠 Proje", "📚 Veri seti", "🧹 Ön işleme", "📊 Keşifsel analiz",
                    "🔢 Temsil ve modeller", "📏 Performans", "🆕 Yeni metin testi", "💡 Sonuçlar"])
with SEKMELER[0]:
    bolum_1()
    st.divider()
    bolum_0()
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

st.divider()
st.caption("Veri: TRSAv1 (Aydoğan & Kocaman, 2023) · Kod: github.com/novarenttr/turkce-duygu-analizi · "
           "Python, scikit-learn, Streamlit")
