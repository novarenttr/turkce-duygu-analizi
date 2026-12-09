"""
app.py  -  Duygu analizi projesinin web sitesi (Streamlit)
==========================================================

Bilgisayarda çalıştırma (proje klasöründen):
    streamlit run app.py          -> tarayıcıda http://localhost:8501 açılır

Sitenin bölümleri, hocanın proje dosyasındaki "Proje kapsamında yapılması
beklenen çalışmalar" maddeleriyle birebir aynı sıradadır:
  1. Problemin ve proje amacının tanımlanması
  2. Uygun bir metinsel veri setinin bulunması
  3. Metin temizleme ve veri ön işleme
  4. Kelime sıklıkları, metin uzunlukları ve veri dağılımları
  5. Tokenization, stop words, stemming
  6. TF-IDF / Bag of Words ile sayısal temsil
  7. Algoritmaların uygulanması
  8. Performans ölçütleri ve modellerin karşılaştırılması
  9. Yeni metinler üzerinde test
 10. Sonuçların görselleştirilmesi ve yorumlanması
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

KOK = Path(__file__).resolve().parent
sys.path.append(str(KOK / "src"))   # src klasöründeki kodları kullanabilmek için
from on_isleme import STOP_WORDS, kok_bul, on_isle, stop_word_cikar, temizle, tokenize  # noqa: E402

GRAFIK = KOK / "outputs" / "figures"
SONUC = KOK / "outputs" / "results"
EMOJI = {"olumlu": "😊", "notr": "😐", "olumsuz": "😞"}

st.set_page_config(page_title="Türkçe Duygu Analizi", page_icon="💬", layout="wide")


# --------------------------------------------------------------- Yükleme
@st.cache_data
def bilgileri_yukle():
    bilgi = json.loads((KOK / "models" / "model_bilgisi.json").read_text(encoding="utf-8"))
    tablo = pd.read_csv(SONUC / "model_karsilastirma.csv")
    stem = pd.read_csv(SONUC / "stemming_deneyi.csv")
    eda = (SONUC / "eda_ozet.txt").read_text(encoding="utf-8")
    return bilgi, tablo, stem, eda


@st.cache_resource   # her model bir kere yüklenir, her tıklamada tekrar yüklenmez
def modeli_yukle(dosya):
    return joblib.load(KOK / "models" / dosya)


bilgi, tablo, stem_tablo, eda_ozet = bilgileri_yukle()
en_iyi = bilgi["en_iyi"]
en_iyi_skor = bilgi["modeller"][0]["test_skorlari"]

# --------------------------------------------------------------- Yan menü
BOLUMLER = [
    "1. Problem ve amaç",
    "2. Veri seti",
    "3. Metin temizleme ve ön işleme",
    "4. Kelime sıklıkları, uzunluklar, dağılımlar",
    "5. Tokenization, stop words, stemming",
    "6. Sayısal temsil (BoW / TF-IDF)",
    "7. Algoritmalar",
    "8. Performans ve model karşılaştırması",
    "9. Yeni metinde test",
    "10. Görselleştirme ve yorum",
]
st.sidebar.title("💬 Duygu Analizi")
bolum = st.sidebar.radio("Bölümler", BOLUMLER, index=8)
st.sidebar.caption(f"En iyi model: {en_iyi['temsil']} + {en_iyi['model']}\n\n"
                   f"Test doğruluğu: %{en_iyi_skor['Accuracy'] * 100:.1f} · "
                   f"Macro F1: {en_iyi_skor['F1']:.3f}")

st.title("Türkçe E-Ticaret Yorumlarında Duygu Analizi")
st.caption("İşletme Analitiği 2026-2027 Güz · Proje 2: Doğal Dil İşleme (NLP)")
st.header(bolum)


def grafik(dosya, aciklama):
    st.image(str(GRAFIK / dosya), caption=aciklama)


# ================================================================ 1
if bolum == BOLUMLER[0]:
    st.markdown("""
**Problem:** E-ticaret sitelerinde her gün binlerce ürün yorumu yazılıyor. İşletmelerin bunları tek
tek okuyup hangi ürünlerin beğenildiğini, hangilerinde sorun olduğunu anlaması mümkün değil.

**Amaç:** Türkçe ürün yorumlarını doğal dil işleme ve makine öğrenmesiyle otomatik olarak
**olumlu**, **nötr** ve **olumsuz** olarak sınıflandıran bir model geliştirmek; farklı yöntemleri
karşılaştırıp en iyisini seçmek ve yeni yorumlarda kullanılabilir hale getirmek.

**İşletme için önemi:**
- Olumsuz yorumlar otomatik ayrılıp müşteri hizmetlerine hızlıca yönlendirilebilir.
- Ürün bazında olumsuz yorum oranı izlenerek sorunlu ürünler erken fark edilir.
- Olumsuz yorumlarda sık geçen kelimeler (beden, kalıp, kumaş, iade) iyileştirme alanlarını gösterir.
""")

# ================================================================ 2
elif bolum == BOLUMLER[1]:
    st.markdown("""
**TRSAv1 (Turkish Sentiment Analysis Version 1)**: Türk e-ticaret sitelerinden toplanmış ürün yorumları.

- **Kaynak bağlantısı:** [github.com/maydogan23/TRSAv1-Dataset](https://github.com/maydogan23/TRSAv1-Dataset)
- **Makale:** Aydoğan, M., & Kocaman, V. (2023). TRSAv1: A new benchmark dataset for classifying user
  reviews on Turkish e-commerce websites. *Journal of Information Science, 49*(6), 1711–1725.
  [doi.org/10.1177/01655515221074328](https://doi.org/10.1177/01655515221074328)
- **Gözlem sayısı:** 150.000 yorum (50.000 olumlu, 50.000 olumsuz, 50.000 nötr)
""")
    st.subheader("Değişkenler")
    st.table(pd.DataFrame({
        "Değişken": ["id", "score", "review"],
        "Tür": ["Tam sayı", "Kategorik (hedef değişken)", "Metin"],
        "Açıklama": ["Satır numarası",
                     "Positive / Negative / Neutral → olumlu / olumsuz / notr",
                     "Kullanıcının yazdığı ürün yorumu"]}))
    st.subheader("Örnek satırlar")
    ham = pd.read_csv(KOK / "data" / "TRSAv1.csv", nrows=8)
    st.dataframe(ham, hide_index=True, width="stretch")
    st.info("Veride yorumun hangi siteden ya da hangi ürün kategorisinden geldiği bilgisi yoktur.")

# ================================================================ 3
elif bolum == BOLUMLER[2]:
    st.subheader("Eksik, hatalı ve tekrar eden veriler")
    st.table(pd.DataFrame({
        "Kontrol": ["Eksik değer", "Temizlikten sonra boş kalan (sadece emoji/sayı)",
                    "Farklı etiketlerle tekrar eden (çelişkili) metin",
                    "Aynı etiketle tekrar eden yorum", "Kalan temiz veri"],
        "Sonuç": ["0", "60 yorum silindi", "1.050 farklı metin silindi",
                  "3.724 kopya silindi", "136.619 yorum"]}))
    st.subheader("Metin temizleme adımları")
    st.markdown("""
1. **Küçük harfe çevirme** (Türkçeye özel: `I → ı`, `İ → i`)
2. **Link, kullanıcı adı (@...), sayı, emoji ve noktalama işaretlerinin silinmesi**
3. Fazla boşlukların tek boşluğa indirilmesi
""")
    ornek = st.text_input("Temizlemeyi denemek için bir yorum yazın:",
                          "Ürün ÇOK güzel!!! ama kargo 5 gün sürdü 😡 www.ornek.com")
    st.write("**Temizlenmiş hali:**", temizle(ornek))

# ================================================================ 4
elif bolum == BOLUMLER[3]:
    st.subheader("Sınıf dağılımı")
    grafik("1_sinif_dagilimi.png", "Temizlik sonrası sınıf dağılımı (dengeli)")
    st.subheader("Metin uzunlukları")
    grafik("2_metin_uzunlugu.png", "Sınıflara göre kelime sayısı")
    st.table(pd.DataFrame({"Sınıf": ["olumlu", "notr", "olumsuz"],
                           "Ort. kelime": [13.7, 12.0, 12.2], "Medyan kelime": [11, 9, 9],
                           "Ort. karakter": [96.6, 82.1, 83.2]}))
    st.subheader("Kelime sıklıkları")
    grafik("3_en_sik_kelimeler.png", "Her sınıfta en sık 15 kelime (stop word'ler çıkarılmış)")
    grafik("4_kelime_bulutlari.png", "Sınıflara göre kelime bulutları")
    with st.expander("Tüm sayısal özet (eda_ozet.txt)"):
        st.text(eda_ozet)

# ================================================================ 5
elif bolum == BOLUMLER[4]:
    st.markdown("""
- **Tokenization:** Temiz metin boşluklardan bölünerek kelimelere (token) ayrılır.
- **Stop words:** "ve, bir, bu, için" gibi anlam taşımayan sık kelimeler çıkarılır.
  **Dikkat:** "değil, yok, hiç, ama, fakat" duyguyu değiştirdiği için bilerek *çıkarılmadı*.
- **Stemming:** Kelimeler köküne indirilir (Snowball Türkçe kök bulucu). Kısa kelimeleri fazla
  kırptığı için ("ürün → ür") yalnızca 5 harf ve üzeri kelimelere uygulanır.
""")
    ornek = st.text_input("Bir yorum yazın, adımları görün:",
                          "Kargo çok hızlıydı ama ürünün kumaşı hiç beğenmediğim kalitedeydi")
    t1 = tokenize(temizle(ornek))
    t2 = stop_word_cikar(t1)
    t3 = kok_bul(t2)
    st.write("**Tokenization:**", t1)
    st.write("**Stop word çıkarıldıktan sonra:**", t2)
    st.write("**Stemming sonrası (modele giden metin):**", " ".join(t3))
    with st.expander(f"Kullanılan stop word listesi ({len(STOP_WORDS)} kelime)"):
        st.write(", ".join(sorted(STOP_WORDS)))
    st.subheader("Ek deney: Stemming işe yarıyor mu?")
    st.dataframe(stem_tablo.round(4), hide_index=True)
    st.markdown("Fark çok küçük (0,0001). Veri büyük olduğu için model kelimelerin ekli "
                "biçimlerini zaten ayrı ayrı öğrenebiliyor; stemming sözlüğü küçülttüğü için kullanıldı.")

# ================================================================ 6
elif bolum == BOLUMLER[5]:
    st.markdown("""
Makine öğrenmesi modelleri metni değil sayıyı anlar. İki yöntem karşılaştırıldı:

- **Bag of Words (BoW):** Her yorum, her kelimenin o yorumda **kaç kez** geçtiğini gösteren bir vektör olur.
- **TF-IDF:** `TF (yorumdaki sıklık) × IDF = log(N / kelimenin geçtiği yorum sayısı)`.
  Her yerde geçen kelimelerin ("ürün") ağırlığı düşer, ayırt edici kelimelerin ("berbat") ağırlığı artar.

**Ortak ayarlar:** tek kelimeler + ikili kelime grupları (`ngram_range=(1,2)`, ör. "kötü değil"),
en az 3 yorumda geçme şartı (`min_df=3`), en fazla 100.000 özellik.
""")
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    st.subheader("Küçük örnek")
    cumleler = ["ürün çok güzel", "ürün hiç güzel değil", "kargo çok hızlı ürün güzel"]
    st.write("Örnek yorumlar (ön işlenmiş):", cumleler)
    bow = CountVectorizer()
    st.write("**Bag of Words**")
    st.dataframe(pd.DataFrame(bow.fit_transform(cumleler).toarray(),
                              columns=bow.get_feature_names_out()), width="stretch")
    tf = TfidfVectorizer()
    st.write("**TF-IDF** (her yorumda geçen 'ürün' kelimesinin ağırlığı düşük)")
    st.dataframe(pd.DataFrame(tf.fit_transform(cumleler).toarray(),
                              columns=tf.get_feature_names_out()).round(2), width="stretch")

# ================================================================ 7
elif bolum == BOLUMLER[6]:
    st.markdown(f"""
Veri **%80 eğitim ({bilgi['egitim_boyutu']:,} yorum)** ve **%20 test ({bilgi['test_boyutu']:,} yorum)**
olarak, sınıf oranları korunarak bölündü. 2 temsil × 3 algoritma = **6 model** eğitildi.

| Algoritma | Nasıl çalışır? | Parametre |
|---|---|---|
| **Multinomial Naive Bayes** | Bayes teoremi: P(sınıf \\| kelimeler) ∝ P(sınıf) × Π P(kelime \\| sınıf). Kelimeleri bağımsız varsayar, çok hızlıdır. | alpha = 0,5 |
| **Lojistik Regresyon** | Her kelimeye her sınıf için bir ağırlık öğrenir; toplamı softmax ile olasılığa çevirir. | C = 2,0 |
| **Doğrusal SVM (LinearSVC)** | Sınıfları en geniş marjla ayıran düzlemi bulur; seyrek metin verisinde güçlüdür. | C = 0,3 |

Her model bir scikit-learn `Pipeline` içinde (temsil + algoritma) eğitildi. Kod: `src/model_egitimi.py`.
""")

# ================================================================ 8
elif bolum == BOLUMLER[7]:
    st.markdown("Ölçütler test verisinde, **macro ortalama** ile (3 sınıfa eşit ağırlık) hesaplandı.")
    st.dataframe(tablo.round(4), hide_index=True, width="stretch")
    grafik("5_model_karsilastirma.png", "6 modelin macro F1 skorları")
    st.subheader("Karışıklık matrisi")
    secenekler = [f"{m['temsil']} + {m['model']}" for m in bilgi["modeller"]]
    secim = st.selectbox("Model seçin:", secenekler, index=0)
    m = bilgi["modeller"][secenekler.index(secim)]
    cm = pd.DataFrame(m["karisiklik_matrisi"], index=[f"gerçek: {s}" for s in bilgi["siniflar"]],
                      columns=[f"tahmin: {s}" for s in bilgi["siniflar"]])
    st.dataframe(cm, width="stretch")
    st.caption("Satırlar gerçek sınıf, sütunlar modelin tahmini. Köşegen = doğru tahminler.")
    with st.expander("Ölçütlerin anlamı"):
        st.markdown("""
- **Accuracy:** doğru tahmin / tüm tahminler
- **Precision:** "olumlu" dediklerimizin ne kadarı gerçekten olumlu? TP / (TP + FP)
- **Recall:** gerçekte olumlu olanların ne kadarını bulduk? TP / (TP + FN)
- **F1:** precision ve recall'un harmonik ortalaması
""")

# ================================================================ 9
elif bolum == BOLUMLER[8]:
    secenekler = [f"{m['temsil']} + {m['model']}" for m in bilgi["modeller"]]
    secim = st.selectbox("Model seçin (varsayılan: en iyi model):", secenekler, index=0)
    m = bilgi["modeller"][secenekler.index(secim)]
    st.caption(f"Bu modelin test sonucu: Accuracy {m['test_skorlari']['Accuracy']:.3f} · "
               f"Macro F1 {m['test_skorlari']['F1']:.3f}")
    model = modeli_yukle(m["dosya"])

    yorumlar = st.text_area("Yorum(lar) yazın, her satıra bir tane:",
                            "Ürün güzel ama kargo çok geç geldi\n"
                            "Harika bir ürün, herkese tavsiye ederim\n"
                            "Bir haftada bozuldu, kesinlikle almayın",
                            height=120)
    if st.button("Tahmin et", type="primary"):
        metinler = [s for s in yorumlar.splitlines() if s.strip()]
        islenmis = [on_isle(s) for s in metinler]
        olasilik = pd.DataFrame(model.predict_proba(islenmis), columns=model.classes_)
        olasilik = olasilik[["olumlu", "notr", "olumsuz"]]
        for metin, (_, satir) in zip(metinler, olasilik.iterrows()):
            tahmin = satir.idxmax()
            st.markdown(f"**{metin}**  \n{EMOJI[tahmin]} **{tahmin.upper()}** "
                        f"(%{satir.max() * 100:.1f}) · olumlu %{satir['olumlu'] * 100:.1f} · "
                        f"nötr %{satir['notr'] * 100:.1f} · olumsuz %{satir['olumsuz'] * 100:.1f}")
        if len(metinler) == 1:
            st.bar_chart(olasilik.iloc[0], horizontal=True)

# ================================================================ 10
elif bolum == BOLUMLER[9]:
    grafik("6_karisiklik_matrisi.png", "En iyi modelin karışıklık matrisi")
    grafik("7_etkili_kelimeler.png", "Her sınıfı en çok belirleyen ifadeler (lojistik regresyon ağırlıkları)")
    st.subheader("Yorum")
    st.markdown(f"""
- En iyi model **{en_iyi['temsil']} + {en_iyi['model']}**: doğruluk
  **%{en_iyi_skor['Accuracy'] * 100:.1f}**, macro F1 **{en_iyi_skor['F1']:.3f}**.
- **TF-IDF** her algoritmada BoW'dan iyi ya da eşit çıktı. İlk üç model arasındaki fark çok küçük (~0,003);
  Naive Bayes birkaç saniyede eğitilip neredeyse aynı başarıya ulaştı.
- **Olumlu ve olumsuz** yorumlar birbirine neredeyse hiç karışmıyor. Hataların çoğu **nötr** sınıfta:
  nötr yorumlar "güzel **ama** ..." gibi hem olumlu hem olumsuz ifade içeriyor (nötr F1 ≈ 0,71).
- Model mantıklı kelimeler öğrendi: olumlu → "harika, mükemmel, çok güzel"; olumsuz → "beğenmedi, iade,
  berbat, tavsiye etmiyor"; nötr → "ama, fakat, biraz, idare". İkili gruplar işe yaradı: "küçük değil" olumlu,
  "kötü değil" nötr.
- Olumsuz yorumlarda "kumaş, beden, kalıp, dar" öne çıkıyor: giyimde en büyük şikâyet beden/kalıp.

**Sınırlılıklar:** site/kategori bilgisi yok; yorumlar çoğunlukla kozmetik ve giyim; BoW/TF-IDF bağlamı
ve ironiyi sınırlı yakalar; nötr etiketlerde tutarsızlık var. **Geliştirme:** BERTurk gibi transformer modelleri.
""")
