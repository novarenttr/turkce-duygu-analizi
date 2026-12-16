"""
on_isleme.py  -  Metin temizleme ve ön işleme adımları
=======================================================

Bu dosyadaki fonksiyonlar hem model eğitiminde hem de web sitesinde
(app.py) AYNI şekilde kullanılır. Böylece model, eğitimde gördüğü
metinle aynı biçimdeki metni tahmin sırasında da görür.

Adımlar (sırasıyla):
1. Küçük harfe çevirme (Türkçeye özel: "I" -> "ı", "İ" -> "i")
2. Temizleme: link, kullanıcı adı (@...), sayı, emoji, noktalama silinir
3. Tokenization: metni kelimelere (token) bölme
4. Stop words: anlam taşımayan sık kelimeleri (ve, bir, bu...) çıkarma
   NOT: "değil", "yok", "hiç", "ama", "fakat" gibi kelimeler duyguyu
   değiştirdiği için stop word listesine BİLEREK eklenmedi.
5. Stemming: kelimeyi köküne indirme (Snowball Turkish stemmer)
   örnek: "kitaplarımızdan" -> "kitap", "kargoda" -> "kargo"
"""

import re

import snowballstemmer

# Türkçe kök bulucu (stemmer). Snowball algoritmasının Türkçe sürümü.
_stemmer = snowballstemmer.stemmer("turkish")

# Türkçe stop word listesi (elle hazırlandı).
# Olumsuzluk / zıtlık bildiren kelimeler (değil, yok, hiç, ama, fakat, ancak,
# ne ... ne) duygu analizinde çok önemli olduğu için listede YOK.
STOP_WORDS = {
    "acaba", "ait", "altı", "altmış", "ayrıca", "bana", "bazı", "belki", "ben",
    "benden", "beni", "benim", "beş", "bile", "bin", "bir", "biri", "birkaç",
    "birçok", "biz", "bize", "bizi", "bizim", "bu", "buna", "bunda", "bundan",
    "bunu", "bunun", "da", "daha", "dahi", "de", "defa", "diye", "doksan",
    "dokuz", "dört", "elli", "en", "gibi", "hem", "hep", "hepsi", "her",
    "için", "iki", "ile", "ise", "işte", "kadar", "kendi", "kendine", "ki",
    "kim", "kimi", "kırk", "mi", "mı", "mu", "mü", "nasıl", "ne", "neden",
    "nerde", "nerede", "nereye", "niye", "o", "on", "ona", "ondan", "onlar",
    "onlardan", "onları", "onların", "onu", "onun", "otuz", "sanki", "sekiz",
    "seksen", "sen", "senden", "seni", "senin", "siz", "sizden", "sizi",
    "sizin", "şey", "şeyden", "şeyi", "şeyler", "şu", "şuna", "şunda",
    "şundan", "şunu", "trilyon", "tüm", "üç", "üzere", "ve", "veya", "ya",
    "yani", "yedi", "yetmiş", "yirmi", "yine", "zaten", "olarak", "olan",
    "oldu", "olduğu", "olur", "var",
}

# Düzenli ifadeler (regex) - bir kere derlenir, hızlı çalışır.
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_SAYI = re.compile(r"\d+")
_HARF_DISI = re.compile(r"[^a-zçğıöşü\s]")  # Türkçe harfler dışındaki her şey
_BOSLUK = re.compile(r"\s+")


def turkce_kucuk_harf(metin: str) -> str:
    """Python'un lower() fonksiyonu 'I' harfini 'i' yapar; Türkçede 'ı' olmalı."""
    return metin.replace("I", "ı").replace("İ", "i").lower()


def temizle(metin: str) -> str:
    """1. ve 2. adım: küçük harf + link/sayı/emoji/noktalama temizliği."""
    metin = turkce_kucuk_harf(str(metin))
    metin = _URL.sub(" ", metin)
    metin = _MENTION.sub(" ", metin)
    metin = _SAYI.sub(" ", metin)
    metin = _HARF_DISI.sub(" ", metin)   # emoji ve noktalama burada gider
    metin = _BOSLUK.sub(" ", metin).strip()
    return metin


def tokenize(metin: str) -> list:
    """3. adım: temiz metni boşluklardan bölerek kelime listesi yapar."""
    return metin.split()


def stop_word_cikar(tokenler: list) -> list:
    """4. adım: stop word'leri ve tek harfli tokenleri atar."""
    return [t for t in tokenler if t not in STOP_WORDS and len(t) > 1]


def kok_bul(tokenler: list) -> list:
    """
    5. adım: kelimeleri köküne indirir (stemming).
    Snowball, kısa kelimeleri fazla kırpıyor ("ürün" -> "ür", "ama" -> "am").
    Bu yüzden sadece 5 harf ve daha uzun kelimelere kök bulma uygulanır.
    """
    return [_stemmer.stemWord(t) if len(t) >= 5 else t for t in tokenler]


def on_isle(metin: str, stemming: bool = True) -> str:
    """
    Tüm adımları sırayla uygular ve modele verilecek metni döndürür.
    stemming=False verilirse kök bulma adımı atlanır (karşılaştırma için).
    """
    tokenler = tokenize(temizle(metin))
    tokenler = stop_word_cikar(tokenler)
    if stemming:
        tokenler = kok_bul(tokenler)
    return " ".join(tokenler)


if __name__ == "__main__":
    # Dosyayı tek başına çalıştırınca örnek gösterir:  python kodlar/on_isleme.py
    ornek = "Ürün ÇOK güzel ama kargo 5 gün sürdü 😡 www.ornek.com"
    print("Orijinal     :", ornek)
    print("Temizlenmiş  :", temizle(ornek))
    print("Tokenler     :", tokenize(temizle(ornek)))
    print("Stop word yok:", stop_word_cikar(tokenize(temizle(ornek))))
    print("Son hali     :", on_isle(ornek))
