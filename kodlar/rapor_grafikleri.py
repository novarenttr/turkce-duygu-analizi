"""
rapor_grafikleri.py  -  Rapor için ek grafikler
===============================================

Çalıştırma (kesifsel_analiz.py ve model_egitimi.py'den sonra):   python kodlar/rapor_grafikleri.py

model_egitimi.py ve kesifsel_analiz.py'nin kaydettiği sonuçlardan şu grafikleri çizer:
  8_roc_egrileri.png, 9_ogrenme_egrisi.png, 10_ikili_kelimeler.png, 11_guven_dagilimi.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent.parent
GRAFIK = KOK / "ciktilar" / "grafikler"
SIRA = ["olumlu", "notr", "olumsuz"]
RENK = {"olumlu": "#2a9d8f", "notr": "#8d99ae", "olumsuz": "#e76f51"}

bilgi = json.loads((KOK / "modeller" / "model_bilgisi.json").read_text(encoding="utf-8"))
site = json.loads((KOK / "ciktilar" / "sonuclar" / "ozet_veriler.json").read_text(encoding="utf-8"))
en_iyi = bilgi["modeller"][0]

# ROC ve precision-recall eğrileri (en iyi model)
fig, eks = plt.subplots(1, 2, figsize=(12, 4.8))
for s in SIRA:
    r = en_iyi["roc"][s]
    eks[0].plot(r["fpr"], r["tpr"], color=RENK[s], lw=2.2, label=f"{s} (AUC = {r['auc']:.3f})")
    eks[1].plot(r["recall"], r["precision"], color=RENK[s], lw=2.2, label=f"{s} (AP = {r['ap']:.3f})")
eks[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
eks[0].set(title="ROC eğrileri (bir sınıf - diğerleri)", xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı")
eks[1].set(title="Precision-Recall eğrileri", xlabel="Recall", ylabel="Precision", ylim=(0.3, 1.02))
for ax in eks:
    ax.legend(loc="lower right" if ax is eks[0] else "lower left")
    ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig(GRAFIK / "8_roc_egrileri.png", dpi=150)
plt.close()

# Öğrenme eğrisi
oe = bilgi["ogrenme_egrisi"]
x = [o["yorum_sayisi"] for o in oe]
plt.figure(figsize=(7.5, 4.3))
plt.plot(x, [o["egitim_f1"] for o in oe], "o-", color="#264653", label="Eğitim verisi")
plt.plot(x, [o["test_f1"] for o in oe], "o-", color="#e9c46a", label="Test verisi")
plt.xlabel("Eğitimde kullanılan yorum sayısı")
plt.ylabel("Macro F1")
plt.title("Öğrenme eğrisi (TF-IDF + Lojistik Regresyon)")
plt.grid(alpha=.3)
plt.legend()
plt.tight_layout()
plt.savefig(GRAFIK / "9_ogrenme_egrisi.png", dpi=150)
plt.close()

# İkili kelime grupları
fig, eks = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, s in zip(eks, SIRA):
    veri = site["bigram"][s][:12][::-1]
    ax.barh([v[0] for v in veri], [v[1] for v in veri], color=RENK[s])
    ax.set_title(f"{s}: en sık 12 ikili kelime grubu")
    ax.set_xlabel("Frekans")
plt.tight_layout()
plt.savefig(GRAFIK / "10_ikili_kelimeler.png", dpi=150)
plt.close()

# Modelin güven dağılımı
gh = bilgi["guven_hist"]
orta = [(a + b) / 2 for a, b in zip(gh["araliklar"][:-1], gh["araliklar"][1:])]
genislik = (gh["araliklar"][1] - gh["araliklar"][0]) * 0.9
plt.figure(figsize=(7.5, 4.3))
plt.bar(orta, gh["dogru"], width=genislik, color="#2a9d8f", label="Doğru tahmin")
plt.bar(orta, gh["yanlis"], width=genislik, bottom=gh["dogru"], color="#e76f51", label="Yanlış tahmin")
plt.xlabel("Modelin tahmin ettiği sınıfa verdiği olasılık")
plt.ylabel("Test yorumu sayısı")
plt.title("Model ne kadar emin olduğunda ne kadar doğru?")
plt.legend()
plt.tight_layout()
plt.savefig(GRAFIK / "11_guven_dagilimi.png", dpi=150)
plt.close()
print("Rapor grafikleri kaydedildi:", GRAFIK)
