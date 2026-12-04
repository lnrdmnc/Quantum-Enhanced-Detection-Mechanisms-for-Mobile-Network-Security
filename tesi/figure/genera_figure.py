"""Genera le figure della tesi dai risultati della repo.

Uso (dalla radice della repo):  python tesi/figure/genera_figure.py
Richiede numpy, pandas, matplotlib. I valori del regime debole sono quelli di
results/regime_debole/README.md (le tabelle complete sono sul server).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
GRIGIO, BLU = "#8a8f98", "#1f5fae"


def tr(s):  # etichette in italiano
    return {"Logistic Regression": "Regressione logistica", "MLP small (10)": "MLP piccolo (~100 par.)",
            "MLP (100, 50)": "MLP (100, 50)", "SVM RBF": "SVM RBF", "Random Forest": "Random Forest",
            "Gradient Boosting": "Gradient Boosting"}.get(s, s)


# 1. Test originale contro test nuovo (classici, 20.000 righe di training)
b = pd.read_csv(REPO / "results" / "baselines_classical.csv")
b = b[b.notes == "train_set=train_large"]
m = b.groupby(["model", "split"]).auroc.mean().unstack()
m = m.sort_values("test")
fig, ax = plt.subplots(figsize=(6.2, 3.2))
y = range(len(m))
ax.hlines(y, m["test"], m["test_original"], color="#c9ced6", lw=2)
ax.scatter(m["test_original"], y, color=GRIGIO, label="test originale (righe già viste)", zorder=3)
ax.scatter(m["test"], y, color=BLU, label="test nuovo (vettori mai visti)", zorder=3)
ax.set_yticks(list(y), [tr(s) for s in m.index])
ax.set_xlabel("AUROC")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False, fontsize=8)
fig.savefig(OUT / "fig_memorizzazione.pdf")

# 2. Test nuovo, 5.000 righe: quantistici e classici
q = pd.read_csv(REPO / "results" / "quantum_variational.csv")
q = q[q.split == "test"].groupby("model").auroc.agg(["mean", "std"])
c = b.iloc[0:0]
c = pd.read_csv(REPO / "results" / "baselines_classical.csv")
c = c[(c.notes == "train_set=train") & (c.split == "test")].groupby("model").auroc.agg(["mean", "std"])
q["fam"], c["fam"] = "quantistico", "classico"
c.index = [tr(s) for s in c.index]
t = pd.concat([q, c]).sort_values("mean")
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for i, (name, r) in enumerate(t.iterrows()):
    col = BLU if r.fam == "quantistico" else GRIGIO
    ax.errorbar(r["mean"], i, xerr=0 if pd.isna(r["std"]) else r["std"], fmt="o", color=col, capsize=3)
    ax.text(r["mean"] + 0.012 + (0 if pd.isna(r["std"]) else r["std"]), i, f"{r['mean']:.3f}".replace(".", ","),
            va="center", fontsize=8, color="#444")
ax.set_yticks(range(len(t)), t.index)
ax.axvline(0.5, ls="--", color="#bbb", lw=1)
ax.set_xlabel("AUROC sul test nuovo (media ± dev. std su 5 seed)")
ax.set_xlim(0.38, 1.04)
fig.savefig(OUT / "fig_confronto_test_nuovo.pdf")

# 3. Regime debole (QCA9880, 5 GHz, 60 cm, 0 dBm): AUROC in funzione del budget
W = [8, 32, 128]
serie = {
    "Random Forest": ("classico", [0.920, 0.962, 0.979]),
    "MLP piccolo (91 par.)": ("classico", [0.871, 0.924, 0.953]),
    "Mahalanobis one-class": ("classico", [0.826, 0.879, 0.931]),
    "Kernel quantistico one-class": ("quantistico", [0.725, 0.757, 0.874]),
    "Kernel separabile (senza CNOT)": ("quantistico", [0.565, 0.625, 0.735]),
    "VQE 7 qubit (44 par.)": ("quantistico", [0.606, 0.644, 0.652]),
}
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for name, (fam, v) in serie.items():
    col = BLU if fam == "quantistico" else GRIGIO
    ax.plot(range(3), v, "-o", color=col, lw=2)
    ax.text(2.08, v[-1], name + " (" + f"{v[-1]:.3f}".replace(".", ",") + ")", va="center", fontsize=8)
ax.set_xticks(range(3), [f"{w} righe" for w in W])
ax.axhline(0.5, ls="--", color="#bbb", lw=1)
ax.set_ylim(0.5, 1.0)
ax.set_xlim(-0.2, 3.6)
ax.set_ylabel("AUROC")
fig.savefig(OUT / "fig_regime_debole.pdf")
print("figure generate in", OUT)
