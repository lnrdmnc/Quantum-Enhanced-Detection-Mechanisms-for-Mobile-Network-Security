"""Diagnosi dei file di jamming QCA9880 a 5 GHz (domanda 3 della nota per il relatore).

Per ogni file grezzo HT20 calcola la potenza totale mediana per canale (dBm) e la confronta
  1. con i benigni in camera (eccesso rispetto ai benigni);
  2. con le sessioni di jamming in cui il jammer è su un altro canale (eccesso rispetto
     al fondo delle sessioni di jamming).
Conta inoltre i report con RSSI >= 128 (valori 254 e 255 presenti anche nei CSV del dataset).

Uso sul server:  QCA_BASE=/percorso/monaco N_JOBS=16 python notebooks/diagnosi_5ghz.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pathlib
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from qdetect.ath10k import bin_power_dbm, parse_file  # noqa: E402

BASE = pathlib.Path(os.environ.get("QCA_BASE", "/home/habes/NotebookProjects/bboi/monaco"))
ROOT = BASE / "spectral_scans_QCA9880"
N_JOBS = int(os.environ.get("N_JOBS", "16"))
OUT = REPO / "results" / "compresso_reale" / "full"


def inventory() -> pd.DataFrame:
    inv = pd.read_csv(BASE / "inventory_full.csv")
    inv = inv[(inv.is_processed == True) & (inv.band == "ht20")].copy()  # noqa: E712
    inv["raw"] = (inv.full_path.str.replace("_processed/", "/", regex=False)
                  .str.replace(r"\.csv$", "", regex=True))
    inv["kind"] = np.where(inv.freq_mhz.notna(), "jam", "benign")
    return pd.DataFrame(inv[[(ROOT / p).is_file() for p in inv.raw]])


def profile(raw):
    df, b = parse_file(ROOT / raw)
    p = bin_power_dbm(df, b)
    tot = 10 * np.log10((10 ** (p / 10)).sum(1))
    ch = df.freq1.to_numpy()
    hi = df.rssi.to_numpy() >= 128
    return (raw, pd.Series(tot).groupby(ch).median().to_dict(),
            int(hi.sum()), len(df), Counter(ch[hi].tolist()))


def main():
    inv = inventory()
    with Pool(N_JOBS) as pool:
        res = pool.map(profile, inv.raw.tolist(), chunksize=8)
    prof = {r: d for r, d, *_ in res}
    ben = inv[(inv.kind == "benign") & (inv.environment == "chamber")].raw
    base = pd.DataFrame([prof[r] for r in ben]).median()

    jam = inv[inv.kind == "jam"]
    other = []  # eccesso sui canali NON dichiarati, per stimare il fondo delle sessioni di jamming
    rows = []
    for _, r in jam.iterrows():
        ex = pd.Series(prof[r.raw]) - base
        f = int(r.freq_mhz)
        other.append(ex.drop(f, errors="ignore"))
        rows.append(dict(raw=r.raw, freq=f, dist=r.distance_cm, pw=r.jam_power_dbm,
                         ex_decl=ex.get(f, np.nan), ch_max=int(ex.idxmax()), ex_max=ex.max()))
    J = pd.DataFrame(rows)
    jam_floor = pd.DataFrame(other).median()
    J["ex_vs_jamfloor"] = J.ex_decl - J.freq.map(jam_floor)
    J.to_csv(OUT / "diagnosi_canali.csv", index=False)

    envs = inv[inv.kind == "benign"]
    B = pd.DataFrame([prof[r] for r in envs.raw], index=envs.environment.values)
    pd.DataFrame({"benigni_" + e: v for e, v in B.groupby(level=0).median().iterrows()}
                 | {"fondo_sessioni_jamming_vs_benigni_camera": jam_floor}
                 ).to_csv(OUT / "diagnosi_fondo_per_canale.csv")

    H = pd.DataFrame([(r, n_hi, n) for r, _, n_hi, n, _ in res], columns=["raw", "n_hi", "n"])
    H = H.merge(inv[["raw", "kind", "environment", "freq_mhz"]], on="raw")
    H["gruppo"] = np.where(H.kind == "benign", "benigni_" + H.environment,
                           np.where(H.freq_mhz > 3000, "jam_5GHz", "jam_2.4GHz"))
    H.groupby("gruppo")[["n_hi", "n"]].sum().assign(quota=lambda x: x.n_hi / x.n).to_csv(
        OUT / "diagnosi_rssi_255.csv")

    F = J[J.freq > 3000]
    print(F.groupby(["freq", "dist", "pw"]).ex_vs_jamfloor.median().unstack(["dist", "pw"]).round(1))


if __name__ == "__main__":
    main()
