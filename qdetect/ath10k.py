"""Lettura dei dump grezzi dello spectral scan ath10k (QCA9880).

I file senza estensione in ``spectral_scans_QCA9880/*_background/`` sono la copia di
``/sys/kernel/debug/ieee80211/phy0/ath10k/spectral_scan0``: una sequenza di record TLV
``fft_sample_ath10k`` (driver Linux ath10k, ``spectral.h``), big endian::

    u8 type (= 3), be16 length,                      # intestazione TLV, length esclude questi 3 byte
    u8 chan_width_mhz, be16 freq1, be16 freq2, be16 noise (con segno),
    be16 max_magnitude, be16 total_gain_db, be16 base_pwr_db, be64 tsf,
    s8 max_index, u8 rssi, u8 relpwr_db, u8 avgpwr_db, u8 max_exp,
    u8 data[length - 26]                             # magnitudini dei bin FFT

Gli otto campi dei CSV "processed" coincidono con questi (verificato sul server su file
ht20, ht40 e vht80). In più il dump contiene i **bin FFT** (64 per report nei file
disponibili) e il **TSF**, il contatore in microsecondi del firmware.

La potenza per bin segue la formula di ``fft_eval`` per ath10k::

    v_i = max(data_i << max_exp, 1)
    P_i [dBm] = noise + rssi + 20 log10(v_i) - 10 log10(sum_j v_j^2)
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pandas as pd

HEADER_FIELDS = ["chan_width_mhz", "freq1", "freq2", "noise", "max_magnitude", "total_gain_db",
                 "base_pwr_db", "tsf", "max_index", "rssi", "relpwr_db", "avgpwr_db", "max_exp"]
_HDR = struct.Struct(">BHHhHHHQbBBBB")  # 26 byte
TLV_TYPE_ATH10K = 3


def parse_bytes(buf: bytes) -> tuple[pd.DataFrame, np.ndarray]:
    """Decodifica un dump. Restituisce le intestazioni (una riga per report, nell'ordine
    del file) e la matrice dei bin ``(n_report, n_bin)`` in ``uint8``.

    Se tutti i record hanno la stessa lunghezza (il caso normale) la decodifica è
    vettorizzata; altrimenti si procede record per record. Record di tipo diverso da 3
    vengono saltati; un record troncato alla fine del file viene scartato. Se i record
    hanno numeri di bin diversi, si tengono solo quelli con il numero più frequente.
    """
    b = memoryview(buf)
    if len(b) >= 3 and b[0] == TLV_TYPE_ATH10K:
        rec = 3 + struct.unpack(">H", b[1:3])[0]
        n = len(b) // rec
        if n and len(b) % rec == 0:
            arr = np.frombuffer(buf, np.uint8, count=n * rec).reshape(n, rec)
            if (arr[:, 0] == TLV_TYPE_ATH10K).all() and \
               ((arr[:, 1].astype(int) << 8 | arr[:, 2]) == rec - 3).all():
                return _from_array(arr)
    recs, bins = [], []
    i = 0
    while i + 3 <= len(b):
        t = b[i]
        length = struct.unpack(">H", b[i + 1:i + 3])[0]
        body = b[i + 3:i + 3 + length]
        if len(body) < length:
            break
        if t == TLV_TYPE_ATH10K and length >= _HDR.size:
            recs.append(_HDR.unpack(body[:_HDR.size]))
            bins.append(np.frombuffer(body[_HDR.size:], np.uint8))
        i += 3 + length
    df = pd.DataFrame(recs, columns=HEADER_FIELDS)
    if not bins:
        return df, np.zeros((0, 0), np.uint8)
    sizes = pd.Series([len(x) for x in bins])
    keep = (sizes == sizes.mode()[0]).to_numpy()
    return df[keep].reset_index(drop=True), np.stack([x for x, k in zip(bins, keep) if k])


def _from_array(arr: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    h = arr[:, 3:3 + _HDR.size]

    def be(cols, dtype):
        v = np.zeros(len(h), np.uint64)
        for c in cols:
            v = (v << np.uint64(8)) | h[:, c].astype(np.uint64)
        return v.astype(dtype)

    df = pd.DataFrame({
        "chan_width_mhz": h[:, 0].astype(int),
        "freq1": be([1, 2], np.int64),
        "freq2": be([3, 4], np.int64),
        "noise": be([5, 6], np.uint16).astype(np.int16).astype(np.int64),
        "max_magnitude": be([7, 8], np.int64),
        "total_gain_db": be([9, 10], np.int64),
        "base_pwr_db": be([11, 12], np.int64),
        "tsf": be(range(13, 21), np.uint64),
        "max_index": h[:, 21].astype(np.int8).astype(int),
        "rssi": h[:, 22].astype(int),
        "relpwr_db": h[:, 23].astype(int),
        "avgpwr_db": h[:, 24].astype(int),
        "max_exp": h[:, 25].astype(int),
    })
    return df, np.ascontiguousarray(arr[:, 3 + _HDR.size:])


def parse_file(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    return parse_bytes(Path(path).read_bytes())


def bin_power_dbm(df: pd.DataFrame, bins: np.ndarray) -> np.ndarray:
    """Potenza per bin in dBm (formula di ``fft_eval`` per ath10k)."""
    v = bins.astype(np.float64) * (2.0 ** df["max_exp"].to_numpy(float))[:, None]
    v = np.maximum(v, 1.0)
    total = 10 * np.log10(np.sum(v ** 2, axis=1))
    base = (df["noise"].to_numpy(float) + df["rssi"].to_numpy(float) - total)[:, None]
    return base + 20 * np.log10(v)
