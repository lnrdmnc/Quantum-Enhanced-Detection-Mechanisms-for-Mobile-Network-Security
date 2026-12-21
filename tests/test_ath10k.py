import struct

import numpy as np

from qdetect.ath10k import bin_power_dbm, parse_bytes

# Primi 29 byte di un report reale (sample_test.bin sul server): intestazione TLV +
# intestazione ath10k. freq1 = 2412, noise = -95, total_gain_db = 81, base_pwr_db = 373.
REAL_HEADER = bytes.fromhex("03005a16096c0000ffa10033005101750000000109e4196c00000a3901")


def _record(freq=2412, noise=-95, tsf=1, bins=None, max_exp=1):
    bins = np.arange(64, dtype=np.uint8) if bins is None else np.asarray(bins, np.uint8)
    body = struct.pack(">BHHhHHHQbBBBB", 22, freq, 0, noise, 51, 81, 373, tsf, 0, 40, 10, 57, max_exp)
    body += bins.tobytes()
    return struct.pack(">BH", 3, len(body)) + body


def test_real_header_decodes_to_known_values():
    buf = REAL_HEADER + bytes(range(64))
    df, bins = parse_bytes(buf)
    r = df.iloc[0]
    assert (r.freq1, r.noise, r.max_magnitude, r.total_gain_db, r.base_pwr_db) == (2412, -95, 51, 81, 373)
    assert (r.relpwr_db, r.avgpwr_db, r.max_exp, r.chan_width_mhz) == (10, 57, 1, 22)
    assert bins.shape == (1, 64) and bins[0, 5] == 5


def test_vectorized_and_loop_paths_agree():
    recs = [_record(freq=5180 + 20 * i, noise=-100 + i, tsf=1000 * i) for i in range(5)]
    df_fast, b_fast = parse_bytes(b"".join(recs))
    # un byte in più alla fine forza il percorso record per record (record troncato scartato)
    df_slow, b_slow = parse_bytes(b"".join(recs) + b"\x03")
    assert df_fast.equals(df_slow.astype(df_fast.dtypes.to_dict()))
    assert np.array_equal(b_fast, b_slow)
    assert df_fast.tsf.tolist() == [0, 1000, 2000, 3000, 4000]
    assert df_fast.noise.tolist() == [-100, -99, -98, -97, -96]


def test_bin_power_formula():
    bins = np.zeros(64, np.uint8); bins[10] = 100
    df, b = parse_bytes(_record(bins=bins, max_exp=0))
    p = bin_power_dbm(df, b)[0]
    # un solo bin non nullo porta quasi tutta la potenza: P = noise + rssi (i 63 bin a zero
    # valgono 1 per la formula e tolgono circa 0,03 dB)
    assert np.isclose(p[10], -95 + 40, atol=0.05)
    assert p[0] < p[10] - 30
