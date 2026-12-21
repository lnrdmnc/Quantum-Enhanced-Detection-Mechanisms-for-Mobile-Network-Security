import numpy as np
import pytest
from scipy import stats

from qdetect.compressed import (
    energy_stat, energy_threshold, glrt_location_stat, matched_pd, matched_stat,
    min_measurements, orthoprojector,
)


def test_orthoprojector_rows_are_orthonormal():
    phi = orthoprojector(8, 56, np.random.default_rng(0))
    assert phi.shape == (8, 56)
    assert np.allclose(phi @ phi.T, np.eye(8))


def test_projection_energy_is_m_over_n_on_average():
    rng = np.random.default_rng(1)
    s = rng.normal(size=56)
    e = [np.sum((orthoprojector(14, 56, rng) @ s) ** 2) for _ in range(3000)]
    assert np.mean(e) == pytest.approx(14 / 56 * np.sum(s ** 2), rel=0.03)


def test_matched_filter_monte_carlo_matches_davenport_formula():
    rng = np.random.default_rng(2)
    n, m, alpha, sigma = 56, 16, 0.01, 1.0
    s = np.zeros(n); s[10] = 6.0          # interferente su un bin, ||s|| / sigma = 6
    hits = fas = 0; trials = 4000
    thr = sigma * stats.norm.isf(alpha)
    for _ in range(trials):
        phi = orthoprojector(m, n, rng)
        y0 = rng.normal(0, sigma, m)
        y1 = phi @ s + rng.normal(0, sigma, m)
        fas += matched_stat(y0, phi, s) >= thr
        hits += matched_stat(y1, phi, s) >= thr
    assert fas / trials == pytest.approx(alpha, abs=0.006)
    # la formula usa ||Phi s|| al valore medio: vale come approssimazione
    assert hits / trials == pytest.approx(matched_pd(m, n, 6.0, alpha), abs=0.05)


def test_energy_threshold_is_exact():
    rng = np.random.default_rng(3)
    y = rng.normal(0, 2.0, size=(20000, 12))
    fpr = np.mean(energy_stat(y) >= energy_threshold(12, 2.0, 0.05))
    assert fpr == pytest.approx(0.05, abs=0.006)


def test_glrt_finds_the_right_bin_at_high_snr():
    rng = np.random.default_rng(4)
    phi = orthoprojector(20, 56, rng)
    s = np.zeros(56); s[33] = 40.0
    y = phi @ s
    cols = phi / np.linalg.norm(phi, axis=0)
    assert np.argmax((y @ cols) ** 2) == 33
    assert glrt_location_stat(y, phi) == pytest.approx(np.max((y @ cols) ** 2))


def test_min_measurements_on_closed_form():
    n, alpha = 56, 0.01
    m = min_measurements(lambda k: matched_pd(k, n, 6.0, alpha), 0.95, n)
    assert matched_pd(m, n, 6.0, alpha) >= 0.95 > matched_pd(m - 1, n, 6.0, alpha)
    assert min_measurements(lambda k: matched_pd(k, n, 1.0, alpha), 0.95, n) is None


def test_glrt_block_reduces_to_location_and_energy():
    from qdetect.compressed import glrt_block_stat
    rng = np.random.default_rng(5)
    phi = orthoprojector(12, 56, rng)
    y = rng.normal(size=(50, 12))
    assert np.allclose(glrt_block_stat(y, phi, 1), glrt_location_stat(y, phi))
    assert np.allclose(glrt_block_stat(y, phi, 20), energy_stat(y))
    # sotto H0 il GLRT a blocchi di larghezza w sta tra chi^2_w e il massimo su più posizioni
    t = glrt_block_stat(rng.normal(size=(4000, 12)), phi, 4)
    assert np.mean(t >= stats.chi2.isf(0.01, 4)) > 0.01


def test_glrt_with_bin_selection_ignores_unobserved_bins():
    phi = np.eye(56)[[0, 10, 20, 30]]          # selezione di 4 bin: 52 colonne nulle
    y = np.array([[1.0, -3.0, 0.5, 2.0]])
    assert np.isfinite(glrt_location_stat(y, phi)).all()
    assert glrt_location_stat(y, phi)[0] == pytest.approx(9.0)
