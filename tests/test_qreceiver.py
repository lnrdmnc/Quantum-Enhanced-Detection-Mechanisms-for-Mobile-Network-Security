import numpy as np
import pytest
from scipy.linalg import logm

from qdetect import qreceiver as q

A = 0.01


def test_thermal_and_displaced_are_normalized():
    rho = q.displaced_thermal(2.0, 3.0, q._cutoff(2.0, 3.0))
    assert np.trace(rho) == pytest.approx(1, abs=1e-9)
    assert np.trace(rho @ np.diag(np.arange(len(rho)))) == pytest.approx(5.0, abs=1e-6)


def test_pure_coherent_states_match_closed_form():
    # stati puri: P_D = (sqrt(a)|c| + sqrt((1-a)(1-|c|^2)))^2 se a <= |c|^2 (Helstrom)
    S = 1.5
    c2 = np.exp(-S)
    expected = (np.sqrt(A * c2) + np.sqrt((1 - A) * (1 - c2))) ** 2
    assert q.pd_tone_quantum(0.0, S, A) == pytest.approx(expected, abs=1e-6)


def test_np_discrete_randomizes_to_exact_alpha():
    p0 = np.array([0.5, 0.3, 0.2])
    p1 = np.array([0.1, 0.3, 0.6])
    # alpha = 0.3: tutto il 3 (0.2) e metà del 2 (0.1 su 0.3) -> 0.6 + 0.3/3
    assert q.np_discrete(p0, p1, 0.3) == pytest.approx(0.6 + 0.1, abs=1e-12)


@pytest.mark.parametrize("n", [0.1, 1.0, 5.0])
def test_quantum_beats_classical_receivers_tone(n):
    S = 2.0
    pq = q.pd_tone_quantum(n, S, A)
    assert pq >= q.pd_tone_homodyne(n, S, A) - 1e-6
    assert q.pd_tone_homodyne(n, S, A) >= q.pd_tone_heterodyne(n, S, A)


@pytest.mark.parametrize("n", [0.5, 3.0])
def test_counting_beats_energy(n):
    assert q.pd_tone_random_counting(n, 3.0, A) >= q.pd_tone_random_energy(n, 3.0, A) - 1e-9
    assert q.pd_noise_counting(n, 2 * n + 1, A, W=4) >= q.pd_noise_energy(n, 2 * n + 1, A, W=4) - 1e-9


def test_relative_entropy_closed_form_matches_matrix_log():
    n, S = 0.8, 1.2
    K = q._cutoff(n, S)
    r1 = q.displaced_thermal(n, S, K)
    r0 = np.diag(q.thermal_probs(n, K))
    num = np.real(np.trace(r1 @ (logm(r1 + 1e-300 * np.eye(K)) - logm(r0))))
    assert num == pytest.approx(q.relent_tone_quantum(n, S), rel=1e-3)


def test_advantage_vanishes_for_large_occupation():
    # D_Q / KL_omodina -> 1 + O(1/n^2); D_Q / KL_eterodina -> 1 + 1/(2n)
    n = 1e4
    assert q.relent_tone_quantum(n, 1) / q.kl_tone_homodyne(n, 1) == pytest.approx(1, abs=1e-8)
    assert q.relent_tone_quantum(n, 1) / q.kl_tone_heterodyne(n, 1) == pytest.approx(1 + 1 / (2 * n), rel=1e-6)
    assert q.kl_noise_counting(n, n) / q.kl_noise_energy(n, n) == pytest.approx(1, abs=1e-3)


def test_min_strength_and_m_star():
    s = q.min_strength(lambda x: q.pd_tone_homodyne(10, x, A), 0.95)
    assert q.pd_tone_homodyne(10, s, A) >= 0.95
    assert q.pd_tone_homodyne(10, s * 0.999, A) < 0.95
    assert q.m_star_from_strength(1.0, 64.0) == 1
    assert np.isnan(q.m_star_from_strength(2.0, 1.0))


def test_thermal_occupation_room_temperature():
    assert q.thermal_occupation(5e9) == pytest.approx(1.380649e-23 * 290 / (6.62607015e-34 * 5e9) - 0.5, rel=1e-3)
