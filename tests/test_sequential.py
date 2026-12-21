import numpy as np
import pytest

from qdetect.sequential import (
    alarm_times, arl_estimate, calibrate_threshold, cusum, detection_delays,
    gaussian_llr, shiryaev_roberts, siegmund_add, siegmund_arl0,
)


def test_cusum_recursion_by_hand():
    assert np.allclose(cusum(np.array([1.0, -3.0, 2.0, 0.5])), [1.0, 0.0, 2.0, 2.5])


def test_shiryaev_roberts_recursion_by_hand():
    l = np.array([0.0, np.log(2.0)])
    # R1 = (1 + 0) e^0 = 1, R2 = (1 + 1) * 2 = 4
    assert np.allclose(np.exp(shiryaev_roberts(l)), [1.0, 4.0])


def test_alarm_restart():
    assert alarm_times(np.array([2.0, 2.0, 2.0, 2.0]), h=3.0) == [1, 3]


def _run_lengths(rng, delta, h, n_runs, shift):
    """Run length esatte del CUSUM, simulando finché non scatta l'allarme."""
    out = []
    for _ in range(n_runs):
        w, t = 0.0, 0
        while True:
            chunk = gaussian_llr(rng.normal(shift, 1.0, 4096), delta)
            for v in chunk:
                t += 1
                w = max(0.0, w + v)
                if w >= h:
                    break
            else:
                continue
            break
        out.append(t)
    return np.asarray(out)


@pytest.mark.parametrize("h", [2.0, 4.0])
def test_siegmund_arl0_matches_simulation(h):
    rng = np.random.default_rng(1)
    delta = 1.0
    rl = _run_lengths(rng, delta, h, 400, shift=0.0)
    assert rl.mean() == pytest.approx(siegmund_arl0(h, delta), rel=0.15)


def test_siegmund_add_matches_simulation():
    rng = np.random.default_rng(2)
    delta, h = 1.0, 4.0
    rl = _run_lengths(rng, delta, h, 2000, shift=delta)
    assert rl.mean() == pytest.approx(siegmund_add(h, delta), rel=0.10)


def test_arl_estimate_on_short_sequences_without_concatenation():
    # 300 sequenze da 500 passi: l'ARL vero (Siegmund) a h=4 è circa 338
    rng = np.random.default_rng(3)
    delta, h = 1.0, 4.0
    seqs = [gaussian_llr(rng.normal(0, 1, 500), delta) for _ in range(300)]
    e = arl_estimate(seqs, h)
    assert e.steps == 150_000
    assert e.arl == pytest.approx(siegmund_arl0(h, delta), rel=0.25)
    assert e.arl_lower < e.arl


def test_zero_alarms_gives_finite_certifiable_bound():
    # Con zero allarmi il limite inferiore al 95% è steps / 2.996 (= -ln 0.05)
    seqs = [np.full(1000, -1.0)] * 3
    e = arl_estimate(seqs, h=1.0)
    assert e.alarms == 0
    assert e.arl_lower == pytest.approx(3000 / -np.log(0.05), rel=1e-6)


def test_calibrate_threshold_and_unreachable_target():
    rng = np.random.default_rng(4)
    seqs = [gaussian_llr(rng.normal(0, 1, 2000), 1.0) for _ in range(50)]
    h = calibrate_threshold(seqs, target_arl=100.0, lower_bound=False)
    assert arl_estimate(seqs, h).arl >= 100.0
    with pytest.raises(ValueError):
        calibrate_threshold(seqs, target_arl=1e6)  # 100.000 passi non bastano


def test_detection_delays_and_misses():
    d = detection_delays([np.full(10, 1.0), np.full(3, -1.0)], h=2.5)
    assert d[0] == 3 and np.isnan(d[1])
