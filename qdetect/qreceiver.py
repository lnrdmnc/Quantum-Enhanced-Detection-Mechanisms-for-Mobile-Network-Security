"""Ricevitore quantistico per i modelli 3 e 4 (versione quantistica di m* e del ritardo).

Q-SPECTRA nomina m_Q* ma non definisce un ricevitore quantistico. Qui il ricevitore è
definito così, nel modo più vicino ai modelli classici.

Modello fisico
--------------
Ogni bin di un report è un modo bosonico del campo. Senza jammer il modo è nello stato
termico ``tau(n)`` con ``n`` fotoni medi per modo. Due ipotesi alternative:

* **tono**: ``D(a) tau(n) D(a)^+`` con ``|a|^2 = S`` fotoni di segnale (fase nota, oppure
  fase casuale, cioè lo stato mediato sulla fase);
* **rumore**: ``tau(n + s)``, jammer a rumore gaussiano con ``s`` fotoni in più.

Misura compressa. La matrice Phi a righe ortonormali (``compressed.orthoprojector``)
corrisponde a un interferometro passivo con m uscite. Un prodotto di stati termici
identici è invariante per trasformazioni passive, quindi le m uscite equivalgono
esattamente a **un solo modo** con segnale ``S * ||Phi_j||^2`` (o ``s * ||Phi_j||^2``),
più m-1 modi termici uguali sotto le due ipotesi e quindi inutili. Con Phi casuale
``E||Phi_j||^2 = m/N``; con la selezione di bin vale 1 se il bin del jammer è osservato.
W report indipendenti moltiplicano per W l'energia del tono a fase nota (un solo modo
con ampiezza sqrt(W) a) e danno W copie indipendenti negli altri casi.

Ricevitori confrontati sullo stesso modo
----------------------------------------
* quantistico ottimo: test di Neyman-Pearson su tutte le misure (POVM) ammesse dalla
  meccanica quantistica; per stati che commutano (rumore, tono a fase casuale) coincide
  con il conteggio di fotoni;
* classici: omodina (fase nota), eterodina (I/Q, ciò che fa un ricevitore radio), ed
  energia dell'eterodina (fase ignota o rumore).

Per il modello 4 il ritardo asintotico del CUSUM è ``log(ARL) / D``: D è la divergenza
di Kullback-Leibler per un ricevitore classico e l'entropia relativa quantistica
``D(rho1 || rho0)`` per quello quantistico con misure collettive.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import integrate, special, stats
from scipy.linalg import eigh, expm

H_PLANCK = 6.62607015e-34
K_BOLTZMANN = 1.380649e-23

__all__ = [
    "thermal_probs", "displaced_thermal", "np_quantum", "np_discrete",
    "pd_tone_quantum", "pd_tone_homodyne", "pd_tone_heterodyne",
    "pd_tone_random_counting", "pd_tone_random_energy",
    "pd_noise_counting", "pd_noise_energy",
    "relent_tone_quantum", "kl_tone_homodyne", "kl_tone_heterodyne",
    "kl_noise_counting", "kl_noise_energy", "kl_tone_random_counting", "kl_tone_random_energy",
    "min_strength", "m_star_from_strength", "photons_per_mode", "thermal_occupation",
]


# ---------------------------------------------------------------- stati

def _cutoff(n: float, S: float) -> int:
    mean = n + S
    return int(np.ceil(mean + 12 * np.sqrt((n + 1) * (mean + 1)) + 40))


def thermal_probs(n: float, K: int) -> np.ndarray:
    """Distribuzione di Bose-Einstein troncata a K livelli (k = 0..K-1)."""
    k = np.arange(K)
    if n == 0:
        p = np.zeros(K)
        p[0] = 1.0
        return p
    return np.exp(k * np.log(n / (n + 1)) - np.log(n + 1))


def displaced_thermal(n: float, S: float, K: int, pad: int = 60) -> np.ndarray:
    """Matrice densità di D(a) tau(n) D(a)^+ con a = sqrt(S) reale, troncata a K livelli."""
    d = K + pad
    a = np.diag(np.sqrt(np.arange(1, d)), 1)
    alpha = np.sqrt(S)
    D = expm(alpha * (a.T - a))
    rho = D @ np.diag(thermal_probs(n, d)) @ D.T
    rho = rho[:K, :K]
    return (rho + rho.T) / 2


# ---------------------------------------------------------------- test di Neyman-Pearson

def np_discrete(p0: np.ndarray, p1: np.ndarray, alpha: float) -> float:
    """P_D del test di Neyman-Pearson randomizzato tra due distribuzioni discrete."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where(p0 > 0, p1 / np.where(p0 > 0, p0, 1), np.inf)
    order = np.argsort(-lr, kind="stable")
    c0 = np.cumsum(p0[order])
    c1 = np.cumsum(p1[order])
    i = int(np.searchsorted(c0, alpha, side="right"))
    pd = c1[i - 1] if i > 0 else 0.0
    if i < len(order):
        prev0 = c0[i - 1] if i > 0 else 0.0
        w = p0[order[i]]
        if w > 0:
            pd += (alpha - prev0) / w * p1[order[i]]
    return float(min(pd, 1.0))


def np_quantum(rho0: np.ndarray, rho1: np.ndarray, alpha: float, tol: float = 1e-8) -> float:
    """P_D del test quantistico ottimo con falso allarme alpha.

    Il test ottimo misura il proiettore sulla parte positiva di rho1 - lam*rho0 (lemma di
    Neyman-Pearson quantistico, Helstrom 1976); lam si trova per bisezione in modo che
    Tr(rho0 P) = alpha. Gli autovalori nulli hanno misura zero in questo problema, quindi
    la randomizzazione non serve.
    """
    def proj(lam):
        w, V = eigh(rho1 - lam * rho0)
        Vp = V[:, w > 0]
        return np.einsum("ij,jk,ik->", Vp.T, rho0, Vp.T), np.einsum("ij,jk,ik->", Vp.T, rho1, Vp.T)

    lo, hi = 0.0, 1.0
    while proj(hi)[0] > alpha:
        hi *= 2
        if hi > 1e300:
            break
    for _ in range(200):
        mid = np.sqrt(lo * hi) if lo > 0 else hi / 2
        fa, _ = proj(mid)
        if fa > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * hi:
            break
    fa_hi, pd_hi = proj(hi)
    fa_lo, pd_lo = proj(lo) if lo > 0 else (1.0, 1.0)
    if fa_lo - fa_hi > 1e-15:  # interpolazione (randomizzazione) tra i due proiettori
        t = (alpha - fa_hi) / (fa_lo - fa_hi)
        return float(pd_hi + t * (pd_lo - pd_hi))
    return float(pd_hi)


# ---------------------------------------------------------------- tono a fase nota

def pd_tone_quantum(n: float, S: float, alpha: float) -> float:
    K = _cutoff(n, S)
    return np_quantum(np.diag(thermal_probs(n, K)), displaced_thermal(n, S, K), alpha)


def _gauss_pd(d: float, alpha: float) -> float:
    return float(stats.norm.sf(stats.norm.isf(alpha) - d))


def pd_tone_homodyne(n: float, S: float, alpha: float) -> float:
    """Omodina sulla quadratura del segnale: N(sqrt(2S), n+1/2) contro N(0, n+1/2)."""
    return _gauss_pd(np.sqrt(2 * S / (n + 0.5)), alpha)


def pd_tone_heterodyne(n: float, S: float, alpha: float) -> float:
    """Eterodina (I/Q) proiettata sulla fase nota: varianza (n+1)/2 per quadratura."""
    return _gauss_pd(np.sqrt(2 * S / (n + 1)), alpha)


# ---------------------------------------------------------------- tono a fase casuale

def _random_phase_counts(n: float, S: float, K: int) -> np.ndarray:
    """Distribuzione del numero di fotoni di D(a)tau(n)D^+ mediato sulla fase (Laguerre)."""
    k = np.arange(K)
    if n == 0:
        return stats.poisson.pmf(k, S)
    x = -S / (n * (n + 1))
    logp = k * np.log(n / (n + 1)) - np.log(n + 1) - S / (n + 1)
    return np.exp(logp) * special.eval_laguerre(k, x)


def _random_phase_counts_stable(n: float, S: float, K: int) -> np.ndarray:
    # per K grandi i polinomi di Laguerre vanno in overflow: uso la diagonale della matrice
    p = _random_phase_counts(n, S, K) if K < 400 else np.full(K, np.nan)
    if not np.all(np.isfinite(p)) or abs(p.sum() - 1) > 1e-8:
        p = np.clip(np.diag(displaced_thermal(n, S, K)), 0, None)
    return p / p.sum()


def pd_tone_random_counting(n: float, S: float, alpha: float) -> float:
    """Conteggio di fotoni: ottimo quantistico per il tono a fase casuale (stati diagonali)."""
    K = _cutoff(n, S)
    return np_discrete(thermal_probs(n, K), _random_phase_counts_stable(n, S, K), alpha)


def pd_tone_random_energy(n: float, S: float, alpha: float) -> float:
    """Energia |beta|^2 dell'eterodina: 2|beta|^2/(n+1) è chi^2 non centrale con 2 gradi."""
    thr = stats.chi2.isf(alpha, 2)
    return float(stats.ncx2.sf(thr, 2, 2 * S / (n + 1)))


# ---------------------------------------------------------------- jammer a rumore

def pd_noise_counting(n: float, s: float, alpha: float, W: int = 1) -> float:
    """Conteggio di fotoni su W copie: la somma è binomiale negativa (ottimo quantistico)."""
    K = int(stats.nbinom.isf(1e-13, W, 1 / (1 + n + s))) + 2
    k = np.arange(K)
    p0 = stats.nbinom.pmf(k, W, 1 / (1 + n))
    p1 = stats.nbinom.pmf(k, W, 1 / (1 + n + s))
    return np_discrete(p0, p1, alpha)


def pd_noise_energy(n: float, s: float, alpha: float, W: int = 1) -> float:
    """Energia dell'eterodina su W copie: Gamma(W, n+1) contro Gamma(W, n+s+1)."""
    thr = stats.gamma.isf(alpha, W, scale=n + 1)
    return float(stats.gamma.sf(thr, W, scale=n + s + 1))


# ---------------------------------------------------------------- divergenze (modello 4)

def relent_tone_quantum(n: float, S: float) -> float:
    """D(D(a)tau(n)D^+ || tau(n)) = S ln(1 + 1/n) (infinita per n = 0)."""
    return np.inf if n == 0 else S * np.log1p(1 / n)


def kl_tone_homodyne(n: float, S: float) -> float:
    return 2 * S / (2 * n + 1)


def kl_tone_heterodyne(n: float, S: float) -> float:
    return S / (n + 1)


def kl_noise_counting(n: float, s: float) -> float:
    """KL tra geometriche di media n+s e n = entropia relativa quantistica (stati diagonali)."""
    n1 = n + s
    if n == 0:
        return np.inf
    return n1 * np.log(n1 / n) - (n1 + 1) * np.log((n1 + 1) / (n + 1))


def kl_noise_energy(n: float, s: float) -> float:
    """KL tra esponenziali di media n+s+1 e n+1."""
    r = (n + s + 1) / (n + 1)
    return r - 1 - np.log(r)


def kl_tone_random_counting(n: float, S: float) -> float:
    K = _cutoff(n, S)
    p1 = _random_phase_counts_stable(n, S, K)
    p0 = thermal_probs(n, K)
    m = p1 > 0
    return float(np.sum(p1[m] * (np.log(p1[m]) - np.log(p0[m]))))


def kl_tone_random_energy(n: float, S: float) -> float:
    """KL tra chi^2 non centrale (2 gradi, nc = 2S/(n+1)) e chi^2 centrale, per integrazione."""
    lam = 2 * S / (n + 1)
    def f(x):
        p1 = stats.ncx2.pdf(x, 2, lam)
        if p1 <= 0:
            return 0.0
        return p1 * (stats.ncx2.logpdf(x, 2, lam) - stats.chi2.logpdf(x, 2))
    hi = lam + 2 + 40 * np.sqrt(lam + 1)
    return float(integrate.quad(f, 0, hi, limit=400)[0])


# ---------------------------------------------------------------- m* e unità fisiche

def min_strength(pd_of_strength: Callable[[float], float], target: float,
                 lo: float = 1e-6, hi: float = 1.0, rtol: float = 1e-4) -> float:
    """Minima intensità (S o s) con P_D >= target, per bisezione in scala logaritmica."""
    while pd_of_strength(hi) < target:
        hi *= 2
    while pd_of_strength(lo) >= target and lo > 1e-12:
        lo /= 2
    while hi / lo > 1 + rtol:
        mid = np.sqrt(lo * hi)
        if pd_of_strength(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def m_star_from_strength(strength_needed: float, strength_per_bin: float, N: int = 64) -> float:
    """m* con ||Phi_j||^2 = m/N: minimo m con strength_per_bin * m/N >= strength_needed."""
    m = int(np.ceil(N * strength_needed / strength_per_bin - 1e-9))
    return float(max(m, 1)) if m <= N else np.nan


def thermal_occupation(f_hz: float, T: float = 290.0) -> float:
    """Fotoni medi per modo del rumore termico a temperatura T (Bose-Einstein)."""
    return 1 / np.expm1(H_PLANCK * f_hz / (K_BOLTZMANN * T))


def photons_per_mode(p_dbm: np.ndarray | float, f_hz: float, df_hz: float) -> np.ndarray | float:
    """Fotoni per modo di una potenza P in un bin di larghezza df: P / (h f df)."""
    p_w = 10 ** ((np.asarray(p_dbm, float) - 30) / 10)
    return p_w / (H_PLANCK * f_hz * df_hz)
