"""Rilevamento spettrale compresso (formulazione 3 della relazione Q-SPECTRA v0.1).

Modello: lo spettro di una scansione è un vettore ``x`` di ``N`` bin; il ricevitore
non osserva ``x`` ma ``m << N`` misure lineari ``y = Phi x + eta``. Si cerca il numero
minimo di misure ``m*`` per cui un rilevatore rispetta ``P_FA <= alpha`` e
``P_D >= 1 - beta``. Il rapporto ``m_C*/m_Q*`` della relazione ha senso solo a parità
di misura, rischio e risorse: qui si implementa il lato classico (``m_C*``), perché un
ricevitore quantistico compressivo non è definito né nella relazione né nei dati.

Contenuto:

* ``orthoprojector``: matrice ``m x N`` con righe ortonormali (proiezione casuale);
* rilevatori: filtro adattato compresso (segnale noto), GLRT su posizione ignota di un
  interferente a banda stretta (un bin), rilevatore di energia;
* ``matched_pd``: formula chiusa di Davenport et al. (2010) per il filtro adattato
  compresso, ``P_D = Q(Q^{-1}(alpha) - ||Phi s|| / sigma)``, con
  ``E||Phi s||^2 = (m/N)||s||^2`` per proiezioni ortonormali casuali;
* ``min_measurements``: ricerca del più piccolo ``m`` che raggiunge l'obiettivo.

Con righe ortonormali e rumore bianco ``eta ~ N(0, sigma^2 I_m)`` le statistiche sotto
H0 hanno distribuzioni note (normale, chi-quadro), quindi le soglie sono esatte e non
servono campioni di calibrazione. Sui dati reali il rumore non è bianco né gaussiano e
le soglie vanno calibrate in modo conforme su spettri benigni.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats

__all__ = [
    "orthoprojector", "matched_stat", "matched_pd", "glrt_location_stat",
    "glrt_block_stat", "energy_stat", "energy_threshold", "min_measurements",
]


def orthoprojector(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Matrice ``m x n`` (``m <= n``) con righe ortonormali, distribuita uniformemente."""
    if not 1 <= m <= n:
        raise ValueError("serve 1 <= m <= n")
    q, r = np.linalg.qr(rng.normal(size=(n, m)))
    q = q * np.sign(np.diag(r))  # rende la distribuzione uniforme (Haar)
    return q.T


def matched_stat(y: np.ndarray, phi: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Filtro adattato compresso ``t = y^T Phi s / ||Phi s||``.

    Con righe ortonormali e rumore bianco di varianza ``sigma^2`` vale
    ``t ~ N(0, sigma^2)`` sotto H0 e ``t ~ N(||Phi s||, sigma^2)`` sotto H1.
    ``y`` può essere una matrice con una misura per riga.
    """
    ps = phi @ s
    return np.asarray(y) @ ps / np.linalg.norm(ps)


def matched_pd(m: int, n: int, snr: float, alpha: float) -> float:
    """``P_D`` attesa del filtro adattato compresso con ``snr = ||s|| / sigma``,
    usando ``||Phi s|| ~ sqrt(m/n) ||s||`` (Davenport et al., 2010).

    È un'approssimazione: ``||Phi s||`` varia con la proiezione estratta e la media di
    ``P_D`` su ``Phi`` è un po' più bassa del valore calcolato nella media (con
    ``m=16, n=56, snr=6`` la simulazione dà circa 0,77 contro 0,81)."""
    return float(stats.norm.sf(stats.norm.isf(alpha) - np.sqrt(m / n) * snr))


def glrt_location_stat(y: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """GLRT per un interferente su un solo bin di posizione ignota:
    ``max_k (y^T phi_k)^2 / ||phi_k||^2``, con ``phi_k`` colonna k di ``Phi``.
    La soglia non ha forma chiusa semplice (massimo di chi-quadro correlate) e va
    calibrata su campioni benigni o per simulazione."""
    norms = np.linalg.norm(phi, axis=0)
    keep = norms > 1e-12  # colonne nulle (bin non osservati, es. selezione di bin) escluse
    cols = phi[:, keep] / norms[keep]
    return np.max((np.asarray(y) @ cols) ** 2, axis=-1)


def glrt_block_stat(y: np.ndarray, phi: np.ndarray, width: int) -> np.ndarray:
    """GLRT per un interferente che occupa ``width`` bin contigui in posizione ignota,
    con ampiezze ignote: ``max_j ||P_j y||^2``, dove ``P_j`` proietta sullo spazio
    generato dalle colonne ``j, ..., j+width-1`` di ``Phi``. Con ``width = 1`` coincide
    con ``glrt_location_stat``. Se ``width >= m`` lo spazio è tutto ``R^m`` e la statistica
    si riduce al rilevatore di energia."""
    y = np.atleast_2d(np.asarray(y, dtype=float))
    m, n = phi.shape
    if width >= m:
        return energy_stat(y)
    best = np.full(len(y), -np.inf)
    for j in range(n - width + 1):
        q, _ = np.linalg.qr(phi[:, j:j + width])
        best = np.maximum(best, np.sum((y @ q) ** 2, axis=1))
    return best


def energy_stat(y: np.ndarray) -> np.ndarray:
    """Rilevatore di energia ``||y||^2``; non usa nessuna conoscenza del segnale."""
    return np.sum(np.asarray(y) ** 2, axis=-1)


def energy_threshold(m: int, sigma: float, alpha: float) -> float:
    """Soglia esatta: sotto H0 ``||y||^2 / sigma^2 ~ chi^2_m``."""
    return float(sigma ** 2 * stats.chi2.isf(alpha, m))


def min_measurements(pd_of_m: Callable[[int], float], target_pd: float, n: int) -> int | None:
    """Più piccolo ``m`` in ``[1, n]`` con ``pd_of_m(m) >= target_pd``.

    Ricerca binaria: presuppone che ``P_D`` cresca con ``m`` (vero per le formule
    chiuse; per stime Monte Carlo conviene una griglia esplicita). ``None`` se nemmeno
    ``m = n`` basta.
    """
    if pd_of_m(n) < target_pd:
        return None
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if pd_of_m(mid) >= target_pd:
            hi = mid
        else:
            lo = mid + 1
    return lo
