"""Rilevamento sequenziale (formulazione 4 della relazione Q-SPECTRA v0.1).

Con un istante di inizio dell'attacco ``nu`` e un tempo di arresto
``tau = inf{t : S_t >= h}``, il criterio di Lorden chiede di minimizzare il ritardo
peggiore ``sup_nu ess sup E_nu[(tau - nu + 1)^+ | F_{nu-1}]`` con il vincolo
``E_inf[tau] >= gamma`` sul tempo medio fino a un falso allarme (ARL).

Il modulo contiene solo la matematica, indipendente dai dati:

* ``cusum`` e ``shiryaev_roberts`` ricevono gli incrementi ``l_t`` di una sequenza
  (log-rapporti di verosimiglianza o punteggi centrati) e restituiscono la statistica;
* ``alarm_times`` applica la soglia con ripartenza dopo ogni allarme;
* ``arl_estimate`` stima l'ARL da sequenze benigne di lunghezza finita, senza
  concatenarle, con un limite inferiore di confidenza;
* ``detection_delays`` misura il ritardo su sequenze che iniziano già sotto attacco;
* ``siegmund_arl0`` e ``siegmund_add`` danno le approssimazioni di Siegmund per il caso
  gaussiano, usate nei test come valori di riferimento.

Nota sul ritardo. Per il CUSUM con ``W_0 = 0`` il ritardo peggiore di Lorden si ottiene
quando la statistica vale 0 all'inizio dell'attacco, perché ``W`` non è mai negativo e
un valore iniziale più alto può solo anticipare l'allarme. Su un file che inizia con il
jammer già acceso, il ritardo misurato dalla prima riga è quindi proprio la quantità di
Lorden, espressa in report e non in secondi. Questo vale per il CUSUM; per
Shiryaev-Roberts partire da ``R_0 = 0`` non è in generale il caso peggiore.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

__all__ = [
    "gaussian_llr", "cusum", "shiryaev_roberts", "alarm_times", "ARLEstimate",
    "arl_estimate", "calibrate_threshold", "detection_delays",
    "siegmund_arl0", "siegmund_add",
]


def gaussian_llr(x: np.ndarray, delta: float) -> np.ndarray:
    """Incrementi di log-verosimiglianza per N(0,1) contro N(delta,1)."""
    x = np.asarray(x, dtype=float)
    return delta * x - 0.5 * delta ** 2


def cusum(incr: np.ndarray, w0: float = 0.0) -> np.ndarray:
    """Statistica di Page: ``W_t = max(0, W_{t-1} + l_t)``."""
    incr = np.asarray(incr, dtype=float)
    out = np.empty_like(incr)
    w = float(w0)
    for t, v in enumerate(incr):
        w = max(0.0, w + v)
        out[t] = w
    return out


def shiryaev_roberts(incr: np.ndarray) -> np.ndarray:
    """Logaritmo della statistica di Shiryaev-Roberts, ``R_t = (1 + R_{t-1}) e^{l_t}``
    con ``R_0 = 0``, calcolato in scala logaritmica per evitare overflow."""
    incr = np.asarray(incr, dtype=float)
    out = np.empty_like(incr)
    logr = -np.inf
    for t, v in enumerate(incr):
        logr = np.logaddexp(0.0, logr) + v
        out[t] = logr
    return out


def alarm_times(incr: np.ndarray, h: float, method: str = "cusum") -> list[int]:
    """Indici (da 0) degli allarmi, con la statistica azzerata dopo ogni allarme.

    Per ``shiryaev_roberts`` la soglia ``h`` è sul logaritmo di ``R``.
    """
    incr = np.asarray(incr, dtype=float)
    alarms: list[int] = []
    if method == "cusum":
        w = 0.0
        for t, v in enumerate(incr):
            w = max(0.0, w + v)
            if w >= h:
                alarms.append(t)
                w = 0.0
    elif method == "shiryaev_roberts":
        logr = -np.inf
        for t, v in enumerate(incr):
            logr = np.logaddexp(0.0, logr) + v
            if logr >= h:
                alarms.append(t)
                logr = -np.inf
    else:
        raise ValueError(f"metodo sconosciuto: {method}")
    return alarms


@dataclass
class ARLEstimate:
    steps: int          # passi benigni osservati in totale
    alarms: int         # falsi allarmi
    arl: float          # stima puntuale steps / alarms (inf se nessun allarme)
    arl_lower: float    # limite inferiore unilaterale al livello ``conf``
    conf: float


def arl_estimate(benign: Iterable[np.ndarray], h: float, method: str = "cusum",
                 conf: float = 0.95) -> ARLEstimate:
    """Stima dell'ARL sotto H0 da più sequenze benigne di lunghezza finita.

    Ogni sequenza viene percorsa per conto suo, con ripartenza dopo ogni allarme: le
    sequenze non vengono concatenate, perché la fine di un file e l'inizio del
    successivo non sono istanti consecutivi.

    Se le run length sono circa geometriche (approssimazione standard per soglie alte),
    gli allarmi sono un processo di Poisson con tasso ``1/ARL`` per passo. Il limite
    inferiore usa l'intervallo esatto di Garwood sul numero di allarmi:
    ``ARL_low = steps / q``, con ``q`` il quantile ``conf`` di una chi-quadro con
    ``2(alarms+1)`` gradi di libertà diviso 2. Con zero allarmi il limite resta finito
    e dice quanti passi benigni servono per certificare un certo ARL.
    """
    steps = alarms = 0
    for seq in benign:
        seq = np.asarray(seq, dtype=float)
        steps += len(seq)
        alarms += len(alarm_times(seq, h, method))
    if steps == 0:
        raise ValueError("nessun passo benigno")
    upper_rate_count = float(stats.chi2.ppf(conf, 2 * (alarms + 1))) / 2.0
    arl = steps / alarms if alarms else np.inf
    return ARLEstimate(steps, alarms, arl, steps / upper_rate_count, conf)


def calibrate_threshold(benign: Sequence[np.ndarray], target_arl: float,
                        method: str = "cusum", conf: float = 0.95,
                        lower_bound: bool = True, h_max: float = 200.0,
                        tol: float = 1e-3) -> float:
    """Soglia più bassa per cui l'ARL (o il suo limite inferiore) raggiunge ``target_arl``.

    Ricerca binaria su ``h``: l'ARL empirico cresce con ``h`` a meno di piccole
    irregolarità dovute al numero finito di allarmi. Solleva un errore se neanche
    ``h_max`` basta, cosa che succede quando i passi benigni sono troppo pochi per
    certificare l'obiettivo (vedi ``arl_estimate``).
    """
    benign = [np.asarray(s, dtype=float) for s in benign]

    def ok(h: float) -> bool:
        e = arl_estimate(benign, h, method, conf)
        return (e.arl_lower if lower_bound else e.arl) >= target_arl

    if not ok(h_max):
        total = sum(len(s) for s in benign)
        raise ValueError(f"ARL {target_arl} non raggiungibile con {total} passi benigni "
                         f"(limite inferiore anche a zero allarmi: "
                         f"{arl_estimate(benign, np.inf, method, conf).arl_lower:.0f})")
    lo, hi = 0.0, h_max
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def detection_delays(attack: Iterable[np.ndarray], h: float, method: str = "cusum"
                     ) -> np.ndarray:
    """Ritardo (numero di report, 1 = allarme al primo report) su sequenze che iniziano
    sotto attacco. ``nan`` se la sequenza finisce senza allarme (attacco mancato entro
    la lunghezza del file)."""
    out = []
    for seq in attack:
        a = alarm_times(np.asarray(seq, dtype=float), h, method)
        out.append(a[0] + 1 if a else np.nan)
    return np.asarray(out, dtype=float)


# ---------------------------------------------------------------------------
# Approssimazioni di Siegmund per il CUSUM gaussiano (riferimento per i test)
# ---------------------------------------------------------------------------
_RHO = 0.583  # costante di correzione dell'overshoot, rho = -zeta(1/2)/sqrt(2 pi)


def siegmund_arl0(h: float, delta: float) -> float:
    """ARL sotto H0 del CUSUM con incrementi ``gaussian_llr(x, delta)``, x ~ N(0,1).

    Formula di Siegmund con soglia corretta ``b = h + 2 rho delta``:
    ``(e^b - b - 1) / (delta^2 / 2)``.
    """
    b = h + 2 * _RHO * delta
    return (np.exp(b) - b - 1.0) / (0.5 * delta ** 2)


def siegmund_add(h: float, delta: float) -> float:
    """Ritardo medio sotto H1 (attacco dal primo passo, ``W_0 = 0``):
    ``(e^{-b} + b - 1) / (delta^2 / 2)``."""
    b = h + 2 * _RHO * delta
    return (np.exp(-b) + b - 1.0) / (0.5 * delta ** 2)
