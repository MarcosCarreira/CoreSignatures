"""
Listing 4: one inversion of the DI1 curve of 7 November 2023, level 5, five segments,
24 starts (about three minutes).

Written by make_listings.py. Self-contained: run it with `python <this file>` from any folder.
The lines between the print markers are the listing printed in the paper.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import brentq, differential_evolution, least_squares
import io

import pandas as pd


# supporting code from coresig.py
DEFAULT_STARTS = 24          # multi-start count for the local solver

DEFAULT_SEED = 20260913

DT_MIN_FRACTION = 0.05      # minimum segment length as a fraction of T (avoids empty segments)

def is_lyndon(w: tuple) -> bool:
    """w is Lyndon iff it is strictly smaller than every non-trivial rotation."""
    return all(w < w[k:] + w[:k] for k in range(1, len(w)))

def lyndon_words(m: int) -> list[tuple]:
    """Lyndon words on {1, 2} of length 1..m, level then lex order (the core index C_m)."""
    out = []
    for n in range(1, m + 1):
        out.extend(w for w in itertools.product((1, 2), repeat=n) if is_lyndon(w))
    return out

@dataclass
class Words:
    """All words of length 0..m, their Chen splits, and the core (Lyndon) index."""
    m: int
    all: list[tuple] = field(init=False)
    splits: dict = field(init=False)
    core: list[tuple] = field(init=False)

    def __post_init__(self):
        self.all = [()] + [w for n in range(1, self.m + 1)
                           for w in itertools.product((1, 2), repeat=n)]
        self.splits = {w: [(w[:j], w[j:]) for j in range(len(w) + 1)] for w in self.all}
        self.core = lyndon_words(self.m)

    def by_level(self, l: int) -> list[tuple]:
        return [w for w in self.core if len(w) == l]

def segment_signature(slope: float, dt: float, words: Words) -> dict:
    """sigma_w of the segment (1, slope) of duration dt: prod(slopes) dt^|w| / |w|!."""
    sig = {(): 1.0}
    for w in words.all[1:]:
        n2 = sum(1 for c in w if c == 2)
        sig[w] = slope ** n2 * dt ** len(w) / math.factorial(len(w))
    return sig

def chen(s1: dict, s2: dict, words: Words) -> dict:
    """Chen's identity, componentwise: z_w = sum_j x_{w[:j]} y_{w[j:]}."""
    return {w: sum(s1[u] * s2[v] for u, v in words.splits[w]) for w in words.all}

def piecewise_signature(breakpoints: Sequence[float], slopes: Sequence[float],
                        words: Words) -> dict:
    """Signature of the path with slope slopes[i] on (breakpoints[i], breakpoints[i+1])."""
    dts = np.diff(np.asarray(breakpoints, float))
    if len(dts) != len(slopes):
        raise ValueError("need one slope per interval")
    sig = segment_signature(float(slopes[0]), float(dts[0]), words)
    for b, dt in zip(slopes[1:], dts[1:]):
        sig = chen(sig, segment_signature(float(b), float(dt), words), words)
    return sig

def signature_of_samples(t: np.ndarray, y: np.ndarray, words: Words) -> dict:
    """Signature of the linear interpolant of the samples (t_i, y_i)."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    return piecewise_signature(t, np.diff(y) / np.diff(t), words)

def core_vector(sig: dict, words: Words) -> np.ndarray:
    """The core entries of a signature dict as a vector (level-then-lex order)."""
    return np.array([sig[w] for w in words.core], float)

def variance_equalising_weights(target: dict, words: Words, floor: float = 0.1) -> dict:
    """
    W_l = 1 / max_{|w|=l} |sigma_w[X]|^2, normalised so that W_1 = 1.
    A level whose entries all vanish (a symmetric target: sigma_12 = 0 for sin(2 pi t))
    would get an infinite weight; its scale is floored at `floor` times the size
    A^l / l! that a path of length scale A has at level l, with A read off the target.
    """
    A = max((abs(target[w]) * math.factorial(len(w))) ** (1.0 / len(w)) for w in words.core)
    W = {}                                              # A: the path's length scale, entries ~ A^l / l!
    for l in range(1, words.m + 1):
        mx = max(abs(target[w]) for w in words.by_level(l))
        W[l] = 1.0 / max(mx, floor * A ** l / math.factorial(l)) ** 2
    scale = W[1]
    return {l: W[l] / scale for l in W}

def theta_to_path(theta: np.ndarray, n: int, T: float) -> tuple[np.ndarray, np.ndarray]:
    """theta = (t_1..t_{n-1}, beta_1..beta_n) -> breakpoints [0, t_1, .., T], slopes."""
    t_int = np.sort(np.asarray(theta[:n - 1], float))
    return np.concatenate([[0.0], t_int, [T]]), np.asarray(theta[n - 1:], float)

def breakpoint_values(theta: np.ndarray, n: int, T: float) -> np.ndarray:
    """y at the breakpoints (path starts at 0): cumulative slope x duration."""
    bp, sl = theta_to_path(theta, n, T)
    return np.concatenate([[0.0], np.cumsum(sl * np.diff(bp))])

def weighted_regression(target: dict, n: int, words: Words, weights: dict | None = None,
                        n_starts: int = DEFAULT_STARTS, seed: int = DEFAULT_SEED,
                        global_search: bool = False, slope_bound: float | None = None,
                        dt_min: float | None = None, verbose: bool = False) -> dict:
    """
    Invert a core signature into an n-segment path by weighted least squares:
        theta* = argmin sum_w W_|w| (sigma_w[g_theta] - z_w)^2  over Lyndon w, |w| <= m.
    weights: {level: W_l}; default variance-equalising from the target (Section 4.5).
    Multi-start local solver (scipy least_squares); global_search=True runs
    differential evolution first and polishes the best point locally.
    dt_min: minimum segment length (default DT_MIN_FRACTION * T); shorter
    segments are penalised so the solver cannot empty a segment.
    Returns dict: theta, breakpoints, slopes, y_breakpoints, cost, n_starts_converged.
    """
    T = target[(1,)]
    W = weights if weights is not None else variance_equalising_weights(target, words)
    sw = np.array([math.sqrt(W[len(w)]) for w in words.core])
    z = core_vector(target, words)
    rng = np.random.default_rng(seed)
    if slope_bound is None:
        slope_bound = 10.0 * max(1.0, abs(target[(2,)]) / T,
                                 6.0 * abs(target[(1, 2)]) / T ** 2)
    if dt_min is None:
        dt_min = DT_MIN_FRACTION * T
    scale = float(np.sqrt(np.sum((sw * z) ** 2))) or 1.0

    def residuals(theta):
        bp, sl = theta_to_path(theta, n, T)
        dts = np.diff(bp)
        if np.any(dts <= 0):
            return 1e3 * np.ones_like(z)
        s = piecewise_signature(bp, sl, words)
        r = sw * (core_vector(s, words) - z)
        short = np.clip(dt_min - dts, 0.0, None)          # penalty for segments shorter than dt_min
        r[0] += scale * float(np.sum(short)) / dt_min
        return r

    lo = np.concatenate([dt_min * np.ones(n - 1), -slope_bound * np.ones(n)])
    hi = np.concatenate([(T - dt_min) * np.ones(n - 1), slope_bound * np.ones(n)])

    def random_start():
        t_int = np.sort(rng.uniform(dt_min, T - dt_min, n - 1))
        while np.any(np.diff(np.concatenate([[0.0], t_int, [T]])) < dt_min):
            t_int = np.sort(rng.uniform(dt_min, T - dt_min, n - 1))
        sl = rng.normal(target[(2,)] / T, 0.5 * slope_bound / 3, n)
        return np.concatenate([t_int, np.clip(sl, -slope_bound, slope_bound)])

    starts = [random_start() for _ in range(n_starts)]
    if global_search:
        de = differential_evolution(lambda th: float(np.sum(residuals(th) ** 2)),
                                    list(zip(lo, hi)), seed=seed, tol=1e-10,
                                    maxiter=300, popsize=25, polish=False)
        starts = [de.x] + starts
        if verbose:
            print(f"    DE cost {de.fun:.3e}", flush=True)

    best, converged = None, 0
    for k, th0 in enumerate(starts):
        try:
            r = least_squares(residuals, th0, bounds=(lo, hi), xtol=1e-14, ftol=1e-14,
                              gtol=1e-14, max_nfev=4000)
        except Exception:
            continue
        if r.success:
            converged += 1
        if best is None or r.cost < best.cost:
            best = r
        if verbose:
            print(f"    start {k + 1:2d}/{len(starts)}: cost {r.cost:.3e}{'' if r.success else ' (not converged)'}"
                  f"  best so far {best.cost:.3e}", flush=True)
    bp, sl = theta_to_path(best.x, n, T)
    return dict(theta=best.x, breakpoints=bp, slopes=sl,
                y_breakpoints=breakpoint_values(best.x, n, T),
                cost=float(best.cost), n_starts_converged=converged, weights=W)

def sqrt_time(tau: np.ndarray) -> np.ndarray:
    """u = (sqrt(tau) - sqrt(tau_0)) / (sqrt(tau_max) - sqrt(tau_0)), in [0, 1]."""
    r = np.sqrt(np.asarray(tau, float))
    return (r - r[0]) / (r[-1] - r[0])

def curve_path(tau: np.ndarray, rate: np.ndarray, axis: str = "sqrt") -> tuple[np.ndarray, np.ndarray, float]:
    """
    A term structure as a time-augmented path starting at the origin.
    Returns (u, x - x0, x0): the axis in [0, 1] ('sqrt' or 'linear'), the rate
    relative to its first value, and the first value (stored separately).
    """
    tau = np.asarray(tau, float); rate = np.asarray(rate, float)
    if axis == "sqrt":
        u = sqrt_time(tau)
    elif axis == "linear":
        u = (tau - tau[0]) / (tau[-1] - tau[0])
    else:
        raise ValueError("axis must be 'sqrt' or 'linear'")
    return u, rate - rate[0], float(rate[0])


# supporting code from curves_load.py (the snapshot of 7 November 2023)
DI1_SNAPSHOT = """\
Date,MATURITY,PX_SETTLE,FUT_BUS_DAYS_VAL,VOLUME,RT_OPEN_INTEREST,CONTRACT,EXCH_YEST_ADJ_ALT_SETT_RATE
2023-11-07,0.06746031746031746,12.154,17.0,14800.0,1031265.0,ODZ23,12.152
2023-11-07,0.14682539682539683,12.009,37.0,118367.0,7262799.0,ODF24,12.01
2023-11-07,0.23412698412698413,11.887,59.0,80119.0,517749.0,ODG24,11.889
2023-11-07,0.30952380952380953,11.715,78.0,14302.0,282835.0,ODH24,11.722
2023-11-07,0.3888888888888889,11.59,98.0,164024.0,1584013.0,ODJ24,11.6
2023-11-07,0.47619047619047616,11.448,120.0,10664.0,97335.0,ODK24,11.463
2023-11-07,0.5595238095238095,11.311,141.0,2028.0,83995.0,ODM24,11.342
2023-11-07,0.6388888888888888,11.216,161.0,313514.0,2137879.0,ODN24,11.247
2023-11-07,0.7301587301587301,11.118,184.0,53.0,80007.0,ODQ24,11.159
2023-11-07,0.8174603174603174,11.038,206.0,2576.0,44592.0,ODU24,11.083
2023-11-07,0.9007936507936508,10.961,227.0,92695.0,601317.0,ODV24,11.008
2023-11-07,1.1547619047619047,10.801,291.0,650351.0,4450327.0,ODF25,10.861
2023-11-07,1.3968253968253967,10.731,352.0,44693.0,1443383.0,ODJ25,10.806
2023-11-07,1.6388888888888888,10.661,413.0,117945.0,1740717.0,ODN25,10.744
2023-11-07,1.9007936507936507,10.645,479.0,37634.0,407453.0,ODV25,10.742
2023-11-07,2.1587301587301586,10.609,544.0,471546.0,3175279.0,ODF26,10.716
2023-11-07,2.4007936507936507,10.648,605.0,4130.0,94677.0,ODJ26,10.781
2023-11-07,2.642857142857143,10.685,666.0,46825.0,1922472.0,ODN26,10.821
2023-11-07,2.9007936507936507,10.738,731.0,557.0,116127.0,ODV26,10.898
2023-11-07,3.1507936507936507,10.759,794.0,251052.0,1655084.0,ODF27,10.915
2023-11-07,3.388888888888889,10.824,854.0,116.0,48805.0,ODJ27,10.993
2023-11-07,3.638888888888889,10.877,917.0,41938.0,499582.0,ODN27,11.043
2023-11-07,3.8968253968253967,10.923,982.0,329.0,62159.0,ODV27,11.104
2023-11-07,4.146825396825397,10.979,1045.0,31137.0,319202.0,ODF28,11.154
2023-11-07,4.396825396825397,11.026,1108.0,65.0,17944.0,ODJ28,11.2
2023-11-07,4.638888888888889,11.07,1169.0,239.0,26168.0,ODN28,11.262
2023-11-07,4.892857142857143,11.106,1233.0,838.0,15774.0,ODV28,11.28
2023-11-07,5.134920634920635,11.132,1294.0,134918.0,1007387.0,ODF29,11.309
2023-11-07,6.126984126984127,11.237,1544.0,1216.0,81329.0,ODF30,11.426
2023-11-07,7.130952380952381,11.327,1797.0,49362.0,676743.0,ODF31,11.509
2023-11-07,8.134920634920634,11.35,2050.0,198.0,53785.0,ODF32,11.528
2023-11-07,9.134920634920634,11.405,2302.0,34176.0,346722.0,ODF33,11.583
2023-11-07,10.130952380952381,11.438,2553.0,28.0,9454.0,ODF34,11.616
2023-11-07,11.119047619047619,11.493,2802.0,,4119.0,ODF35,11.671
2023-11-07,12.11111111111111,11.459,3052.0,,21454.0,ODF36,11.637
2023-11-07,13.119047619047619,11.478,3306.0,,2190.0,ODF37,11.656
2023-11-07,14.11111111111111,11.478,3556.0,,3200.0,ODF38,11.656
"""

DI1_MIN_TAU = 0.0          # keep every listed contract; set e.g. 1/12 to drop the front month

DI1_MAX_TAU = 15.0         # contracts beyond this are illiquid and sparse

def load_di1(path: str | None = None) -> pd.DataFrame:
    """DI1 settlement rates as [date, tau, rate]; one row per contract per day.
    path None: the embedded snapshot."""
    src = io.StringIO(DI1_SNAPSHOT) if path is None else path
    df = pd.read_csv(src, usecols=["Date", "MATURITY", "PX_SETTLE"],
                     parse_dates=["Date"])
    df = df.rename(columns={"Date": "date", "MATURITY": "tau", "PX_SETTLE": "rate"})
    df = df.dropna(subset=["tau", "rate"])
    df = df[(df["tau"] >= DI1_MIN_TAU) & (df["tau"] <= DI1_MAX_TAU) & (df["rate"] > 0)]
    df = df.sort_values(["date", "tau"]).drop_duplicates(["date", "tau"])
    return df.reset_index(drop=True)

def curve_on(df: pd.DataFrame, date: str) -> tuple[np.ndarray, np.ndarray]:
    """(tau, rate) arrays of one date; raises if the date is absent."""
    d = pd.Timestamp(date)
    c = df[df["date"] == d].sort_values("tau")
    if c.empty:
        near = df["date"].iloc[(df["date"] - d).abs().argsort().iloc[0]]
        raise KeyError(f"{date} not in file; nearest available date is {near.date()}")
    return c["tau"].to_numpy(float), c["rate"].to_numpy(float)


# >>> print
# one inversion of the DI1 curve of 7 November 2023 (fig_curve_inversion.py, abridged)
# from coresig.py: Words, curve_path, signature_of_samples, variance_equalising_weights,
# weighted_regression; from curves_load.py: load_di1, curve_on (copied into this file)
import numpy as np

# maturities in years, rates in percent
tau, rate = curve_on(load_di1(), "2023-11-07")
# u in [0, 1] on the square-root axis; x = rate - x0
u, x, x0 = curve_path(tau, rate, axis="sqrt")
words = Words(5)  # level 5: 14 core entries
target = signature_of_samples(u, x, words)  # signature of the linear interpolant
W = variance_equalising_weights(target, words)  # magnitude weights of Section 4.5
res = weighted_regression(target, n=5, words=words, weights=W,
                          n_starts=24, dt_min=0.02)
print(np.round(res["breakpoints"][1:-1], 3), res["cost"], res["n_starts_converged"])
# <<< print
