"""
Zevendesim minimal per pykep (vetem ato qe perdor UDP zyrtar), per rastin kur
pykep nuk instalohet me pip. Nese ke pykep te instaluar, UDP perdor ate.
"""
import math
import numpy as np

EARTH_RADIUS = 6378137.0
G0 = 9.80665
SEC2DAY = 1.0 / 86400.0


def ic2par(r, v, mu):
    r = np.asarray(r, float); v = np.asarray(v, float)
    rn = np.linalg.norm(r)
    a = 1.0 / (2.0 / rn - v @ v / mu)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    ev = np.cross(v, h) / mu - r / rn
    e = np.linalg.norm(ev)
    i = math.acos(max(-1.0, min(1.0, h[2] / hn)))
    nvec = np.cross([0.0, 0.0, 1.0], h)
    nn = np.linalg.norm(nvec)
    W = math.atan2(nvec[1], nvec[0]) if nn > 0 else 0.0
    w = math.acos(max(-1.0, min(1.0, (nvec @ ev) / (nn * e)))) if nn > 0 and e > 0 else 0.0
    if ev[2] < 0:
        w = 2 * math.pi - w
    nu = math.acos(max(-1.0, min(1.0, (ev @ r) / (e * rn)))) if e > 0 else 0.0
    if r @ v < 0:
        nu = 2 * math.pi - nu
    E = 2 * math.atan(math.sqrt(max((1 - e) / (1 + e), 0.0)) * math.tan(nu / 2)) if e < 1 else nu
    return [a, e, i, W, w, E]
