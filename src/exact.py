"""
"Saktesimi" i nje transferi me te NJEJTIN integrator si kodi zyrtar (heyoka, tol=1e-16).

Per transferet e gjata (me ndihmen e Diellit) gabimet e vogla te integrimit rriten shume,
prandaj DV1 dhe DV2 rillogariten duke perdorur propagimin zyrtar:
  - Newton mbi DV1 qe ne fund te T2: |r| = r_target dhe inklinimi = i_L
  - DV2 analitik nga gjendja perfundimtare
Keshtu vleresuesi zyrtar e riprodhon trajektoren saktesisht.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "official"))
import bcp  # noqa: E402
import udp_ltl as U  # noqa: E402
import heyoka as hy  # noqa: E402

_TA = None


def _ta():
    global _TA
    if _TA is None:
        x, y, z, vx, vy, vz = hy.make_vars("x", "y", "z", "vx", "vy", "vz")
        ta = hy.taylor_adaptive(U.bcp_dyn(), tol=1e-16)
        ta.pars[:] = [U.CR3BP_MU_EARTH_MOON, U.BCP_MU_S, U.BCP_RHO_S, U.BCP_OMEGA_S]
        _TA = ta
    return _TA


def prop(state, t0, T):
    ta = _ta()
    ta.time = t0
    ta.state[:6] = list(state)
    ta.propagate_for(T)
    return np.array(ta.state[:6])


def exactify(chunk, l_orbit, iters=15):
    ch = np.array(chunk, float).copy()
    t0, T1, T2 = ch[3], ch[19], ch[20]
    s = ch[4:10].copy(); s[3:] += ch[10:13]
    s1 = prop(s, t0, T1)
    a, e, i = l_orbit
    rp, ra = a * (1 - e), a * (1 + e)
    r_target = rp + min(0.25 * (ra - rp), 1e-9)

    def resid(dv1):
        s = s1.copy(); s[3:] += dv1
        sf = prop(s, t0 + T1, T2)
        r, v = bcp.to_rel(sf, bcp.R_MOON_POS)
        h = np.cross(r, v); hn = h / np.linalg.norm(h)
        if i < 1e-2 or i > math.pi - 1e-2:
            f = np.array([np.linalg.norm(r) - r_target, hn[0], hn[1]])
        else:
            f = np.array([np.linalg.norm(r) - r_target, math.acos(max(-1, min(1, hn[2]))) - i])
        return f, sf

    dv1 = ch[13:16].copy()
    ok = False
    for _ in range(iters):
        f, sf = resid(dv1)
        if abs(f[0]) < 1e-12 and np.all(np.abs(f[1:]) < 1e-10):
            ok = True
            break
        J = np.zeros((len(f), 3))
        h = 1e-9
        for j in range(3):
            d = np.zeros(3); d[j] = h
            J[:, j] = (resid(dv1 + d)[0] - f) / h
        dv1 = dv1 - np.linalg.pinv(J) @ f
    if not ok:
        return None
    r, v = bcp.to_rel(sf, bcp.R_MOON_POS)
    vt, _ = bcp.closest_orbit_velocity(r, v, a, e, i, bcp.MU_M, slack=1e-8)
    if vt is None:
        return None
    dv2 = bcp.from_rel(r, vt, bcp.R_MOON_POS)[3:] - sf[3:]
    ch[13:16] = dv1
    ch[16:19] = dv2
    return ch


def official_check(chunk):
    """Kthen masen sipas kodit zyrtar per nje transfer te vetem (0 nese i pavlefshem)."""
    x = np.zeros((400, 21)); x[:, 0] = -1; x[0] = chunk
    if not hasattr(official_check, "udp"):
        official_check.udp = U.ltl()
    return -official_check.udp.fitness(x.ravel())[0]
