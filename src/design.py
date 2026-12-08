"""
Ndertimi i transfereve Toke -> Hene ne dinamiken BCP (3 impulse).

Ideja (e shpejte dhe e sakte):
  1. NISJA: anija fillon ne PERIGJEUN e orbites se Tokes E (gjendje e sakte me a,e,i).
     DV0 = impuls tangjencial (rrit shpejtesine) -> orbite transferi drejt Henes.
     Parametrat (RAAN, k=madhesia e DV0) zgjidhen qe trajektorja te kaloje prane Henes.
     Kjo pjese varet VETEM nga orbita E, prandaj llogaritet nje here per çdo E.
  2. KORRIGJIMI: pas T1 (~1 dite) jepet nje impuls i vogel DV1 (Newton) qe:
        - periluna (afrimi me i madh me Henen) = periapsidi i orbites L
        - inklinimi i orbites hiperbolike rreth Henes = i_L
  3. MBERRITJA: ne perilune llogaritet analitikisht DV2 qe e fut anijen saktesisht
     ne orbiten L (a,e,i).
"""
import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar

import bcp

T_MAX_DAYS = 9.0      # kohezgjatja maksimale e kerkimit te perilunes
T1_DAYS = 1.0         # koha e impulsit te korrigjimit


# ---------------- Pjesa e nisjes (vetem nga orbita E) ----------------
def earth_start(e_orbit, raan):
    """Perigjeu i orbites E, me perigjeun ne nyjen ngjitese (argp=0)."""
    a, e, i = e_orbit
    r, v = bcp.kep2cart(a, e, i, raan, 0.0, 0.0, bcp.MU_E)
    return bcp.from_rel(r, v, bcp.R_EARTH_POS)


def after_dv0(s0, k):
    """Impuls tangjencial (ne kornizen inerciale) me madhesi k."""
    r, v = bcp.to_rel(s0, bcp.R_EARTH_POS)
    v2 = v + k * v / np.linalg.norm(v)
    return bcp.from_rel(r, v2, bcp.R_EARTH_POS)


def perilune(sol, t_lo=None):
    """Gjen kohen e afrimit me te madh me Henen ne nje zgjidhje me dense output."""
    t_a, t_b = sol.t[0], sol.t[-1]
    if t_lo is not None:
        t_a = t_lo
    ts = np.linspace(t_a, t_b, 1500)
    ys = sol.sol(ts)
    d = np.sqrt((ys[0] - 1 + bcp.MU) ** 2 + ys[1] ** 2 + ys[2] ** 2)
    k = int(np.argmin(d))
    lo, hi = ts[max(k - 1, 0)], ts[min(k + 1, len(ts) - 1)]
    f = lambda t: float(np.sum((sol.sol(t)[:3] - bcp.R_MOON_POS) ** 2))
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
    return res.x, math.sqrt(res.fun)


def earth_leg(e_orbit, raan, k, t0=0.0):
    s = after_dv0(earth_start(e_orbit, raan), k)
    sol = bcp.propagate(s, t0, T_MAX_DAYS * bcp.DAY, dense=True)
    tp, dmin = perilune(sol)
    return sol, tp, dmin


def k_hohmann(e_orbit, apo=1.0):
    """DV0 tangjencial qe e çon apogjeun ne distancen 'apo' (pa dimension)."""
    a, e, i = e_orbit
    rp = a * (1 - e)
    vp = math.sqrt(bcp.MU_E * (1 + e) / rp)
    at = (rp + apo) / 2
    return math.sqrt(bcp.MU_E * (2 / rp - 1 / at)) - vp


def design_earth_leg(e_orbit, r_target=0.006, apo_list=(0.99, 1.01), n_raan=36):
    """Gjen (raan, k) qe trajektorja te kaloje ne distancen r_target nga Hena."""
    best = None
    for apo in apo_list:
        k = k_hohmann(e_orbit, apo)
        for raan in np.linspace(0, 2 * np.pi, n_raan, endpoint=False):
            try:
                _, tp, dmin = earth_leg(e_orbit, raan, k)
            except Exception:
                continue
            if best is None or dmin < best[0]:
                best = (dmin, raan, k)
    _, raan, k = best

    def obj(p):
        try:
            _, tp, dmin = earth_leg(e_orbit, p[0], p[1])
        except Exception:
            return 1e3
        return (dmin - r_target) ** 2 * 1e4 + 1e-3 * p[1]

    res = minimize(obj, [raan, k], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 300})
    raan, k = res.x
    sol, tp, dmin = earth_leg(e_orbit, raan, k)
    return {"raan": raan, "k": k, "tp": tp, "dmin": dmin}


# ---------------- Korrigjimi + mberritja (per çift E-L) ----------------
def arrival_residual(s1, t1, dv1, l_orbit, r_target, t_guess, radius_only=False):
    s = s1.copy(); s[3:] += dv1
    T = max(t_guess - t1, 0.05) * 1.5
    sol = bcp.propagate(s, t1, T, dense=True)
    tp, dmin = perilune(sol, t_lo=t1 + 0.3 * (t_guess - t1))
    st = sol.sol(tp)
    r, v = bcp.to_rel(st, bcp.R_MOON_POS)
    if radius_only:
        return np.array([dmin - r_target]), st, tp
    h = np.cross(r, v)
    hn = h / np.linalg.norm(h)
    il = l_orbit[2]
    if il < 1e-2 or il > math.pi - 1e-2:
        # inklinim afer 0 ose pi: synojme drejtpersedrejti vektorin h
        sgn = 1.0 if il < 1 else -1.0
        return np.array([dmin - r_target, hn[0], hn[1]]), st, tp
    inc = math.acos(max(-1, min(1, hn[2])))
    return np.array([dmin - r_target, inc - il]), st, tp


def target_pair(e_orbit, l_orbit, leg, t0=0.0, iters=20, radius_only=False):
    """Kthen chunk-un e transferit (pa id) dhe DV totale, ose None."""
    a, e, i = l_orbit
    rp, ra = a * (1 - e), a * (1 + e)
    r_target = rp + min(0.25 * (ra - rp), 1e-9)
    s0 = earth_start(e_orbit, leg["raan"])
    s = after_dv0(s0, leg["k"])
    dv0 = s[3:] - s0[3:]
    T1 = T1_DAYS * bcp.DAY
    s1 = bcp.propagate(s, t0, T1).y[:, -1]
    t1 = t0 + T1
    dv1 = np.zeros(3)
    tg = leg["tp"]
    ok = False
    for _ in range(iters):
        f, st, tp = arrival_residual(s1, t1, dv1, l_orbit, r_target, tg, radius_only)
        tg = tp
        if abs(f[0]) < 1e-11 and np.all(np.abs(f[1:]) < 1e-9):
            ok = True
            break
        J = np.zeros((len(f), 3))
        hstep = 1e-7
        for j in range(3):
            d = np.zeros(3); d[j] = hstep
            fj, _, _ = arrival_residual(s1, t1, dv1 + d, l_orbit, r_target, tg, radius_only)
            J[:, j] = (fj - f) / hstep
        step = -np.linalg.pinv(J) @ f
        if np.linalg.norm(step) > 0.01:
            step *= 0.01 / np.linalg.norm(step)
        dv1 = dv1 + step
    if not ok:
        if not radius_only:
            # rezerve: synojme vetem rrezen; DV2 e ben ndryshimin e planit (me shtrenjte, por e vlefshme)
            return target_pair(e_orbit, l_orbit, leg, t0, iters, radius_only=True)
        return None, math.inf
    # DV2 analitik
    r, v = bcp.to_rel(st, bcp.R_MOON_POS)
    vt, _ = bcp.closest_orbit_velocity(r, v, a, e, i, bcp.MU_M, slack=1e-9)
    if vt is None:
        return None, math.inf
    s_after = bcp.from_rel(r, vt, bcp.R_MOON_POS)
    dv2 = s_after[3:] - st[3:]
    T2 = tp - t1
    chunk = np.array([-1, -1, -1, t0, *s0, *dv0, *dv1, *dv2, T1, T2], float)
    dv = np.linalg.norm(dv0) + np.linalg.norm(dv1) + np.linalg.norm(dv2)
    return chunk, dv


def estimate_dv2(vinf, l_orbit):
    """Vleresim analitik i DV2 (futja ne periapsid)."""
    a, e, i = l_orbit
    rp = a * (1 - e)
    return math.sqrt(vinf ** 2 + 2 * bcp.MU_M / rp) - math.sqrt(bcp.MU_M * (1 + e) / rp)


def vinf_of_leg(e_orbit, leg):
    sol, tp, dmin = earth_leg(e_orbit, leg["raan"], leg["k"])
    st = sol.sol(tp)
    r, v = bcp.to_rel(st, bcp.R_MOON_POS)
    en = 0.5 * v @ v - bcp.MU_M / np.linalg.norm(r)
    return math.sqrt(max(2 * en, 0.0))


def asymptote_dec(e_orbit, leg):
    """Deklinimi i shpejtesise se mberritjes ne Hene (rad). Inklinimi i arritshem i ~ [|dec|, pi-|dec|]."""
    sol, tp, dmin = earth_leg(e_orbit, leg["raan"], leg["k"])
    # marrim shpejtesine relative 0.6 dite para perilunes (larg ndikimit te Henes)
    st = sol.sol(tp - 0.6 * bcp.DAY)
    r, v = bcp.to_rel(st, bcp.R_MOON_POS)
    return math.asin(abs(v[2]) / np.linalg.norm(v))


def target_pair_dv0(e_orbit, l_orbit, leg, t0=0.0, iters=40):
    """
    Si target_pair, por korrigjimi behet me ndryshim te vogel te DV0 (ne nisje),
    jo me DV1. Komponentet pingule te korrigjimit jane pothuajse 'falas'
    (|DV0+d| ~ |DV0| + d_paralel), prandaj DV totale zvogelohet.
    """
    a, e, i = l_orbit
    rp, ra = a * (1 - e), a * (1 + e)
    r_target = rp + min(0.25 * (ra - rp), 1e-9)
    s0 = earth_start(e_orbit, leg["raan"])
    sk = after_dv0(s0, leg["k"])
    dv0_nom = sk[3:] - s0[3:]
    tg = leg["tp"]

    def resid(dv0, tg):
        s = s0.copy(); s[3:] += dv0
        return arrival_residual(s, t0, np.zeros(3), l_orbit, r_target, tg)

    dv0 = dv0_nom.copy()
    ok = False
    for _ in range(iters):
        f, st, tp = resid(dv0, tg)
        tg = tp
        if abs(f[0]) < 1e-11 and np.all(np.abs(f[1:]) < 1e-9):
            ok = True
            break
        J = np.zeros((len(f), 3))
        hstep = 1e-9
        for j in range(3):
            d = np.zeros(3); d[j] = hstep
            fj, _, _ = resid(dv0 + d, tg)
            J[:, j] = (fj - f) / hstep
        # zgjidhja me norme minimale, por me peshe me te madhe per drejtimin paralel
        u = dv0 / np.linalg.norm(dv0)
        P = np.eye(3) + 30.0 * np.outer(u, u)   # penalizon ndryshimin e madhesise
        Pi = np.linalg.inv(P)
        Jp = J @ Pi
        step = -Pi @ np.linalg.pinv(Jp) @ f
        if np.linalg.norm(step) > 3e-2:
            step *= 3e-2 / np.linalg.norm(step)
        dv0 = dv0 + step
    if not ok:
        return target_pair(e_orbit, l_orbit, leg, t0)
    r, v = bcp.to_rel(st, bcp.R_MOON_POS)
    vt, _ = bcp.closest_orbit_velocity(r, v, a, e, i, bcp.MU_M, slack=1e-9)
    if vt is None:
        return target_pair(e_orbit, l_orbit, leg, t0)
    s_after = bcp.from_rel(r, vt, bcp.R_MOON_POS)
    dv2 = s_after[3:] - st[3:]
    T = tp - t0
    chunk = np.array([-1, -1, -1, t0, *s0, *dv0, 0, 0, 0, *dv2, T / 2, T / 2], float)
    dv = np.linalg.norm(dv0) + np.linalg.norm(dv2)
    return chunk, dv
