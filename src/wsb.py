"""
Transfere me energji te ulet (te ndihmuara nga Dielli, "Weak Stability Boundary").

Ideja: nga perigjeu i orbites E, nje DV0 tangjencial e çon anijen deri ne ~1.2-1.6 milion km.
Atje graviteti i Diellit e ngre perigjeun deri ne distancen e Henes; anija kthehet dhe
takon Henen me shpejtesi relative shume te ulet (v_inf ~ 0-300 m/s), pra DV2 eshte i vogel.
Zgjat ~70-120 dite, por kursen ~50-150 m/s per transfer.

Parametrat e kembes: (raan, argp, t0, apo)  ->  propagim perpara ne BCP.
  - per nje E te pare: kerkim ne rrjete + Nelder-Mead
  - per E te tjera: "continuation" (nisemi nga zgjidhja e fqinjit me inklinim te ngjashem)
Pastaj per çdo çift (E, L): DV1 disa dite para mberritjes (Newton) per perilunen dhe
inklinimin e sakte, dhe DV2 analitik (si te transferet direkte).
"""
import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar

import bcp
import design

T_MIN_DAYS = 30.0
T_MAX_DAYS = 140.0
R_TARGET = 0.006
RP_REF = 1838e3 / bcp.L_UNIT      # orbita L referuese per vleresim
VP_REF = math.sqrt(bcp.MU_M / RP_REF)


def start_state(e_orbit, raan, argp, apo):
    a, e, i = e_orbit
    r, v = bcp.kep2cart(a, e, i, raan, argp, 0.0, bcp.MU_E)
    s0 = bcp.from_rel(r, v, bcp.R_EARTH_POS)
    k = design.k_hohmann(e_orbit, apo)
    r_, v_ = bcp.to_rel(s0, bcp.R_EARTH_POS)
    s1 = bcp.from_rel(r_, v_ * (1 + k / np.linalg.norm(v_)), bcp.R_EARTH_POS)
    return s0, s1, k


def encounter(sol, t0):
    """Afrimi me i madh me Henen ne dritaren [T_MIN, T_MAX]. Kthen (t, d, energjia_relative, perplasje)."""
    ts = np.linspace(t0 + T_MIN_DAYS * bcp.DAY, sol.t[-1], 6000)
    ys = sol.sol(ts)
    d = np.sqrt((ys[0] - 1 + bcp.MU) ** 2 + ys[1] ** 2 + ys[2] ** 2)
    de = np.sqrt((ys[0] + bcp.MU) ** 2 + ys[1] ** 2 + ys[2] ** 2)
    k = int(np.argmin(d))
    lo, hi = ts[max(k - 1, 0)], ts[min(k + 1, len(ts) - 1)]
    f = lambda t: float(np.sum((sol.sol(t)[:3] - bcp.R_MOON_POS) ** 2))
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
    tp = res.x
    st = sol.sol(tp)
    r, v = bcp.to_rel(st, bcp.R_MOON_POS)
    en = 0.5 * v @ v - bcp.MU_M / np.linalg.norm(r)
    hit_earth = bool(np.any(de[:k + 1] < bcp.R_EARTH))
    h = np.cross(r, v)
    encounter.last_inc = math.acos(max(-1.0, min(1.0, h[2] / np.linalg.norm(h))))
    return tp, math.sqrt(res.fun), en, hit_earth


def leg_eval(p, e_orbit):
    raan, argp, t0, apo = p
    if not (0.8 < apo < 8.0):
        return None
    s0, s1, k = start_state(e_orbit, raan, argp, apo)
    try:
        sol = bcp.propagate(s1, t0, T_MAX_DAYS * bcp.DAY, dense=True)
        tp, d, en, hit = encounter(sol, t0)
        if apo < 1.5:
            # kembe me flyby te Henes: flyby-i duhet te jete te pakten 200 km mbi siperfaqe
            ts = np.linspace(t0, tp - 2 * bcp.DAY, 3000)
            ys = sol.sol(ts)
            dm = np.sqrt((ys[0] - 1 + bcp.MU) ** 2 + ys[1] ** 2 + ys[2] ** 2)
            if dm.min() < (1737.4e3 + 200e3) / bcp.L_UNIT:
                hit = True
    except Exception:  # noqa: BLE001
        return None
    return {"k": k, "tp": tp, "d": d, "en": en, "hit": hit, "t0": t0, "inc": encounter.last_inc}


def leg_cost(p, e_orbit):
    r = leg_eval(p, e_orbit)
    if r is None or r["hit"]:
        return 10.0
    vpre = math.sqrt(max(2 * (r["en"] + bcp.MU_M / RP_REF), 0.0))
    dv2 = max(vpre - VP_REF, 0.0)
    miss = abs(r["d"] - R_TARGET)
    return r["k"] + dv2 + 200.0 * miss


def refine(p0, e_orbit, maxiter=300, scale=(0.02, 0.02, 0.02, 0.05)):
    simplex = np.array([p0] + [p0 + np.diag(scale)[j] for j in range(4)])
    res = minimize(leg_cost, p0, args=(e_orbit,), method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-10, "fatol": 1e-11, "initial_simplex": simplex})
    return res.fun, res.x


def grid_search(e_orbit, n_ang=36, n_t0=24, apos=(3.5, 4.2)):
    out = []
    syn = 2 * math.pi / abs(bcp.OM_S)
    for apo in apos:
        for ang in np.linspace(0, 2 * math.pi, n_ang, endpoint=False):
            for t0 in np.linspace(0, syn, n_t0, endpoint=False):
                p = np.array([ang, 0.0, t0, apo])
                out.append((leg_cost(p, e_orbit), p))
    out.sort(key=lambda z: z[0])
    return out


def leg_info(p, e_orbit):
    r = leg_eval(p, e_orbit)
    return {"raan": float(p[0]), "argp": float(p[1]), "t0": float(p[2]), "apo": float(p[3]),
            "k": float(r["k"]), "tp": float(r["tp"]), "dmin": float(r["d"]), "en": float(r["en"]),
            "vinf": math.sqrt(max(2 * r["en"], 0.0))}


def estimate_dv2(en, l_orbit):
    a, e, i = l_orbit
    rp = a * (1 - e)
    vpre = math.sqrt(max(2 * (en + bcp.MU_M / rp), 0.0))
    return max(vpre - math.sqrt(bcp.MU_M * (1 + e) / rp), 0.0)


# ---------------- çifti (E, L): korrigjim + futje ----------------
def target_pair(e_orbit, l_orbit, leg, t_corr_days=(6.0, 3.0, 10.0), iters=25):
    a, e, i = l_orbit
    rp, ra = a * (1 - e), a * (1 + e)
    r_target = rp + min(0.25 * (ra - rp), 1e-9)
    s0, s1, k = start_state(e_orbit, leg["raan"], leg["argp"], leg["apo"])
    t0 = leg["t0"]
    dv0 = s1[3:] - s0[3:]
    best = (math.inf, None)
    for tc in t_corr_days:
        T1 = leg["tp"] - t0 - tc * bcp.DAY
        if T1 <= 0:
            continue
        s_c = bcp.propagate(s1, t0, T1).y[:, -1]
        t1 = t0 + T1
        dv1 = np.zeros(3)
        tg = leg["tp"]
        ok = False
        for _ in range(iters):
            f, st, tp = design.arrival_residual(s_c, t1, dv1, l_orbit, r_target, tg)
            tg = tp
            if abs(f[0]) < 1e-11 and np.all(np.abs(f[1:]) < 1e-9):
                ok = True
                break
            J = np.zeros((len(f), 3))
            h = 1e-8
            for j in range(3):
                d = np.zeros(3); d[j] = h
                fj, _, _ = design.arrival_residual(s_c, t1, dv1 + d, l_orbit, r_target, tg)
                J[:, j] = (fj - f) / h
            step = -np.linalg.pinv(J) @ f
            if np.linalg.norm(step) > 0.01:
                step *= 0.01 / np.linalg.norm(step)
            dv1 = dv1 + step
        if not ok:
            continue
        r, v = bcp.to_rel(st, bcp.R_MOON_POS)
        vt, _ = bcp.closest_orbit_velocity(r, v, a, e, i, bcp.MU_M, slack=1e-9)
        if vt is None:
            continue
        dv2 = bcp.from_rel(r, vt, bcp.R_MOON_POS)[3:] - st[3:]
        dv = np.linalg.norm(dv0) + np.linalg.norm(dv1) + np.linalg.norm(dv2)
        if dv < best[0]:
            chunk = np.array([-1, -1, -1, t0, *s0, *dv0, *dv1, *dv2, T1, tp - t1], float)
            best = (dv, chunk)
    return best[1], best[0]


def pair_cost(p, e_orbit, l_orbit, w_inc=0.25):
    """Kosto e kembes e pershtatur per nje orbite L konkrete (perilune + inklinim)."""
    r = leg_eval(p, e_orbit)
    if r is None or r["hit"]:
        return 10.0
    a, e, i = l_orbit
    rp = a * (1 - e)
    dv2 = estimate_dv2(r["en"], l_orbit)
    miss = abs(r["d"] - rp)
    return r["k"] + dv2 + 300.0 * miss + w_inc * abs(r["inc"] - i)


def refine_pair(leg, e_orbit, l_orbit, maxiter=150):
    p0 = np.array([leg["raan"], leg["argp"], leg["t0"], leg["apo"]])
    simplex = np.array([p0] + [p0 + np.diag([0.005, 0.005, 0.005, 0.01])[j] for j in range(4)])
    res = minimize(pair_cost, p0, args=(e_orbit, l_orbit), method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-10, "fatol": 1e-11, "initial_simplex": simplex})
    return leg_info(res.x, e_orbit)
