"""
Transfere me energji te ulet me FLYBY te Henes ne fillim (Lunar Gravity Assist + Dielli).

Ideja: DV0 si te transferi direkt (apogje ~ distanca e Henes), anija kalon prane Henes pas ~4-5 diteve,
flyby-i e hedh drejt rajonit ~1-1.5 milion km, Dielli e ngre perigjeun dhe anija kthehet te Hena
me energji te ulet. Krahasuar me kemben WSB pa flyby, DV0 eshte ~60-90 m/s me i vogel.

Parametrat jane te njejte me wsb.py: (raan, argp, t0, apo), vetem apo ~ 1.0-1.3 (ne vend te 3.5).
  python src/flyby.py --ids 54 --out data/flyby_legs.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import wsb  # noqa: E402

FB_MIN = (1737.4e3 + 200e3) / bcp.L_UNIT   # flyby jo me afer se 200 km mbi siperfaqe


def moon_dist(ys):
    return np.sqrt((ys[0] - 1 + bcp.MU) ** 2 + ys[1] ** 2 + ys[2] ** 2)


def fb_eval(p, e_orbit):
    raan, argp, t0, apo = p
    if not (0.8 < apo < 1.6):
        return None
    s0, s1, k = wsb.start_state(e_orbit, raan, argp, apo)
    try:
        sol = bcp.propagate(s1, t0, wsb.T_MAX_DAYS * bcp.DAY, dense=True)
        if sol.status != 0:
            return None
        tp, d, en, hit = wsb.encounter(sol, t0)
    except Exception:  # noqa: BLE001
        return None
    ts = np.linspace(t0, tp - 2 * bcp.DAY, 3000)
    ys = sol.sol(ts)
    dm = moon_dist(ys)
    fb = float(dm[ts < t0 + wsb.T_MIN_DAYS * bcp.DAY].min())
    hit_moon = bool(dm.min() < FB_MIN)
    return {"k": k, "tp": tp, "d": d, "en": en, "hit": hit or hit_moon, "t0": t0,
            "inc": wsb.encounter.last_inc, "fb": fb}


def fb_cost(p, e_orbit):
    r = fb_eval(p, e_orbit)
    if r is None or r["hit"]:
        return 1000.0
    vpre = math.sqrt(max(2 * (r["en"] + bcp.MU_M / wsb.RP_REF), 0.0))
    dv2 = max(vpre - wsb.VP_REF, 0.0)
    miss = abs(r["d"] - wsb.R_TARGET)
    return r["k"] + dv2 + 200.0 * miss


def first_pass(e_orbit, raan, apo, days=9.0):
    s0, s1, k = wsb.start_state(e_orbit, raan, 0.0, apo)
    sol = bcp.propagate(s1, 0.0, days * bcp.DAY, dense=True)
    ts = np.linspace(0, sol.t[-1], 3000)
    return float(moon_dist(sol.sol(ts)).min())


def _cost_job(a):
    p, e_orbit = a
    return fb_cost(p, e_orbit), p


def _nm_job(a):
    p, e_orbit, maxiter = a
    simplex = np.array([p] + [p + np.diag((0.003, 0.01, 0.02, 0.01))[j] for j in range(4)])
    r = minimize(fb_cost, p, args=(e_orbit,), method="Nelder-Mead",
                 options={"maxiter": maxiter, "xatol": 1e-10, "fatol": 1e-11, "initial_simplex": simplex})
    return r.fun, r.x


def _fp_job(a):
    e_orbit, raan, apo = a
    try:
        return raan, apo, first_pass(e_orbit, raan, apo)
    except Exception:  # noqa: BLE001
        return raan, apo, 9.0


def search(e_orbit, n_raan=720, apos=(1.0, 1.05, 1.12, 1.25), n_t0=32, fb_max=0.05, top=12, maxiter=200,
           log=None, pool=None):
    if pool is not None:
        syn = 2 * math.pi / abs(bcp.OM_S)
        fps = pool.map(_fp_job, [(e_orbit, r, a) for a in apos
                                 for r in np.linspace(0, 2 * math.pi, n_raan, endpoint=False)], chunksize=20)
        cand = [(r, a) for r, a, dm in fps if FB_MIN < dm < fb_max]
        if log:
            log(f"  kandidate flyby: {len(cand)}")
        jobs = [(np.array([r, 0.0, t0, a]), e_orbit) for r, a in cand
                for t0 in np.linspace(0, syn, n_t0, endpoint=False)]
        res = sorted(pool.map(_cost_job, jobs, chunksize=8), key=lambda z: z[0])
        if log and res:
            log(f"  me i miri ne rrjete: {res[0][0] * bcp.V_UNIT:.1f} m/s")
        res = [z for z in res[:top] if z[0] < 999]
        out = pool.map(_nm_job, [(p, e_orbit, maxiter) for _, p in res], chunksize=1)
        return min(out, key=lambda z: z[0]) if out else (math.inf, None)
    return search_serial(e_orbit, n_raan, apos, n_t0, fb_max, top, maxiter, log)


def search2(e_orbit, raan_d, pool, n_r=41, dr=0.05, apos=None, n_t0=36, fb_max=0.04, top=12, maxiter=250,
            log=None):
    """Kerkim 2D i pikes se shenjestrimit (raan x apo) rreth kembes direkte + fazat e Diellit."""
    if apos is None:
        apos = np.linspace(0.86, 1.06, 21)
    syn = 2 * math.pi / abs(bcp.OM_S)
    fps = pool.map(_fp_job, [(e_orbit, r, a) for a in apos
                             for r in raan_d + np.linspace(-dr, dr, n_r)], chunksize=8)
    cand = [(r, a) for r, a, dm in fps if FB_MIN < dm < fb_max]
    if log:
        log(f"  kandidate flyby (2D): {len(cand)}")
    jobs = [(np.array([r, 0.0, t0, a]), e_orbit) for r, a in cand
            for t0 in np.linspace(0, syn, n_t0, endpoint=False)]
    res = sorted(pool.map(_cost_job, jobs, chunksize=8), key=lambda z: z[0])
    if log and res:
        log(f"  me i miri ne rrjete: {res[0][0] * bcp.V_UNIT:.1f} m/s")
    res = [z for z in res[:top] if z[0] < 999]
    out = pool.map(_nm_job, [(p, e_orbit, maxiter) for _, p in res], chunksize=1)
    return min(out, key=lambda z: z[0]) if out else (math.inf, None)


def search_serial(e_orbit, n_raan=720, apos=(1.0, 1.08, 1.2), n_t0=16, fb_max=0.06, top=6, maxiter=250, log=None):
    syn = 2 * math.pi / abs(bcp.OM_S)
    cand = []
    for apo in apos:
        for raan in np.linspace(0, 2 * math.pi, n_raan, endpoint=False):
            try:
                dm = first_pass(e_orbit, raan, apo)
            except Exception:  # noqa: BLE001
                continue
            if FB_MIN < dm < fb_max:
                cand.append((raan, apo))
    if log:
        log(f"  kandidate flyby: {len(cand)}")
    res = []
    for raan, apo in cand:
        for t0 in np.linspace(0, syn, n_t0, endpoint=False):
            p = np.array([raan, 0.0, t0, apo])
            res.append((fb_cost(p, e_orbit), p))
    res.sort(key=lambda z: z[0])
    if log and res:
        log(f"  me i miri ne rrjete: {res[0][0] * bcp.V_UNIT:.1f} m/s")
    best = (math.inf, None)
    for c, p in res[:top]:
        if c >= 999:
            break
        simplex = np.array([p] + [p + np.diag((0.003, 0.01, 0.02, 0.01))[j] for j in range(4)])
        r = minimize(fb_cost, p, args=(e_orbit,), method="Nelder-Mead",
                     options={"maxiter": maxiter, "xatol": 1e-10, "fatol": 1e-11, "initial_simplex": simplex})
        if r.fun < best[0]:
            best = (r.fun, r.x)
    return best


def leg_info(p, e_orbit):
    r = fb_eval(p, e_orbit)
    return {"raan": float(p[0]), "argp": float(p[1]), "t0": float(p[2]), "apo": float(p[3]),
            "k": float(r["k"]), "tp": float(r["tp"]), "dmin": float(r["d"]), "en": float(r["en"]),
            "vinf": math.sqrt(max(2 * r["en"], 0.0)), "fb": float(r["fb"]), "ok": True, "flyby": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--n-raan", type=int, default=720)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--mode2", action="store_true")
    args = ap.parse_args()
    from multiprocessing import Pool
    pool = Pool(args.workers) if args.workers > 1 else None
    earth, moon, ltl = bcp.load_problem(os.path.join(os.path.dirname(__file__), "..", "data"))
    out = json.load(open(args.out)) if args.out and os.path.exists(args.out) else {}
    for e in args.ids:
        t = time.time()
        if args.mode2:
            legs = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "legs.json")))
            c, p = search2(earth[e], legs[str(e)]["raan"], pool, log=print)
        else:
            c, p = search(earth[e], n_raan=args.n_raan, log=print, pool=pool)
        if p is None:
            print(e, "asnje zgjidhje"); continue
        info = leg_info(p, earth[e]); info["cost"] = float(c)
        print(e, f"kosto {c * bcp.V_UNIT:.1f} m/s  k {info['k'] * bcp.V_UNIT:.1f}  en {info['en']:.4f}  "
                 f"fb {info['fb'] * bcp.L_UNIT / 1e3:.0f} km  {time.time() - t:.0f}s", flush=True)
        out[str(e)] = info
        if args.out:
            json.dump(out, open(args.out + ".tmp", "w")); os.replace(args.out + ".tmp", args.out)
