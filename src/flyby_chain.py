"""
Kembe me flyby te Henes per shume orbita E me "continuation":
per çdo E marrim si fare zgjidhjen e E-se fqinje (orbite e ngjashme) qe eshte zgjidhur me pare,
bejme nje kerkim te vogel lokal (raan x apo x faza e Diellit) dhe Nelder-Mead.
Rezultati ruhet ne data/flyby_legs.json (vazhdon nga aty ku mbeti).

  python src/flyby_chain.py --seeds /tmp/fb_seed.json --out data/flyby_legs.json --workers 3 --ids 280 281 ...
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import flyby  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
EARTH = MOON = LEGS = None


def init():
    global EARTH, MOON, LEGS
    EARTH, MOON, _ = bcp.load_problem(DATA)
    LEGS = {int(k): v for k, v in json.load(open(os.path.join(DATA, "legs.json"))).items()}


def orbit_dist(a, b):
    return abs(math.log(a[0] / b[0])) * 3 + abs(a[1] - b[1]) * 2 + abs(a[2] - b[2])


def pass_state(eo, r, apo, days=14.0):
    s0, s1, k = flyby.wsb.start_state(eo, r, 0.0, apo)
    sol = bcp.propagate(s1, 0.0, days * bcp.DAY, dense=True)
    ts = np.linspace(0, sol.t[-1], 3000)
    dm = float(flyby.moon_dist(sol.sol(ts)).min())
    return dm, sol.y[:3, -1]


def _fp(a):
    eo, r, apo = a
    try:
        dm, p = pass_state(eo, r, apo)
        return r, apo, dm, p
    except Exception:  # noqa: BLE001
        return r, apo, 9.0, np.zeros(3)


def _cost(a):
    p, eo = a
    bcp.RTOL, bcp.ATOL = 1e-10, 1e-12
    try:
        return flyby.fb_cost(p, eo), p
    finally:
        bcp.RTOL, bcp.ATOL = 1e-13, 1e-13


def _nm(a):
    p, eo = a
    simplex = np.array([p] + [p + np.diag((0.002, 0.01, 0.02, 0.005))[j] for j in range(4)])
    rr = minimize(flyby.fb_cost, p, args=(eo,), method="Nelder-Mead",
                  options={"maxiter": 300, "xatol": 1e-10, "fatol": 1e-11, "initial_simplex": simplex})
    return rr.fun, rr.x


def solve_one(e, seeds, pool):
    eo = EARTH[e]
    t = time.time()
    near = sorted(seeds.items(), key=lambda kv: orbit_dist(EARTH[int(kv[0])], eo))[:3]
    syn = 2 * math.pi / abs(bcp.OM_S)
    fp_jobs, meta = [], []
    for se, sl in near:
        if "p14" not in sl:
            sl["p14"] = pass_state(EARTH[int(se)], sl["raan"], sl["apo"])[1].tolist()
        r0 = LEGS[e]["raan"] + sl["raan"] - LEGS[int(se)]["raan"]
        for apo in np.linspace(sl["apo"] - 0.04, sl["apo"] + 0.04, 11):
            for r in r0 + np.linspace(-0.02, 0.02, 17):
                fp_jobs.append((eo, r, apo)); meta.append(sl)
    fps = pool.map(_fp, fp_jobs, chunksize=16)
    cand = sorted([(float(np.linalg.norm(p - np.array(sl["p14"]))), r, apo, sl)
                   for (r, apo, dm, p), sl in zip(fps, meta) if flyby.FB_MIN < dm < 0.05], key=lambda z: z[0])
    jobs = []
    for _, r, apo, sl in cand[:20]:
        for dt in np.linspace(-0.5, 0.5, 11):
            jobs.append((np.array([r, 0.0, (sl["t0"] + dt) % syn, apo]), eo))
    res = sorted(pool.map(_cost, jobs, chunksize=6), key=lambda z: z[0])
    res = [z for z in res[:3] if z[0] < 999]
    if not res or res[0][0] > 8.0:   # rrjeta pa asgje premtuese: mos humb kohe me NM
        return None, time.time() - t
    if not res:
        return None, time.time() - t
    c, p = min(pool.map(_nm, [(p, eo) for _, p in res]), key=lambda z: z[0])
    info = flyby.leg_info(p, eo)
    info["cost"] = float(c)
    return info, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="JSON me kembe flyby te gatshme (fare)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", type=int, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    init()
    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    seeds = json.load(open(args.seeds))
    seeds.update({k: v for k, v in out.items() if v and v["en"] < 0.1})
    todo = [e for e in args.ids if str(e) not in out]
    wl = {int(k): v for k, v in json.load(open(os.path.join(DATA, "wsb_legs.json"))).items()}
    with Pool(args.workers, initializer=init) as pool:
        while todo:
            # dinamike: merr E-ne me te afert me ndonje fare te suksesshme
            e = min(todo, key=lambda x: min(orbit_dist(EARTH[x], EARTH[int(k)]) for k in seeds))
            todo.remove(e)
            info, dt = solve_one(e, seeds, pool)
            out[str(e)] = info
            if info and info["en"] < 0.1:
                seeds[str(e)] = info
                old = wl.get(e, {})
                oc = old.get("k", math.inf) if old.get("ok") else math.inf
                print(f"{e}: kosto {info['cost'] * bcp.V_UNIT:.1f} m/s, k {info['k'] * bcp.V_UNIT:.1f} "
                      f"(WSB i vjeter k {oc * bcp.V_UNIT:.1f}), en {info['en']:.4f}, {dt:.0f}s", flush=True)
            else:
                print(f"{e}: asnje zgjidhje ({dt:.0f}s)", flush=True)
            json.dump(out, open(args.out + ".tmp", "w"))
            os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()
