"""
Ndertim i gjere i transfereve me ndihmen e Diellit: per çdo orbite E nderto disa
alternativa (me disa orbita L te ndryshme), qe matching-u final te kete me shume zgjedhje.
Çiftet zgjidhen nga disa zgjidhje te "zhurmshme" te modelit (vleresime +/- 3%).

  python src/broad_build.py --cache data/traj_cache.pkl --workers 4 --solutions 6 --max-builds 500
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import design  # noqa: E402
import wsb  # noqa: E402
import trajectory_wsb as tw  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
N = 400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(DATA, "traj_cache.pkl"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--solutions", type=int, default=6)
    ap.add_argument("--max-builds", type=int, default=500)
    ap.add_argument("--noise", type=float, default=0.03)
    args = ap.parse_args()
    earth, moon, ltl = bcp.load_problem(DATA)
    legs = {int(k): v for k, v in json.load(open(os.path.join(DATA, "legs.json"))).items()}
    wl = {int(k): v for k, v in json.load(open(os.path.join(DATA, "wsb_legs.json"))).items()}
    cache = pickle.load(open(args.cache, "rb"))
    Md = np.zeros((N, N)); Td = np.zeros((N, N)); Mw = np.full((N, N), -1.0); Tw = np.full((N, N), 200.0)
    for e in range(N):
        lg = legs[e]
        dec = lg.get("dec") or design.asymptote_dec(earth[e], lg)
        for l in range(N):
            Md[e, l] = tw.mass(lg["k"] + design.estimate_dv2(lg["vinf"], moon[l]) + 12 / bcp.V_UNIT)
            Td[e, l] = lg["tp"] / bcp.DAY
            il = moon[l][2]
            if il < dec + 0.02 or il > math.pi - dec - 0.02:
                Md[e, l] = -1
        w = wl[e]
        if w.get("ok"):
            for l in range(N):
                Mw[e, l] = tw.mass(w["k"] + wsb.estimate_dv2(w["en"], moon[l]) + 15 / bcp.V_UNIT)
                Tw[e, l] = (w["tp"] - w["t0"]) / bcp.DAY + 2
    for (kind, e, l), (ch, dv) in cache.items():
        M_, T_ = (Mw, Tw) if kind == "w" else (Md, Td)
        if ch is None:
            M_[e, l] = -1
        else:
            M_[e, l] = tw.mass(dv); T_[e, l] = (ch[19] + ch[20]) / bcp.DAY
    rng = np.random.default_rng(int(time.time()) % 1000)
    cand = {}
    for s in range(args.solutions):
        f1 = 1 + args.noise * rng.standard_normal((N, N))
        f2 = 1 + args.noise * rng.standard_normal((N, N))
        model = tw.Model(Md * f1, Td, Mw * f2, Tw, ltl)
        l_of, d_of, val = model.solve(rng)
        for e in range(N):
            l, d = l_of[e], d_of[e]
            c = ltl[l, d]
            od = min(Md[e, l], (200 - Td[e, l]) * c)
            ow = min(Mw[e, l], (200 - Tw[e, l]) * c)
            for kind, gain in (("w", ow), ("d", od)):
                if gain > 1 and ("w" if ow > od else "d") == kind and (kind, e, l) not in cache:
                    cand[(kind, e, l)] = max(cand.get((kind, e, l), 0), gain)
        print(f"zgjidhja {s}: vleresim {val:.0f}, kandidate te reja gjithsej {len(cand)}", flush=True)
    todo = sorted(cand, key=lambda k: -cand[k])[:args.max_builds]
    jobs = [(k, e, l, earth[e], moon[l], wl[e] if k == "w" else legs[e]) for k, e, l in todo]
    print(f"Ndertim i {len(jobs)} trajektoreve", flush=True)
    with Pool(args.workers) as pool:
        for n, (kind, e, l, ch, dv) in enumerate(pool.imap_unordered(tw.build, jobs), 1):
            cache[(kind, e, l)] = (ch, dv)
            if n % 5 == 0 or n == len(jobs):
                pickle.dump(cache, open(args.cache + ".tmp", "wb"))
                os.replace(args.cache + ".tmp", args.cache)
                ok = sum(1 for j in jobs[:0])
                print(f"  {n}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
