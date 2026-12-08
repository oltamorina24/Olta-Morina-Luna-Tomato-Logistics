"""
Perzgjedhja finale per Trajectory Matching nga trajektoret e ndertuara (cache).
  1. çdo trajektore kontrollohet VEÇMAS me kodin zyrtar (heyoka); te pavlefshmet hidhen
  2. 3D-matching vetem mbi trajektoret e vlefshme (Hungarian i alternuar)
  3. kontroll zyrtar i vektorit te plote

  python src/final_select.py --cache data/traj_cache.pkl --out submissions/trajectory.json
"""
import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import trajectory_wsb as tw  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
N = 400


def check(item):
    key, ch = item
    import exact
    c = ch.copy(); c[0], c[1] = key[1], key[2]
    # d e perkohshme: ajo me kapacitetin me te madh (vetem per vlefshmerine)
    _, _, ltl = bcp.load_problem(DATA) if not hasattr(check, "ltl") else (None, None, check.ltl)
    check.ltl = ltl
    c[2] = int(np.argmax(ltl[key[2]]))
    m = exact.official_check(c)
    return key, m > 0 or m < 0  # 0 => i pavlefshem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(DATA, "traj_cache.pkl"))
    ap.add_argument("--valid-cache", default=os.path.join(DATA, "traj_valid.json"))
    ap.add_argument("--out", default=os.path.join(DATA, "..", "submissions", "trajectory.json"))
    ap.add_argument("--problem", default="trajectory-matching")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    earth, moon, ltl = bcp.load_problem(DATA)
    cache = pickle.load(open(args.cache, "rb"))
    valid = {}
    if os.path.exists(args.valid_cache):
        valid = {tuple(json.loads(k)): v for k, v in json.load(open(args.valid_cache)).items()}
        valid = {(k[0], int(k[1]), int(k[2])): v for k, v in valid.items()}
    todo = [(k, v[0]) for k, v in cache.items() if v[0] is not None and k not in valid]
    print(f"Trajektore te ndertuara: {sum(v[0] is not None for v in cache.values())}, per kontroll: {len(todo)}")
    with Pool(args.workers) as pool:
        for n, (k, ok) in enumerate(pool.imap_unordered(check, todo), 1):
            valid[k] = bool(ok)
            if n % 20 == 0:
                json.dump({json.dumps([kk[0], int(kk[1]), int(kk[2])]): vv for kk, vv in valid.items()}, open(args.valid_cache, "w"))
                print(f"  {n}/{len(todo)}", flush=True)
    json.dump({json.dumps([kk[0], int(kk[1]), int(kk[2])]): vv for kk, vv in valid.items()}, open(args.valid_cache, "w"))
    print(f"Te pavlefshme sipas kodit zyrtar: {sum(not v for v in valid.values())}")

    Md = np.full((N, N), -1.0); Td = np.full((N, N), 200.0)
    Mw = np.full((N, N), -1.0); Tw = np.full((N, N), 200.0)
    for (kind, e, l), (ch, dv) in cache.items():
        if ch is None or not valid.get((kind, e, l), False):
            continue
        dT = (ch[19] + ch[20]) / bcp.DAY
        if kind == "w":
            Mw[e, l], Tw[e, l] = tw.mass(dv), dT
        else:
            Md[e, l], Td[e, l] = tw.mass(dv), dT
    model = tw.Model(Md, Td, Mw, Tw, ltl)
    rng = np.random.default_rng(1)
    best = max((model.solve(rng) for _ in range(20)), key=lambda s: s[2])
    l_of, d_of, val = best
    print(f"Vlera (masat e verteta): {val:.2f}")
    x = np.zeros((N, 21)); x[:, 0] = -1
    k = 0
    for e in range(N):
        l, d = l_of[e], d_of[e]
        c = ltl[l, d]
        od = min(Md[e, l], (200 - Td[e, l]) * c) if Md[e, l] > 0 else -1
        ow = min(Mw[e, l], (200 - Tw[e, l]) * c) if Mw[e, l] > 0 else -1
        if max(od, ow) <= 1.0:
            continue
        kind = "w" if ow > od else "d"
        ch = cache[(kind, e, l)][0].copy()
        ch[0], ch[1], ch[2] = e, l, d
        x[k] = ch; k += 1
    print(f"Transfere: {k}")
    json.dump([{"decisionVector": [float(v) for v in x.ravel()], "problem": args.problem,
                "challenge": tw.CHALLENGE}], open(args.out, "w"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "official"))
    import udp_ltl
    f = udp_ltl.ltl().fitness(x.ravel())[0]
    print(f"KODI ZYRTAR: {-f:.2f}  -> ne leaderboard {f:.2f}")
    print("U shkrua:", args.out)


if __name__ == "__main__":
    main()
