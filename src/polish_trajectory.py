"""
Hapi 3 (opsional) i Trajectory Matching: lemim i zgjidhjes.
Per çdo transfer provon disa kohe per impulsin e korrigjimit DV1 (T1) dhe mban
variantin me DV me te vogel; pastaj ri-cakton destinacionet D me Hungarian.

  python src/polish_trajectory.py submissions/trajectory.json --workers 4
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import design  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
T1_OPTIONS = (0.25, 0.5)


def work(args):
    e, l, legs_e = args
    earth, moon, _ = bcp.load_problem(DATA)
    best = (np.inf, None)
    for t1 in T1_OPTIONS:
        design.T1_DAYS = t1
        try:
            ch, dv = design.target_pair(earth[e], moon[l], legs_e)
        except Exception:  # noqa: BLE001
            continue
        if ch is not None and dv < best[0]:
            best = (dv, ch)
    return e, l, best


def chunk_dv(ch):
    return sum(np.linalg.norm(ch[a:a + 3]) for a in (10, 13, 16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    out = args.out or args.submission
    sub = json.load(open(args.submission))
    x = np.array(sub[0]["decisionVector"], float).reshape(-1, 21)
    earth, moon, ltl = bcp.load_problem(DATA)
    legs = {int(k): v for k, v in json.load(open(os.path.join(DATA, "legs.json"))).items()}
    active = [k for k in range(len(x)) if x[k, 0] >= 0]
    todo = [(int(x[k, 0]), int(x[k, 1]), legs[int(x[k, 0])]) for k in active]
    with Pool(args.workers) as pool:
        res = {(e, l): (dv, ch) for e, l, (dv, ch) in pool.imap_unordered(work, todo)}
    n_imp = 0
    for k in active:
        e, l, d = int(x[k, 0]), int(x[k, 1]), int(x[k, 2])
        dv, ch = res[(e, l)]
        if ch is not None and dv < chunk_dv(x[k]) - 1e-9:
            m, _ = bcp.eval_transfer(np.r_[[e, l, d], ch[3:]], earth, moon, ltl)
            if m > 0:
                x[k, 3:] = ch[3:]
                n_imp += 1
    print(f"Transfere te permiresuara: {n_imp}/{len(active)}")
    # ri-caktimi i D
    m = np.array([bcp.delivered_mass(chunk_dv(x[k])) for k in active])
    dT = np.array([(x[k, 19] + x[k, 20]) / bcp.DAY for k in active])
    L = np.array([int(x[k, 1]) for k in active])
    W = np.minimum(m[:, None], (bcp.HORIZON_DAYS - dT)[:, None] * ltl[L, :])
    r, c = linear_sum_assignment(-W)
    for ri, di in zip(r, c):
        x[active[ri], 2] = di
    score = bcp.evaluate_vector(x.ravel(), earth, moon, ltl, verbose=False)
    print(f"REZULTATI: {score:.2f}  -> ne leaderboard {-score:.2f}")
    sub[0]["decisionVector"] = [float(v) for v in x.ravel()]
    json.dump(sub, open(out, "w"))
    print("U shkrua:", out)


if __name__ == "__main__":
    main()
