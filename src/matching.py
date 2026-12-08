"""
SPOC-4 Luna Tomato Logistics - Matching I / Matching II (Beginner)

Problemi: max-weight 3-dimensional matching.
  T = lista e transfereve (e, l, d, w)
  Zgjedh x_i in {0,1} ashtu qe çdo e, çdo l dhe çdo d perdoret me se shumti 1 here,
  dhe maksimizo sum(w_i * x_i).

Metoda:
  1. Greedy (rendit transferet sipas peshes) -> zgjidhje fillestare e shpejte.
  2. OR-Tools CP-SAT (programim me kufizime, me LNS te brendshem), i nisur nga greedy.
     Ky eshte modeli ILP: max sum w_i x_i,  AtMostOne per çdo e, l, d.
  3. (opsionale) --solver highs: i njejti ILP me HiGHS (me i dobet ketu).
  Programi shfaq edhe KUFIRIN E SIPERM (asnje zgjidhje s'mund ta kaloje).

Perdorimi:
  python src/matching.py data/matching-i.txt  submissions/matching-i.json  --problem matching-i  --time-limit 600
  python src/matching.py data/matching-ii.txt submissions/matching-ii.json --problem matching-ii --time-limit 1200
  (sa me shume kohe, aq me mire; mund ta rinisesh me --warm submissions/matching-i.json)
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, vstack

CHALLENGE = "spoc-4-luna-tomato-logistics"


def load_instance(path):
    data = np.loadtxt(path, comments="#")
    e = data[:, 0].astype(np.int64)
    l = data[:, 1].astype(np.int64)
    d = data[:, 2].astype(np.int64)
    w = data[:, 3].astype(np.float64)
    return e, l, d, w


def evaluate(x, e, l, d, w):
    """Vleresuesi lokal: kthen peshen totale, ose 0 nese zgjidhja eshte e pavlefshme."""
    x = np.asarray(x).astype(int)
    if x.shape[0] != w.shape[0] or not np.isin(x, [0, 1]).all():
        return 0.0, "gjatesi ose vlera te gabuara"
    sel = x == 1
    for name, arr in (("E", e), ("L", l), ("D", d)):
        vals, counts = np.unique(arr[sel], return_counts=True)
        if (counts > 1).any():
            return 0.0, f"{name}={vals[counts > 1][0]} perdoret me shume se 1 here"
    return float(w[sel].sum()), "OK"


def greedy(e, l, d, w):
    order = np.argsort(-w)
    ue, ul, ud = set(), set(), set()
    x = np.zeros(len(w), dtype=int)
    for i in order:
        if w[i] <= 0:
            break
        if e[i] in ue or l[i] in ul or d[i] in ud:
            continue
        x[i] = 1
        ue.add(e[i]); ul.add(l[i]); ud.add(d[i])
    return x


def incidence(ids):
    """Matrice (num_unique_ids x n) me 1 kur transferi i perdor id-ne."""
    _, inv = np.unique(ids, return_inverse=True)
    n = len(ids)
    return csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(inv.max() + 1, n))


def solve_ilp(e, l, d, w, time_limit=600, verbose=True):
    n = len(w)
    A = vstack([incidence(e), incidence(l), incidence(d)]).tocsr()
    cons = LinearConstraint(A, -np.inf, 1)
    res = milp(
        c=-w,  # milp minimizon -> negojme
        constraints=[cons],
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        options={"disp": verbose, "time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    if res.x is None:
        return None, res
    return (res.x > 0.5).astype(int), res


def solve_cpsat(e, l, d, w, x_hint, time_limit=600, workers=8, verbose=True):
    from collections import defaultdict
    from ortools.sat.python import cp_model
    W = np.round(w * 1000).astype(np.int64)  # peshat si numra te plote (3 shifra pas presjes)
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(len(w))]
    for arr in (e, l, d):
        groups = defaultdict(list)
        for i, v in enumerate(arr):
            groups[v].append(x[i])
        for lst in groups.values():
            if len(lst) > 1:
                m.AddAtMostOne(lst)
    for i in range(len(w)):
        if W[i] <= 0:
            m.Add(x[i] == 0)
    m.Maximize(sum(int(W[i]) * x[i] for i in range(len(w)) if W[i] > 0))
    for i in range(len(w)):
        m.AddHint(x[i], int(x_hint[i]))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    s.parameters.log_search_progress = verbose
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, None
    return np.array([s.Value(v) for v in x], dtype=int), s.BestObjectiveBound() / 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("out")
    ap.add_argument("--problem", required=True, help="id e problemit ne platforme, p.sh. matching-i")
    ap.add_argument("--time-limit", type=float, default=600, help="sekonda")
    ap.add_argument("--workers", type=int, default=8, help="threads per CP-SAT")
    ap.add_argument("--solver", choices=["cpsat", "highs"], default="cpsat")
    ap.add_argument("--warm", help="JSON i nje zgjidhjeje te meparshme per te vazhduar")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    e, l, d, w = load_instance(args.instance)
    print(f"Transfere: {len(w)}  |E|={len(set(e))} |L|={len(set(l))} |D|={len(set(d))}")

    t = time.time()
    xg = greedy(e, l, d, w)
    print(f"Greedy: {evaluate(xg, e, l, d, w)}  ({time.time()-t:.1f}s)")

    if args.warm:
        xw = np.array(json.load(open(args.warm))[0]["decisionVector"], dtype=int)
        if evaluate(xw, e, l, d, w)[0] > evaluate(xg, e, l, d, w)[0]:
            xg = xw
            print(f"Nisje nga zgjidhja e meparshme: {evaluate(xg, e, l, d, w)}")

    t = time.time()
    if args.solver == "highs":
        x, res = solve_ilp(e, l, d, w, args.time_limit)
        bound = -res.mip_dual_bound if getattr(res, "mip_dual_bound", None) is not None else None
    else:
        x, bound = solve_cpsat(e, l, d, w, xg, args.time_limit, args.workers, verbose=args.verbose)
    print(f"Solver perfundoi ({time.time()-t:.1f}s)")
    if x is None or evaluate(x, e, l, d, w)[0] < evaluate(xg, e, l, d, w)[0]:
        x = xg
    score, msg = evaluate(x, e, l, d, w)
    print(f"REZULTATI: {score:.3f}  ({msg})  -> ne leaderboard shfaqet si {-score:.3f}")
    if bound is not None:
        print(f"Kufiri i siperm (asnje zgjidhje s'e kalon): {bound:.3f}  (gap {100*(bound-score)/bound:.2f}%)")

    sub = [{
        "decisionVector": [int(v) for v in x],
        "problem": args.problem,
        "challenge": CHALLENGE,
    }]
    with open(args.out, "w") as f:
        json.dump(sub, f)
    print(f"U shkrua: {args.out}")


if __name__ == "__main__":
    main()
