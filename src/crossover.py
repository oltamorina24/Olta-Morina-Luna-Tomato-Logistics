"""
Kryqezim optimal (optimal recombination) i disa zgjidhjeve te matching-ut.
Merr bashkimin e skajeve te zgjedhura nga disa zgjidhje "prind" dhe gjen me CP-SAT
kombinimin me te mire te mundshem brenda ketij bashkimi. Femija eshte gjithmone >= prindi me i mire.

  python src/crossover.py data/matching-ii.txt out.json --problem matching-ii p1.json p2.json ...
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from ortools.sat.python import cp_model

sys.path.insert(0, os.path.dirname(__file__))
from matching import load_instance, evaluate, CHALLENGE  # noqa: E402


def recombine(e, l, d, w, parents, time_limit=60, workers=1):
    U = np.nonzero(np.any(np.stack(parents), axis=0))[0]
    best_p = max(parents, key=lambda x: w[x == 1].sum())
    W = np.round(w * 1000).astype(int)
    m = cp_model.CpModel()
    X = {i: m.NewBoolVar("") for i in U}
    for arr in (e, l, d):
        g = defaultdict(list)
        for i in U:
            g[arr[i]].append(X[i])
        for v in g.values():
            if len(v) > 1:
                m.AddAtMostOne(v)
    m.Maximize(sum(int(W[i]) * X[i] for i in U))
    for i in U:
        m.AddHint(X[i], int(best_p[i]))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    r = s.Solve(m)
    x = np.zeros(len(w), int)
    if r in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for i in U:
            x[i] = s.Value(X[i])
    if w[x == 1].sum() < w[best_p == 1].sum():
        x = best_p.copy()
    return x, s.StatusName(r), len(U)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("out")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--time", type=float, default=60)
    ap.add_argument("parents", nargs="+")
    a = ap.parse_args()
    e, l, d, w = load_instance(a.instance)
    P = []
    for f in a.parents:
        x = np.array(json.load(open(f))[0]["decisionVector"], dtype=int)
        print(f, f"{w[x == 1].sum():.3f}")
        P.append(x)
    t = time.time()
    x, st, nu = recombine(e, l, d, w, P, a.time)
    v, msg = evaluate(x, e, l, d, w)
    print(f"femija: {v:.3f} ({msg}, {st}, bashkimi {nu} skaje, {time.time()-t:.0f}s)")
    json.dump([{"decisionVector": [int(z) for z in x], "problem": a.problem, "challenge": CHALLENGE}], open(a.out, "w"))
