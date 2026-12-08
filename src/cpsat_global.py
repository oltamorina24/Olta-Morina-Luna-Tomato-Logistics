"""
Modeli GLOBAL ILP me CP-SAT per Matching I / II, i nisur nga zgjidhja me e mire (hint).
Ndryshe nga LNS (qe optimizon nje rajon te vogel), ketu CP-SAT sheh te gjithe problemin:
  max sum w_i x_i   s.t.  AtMostOne per çdo e, l, d
Shton gjithashtu kufizimin  sum w_i x_i >= vlera_aktuale  (kerkon vetem zgjidhje me te mira)
dhe ruan çdo zgjidhje me te mire qe gjen (callback), qe te mos humbase asgje.

  python src/cpsat_global.py data/matching-i.txt submissions/matching-i.json --problem matching-i --warm submissions/matching-i.json --minutes 45 --workers 4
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


class Saver(cp_model.CpSolverSolutionCallback):
    def __init__(self, x, out, problem, start):
        super().__init__()
        self.x, self.out, self.problem, self.best, self.t = x, out, problem, start, time.time()

    def on_solution_callback(self):
        v = self.ObjectiveValue()
        if v > self.best:
            self.best = v
            sol = [int(self.Value(z)) for z in self.x]
            tmp = self.out + ".tmp"
            json.dump([{"decisionVector": sol, "problem": self.problem, "challenge": CHALLENGE}], open(tmp, "w"))
            os.replace(tmp, self.out)
            print(f"  {time.time()-self.t:.0f}s: {v/1000:.3f}  (kufiri {self.BestObjectiveBound()/1000:.3f})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("out")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--warm", required=True)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    e, l, d, w = load_instance(args.instance)
    W = np.round(w * 1000).astype(np.int64)
    xw = np.array(json.load(open(args.warm))[0]["decisionVector"], dtype=int)
    start = int(W[xw == 1].sum())
    print(f"Fillimi: {start/1000:.3f}  ({evaluate(xw, e, l, d, w)[1]})", flush=True)
    m = cp_model.CpModel()
    x = [m.NewBoolVar("") for _ in range(len(w))]
    for arr in (e, l, d):
        g = defaultdict(list)
        for i, v in enumerate(arr):
            g[v].append(x[i])
        for lst in g.values():
            if len(lst) > 1:
                m.AddAtMostOne(lst)
    obj = sum(int(W[i]) * x[i] for i in range(len(w)) if W[i] > 0)
    for i in range(len(w)):
        if W[i] <= 0:
            m.Add(x[i] == 0)
        m.AddHint(x[i], int(xw[i]))
    m.Add(obj >= start)
    m.Maximize(obj)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = args.minutes * 60
    s.parameters.num_workers = args.workers
    s.parameters.fix_variables_to_their_hinted_value = False
    st = s.Solve(m, Saver(x, args.out, args.problem, start))
    print(f"Statusi: {s.StatusName(st)}  me e mira: {max(start, s.ObjectiveValue() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else 0)/1000:.3f}"
          f"  kufiri i siperm: {s.BestObjectiveBound()/1000:.3f}")


if __name__ == "__main__":
    main()
