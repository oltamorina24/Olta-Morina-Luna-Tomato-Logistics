"""
Large Neighborhood Search (LNS) me CP-SAT per Matching I / II.
Perdoret pas SA, kur SA nuk permireson me.

Ne çdo iteracion:
  1. zgjidhet nje "lagje": ~K transfere te zgjedhura qe jane afer njeri-tjetrit
     (ndajne elemente e/l/d me transfere te perbashketa)
  2. keto hiqen nga zgjidhja; te gjitha tjerat mbeten fikse
  3. CP-SAT zgjidh SAKTESISHT nenproblemin: cilet transfere (qe s'bien ndesh me pjesen fikse)
     te shtohen per te maksimizuar peshen
  4. nese pesha rritet, pranohet (zgjidhja s'mund te perkeqesohet kurre)

  python src/lns_matching.py data/matching-i.txt submissions/matching-i.json --problem matching-i --warm submissions/matching-i.json --minutes 30
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from ortools.sat.python import cp_model

sys.path.insert(0, os.path.dirname(__file__))
from matching import load_instance, evaluate, greedy, CHALLENGE  # noqa: E402
from sa_matching import csr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("out")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--warm")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--k", type=int, default=400, help="sa transfere te zgjedhura hiqen ne çdo iteracion")
    ap.add_argument("--sub-time", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["bfs", "dim", "mix"], default="bfs",
                    help="bfs: rajon i lidhur; dim: nenbashkesi e rastesishme e E, L ose D; mix: te dyja")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    e, l, d, w = load_instance(args.instance)
    _, E = np.unique(e, return_inverse=True)
    _, L = np.unique(l, return_inverse=True)
    _, D = np.unique(d, return_inverse=True)
    nE, nL, nD = E.max() + 1, L.max() + 1, D.max() + 1
    pE, iE = csr(E, nE); pL, iL = csr(L, nL); pD, iD = csr(D, nD)
    W = np.round(w * 1000).astype(np.int64)

    x = greedy(e, l, d, w)
    if args.warm and os.path.exists(args.warm):
        xw = np.array(json.load(open(args.warm))[0]["decisionVector"], dtype=int)
        if evaluate(xw, e, l, d, w)[0] >= evaluate(x, e, l, d, w)[0]:
            x = xw
    cur = W[x == 1].sum()
    print(f"Fillimi: {cur/1000:.3f}", flush=True)

    def triples_of(t):
        return np.concatenate([iE[pE[E[t]]:pE[E[t] + 1]], iL[pL[L[t]]:pL[L[t] + 1]], iD[pD[D[t]]:pD[D[t] + 1]]])

    owner = {}
    def rebuild_owner():
        oe = -np.ones(nE, np.int64); ol = -np.ones(nL, np.int64); od = -np.ones(nD, np.int64)
        s = np.flatnonzero(x)
        oe[E[s]] = s; ol[L[s]] = s; od[D[s]] = s
        return oe, ol, od

    t_end = time.time() + args.minutes * 60
    it = 0
    n_imp = 0
    while time.time() < t_end:
        it += 1
        oe, ol, od = rebuild_owner()
        sel = np.flatnonzero(x)
        mode = args.mode if args.mode != "mix" else ("bfs" if it % 2 else "dim")
        if mode == "dim":
            # lagje e strukturuar: zgjidh rastesisht nje dimension dhe nje nenbashkesi elementesh
            arr, nn = [(E, nE), (L, nL), (D, nD)][rng.integers(3)]
            frac = args.k / len(sel)
            chosen = rng.random(nn) < frac
            region = sel[chosen[arr[sel]]]
        else:
            region = None
        # lagja: BFS nga nje transfer i rastesishem
        start = rng.choice(sel)
        if region is None:
            region = {int(start)}
            frontier = [int(start)]
        else:
            region = set(int(t) for t in region)
            frontier = []
        while frontier and len(region) < args.k:
            t = frontier.pop(rng.integers(len(frontier)))
            for u in triples_of(t):
                for c in (oe[E[u]], ol[L[u]], od[D[u]]):
                    if c != -1 and c not in region:
                        region.add(int(c)); frontier.append(int(c))
                        if len(region) >= args.k:
                            break
                if len(region) >= args.k:
                    break
        region = np.array(sorted(region))
        x_new = x.copy(); x_new[region] = 0
        s = np.flatnonzero(x_new)
        usedE = np.zeros(nE, bool); usedL = np.zeros(nL, bool); usedD = np.zeros(nD, bool)
        usedE[E[s]] = True; usedL[L[s]] = True; usedD[D[s]] = True
        cand = np.flatnonzero(~usedE[E] & ~usedL[L] & ~usedD[D] & (W > 0))
        old_val = W[region].sum()
        # nenproblemi
        m = cp_model.CpModel()
        v = {int(t): m.NewBoolVar("") for t in cand}
        for arr in (E, L, D):
            groups = {}
            for t in cand:
                groups.setdefault(int(arr[t]), []).append(v[int(t)])
            for g in groups.values():
                if len(g) > 1:
                    m.AddAtMostOne(g)
        m.Maximize(sum(int(W[t]) * v[int(t)] for t in cand))
        for t in cand:
            m.AddHint(v[int(t)], int(x[t]))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = args.sub_time
        solver.parameters.num_workers = args.workers
        st = solver.Solve(m)
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            new_val = int(round(solver.ObjectiveValue()))
            if new_val > old_val:
                for t in cand:
                    x_new[t] = solver.Value(v[int(t)])
                x = x_new
                cur += new_val - old_val
                n_imp += 1
        if it % 10 == 0:
            print(f"iter {it}: {cur/1000:.3f}  (permiresime {n_imp}, kandidate {len(cand)}, "
                  f"{solver.StatusName(st)})", flush=True)
            tmp = args.out + ".tmp"
            json.dump([{"decisionVector": [int(z) for z in x], "problem": args.problem,
                        "challenge": CHALLENGE}], open(tmp, "w"))
            os.replace(tmp, args.out)  # shkrim atomik
    v_, msg = evaluate(x, e, l, d, w)
    print(f"REZULTATI: {v_:.3f} ({msg}) -> ne leaderboard {-v_:.3f}")
    json.dump([{"decisionVector": [int(z) for z in x], "problem": args.problem,
                "challenge": CHALLENGE}], open(args.out, "w"))


if __name__ == "__main__":
    main()
