"""
Simulated Annealing (SA) per Matching I / II, me levizje "ejection chain":
  1. zgjidh rastesisht nje transfer t qe s'eshte ne zgjidhje
  2. shto t dhe hiq transferet qe bien ndesh me te (max 3)
  3. riparim greedy: per elementet (e, l, d) qe u liruan, shto transferin me te mire
     qe perdor vetem elemente te lira
  4. prano ndryshimin sipas kriterit te Metropolis (temperatura ulet gradualisht)
Shkruar me numba (shume i shpejte). Zakonisht e kalon CP-SAT ne te njejten kohe.

  python src/sa_matching.py data/matching-i.txt submissions/matching-i.json --problem matching-i --minutes 10
  python src/sa_matching.py data/matching-ii.txt submissions/matching-ii.json --problem matching-ii --minutes 20 --warm submissions/matching-ii.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(__file__))
from matching import load_instance, evaluate, greedy, CHALLENGE  # noqa: E402


def csr(ids, n):
    order = np.argsort(ids, kind="stable")
    counts = np.bincount(ids, minlength=n)
    ptr = np.zeros(n + 1, np.int64)
    ptr[1:] = np.cumsum(counts)
    return ptr, order.astype(np.int64)


@njit(cache=True)
def _free(t, E, L, D, oe, ol, od):
    return oe[E[t]] == -1 and ol[L[t]] == -1 and od[D[t]] == -1


@njit(cache=True)
def _add(t, E, L, D, oe, ol, od, sel):
    oe[E[t]] = t; ol[L[t]] = t; od[D[t]] = t; sel[t] = True


@njit(cache=True)
def _rem(t, E, L, D, oe, ol, od, sel):
    oe[E[t]] = -1; ol[L[t]] = -1; od[D[t]] = -1; sel[t] = False


@njit(cache=True)
def _best_free(ptr, idx, el, E, L, D, W, oe, ol, od):
    best, bw = -1, 0.0
    for k in range(ptr[el], ptr[el + 1]):
        t = idx[k]
        if W[t] > bw and _free(t, E, L, D, oe, ol, od):
            best, bw = t, W[t]
    return best


@njit(cache=True)
def anneal(E, L, D, W, pE, iE, pL, iL, pD, iD, sel0, n_iter, T0, T1, seed, pf=0.0):
    np.random.seed(seed)
    n = W.shape[0]
    nE, nL, nD = pE.shape[0] - 1, pL.shape[0] - 1, pD.shape[0] - 1
    oe = -np.ones(nE, np.int64); ol = -np.ones(nL, np.int64); od = -np.ones(nD, np.int64)
    sel = np.zeros(n, np.bool_)
    cur = 0.0
    for t in range(n):
        if sel0[t]:
            _add(t, E, L, D, oe, ol, od, sel)
            cur += W[t]
    best = cur
    best_sel = sel.copy()
    removed = np.empty(3, np.int64)
    added = np.empty(16, np.int64)
    for it in range(n_iter):
        T = T0 * (T1 / T0) ** (it / n_iter)
        t = np.random.randint(n)
        if pf > 0.0 and np.random.random() < pf:
            # levizje e shenjestruar: nje skaj qe prek nje element te lire
            z = np.random.randint(3)
            for _try in range(60):
                if z == 0:
                    el = np.random.randint(nE)
                    if oe[el] == -1 and pE[el + 1] > pE[el]:
                        t = iE[pE[el] + np.random.randint(pE[el + 1] - pE[el])]
                        break
                elif z == 1:
                    el = np.random.randint(nL)
                    if ol[el] == -1 and pL[el + 1] > pL[el]:
                        t = iL[pL[el] + np.random.randint(pL[el + 1] - pL[el])]
                        break
                else:
                    el = np.random.randint(nD)
                    if od[el] == -1 and pD[el + 1] > pD[el]:
                        t = iD[pD[el] + np.random.randint(pD[el + 1] - pD[el])]
                        break
        if sel[t] or W[t] <= 0:
            continue
        # hiq konfliktet
        nr = 0
        delta = W[t]
        for c in (oe[E[t]], ol[L[t]], od[D[t]]):
            if c != -1 and sel[c]:
                _rem(c, E, L, D, oe, ol, od, sel)
                removed[nr] = c; nr += 1
                delta -= W[c]
        _add(t, E, L, D, oe, ol, od, sel)
        # riparim greedy per elementet e liruara
        na = 0
        for r in range(nr):
            c = removed[r]
            for dim in range(3):
                if dim == 0:
                    el = E[c]
                    if oe[el] != -1:
                        continue
                    b = _best_free(pE, iE, el, E, L, D, W, oe, ol, od)
                elif dim == 1:
                    el = L[c]
                    if ol[el] != -1:
                        continue
                    b = _best_free(pL, iL, el, E, L, D, W, oe, ol, od)
                else:
                    el = D[c]
                    if od[el] != -1:
                        continue
                    b = _best_free(pD, iD, el, E, L, D, W, oe, ol, od)
                if b != -1:
                    _add(b, E, L, D, oe, ol, od, sel)
                    added[na] = b; na += 1
                    delta += W[b]
        if delta >= 0 or np.random.random() < math.exp(delta / T):
            cur += delta
            if cur > best + 1e-9:
                best = cur
                best_sel[:] = sel
        else:
            for a in range(na):
                _rem(added[a], E, L, D, oe, ol, od, sel)
            _rem(t, E, L, D, oe, ol, od, sel)
            for r in range(nr):
                _add(removed[r], E, L, D, oe, ol, od, sel)
    return best_sel, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("out")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--warm", help="nis nga nje zgjidhje JSON")
    ap.add_argument("--T0", type=float, default=1.0)
    ap.add_argument("--T1", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pf", type=float, default=0.0, help="probabiliteti i levizjeve te shenjestruara (element i lire)")
    args = ap.parse_args()
    e, l, d, w = load_instance(args.instance)
    _, E = np.unique(e, return_inverse=True)
    _, L = np.unique(l, return_inverse=True)
    _, D = np.unique(d, return_inverse=True)
    pE, iE = csr(E, E.max() + 1); pL, iL = csr(L, L.max() + 1); pD, iD = csr(D, D.max() + 1)
    x0 = greedy(e, l, d, w)
    if args.warm and os.path.exists(args.warm):
        xw = np.array(json.load(open(args.warm))[0]["decisionVector"], dtype=int)
        if evaluate(xw, e, l, d, w)[0] > evaluate(x0, e, l, d, w)[0]:
            x0 = xw
    best_x = x0.copy()
    best_v = evaluate(x0, e, l, d, w)[0]
    print(f"Fillimi: {best_v:.3f}")
    # kalibrimi i shpejtesise
    t = time.time()
    anneal(E, L, D, w, pE, iE, pL, iL, pD, iD, x0.astype(np.bool_), 1000, args.T0, args.T1, 0, args.pf)
    t = time.time()
    anneal(E, L, D, w, pE, iE, pL, iL, pD, iD, x0.astype(np.bool_), 2_000_000, args.T0, args.T1, 0, args.pf)
    rate = 2_000_000 / (time.time() - t)
    n_iter = int(rate * args.minutes * 60)
    print(f"~{rate/1e6:.1f} milion levizje/s -> {n_iter/1e6:.0f} milion levizje")
    sel, val = anneal(E, L, D, w, pE, iE, pL, iL, pD, iD, x0.astype(np.bool_), n_iter, args.T0, args.T1, args.seed, args.pf)
    x = sel.astype(int)
    v, msg = evaluate(x, e, l, d, w)
    print(f"SA: {v:.3f} ({msg})")
    if v > best_v:
        best_x, best_v = x, v
    print(f"REZULTATI: {best_v:.3f}  -> ne leaderboard {-best_v:.3f}")
    json.dump([{"decisionVector": [int(z) for z in best_x], "problem": args.problem,
                "challenge": CHALLENGE}], open(args.out, "w"))
    print("U shkrua:", args.out)


if __name__ == "__main__":
    main()
