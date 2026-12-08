"""
Relaksim Lagrangian per Matching I / II (problem caktimi me tre indekse).

Kufizimi "çdo D perdoret me se shumti 1 here" hiqet dhe futet ne objektiv me shumezues
lambda_d >= 0:
    L(lambda) = max_{matching E-L}  sum (w_t - lambda_{d_t}) x_t  +  sum_d lambda_d
Per lambda te dhene, kjo eshte nje MATCHING BIPARTIT me peshe maksimale (E kunder L),
qe zgjidhet saktesisht dhe shpejt (scipy min_weight_full_bipartite_matching).
  - L(lambda) eshte KUFI I SIPERM per optimumin
  - lambda perditesohet me metoden e subgradientit (hapi Polyak)
  - nga çdo zgjidhje e relaksuar nderto nje zgjidhje te vlefshme (riparim greedy i
    konflikteve ne D) -> kandidate te reja, ne nje zone tjeter te hapesires se zgjidhjeve
Ne fund zgjidhja me e mire lemohet me SA / LNS.

  python src/lagrange_matching.py data/matching-i.txt /tmp/lag1.json --problem matching-i --iters 600
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

sys.path.insert(0, os.path.dirname(__file__))
from matching import load_instance, evaluate, CHALLENGE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("out")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--relax", choices=["e", "l", "d"], default="d", help="cila dimension relaksohet")
    ap.add_argument("--warm", help="zgjidhje per kufirin e poshtem fillestar")
    args = ap.parse_args()
    e, l, d, w = load_instance(args.instance)
    _, E = np.unique(e, return_inverse=True)
    _, L = np.unique(l, return_inverse=True)
    _, D = np.unique(d, return_inverse=True)
    dims = {"e": E, "l": L, "d": D}
    R = dims[args.relax]
    A, B = [dims[k] for k in "eld" if k != args.relax]
    n = max(A.max(), B.max()) + 1
    nR = R.max() + 1
    order_w = np.argsort(-w)

    def repair(sel):
        """Nga transferet e zgjedhura (me konflikte ne R) nderto zgjidhje te vlefshme + greedy."""
        x = np.zeros(len(w), int)
        uA = np.zeros(A.max() + 1, bool); uB = np.zeros(B.max() + 1, bool); uR = np.zeros(nR, bool)
        for t in sel[np.argsort(-w[sel])]:
            if not uR[R[t]]:
                x[t] = 1; uA[A[t]] = uB[B[t]] = uR[R[t]] = True
        for t in order_w:
            if w[t] <= 0:
                break
            if not (uA[A[t]] or uB[B[t]] or uR[R[t]]):
                x[t] = 1; uA[A[t]] = uB[B[t]] = uR[R[t]] = True
        return x

    best_x, LB = None, 0.0
    if args.warm and os.path.exists(args.warm):
        best_x = np.array(json.load(open(args.warm))[0]["decisionVector"], int)
        LB = evaluate(best_x, e, l, d, w)[0]
    lam = np.zeros(nR)
    UB_best = np.inf
    theta = 1.0
    no_imp = 0
    t0 = time.time()
    pool = []
    key = A * n + B
    for it in range(args.iters):
        rw = w - lam[R]
        order = np.lexsort((-rw, key))
        first = np.ones(len(order), bool)
        first[1:] = key[order][1:] != key[order][:-1]
        idx = order[first]
        idx = idx[rw[idx] > 0]
        rows = np.concatenate([A[idx], np.arange(n)])
        cols = np.concatenate([B[idx], n + np.arange(n)])
        cost = np.concatenate([-rw[idx], np.full(n, 1e-12)])
        M = csr_matrix((cost, (rows, cols)), shape=(n, 2 * n))
        r, c = min_weight_full_bipartite_matching(M)
        real = c < n
        # transferi per çdo çift te zgjedhur
        lookup = {int(k): int(t) for k, t in zip(key[idx], idx)}
        sel = np.array([lookup[int(rr) * n + int(cc)] for rr, cc in zip(r[real], c[real])], dtype=np.int64)
        UB = rw[sel].sum() + lam.sum()
        if UB < UB_best - 1e-9:
            UB_best = UB; no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 20:
                theta *= 0.7; no_imp = 0
        x = repair(sel)
        val = w[x == 1].sum()
        if val > LB:
            LB, best_x = val, x
        pool.append((val, x))
        cnt = np.bincount(R[sel], minlength=nR)
        g = 1 - cnt  # subgradient
        g = np.where((lam <= 0) & (g > 0), 0, g)
        gn = (g * g).sum()
        if gn == 0:
            print("Optimum i provuar!")
            break
        step = theta * (UB - LB) / gn
        lam = np.maximum(0.0, lam - step * g)
        if it % 10 == 0:
            print(f"iter {it}: UB={UB:.3f} (me i miri {UB_best:.3f})  LB={LB:.3f}  zgjidhja e iteracionit={val:.3f}  "
                  f"theta={theta:.3g}  ({time.time()-t0:.0f}s)", flush=True)
            json.dump([{"decisionVector": [int(z) for z in best_x], "problem": args.problem, "challenge": CHALLENGE}],
                      open(args.out + ".tmp", "w"))
            os.replace(args.out + ".tmp", args.out)
    print(f"KUFIRI I SIPERM (Lagrange): {UB_best:.3f}   ZGJIDHJA ME E MIRE: {LB:.3f}")
    json.dump([{"decisionVector": [int(z) for z in best_x], "problem": args.problem, "challenge": CHALLENGE}],
              open(args.out, "w"))
    # ruaj 10 zgjidhjet me te mira te iteracioneve (per lemim me SA/LNS)
    pool.sort(key=lambda z: -z[0])
    np.save(args.out + ".pool.npy", np.array([p[1] for p in pool[:10]], dtype=np.int8))


if __name__ == "__main__":
    main()
