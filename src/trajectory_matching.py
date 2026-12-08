"""
Hapi 2 i Trajectory Matching: zgjedh treshet (E, L, D) dhe nderton transferet.

  python src/trajectory_matching.py --problem <id-e-problemit> --workers 4

1. Vleresim i shpejte i DV(e,l) = DV0(e) + DV2_analitik(v_inf(e), L) + rezerve,
   duke perdorur data/legs.json (nga legs.py).
2. Pesha e treshes:  w(e,l,d) = min( m(DV(e,l)),  (200 - dT_e) * c_ld ).
3. 3D-matching me "alternating assignment": fiksojme dy dimensione si çifte dhe
   zgjidhim problemin e caktimit (Hungarian / linear_sum_assignment) per te tretin;
   perserisim derisa s'ka permiresim, me disa rinisje te rastesishme.
4. Per treshet e zgjedhura ndertohen trajektoret e verteta (design.target_pair),
   pastaj ri-caktohen destinacionet D me masat e verteta.
5. Vleresim i plote (propagim perpara) dhe shkrim i submission JSON.
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import design  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
CHALLENGE = "spoc-4-luna-tomato-logistics"
N_SLOTS = 400


def mass_from_dv(dv_nd):
    return bcp.M_WET * np.exp(-dv_nd * bcp.V_UNIT / (bcp.ISP * bcp.G0)) - bcp.M_DRY


def lsa_max(W):
    r, c = linear_sum_assignment(-W)
    return r, c


def alternating_3dm(M, dT, C, rng, iters=30):
    """
    M[e,l] masa e transferit, dT[e] kohezgjatja (dite), C[l,d] kapaciteti (kg/dite).
    Kthen perm: l_of_e[e], d_of_e[e] dhe vleren totale.
    """
    nE, nL = M.shape
    nD = C.shape[1]
    capfac = (bcp.HORIZON_DAYS - dT)[:, None]  # (nE,1)
    # fillim: e -> l me LSA mbi M, pastaj l -> d
    noise = rng.random(M.shape) * 1e-3 * M.max()
    _, l_of_e = lsa_max(M + noise)
    d_of_e = np.zeros(nE, dtype=int)

    def total(l_of_e, d_of_e):
        m = M[np.arange(nE), l_of_e]
        cap = capfac[:, 0] * C[l_of_e, d_of_e]
        return np.minimum(m, cap).clip(min=0).sum()

    # caktimi i D per çiftet (e,l)
    def assign_d(l_of_e):
        m = M[np.arange(nE), l_of_e][:, None]
        W = np.minimum(m, capfac * C[l_of_e, :]).clip(min=0)
        _, d = lsa_max(W)
        return d

    def assign_l(d_of_e):  # çiftet (e,d) fikse, cakto l
        W = np.minimum(M, capfac * C[:, d_of_e].T).clip(min=0)  # (nE, nL)
        _, l = lsa_max(W)
        return l

    def assign_e(l_of_e, d_of_e):  # çiftet (l,d) fikse, cakto e
        pairs_l, pairs_d = l_of_e.copy(), d_of_e.copy()
        W = np.minimum(M[:, pairs_l], capfac * C[pairs_l, pairs_d][None, :]).clip(min=0)
        r, c = lsa_max(W)  # r: e, c: indeksi i çiftit
        nl, nd = np.empty(nE, int), np.empty(nE, int)
        nl[r], nd[r] = pairs_l[c], pairs_d[c]
        return nl, nd

    d_of_e = assign_d(l_of_e)
    best = total(l_of_e, d_of_e)
    for _ in range(iters):
        l2 = assign_l(d_of_e)
        d2 = assign_d(l2)
        l3, d3 = assign_e(l2, d2)
        val = total(l3, d3)
        if val <= best + 1e-9:
            break
        best, l_of_e, d_of_e = val, l3, d3
    return l_of_e, d_of_e, best


def _build(args):
    eid, lid, orbE, orbL, leg = args
    try:
        ch, dv = design.target_pair(orbE, orbL, leg)
    except Exception:  # noqa: BLE001
        ch, dv = None, math.inf
    return eid, lid, ch, dv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="trajectory-matching",
                    help="id e problemit ne platforme (kopjoje nga faqja e submit)")
    ap.add_argument("--legs", default=os.path.join(DATA, "legs.json"))
    ap.add_argument("--out", default=os.path.join(DATA, "..", "submissions", "trajectory.json"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--margin", type=float, default=10.0, help="rezerve DV ne m/s per vleresimin")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    earth, moon, ltl = bcp.load_problem(DATA)
    legs = {int(k): v for k, v in json.load(open(args.legs)).items()}
    eids = sorted(e for e in legs if legs[e].get("ok"))
    lids = sorted(moon)
    print(f"Orbita E te perdorshme: {len(eids)}/{len(earth)}")

    # --- 1. matrica e vleresimit ---
    margin = args.margin / bcp.V_UNIT
    DV = np.zeros((len(eids), len(lids)))
    dT = np.zeros(len(eids))
    for a, e in enumerate(eids):
        leg = legs[e]
        dT[a] = leg["tp"] / bcp.DAY
        for b, l in enumerate(lids):
            DV[a, b] = leg["k"] + design.estimate_dv2(leg["vinf"], moon[l]) + margin
    M = mass_from_dv(DV)
    # Kombinimet ku inklinimi i L nuk arrihet me DV1 te vogel (p.sh. E polare -> L ekuatoriale)
    # i ndalojme: kerkojne ndryshim te madh te planit.
    for a, e in enumerate(eids):
        if "dec" not in legs[e]:
            legs[e]["dec"] = design.asymptote_dec(earth[e], legs[e])
        dec = legs[e]["dec"] + 0.02
        for b, l in enumerate(lids):
            il = moon[l][2]
            if il < dec or il > math.pi - dec:
                M[a, b] = -1.0
    C = ltl[np.ix_(lids, sorted(range(ltl.shape[1])))]
    banned = np.zeros_like(M, dtype=bool)

    rng = np.random.default_rng(args.seed)
    cache = {}  # (e,l) -> (chunk, dv)
    for rnd in range(10):
        Mb = np.where(banned, -1e3, M)
        best = None
        t = time.time()
        for r in range(args.restarts):
            lo, do, val = alternating_3dm(Mb, dT, C, rng)
            if best is None or val > best[2]:
                best = (lo, do, val)
        l_of, d_of, val = best
        print(f"[raundi {rnd}] vlera e vleresuar: {val:.1f} kg  ({time.time()-t:.1f}s)")

        # --- 2. ndertimi i trajektoreve per çiftet e zgjedhura ---
        sel = []
        for a in range(len(eids)):
            m = M[a, l_of[a]]
            cap = (bcp.HORIZON_DAYS - dT[a]) * C[l_of[a], d_of[a]]
            if min(m, cap) > 1.0 and not banned[a, l_of[a]]:
                sel.append(a)
        sel.sort(key=lambda a: -min(M[a, l_of[a]], (200 - dT[a]) * C[l_of[a], d_of[a]]))
        sel = sel[:N_SLOTS]
        todo = [(eids[a], lids[l_of[a]], earth[eids[a]], moon[lids[l_of[a]]], legs[eids[a]])
                for a in sel if (eids[a], lids[l_of[a]]) not in cache]
        print(f"Ndertim i {len(todo)} trajektoreve ...")
        t = time.time()
        with Pool(args.workers) as pool:
            for eid, lid, ch, dv in pool.imap_unordered(_build, todo, chunksize=4):
                cache[(eid, lid)] = (ch, dv)
        print(f"  gati ({time.time()-t:.1f}s)")
        n_fail = 0
        for a in sel:
            ch, dv = cache[(eids[a], lids[l_of[a]])]
            if ch is None:
                banned[a, l_of[a]] = True
                n_fail += 1
            else:
                M[a, l_of[a]] = mass_from_dv(dv)  # masa e vertete
        print(f"  deshtime: {n_fail}")
        if n_fail == 0:
            break

    # --- 3. ri-caktimi final i D me masat e verteta ---
    pairs = [(a, l_of[a]) for a in sel if cache[(eids[a], lids[l_of[a]])][0] is not None]
    mvec = np.array([M[a, b] for a, b in pairs])
    W = np.minimum(mvec[:, None], (200 - dT[[a for a, _ in pairs]])[:, None] * C[[b for _, b in pairs], :])
    r, c = lsa_max(W)

    x = np.zeros((N_SLOTS, 21))
    x[:, 0] = -1
    k = 0
    for ri, di in zip(r, c):
        if W[ri, di] <= 1.0:
            continue
        a, b = pairs[ri]
        ch = cache[(eids[a], lids[b])][0].copy()
        ch[0], ch[1], ch[2] = eids[a], lids[b], di
        x[k] = ch
        k += 1
    print(f"Transfere te zgjedhura: {k}")

    # --- 4. vleresim i plote (si vleresuesi zyrtar) ---
    score = bcp.evaluate_vector(x.ravel(), earth, moon, ltl, verbose=False)
    print(f"REZULTATI (vleresues lokal): {score:.2f} kg  -> ne leaderboard {-score:.2f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump([{"decisionVector": [float(v) for v in x.ravel()],
                "problem": args.problem, "challenge": CHALLENGE}], open(args.out, "w"))
    print("U shkrua:", args.out)


if __name__ == "__main__":
    main()
