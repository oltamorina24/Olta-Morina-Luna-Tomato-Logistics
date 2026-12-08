"""
Trajectory Matching, versioni 2: kombinon transferet DIREKTE (~4.5 dite) dhe ato
me ndihmen e DIELLIT (~90-135 dite, DV me i vogel).

Per çdo tresh (e,l,d) pesha = max( min(m_direkt, (200-dT_d) c_ld), min(m_diell, (200-dT_w) c_ld) ).
3D-matching me caktim te alternuar (Hungarian), pastaj ndertimi i trajektoreve:
  - direkt: design.target_pair
  - Dielli: wsb.refine_pair -> wsb.target_pair -> exact.exactify (heyoka, si kodi zyrtar)
Ne fund: kontroll me kodin zyrtar.

  python src/trajectory_wsb.py --problem trajectory-matching --workers 4
Kerkon: data/legs.json (legs.py) dhe data/wsb_legs.json (wsb_legs.py).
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
import wsb  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
CHALLENGE = "spoc-4-luna-tomato-logistics"
N = 400


def mass(dv):
    return bcp.M_WET * np.exp(-dv * bcp.V_UNIT / (bcp.ISP * bcp.G0)) - bcp.M_DRY


def lsa_max(W):
    return linear_sum_assignment(-W)


class Model:
    """Dy opsione per çdo çift (e,l): direkt (Md, Td) dhe Dielli (Mw, Tw)."""

    def __init__(self, Md, Td, Mw, Tw, C):
        self.Md, self.Td, self.Mw, self.Tw, self.C = Md, Td, Mw, Tw, C

    def w(self, ei, li, C_cols):
        # ei, li: vektore (n,), C_cols: (n, k) kapacitetet -> pesha (n, k)
        md = self.Md[ei, li][:, None]; td = self.Td[ei, li][:, None]
        mw = self.Mw[ei, li][:, None]; tw = self.Tw[ei, li][:, None]
        return np.maximum(np.minimum(md, (200 - td) * C_cols), np.minimum(mw, (200 - tw) * C_cols)).clip(min=0)

    def solve(self, rng, iters=40):
        n = self.Md.shape[0]
        ar = np.arange(n)
        best_m = np.maximum(self.Md, self.Mw)
        _, l_of = lsa_max(best_m + rng.random(best_m.shape) * 1e-3 * best_m.max())
        W = self.w(ar, l_of, self.C[l_of, :])
        _, d_of = lsa_max(W)
        val = W[ar, d_of].sum()
        for _ in range(iters):
            # cakto l per çiftet (e,d)
            Wl = np.zeros((n, n))
            for li in range(n):
                Wl[:, li] = self.w(ar, np.full(n, li), self.C[li, d_of][:, None])[:, 0]
            _, l2 = lsa_max(Wl)
            W2 = self.w(ar, l2, self.C[l2, :])
            _, d2 = lsa_max(W2)
            # cakto e per çiftet (l,d)
            We = np.zeros((n, n))
            for k in range(n):
                We[:, k] = self.w(ar, np.full(n, l2[k]), np.full((n, 1), self.C[l2[k], d2[k]]))[:, 0]
            r, c = lsa_max(We)
            l3 = np.empty(n, int); d3 = np.empty(n, int)
            l3[r] = l2[c]; d3[r] = d2[c]
            v3 = self.w(ar, l3, self.C[l3, :])[ar, d3].sum()
            if v3 <= val + 1e-9:
                break
            val, l_of, d_of = v3, l3, d3
        return l_of, d_of, val


def build(args):
    kind, e, l, e_orb, l_orb, leg = args
    try:
        if kind == "d":
            ch, dv = design.target_pair(e_orb, l_orb, leg)
            return kind, e, l, ch, dv
        import exact
        lp = wsb.refine_pair(leg, e_orb, l_orb)
        ch, dv = wsb.target_pair(e_orb, l_orb, lp)
        if ch is None:
            return kind, e, l, None, math.inf
        ce = exact.exactify(ch, l_orb)
        if ce is None:
            return kind, e, l, None, math.inf
        dv = sum(np.linalg.norm(ce[a:a + 3]) for a in (10, 13, 16))
        return kind, e, l, ce, dv
    except Exception:  # noqa: BLE001
        return kind, e, l, None, math.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="trajectory-matching")
    ap.add_argument("--out", default=os.path.join(DATA, "..", "submissions", "trajectory.json"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-official", action="store_true")
    ap.add_argument("--wsb-legs", default=os.path.join(DATA, "wsb_legs.json"),
                    help="kembet me ndihmen e Diellit (p.sh. data/wsb_legs_fb.json me flyby)")
    ap.add_argument("--cache", default=os.path.join(DATA, "traj_cache.pkl"),
                    help="ruan trajektoret e ndertuara (per te vazhduar pas nderprerjes)")
    args = ap.parse_args()
    earth, moon, ltl = bcp.load_problem(DATA)
    legs = {int(k): v for k, v in json.load(open(os.path.join(DATA, "legs.json"))).items()}
    wpath = args.wsb_legs
    wlegs = {int(k): v for k, v in json.load(open(wpath)).items()} if os.path.exists(wpath) else {}

    # vleresimet
    Md = np.zeros((N, N)); Td = np.zeros((N, N)); Mw = np.full((N, N), -1.0); Tw = np.full((N, N), 200.0)
    for e in range(N):
        lg = legs[e]
        for l in range(N):
            Md[e, l] = mass(lg["k"] + design.estimate_dv2(lg["vinf"], moon[l]) + 12 / bcp.V_UNIT)
            Td[e, l] = lg["tp"] / bcp.DAY
        dec = lg.get("dec")
        if dec is None:
            lg["dec"] = dec = design.asymptote_dec(earth[e], lg)
        for l in range(N):
            il = moon[l][2]
            if il < dec + 0.02 or il > math.pi - dec - 0.02:
                Md[e, l] = -1.0
        w = wlegs.get(e)
        if w and w.get("ok"):
            for l in range(N):
                Mw[e, l] = mass(w["k"] + wsb.estimate_dv2(w["en"], moon[l]) + 25 / bcp.V_UNIT)
                Tw[e, l] = (w["tp"] - w["t0"]) / bcp.DAY + 2
    model = Model(Md, Td, Mw, Tw, ltl)
    rng = np.random.default_rng(0)
    import pickle
    cache_path = args.cache
    cache = {}
    if cache_path and os.path.exists(cache_path):
        cache = pickle.load(open(cache_path, "rb"))
        print(f"Cache: {len(cache)} trajektore te ndertuara me pare")
        for (kind, e, l), (ch, dv) in cache.items():
            if ch is None:
                (Mw if kind == "w" else Md)[e, l] = -1.0
            elif kind == "w":
                Mw[e, l] = mass(dv); Tw[e, l] = (ch[19] + ch[20]) / bcp.DAY
            else:
                Md[e, l] = mass(dv); Td[e, l] = (ch[19] + ch[20]) / bcp.DAY
    for rnd in range(args.rounds):
        best = None
        for _ in range(args.restarts):
            sol = model.solve(rng)
            if best is None or sol[2] > best[2]:
                best = sol
        l_of, d_of, val = best
        print(f"[raundi {rnd}] vlera e vleresuar {val:.1f}", flush=True)
        todo = []
        for e in range(N):
            l, d = l_of[e], d_of[e]
            c = ltl[l, d]
            opt_d = min(Md[e, l], (200 - Td[e, l]) * c)
            opt_w = min(Mw[e, l], (200 - Tw[e, l]) * c)
            kind = "w" if opt_w > opt_d else "d"
            if max(opt_d, opt_w) <= 1.0 or (kind, e, l) in cache:
                continue
            leg = wlegs[e] if kind == "w" else legs[e]
            todo.append((kind, e, l, earth[e], moon[l], leg))
        print(f"  ndertim i {len(todo)} trajektoreve", flush=True)
        t = time.time()
        with Pool(args.workers) as pool:
            for n_done, (kind, e, l, ch, dv) in enumerate(pool.imap_unordered(build, todo), 1):
                cache[(kind, e, l)] = (ch, dv)
                if cache_path and n_done % 5 == 0:
                    pickle.dump(cache, open(cache_path + ".tmp", "wb"))
                    os.replace(cache_path + ".tmp", cache_path)
                    print(f"    {n_done}/{len(todo)}", flush=True)
                if ch is None:
                    (Mw if kind == "w" else Md)[e, l] = -1.0
                else:
                    if kind == "w":
                        Mw[e, l] = mass(dv); Tw[e, l] = (ch[19] + ch[20]) / bcp.DAY
                    else:
                        Md[e, l] = mass(dv); Td[e, l] = (ch[19] + ch[20]) / bcp.DAY
        if cache_path:
            pickle.dump(cache, open(cache_path, "wb"))
        print(f"  gati ({time.time()-t:.0f}s), deshtime: {sum(1 for k in todo if cache[k[:3]][0] is None)}", flush=True)

    # perzgjedhja finale vetem nga trajektoret e ndertuara
    l_of, d_of, _ = max((model.solve(rng) for _ in range(args.restarts)), key=lambda s: s[2])
    pairs = []
    for e in range(N):
        l = l_of[e]
        opts = [(k, cache[(k, e, l)]) for k in ("d", "w") if (k, e, l) in cache and cache[(k, e, l)][0] is not None]
        if opts:
            pairs.append((e, l, opts))
    # D me Hungarian mbi opsionet e verteta
    W = np.zeros((len(pairs), N)); choice = {}
    for r, (e, l, opts) in enumerate(pairs):
        for k, (ch, dv) in opts:
            m = mass(dv); dT = (ch[19] + ch[20]) / bcp.DAY
            wk = np.minimum(m, (200 - dT) * ltl[l, :])
            better = wk > W[r]
            W[r][better] = wk[better]
            for dd in np.flatnonzero(better):
                choice[(r, dd)] = ch
    rr, cc = lsa_max(W)
    x = np.zeros((N, 21)); x[:, 0] = -1
    k = 0
    for r, dd in zip(rr, cc):
        if W[r, dd] <= 1.0:
            continue
        e, l, _ = pairs[r]
        ch = choice[(r, dd)].copy(); ch[0], ch[1], ch[2] = e, l, dd
        x[k] = ch; k += 1
    n_w = sum(1 for row in x if row[0] >= 0 and row[19] + row[20] > 20 * bcp.DAY)
    print(f"Transfere: {k} (me ndihmen e Diellit: {n_w})")
    if args.no_official:
        score = bcp.evaluate_vector(x.ravel(), earth, moon, ltl, verbose=False)
        print(f"Vleresuesi lokal (DOP853, mund te gaboje per transferet e gjata): {score:.2f}")
    json.dump([{"decisionVector": [float(v) for v in x.ravel()], "problem": args.problem,
                "challenge": CHALLENGE}], open(args.out, "w"))
    if not args.no_official:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "official"))
        import udp_ltl
        f = udp_ltl.ltl().fitness(x.ravel())[0]
        print(f"KODI ZYRTAR: {-f:.2f}  -> ne leaderboard {f:.2f}")
    print("U shkrua:", args.out)


if __name__ == "__main__":
    main()
