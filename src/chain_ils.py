"""
Iterated Local Search me "ejection chains" te gjata (si shtigjet augmentuese te matching-ut 2D).

Pse: LNS me CP-SAT provon optimalitetin brenda lagjeve lokale (~4000 skaje), por permiresimet e
mbetura kerkojne zinxhire te gjata qe pershkojne gjithe grafin. Ketu zinxhiri me i mire gjendet
me programim dinamik (Bellman-Ford me shtresa) ne kohe lineare:

  hiq b0 (ose shto a qe bie ndesh vetem me b0)  ->  shto c1 qe perdor nje element te liruar dhe
  bie ndesh vetem me d1  ->  hiq d1  ->  shto c2 ...  ->  shto c_k qe nuk bie ndesh me asgje.

  fitimi = w(a) - w(b0) + w(c1) - w(d1) + ... + w(c_k)

Kur nuk ka me zinxhir pozitiv: perturbim (disa futje te rastesishme) + perseri zinxhire;
pranojme zgjidhjen e re nese nuk eshte me shume se `tol` me e keqe (ILS).

  python src/chain_ils.py data/matching-ii.txt submissions/matching-ii.json --problem matching-ii \
      --warm submissions/matching-ii.json --minutes 60
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(__file__))
from matching import load_instance, evaluate, CHALLENGE  # noqa: E402

NEG = -1e18


@njit(cache=True)
def _add(t, NODES, own, sel):
    for z in range(3):
        own[z, NODES[t, z]] = t
    sel[t] = True


@njit(cache=True)
def _rem(t, NODES, own, sel):
    for z in range(3):
        own[z, NODES[t, z]] = -1
    sel[t] = False


@njit(cache=True)
def best_chain(NODES, W, ptr, idx, own, sel, ban, it, K, prune):
    n = W.shape[0]
    sl = np.nonzero(sel)[0]
    m = sl.shape[0]
    pos = -np.ones(n, np.int64)
    for j in range(m):
        pos[sl[j]] = j
    S = 4 * m
    V = np.full((K + 1, S), NEG)
    PS = -np.ones((K + 1, S), np.int64)
    PC = -np.ones((K + 1, S), np.int64)
    for j in range(m):
        b = sl[j]
        V[0, 4 * j + 3] = -W[b]
        for x in range(3):
            node = NODES[b, x]
            for k in range(ptr[x, node], ptr[x, node + 1]):
                a = idx[x, k]
                if a == b or ban[a] > it:
                    continue
                ok = True
                for z in range(3):
                    if z != x and own[z, NODES[a, z]] != -1:
                        ok = False
                if ok:
                    v = W[a] - W[b]
                    if v > V[0, 4 * j + x]:
                        V[0, 4 * j + x] = v
                        PC[0, 4 * j + x] = a
    best_g = 1e-7
    best_k = -1
    best_s = -1
    best_c = -1
    for k in range(K):
        for s in range(S):
            v = V[k, s]
            if v < prune:
                continue
            j = s // 4
            u = s % 4
            b = sl[j]
            for y in range(3):
                if y == u:
                    continue
                node = NODES[b, y]
                for q in range(ptr[y, node], ptr[y, node + 1]):
                    c = idx[y, q]
                    if c == b or sel[c] or ban[c] > it:
                        continue
                    d = -1
                    dz = -1
                    nown = 0
                    for z in range(3):
                        if z == y:
                            continue
                        o = own[z, NODES[c, z]]
                        if o == -1 or o == b:
                            continue
                        if d == -1:
                            d = o
                            dz = z
                            nown += 1
                        elif o != d:
                            nown += 1
                        else:
                            nown += 10  # d zoteron dy elemente te c
                    gv = v + W[c]
                    if nown == 0:
                        if gv > best_g:
                            best_g = gv
                            best_k = k
                            best_s = s
                            best_c = c
                    elif nown == 1:
                        s2 = 4 * pos[d] + dz
                        g2 = gv - W[d]
                        if g2 > V[k + 1, s2]:
                            V[k + 1, s2] = g2
                            PS[k + 1, s2] = s
                            PC[k + 1, s2] = c
    # rindertimi
    if best_k < 0:
        return best_g, np.zeros(0, np.int64), np.zeros(0, np.int64), -1, -1
    ins = np.empty(best_k + 2, np.int64)
    rem = np.empty(best_k + 1, np.int64)
    ins[best_k + 1] = best_c
    s = best_s
    k = best_k
    while k > 0:
        rem[k] = sl[s // 4]
        ins[k] = PC[k, s]
        s = PS[k, s]
        k -= 1
    rem[0] = sl[s // 4]
    ins[0] = PC[0, s]  # -1 nese fillon me heqje te paster
    return best_g, ins, rem, best_c, best_k


@njit(cache=True)
def apply_chain(ins, rem, NODES, W, own, sel):
    """Zbaton: hiq rem[0], shto ins[0]; per i>=1: hiq rem[i], shto ins[i]; shto ins[-1]. Kthen delta ose None."""
    K = rem.shape[0]
    done_rem = np.zeros(K, np.int64)
    done_ins = np.zeros(K + 1, np.int64)
    nr = 0
    ni = 0
    ok = True
    delta = 0.0
    for i in range(K + 1):
        if i < K:
            r = rem[i]
            if not sel[r]:
                ok = False
                break
            _rem(r, NODES, own, sel)
            done_rem[nr] = r
            nr += 1
            delta -= W[r]
        t = ins[i]
        if t == -1:
            continue
        free = not sel[t]
        for z in range(3):
            if own[z, NODES[t, z]] != -1:
                free = False
        if not free:
            ok = False
            break
        _add(t, NODES, own, sel)
        done_ins[ni] = t
        ni += 1
        delta += W[t]
    if ok and delta > 1e-9:
        return delta
    for i in range(ni - 1, -1, -1):
        _rem(done_ins[i], NODES, own, sel)
    for i in range(nr - 1, -1, -1):
        _add(done_rem[i], NODES, own, sel)
    return -1.0


@njit(cache=True)
def local_search(NODES, W, ptr, idx, own, sel, ban, it0, K, prune, max_steps):
    it = it0
    gain = 0.0
    fails = 0
    steps = 0
    while steps < max_steps:
        g, ins, rem, c, k = best_chain(NODES, W, ptr, idx, own, sel, ban, it, K, prune)
        if k < 0:
            break
        d = apply_chain(ins, rem, NODES, W, own, sel)
        it += 1
        steps += 1
        if d > 0:
            gain += d
            fails = 0
        else:
            ban[c] = it + 30
            fails += 1
            if fails > 40:
                break
    return gain, it


@njit(cache=True)
def perturb(NODES, W, ptr, idx, own, sel, n_moves, wmin):
    n = W.shape[0]
    delta = 0.0
    done = 0
    tries = 0
    while done < n_moves and tries < 1000:
        tries += 1
        t = np.random.randint(n)
        if sel[t] or W[t] < wmin:
            continue
        for z in range(3):
            o = own[z, NODES[t, z]]
            if o != -1:
                delta -= W[o]
                _rem(o, NODES, own, sel)
        _add(t, NODES, own, sel)
        delta += W[t]
        done += 1
    # mbushje greedy e elementeve te lira
    for z in range(3):
        for node in range(own.shape[1]):
            if own[z, node] != -1:
                continue
            bt = -1
            bw = 0.0
            for q in range(ptr[z, node], ptr[z, node + 1]):
                t = idx[z, q]
                if W[t] <= bw:
                    continue
                fr = True
                for y in range(3):
                    if own[y, NODES[t, y]] != -1:
                        fr = False
                if fr:
                    bt = t
                    bw = W[t]
            if bt != -1:
                _add(bt, NODES, own, sel)
                delta += bw
    return delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("out")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--warm", required=True)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--K", type=int, default=40, help="gjatesia max e zinxhirit")
    ap.add_argument("--prune", type=float, default=-25.0)
    ap.add_argument("--moves", type=int, default=3, help="futje te rastesishme ne perturbim")
    ap.add_argument("--tol", type=float, default=0.3, help="pranon zgjidhje deri ne tol me te keqe")
    ap.add_argument("--drift", type=float, default=3.0, help="kthehu te me e mira nese bie me shume")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    np.random.seed(args.seed)
    e, l, d, w = load_instance(args.instance)
    cols = [np.unique(a, return_inverse=True)[1] for a in (e, l, d)]
    NODES = np.stack(cols, axis=1).astype(np.int64)
    N = int(NODES.max()) + 1
    n = len(w)
    ptr = np.zeros((3, N + 1), np.int64)
    idx = np.zeros((3, n), np.int64)
    for z in range(3):
        order = np.argsort(NODES[:, z], kind="stable")
        ptr[z, 1:] = np.cumsum(np.bincount(NODES[:, z], minlength=N))
        idx[z] = order
    x0 = np.array(json.load(open(args.warm))[0]["decisionVector"], dtype=int)
    own = -np.ones((3, N), np.int64)
    sel = np.zeros(n, np.bool_)
    for t in np.nonzero(x0)[0]:
        _add(t, NODES, own, sel)
    ban = np.zeros(n, np.int64)
    cur = float(w[sel].sum())
    best = cur
    print(f"Fillimi: {cur:.3f}", flush=True)
    t = time.time()
    g, it = local_search(NODES, w, ptr, idx, own, sel, ban, 0, args.K, args.prune, 100000)
    cur = float(w[sel].sum())
    print(f"Kerkimi lokal me zinxhire: {cur:.3f} (+{g:.3f}) ne {time.time()-t:.1f}s", flush=True)

    def save(selv):
        x = selv.astype(int)
        v, msg = evaluate(x, e, l, d, w)
        assert msg == "OK" or v > 0, msg
        json.dump([{"decisionVector": [int(z) for z in x], "problem": args.problem, "challenge": CHALLENGE}],
                  open(args.out + ".tmp", "w"))
        os.replace(args.out + ".tmp", args.out)
        return v

    best = save(sel)
    best_own, best_sel = own.copy(), sel.copy()
    t_end = time.time() + args.minutes * 60
    rounds = 0
    last_print = time.time()
    while time.time() < t_end:
        rounds += 1
        own_b, sel_b = own.copy(), sel.copy()
        perturb(NODES, w, ptr, idx, own, sel, np.random.randint(1, args.moves + 1), 5.0)
        _, it = local_search(NODES, w, ptr, idx, own, sel, ban, it, args.K, args.prune, 100000)
        v = float(w[sel].sum())
        if v > best + 1e-6:
            best = save(sel)
            best_own, best_sel = own.copy(), sel.copy()
            print(f"  [{rounds}] I RI MAKSIMAL: {best:.3f}", flush=True)
        if v >= cur - args.tol:
            cur = v
        else:
            own, sel = own_b, sel_b
        if cur < best - args.drift:
            own, sel, cur = best_own.copy(), best_sel.copy(), best
        if time.time() - last_print > 60:
            print(f"  [{rounds}] aktual {cur:.3f}  me i miri {best:.3f}", flush=True)
            last_print = time.time()
    print(f"REZULTATI: {best:.3f}")


if __name__ == "__main__":
    main()
