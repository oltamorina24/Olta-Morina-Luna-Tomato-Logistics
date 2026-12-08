"""
Kembet me energji te ulet (te ndihmuara nga Dielli) per te gjitha orbitat E, me "continuation":
orbitat E renditen sipas inklinimit; zgjidhja e nje orbite perdoret si pike nisjeje
(Nelder-Mead) per orbiten tjeter. Lista ndahet ne N pjese (nje per çdo CPU); fillimi i
çdo pjese gjendet me kerkim ne rrjete.

  python src/wsb_legs.py --workers 4        -> data/wsb_legs.json
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import wsb  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def seed_for(e_orbit):
    g = wsb.grid_search(e_orbit, n_ang=30, n_t0=20, apos=(3.3, 3.9))
    best = (math.inf, None)
    for c, p in g[:4]:
        cc, pp = wsb.refine(p, e_orbit, maxiter=250)
        if cc < best[0]:
            best = (cc, pp)
    return best


def chain(args):
    ids, earth, out_path = args
    res = {}
    prev = []
    if os.path.exists(out_path):  # vazhdo nga aty ku ka mbetur
        try:
            res = {int(k): v for k, v in json.load(open(out_path)).items()}
        except Exception:  # noqa: BLE001
            res = {}
    for e in ids:
        if e in res and res[e].get("ok"):
            v = res[e]
            prev.append(np.array([v["raan"], v["argp"], v["t0"], v["apo"]]))
    for n, e in enumerate(ids):
        if e in res:
            continue
        t = time.time()
        orb = earth[e]
        best = (math.inf, None)
        if not prev:
            best = seed_for(orb)
        else:
            for p0 in prev[-2:]:
                cc, pp = wsb.refine(np.array(p0), orb, maxiter=250)
                if cc < best[0]:
                    best = (cc, pp)
            # nese continuation deshton (kosto e larte), kerko perseri
            if best[0] > 4.5:
                cs = seed_for(orb)
                if cs[0] < best[0]:
                    best = cs
        info = wsb.leg_info(best[1], orb)
        info["cost"] = float(best[0])
        info["ok"] = bool(best[0] < 4.5 and info["dmin"] < 0.0065)
        res[e] = info
        if info["ok"]:
            prev.append(best[1])
        print(f"E{e} i={math.degrees(orb[2]):.1f}: kosto={best[0]*bcp.V_UNIT:.1f} m/s  "
              f"dite={(info['tp']-info['t0'])/bcp.DAY:.1f}  ok={info['ok']} ({time.time()-t:.0f}s)", flush=True)
        json.dump({str(k): v for k, v in res.items()}, open(out_path + ".tmp", "w"))
        os.replace(out_path + ".tmp", out_path)
    return res


def redo(args):
    """Kalimi i dyte: per kembet me energji te larte (en > 0.05): (1) provo si pike nisjeje
    kembet e mira te orbitave me inklinim te ngjashem; (2) nese s'mjafton, kerkim ne rrjete."""
    ids, earth, out_path = args[:3]
    good = args[3] if len(args) > 3 else {}
    res = {int(k): v for k, v in json.load(open(out_path)).items()} if os.path.exists(out_path) else {}
    for e in ids:
        if e in res:
            continue
        t = time.time()
        orb = earth[e]
        near = sorted(good.items(), key=lambda kv: abs(earth[kv[0]][2] - orb[2]))[:3]
        c, p = math.inf, None
        for _, g in near:
            cc, pp = wsb.refine(np.array([g["raan"], g["argp"], g["t0"], g["apo"]]), orb, maxiter=200)
            if cc < c:
                c, p = cc, pp
        # kufiri: vleresimi i transferit direkt (nese ekziston legs.json)
        dlegs = getattr(redo, "dlegs", None)
        if dlegs is None:
            try:
                dlegs = {int(k): v for k, v in json.load(open(os.path.join(DATA, "legs.json"))).items()}
            except Exception:  # noqa: BLE001
                dlegs = {}
            redo.dlegs = dlegs
        import design
        ref = (wsb.RP_REF, 0.0, 0.6)
        direct = dlegs[e]["k"] + design.estimate_dv2(dlegs[e]["vinf"], ref) if e in dlegs else math.inf
        if dlegs.get(e, {}).get("k", 9) * bcp.V_UNIT < 1500:
            pass  # orbitat shume eliptike: transferi direkt eshte me i mire, s'ia vlen kerkimi
        elif p is None or c > direct - 30 / bcp.V_UNIT:
            c2, p2 = seed_for(orb)
            if c2 < c:
                c, p = c2, p2
        info = wsb.leg_info(p, orb)
        info["cost"] = float(c)
        info["ok"] = bool(c < 4.5 and info["dmin"] < 0.0065)
        res[e] = info
        print(f"[redo] E{e}: kosto={c*bcp.V_UNIT:.1f} en={info['en']:.3f} ({time.time()-t:.0f}s)", flush=True)
        json.dump({str(k): v for k, v in res.items()}, open(out_path + ".tmp", "w"))
        os.replace(out_path + ".tmp", out_path)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=os.path.join(DATA, "wsb_legs.json"))
    ap.add_argument("--redo-bad", action="store_true", help="kerkim i plote per kembet e dobeta")
    args = ap.parse_args()
    if args.redo_bad:
        earth, moon, ltl = bcp.load_problem(DATA)
        cur = {int(k): v for k, v in json.load(open(args.out)).items()}
        bad = sorted(e for e, v in cur.items() if v["en"] > 0.05 or not v["ok"])
        print(f"Kemb te dobeta: {len(bad)}")
        parts = np.array_split(np.array(bad), args.workers)
        good = {e: v for e, v in cur.items() if v["ok"] and v["en"] <= 0.05}
        jobs = [([int(i) for i in p], earth, args.out + f".redo{k}", good) for k, p in enumerate(parts)]
        with Pool(args.workers) as pool:
            results = pool.map(redo, jobs)
        for r in results:
            for e, v in r.items():
                if v["cost"] < cur[e]["cost"]:
                    cur[e] = v
        json.dump({str(k): v for k, v in cur.items()}, open(args.out, "w"), indent=0)
        print("U ruajt:", args.out)
        return
    earth, moon, ltl = bcp.load_problem(DATA)
    ids = sorted(earth, key=lambda e: (earth[e][2], earth[e][0] * (1 - earth[e][1])))
    parts = np.array_split(np.array(ids), args.workers)
    jobs = [([int(i) for i in p], earth, args.out + f".part{k}") for k, p in enumerate(parts)]
    with Pool(args.workers) as pool:
        results = pool.map(chain, jobs)
    allres = {}
    for r in results:
        allres.update(r)
    json.dump({str(k): v for k, v in allres.items()}, open(args.out, "w"), indent=0)
    print("U ruajt:", args.out, " ok:", sum(v["ok"] for v in allres.values()))


if __name__ == "__main__":
    main()
