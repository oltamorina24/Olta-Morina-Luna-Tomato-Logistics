"""
Hapi 1 i Trajectory Matching: per çdo orbite te Tokes E llogarit "kemben e nisjes"
(RAAN, madhesia e DV0, koha e mberritjes, v_inf te Hena). Ruhet ne data/legs.json.

  python src/legs.py --workers 4
Kohezgjatja: ~10-30 min (varet nga CPU). Rezultati ruhet, s'ka nevoje te perseritet.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import design  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def work(args):
    eid, orb = args
    t = time.time()
    try:
        leg = design.design_earth_leg(orb)
        leg["vinf"] = design.vinf_of_leg(orb, leg)
        leg = {k: float(v) for k, v in leg.items()}
        leg["ok"] = abs(leg["dmin"] - 0.006) < 1e-4
    except Exception as ex:  # noqa: BLE001
        leg = {"ok": False, "err": str(ex)}
    leg["eid"] = eid
    leg["sec"] = time.time() - t
    return leg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=os.path.join(DATA, "legs.json"))
    args = ap.parse_args()
    earth, moon, ltl = bcp.load_problem(DATA)
    done = {}
    if os.path.exists(args.out):
        done = {int(k): v for k, v in json.load(open(args.out)).items()}
    todo = [(e, earth[e]) for e in sorted(earth) if e not in done or not done[e].get("ok")]
    print(f"Per t'u llogaritur: {len(todo)} orbita")
    with Pool(args.workers) as pool:
        for n, leg in enumerate(pool.imap_unordered(work, todo), 1):
            done[leg["eid"]] = leg
            if leg.get("ok"):
                print(f"[{n}/{len(todo)}] E{leg['eid']}: DV0={leg['k']*bcp.V_UNIT:.1f} m/s "
                      f"vinf={leg['vinf']*bcp.V_UNIT:.1f} m/s  ({leg['sec']:.1f}s)", flush=True)
            else:
                print(f"[{n}/{len(todo)}] E{leg['eid']}: DESHTOI {leg.get('err', '')}", flush=True)
            if n % 10 == 0:
                json.dump({str(k): v for k, v in done.items()}, open(args.out, "w"))
    json.dump({str(k): v for k, v in done.items()}, open(args.out, "w"), indent=0)
    print("U ruajt:", args.out)


if __name__ == "__main__":
    main()
