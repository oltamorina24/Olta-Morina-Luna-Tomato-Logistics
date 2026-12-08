"""
Integrimi i kembeve me flyby ne trajektoret finale.

  prepare: krijon data/wsb_legs_fb.json (kemba flyby aty ku eshte me e lire) dhe nje cache te kombinuar
           per trajectory_wsb.py (pa ndertimet e vjetra 'w' per E-te qe kane flyby).
  collect: pas trajectory_wsb.py, ruan ndertimet e reja flyby ne --fb-builds.
  final:   cache final = cache i vjeter + ndertimet flyby (merret me i miri per çdo çift).

  python src/fb_pipeline.py prepare --old /tmp/tc_old.pkl --fb-builds /tmp/tc_fbb.pkl --combined /tmp/tc_comb.pkl
  python src/trajectory_wsb.py --cache /tmp/tc_comb.pkl --wsb-legs data/wsb_legs_fb.json --rounds 2 --no-official
  python src/fb_pipeline.py collect --old /tmp/tc_old.pkl --combined /tmp/tc_comb.pkl --fb-builds /tmp/tc_fbb.pkl
  python src/fb_pipeline.py final --old /tmp/tc_old.pkl --fb-builds /tmp/tc_fbb.pkl --out /tmp/tc_final.pkl
"""
import argparse
import json
import math
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(__file__))
import bcp  # noqa: E402
import wsb  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
FB_LEGS = os.path.join(DATA, "flyby_legs.json")
MERGED = os.path.join(DATA, "wsb_legs_fb.json")


def leg_cost(l):
    vpre = math.sqrt(max(2 * (l["en"] + bcp.MU_M / wsb.RP_REF), 0.0))
    return l["k"] + max(vpre - wsb.VP_REF, 0.0)


def fb_set():
    wl = json.load(open(os.path.join(DATA, "wsb_legs.json")))
    fl = json.load(open(FB_LEGS)) if os.path.exists(FB_LEGS) else {}
    seeds = os.path.join(DATA, "flyby_seeds.json")   # farat nga kerkimi i plote (flyby.py)
    if os.path.exists(seeds):
        for k, v in json.load(open(seeds)).items():
            fl.setdefault(k, v)
    merged = dict(wl)
    chosen = []
    for e, l in fl.items():
        if not l or l["en"] > 0.1:
            continue
        old = wl.get(e, {})
        oc = leg_cost(old) if old.get("ok") else math.inf
        if leg_cost(l) < oc - 15 / bcp.V_UNIT:
            merged[e] = dict(l, ok=True)
            chosen.append(int(e))
    return merged, set(chosen)


def load(p):
    return pickle.load(open(p, "rb")) if os.path.exists(p) else {}


def save(obj, p):
    pickle.dump(obj, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "collect", "final"])
    ap.add_argument("--old")
    ap.add_argument("--fb-builds")
    ap.add_argument("--combined")
    ap.add_argument("--out")
    a = ap.parse_args()
    merged, S = fb_set()
    if a.cmd == "prepare":
        json.dump(merged, open(MERGED, "w"))
        old, fbb = load(a.old), load(a.fb_builds)
        comb = {k: v for k, v in old.items() if not (k[0] == "w" and int(k[1]) in S)}
        comb.update({k: v for k, v in fbb.items() if int(k[1]) in S})
        save(comb, a.combined)
        print(f"E me flyby: {len(S)}; ndertime flyby te gatshme: {len(fbb)}; cache i kombinuar: {len(comb)}")
    elif a.cmd == "collect":
        comb, fbb, old = load(a.combined), load(a.fb_builds), load(a.old)
        # vetem ndertimet e reja (jo ato te vjetra qe kane mbetur ne cache-in e kombinuar)
        new = {k: v for k, v in comb.items() if k[0] == "w" and int(k[1]) in S
               and (k not in old or old[k][1] != v[1])}
        fbb.update(new)
        save(fbb, a.fb_builds)
        # ndertimet e reja jo-flyby shkojne ne cache-in e vjeter
        extra = {k: v for k, v in comb.items() if k not in old and not (k[0] == "w" and int(k[1]) in S)}
        old.update(extra)
        save(old, a.old)
        print(f"ndertime te reja jo-flyby: {len(extra)}")
        ok = sum(1 for v in fbb.values() if v[0] is not None)
        print(f"ndertime flyby: {len(fbb)} (te vlefshme {ok})")
    else:
        old, fbb = load(a.old), load(a.fb_builds)
        fin = dict(old)
        rep = 0
        for k, v in fbb.items():
            if v[0] is None:
                continue
            if k not in fin or fin[k][0] is None or v[1] < fin[k][1]:
                fin[k] = v
                rep += 1
        save(fin, a.out)
        print(f"cache final: {len(fin)}, ndertime flyby te perdorura: {rep}")
        # çelesat e zevendesuar duhet te rikontrollohen nga final_select
        json.dump([[k[0], int(k[1]), int(k[2])] for k, v in fbb.items() if v[0] is not None],
                  open(a.out + ".fbkeys.json", "w"))


if __name__ == "__main__":
    main()
