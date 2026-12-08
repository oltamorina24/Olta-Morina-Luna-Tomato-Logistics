"""
Vleresuesi lokal per te tre problemet.

  python src/evaluate.py submissions/matching-i.json  --instance data/matching-i.txt
  python src/evaluate.py submissions/matching-ii.json --instance data/matching-ii.txt
  python src/evaluate.py submissions/trajectory.json  --trajectory [--verbose]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--instance", help="skedari .txt per matching-i / matching-ii")
    ap.add_argument("--trajectory", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    sub = json.load(open(args.submission))
    assert isinstance(sub, list) and len(sub) == 1, "Formati: lista me nje objekt"
    for key in ("decisionVector", "problem", "challenge"):
        assert key in sub[0], f"Mungon fusha {key}"
    x = sub[0]["decisionVector"]
    print(f"problem={sub[0]['problem']}  challenge={sub[0]['challenge']}  len(x)={len(x)}")
    if args.trajectory:
        import bcp
        assert len(x) == 400 * 21, "Vektori duhet te kete 8400 elemente"
        earth, moon, ltl = bcp.load_problem(DATA)
        score = bcp.evaluate_vector(x, earth, moon, ltl, verbose=args.verbose)
    else:
        from matching import load_instance, evaluate
        e, l, d, w = load_instance(args.instance)
        score, msg = evaluate(np.array(x), e, l, d, w)
        print(msg)
    print(f"FITNESS: {score:.3f}   (ne leaderboard: {-score:.3f})")


if __name__ == "__main__":
    main()
