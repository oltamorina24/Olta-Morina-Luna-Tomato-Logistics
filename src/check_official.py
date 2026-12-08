"""
Kontroll me kodin ZYRTAR te vleresimit (UDP) te ESA-s.

1. Ne faqen e problemit ne https://optimise.esa.int (pasi te kyçesh) shkarko skedarin
   Python te problemit (UDP) dhe ruaje ne kete dosje si:  official/udp_ltl.py
   (dhe skedaret e te dhenave qe ai kerkon, ne te njejten dosje).
2. Ekzekuto:
     python src/check_official.py submissions/matching-i.json
     python src/check_official.py submissions/trajectory.json

Skripti kerkon ne udp_ltl.py nje klase me metoden fitness(x) dhe e therret.
Fitness negative = e mire (PyGMO minimizon). 0 = zgjidhje e pavlefshme.
"""
import importlib.util
import inspect
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
UDP_PATH = os.path.join(HERE, "..", "official", "udp_ltl.py")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    sub = json.load(open(sys.argv[1]))[0]
    x = sub["decisionVector"]
    path = sys.argv[2] if len(sys.argv) > 2 else UDP_PATH
    if not os.path.exists(path):
        print(f"Nuk u gjet {path}. Shkarko UDP zyrtar nga platforma (shih udhezimet).")
        return
    os.chdir(os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location("udp_ltl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    classes = [c for _, c in inspect.getmembers(mod, inspect.isclass)
               if hasattr(c, "fitness") and c.__module__ == mod.__name__]
    print("Klasat UDP te gjetura:", [c.__name__ for c in classes])
    for cls in classes:
        try:
            udp = cls()
        except TypeError as ex:
            print(f"  {cls.__name__}() kerkon argumente ({ex}); hape skedarin dhe krijoje manualisht.")
            continue
        try:
            f = udp.fitness(x)
            print(f"  {cls.__name__}.fitness = {f}")
        except Exception as ex:  # noqa: BLE001
            print(f"  {cls.__name__}: gabim {ex}")


if __name__ == "__main__":
    main()
