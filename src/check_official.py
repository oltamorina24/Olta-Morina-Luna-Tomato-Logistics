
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
