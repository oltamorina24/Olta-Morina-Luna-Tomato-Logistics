# SPOC-4 · Luna Tomato Logistics: zgjidhje në Python

Ky projekt zgjidh tre problemet e sfidës **Luna Tomato Logistics** (ESA Optimise / SpOC 4):

| Problemi | Çka është | Algoritmi |
|---|---|---|
| **Matching I** (5.000 orbita, 25.000 transfere) | 3D-matching me peshë maksimale | Greedy → **Simulated Annealing** (ejection chain, numba); alternativë: ILP me CP-SAT |
| **Matching II** (10.000 orbita, 92.103 transfere) | i njëjti problem, më i madh | i njëjti |
| **Trajectory Matching** (400 E, 400 L, 400 D) | trajektore Tokë→Hënë në modelin BCP + 3D-matching | 3 impulse: nisje tangjenciale, korrigjim me Newton, futje analitike në orbitë; matching me Hungarian të alternuar |

---

## Rezultatet (të kontrolluara me kodin zyrtar)

| Problemi | Rezultati | Metoda |
|---|---|---|
| Matching I | 33,500.753 | Greedy → SA → LNS me CP-SAT → CP-SAT global → SA e gjatë me ngrohje → ILS me "ejection chains" |
| Matching II | 73,150.911 | Greedy → SA → LNS me CP-SAT → SA të gjata me ngrohje → kryqëzim optimal (CP-SAT) |
| Trajectory Matching | 498,099.04 kg | transfere direkte + me ndihmën e Diellit + **flyby i Hënës + Dielli**, Hungarian i alternuar |



## 1. Instalimi (një herë)

1. Instalo **Python 3.10 deri 3.12** nga https://www.python.org/downloads/ .
2. Instalo **VS Code** dhe extension-in **Python** .
3. Hape dosjen `spoc4-ltl` në VS Code.
4. Hape terminalin në VS Code (**Terminal → New Terminal**) dhe shkruaj:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

5. Në VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → zgjidh `.venv`.

Struktura e dosjes (emrat e saktë të skedarëve):

```
spoc4-ltl/
  data/          të dhënat e sfidës (+ legs.json i llogaritur)
  src/
    matching.py            Matching I dhe II
    bcp.py                 dinamika BCP + vlerësuesi lokal i trajektoreve
    design.py              ndërtimi i një transferi Tokë→Hënë
    legs.py                hapi 1 i Trajectory: nisja për secilën orbitë E
    trajectory_matching.py hapi 2 i Trajectory: zgjedhja e (E,L,D) + submission
    evaluate.py            vlerësuesi lokal për të tre problemet
    sa_matching.py         Simulated Annealing për Matching I/II (metoda kryesore, --pf për lëvizje të shenjestruara)
    lns_matching.py        LNS me CP-SAT, përmirëson zgjidhjen e SA-së
    cpsat_global.py        CP-SAT mbi gjithë modelin, nis nga zgjidhja më e mirë (jep edhe kufirin e sipërm)
    chain_ils.py           Iterated Local Search me "ejection chains" të gjata (programim dinamik)
    crossover.py           kryqëzim optimal i disa zgjidhjeve me CP-SAT
    lagrange_matching.py   relaksim Lagrangian: kufiri i sipërm për Matching II
    wsb.py / wsb_legs.py   transferet me ndihmën e Diellit
    flyby.py               këmbë me flyby të Hënës + Dielli (kërkim i plotë për një orbitë E)
    flyby_chain.py         këmbë flyby për shumë orbita E me "continuation"
    fb_pipeline.py         fut këmbët flyby në ndërtimin e trajektoreve dhe në zgjedhjen finale
    trajectory_wsb.py      Trajectory v2: kombinon transferet direkte me ato të Diellit
    broad_build.py         ndërton alternativa shtesë për matching-un final
    final_select.py        kontrollon çdo transfer me kodin zyrtar dhe bën zgjedhjen finale
    exact.py               saktëson trajektoret me të njëjtin integrator si kodi zyrtar (heyoka)
    polish_trajectory.py   lëmim i trajektoreve direkte
    check_official.py      kontroll me kodin zyrtar të ESA-s (UDP)
  official/
    udp_ltl.py             kodi zyrtar i vlerësimit të trajektoreve (nga ESA)
    _pk_shim.py            zëvendësim i vogël nëse pykep nuk instalohet
  submissions/
    matching-i.json        zgjidhja për Matching I   (instanca: random_harder_5000.txt = data/matching-i.txt)
    matching-ii.json       zgjidhja për Matching II  (instanca: random_hard_10000.txt = data/matching-ii.txt)
    trajectory.json        zgjidhja për Trajectory Matching
```

## 2. Matching I dhe II

**Metoda më e mirë: Simulated Annealing** (`src/sa_matching.py`). Në 10 minuta jep më shumë se CP-SAT në 30 minuta.
Lëvizja: shto një transfer jashtë zgjidhjes, hiq ato që bien ndesh me të (max 3), riparo me greedy elementet e liruara, prano sipas Metropolis.

```bash
python src/sa_matching.py data/matching-i.txt  submissions/matching-i.json  --problem matching-i  --minutes 30 --T0 2 --T1 0.01 --warm submissions/matching-i.json
python src/sa_matching.py data/matching-ii.txt submissions/matching-ii.json --problem matching-ii --minutes 60 --T0 2 --T1 0.01 --warm submissions/matching-ii.json
```

* Ekzekuto disa herë me `--seed` të ndryshëm (p.sh. në disa terminale njëkohësisht) dhe mbaje më të mirin.
* Me `--warm`, SA nis nga zgjidhja ekzistuese. Skedari mbishkruhet vetëm me zgjidhjen më të mirë të gjetur.

**Si u arrit rezultati final (radha e hapave):**

1. SA nga greedy, pastaj LNS me CP-SAT (`lns_matching.py`), derisa çdo lagje me deri në ~4.000 transfere është optimale.
2. SA e gjatë që "ngroh" zgjidhjen (T0 = 1) dhe e fton ngadalë (80+ minuta). Kjo e nxjerr nga optimumi lokal (M-II: +84):
   ```bash
   python src/sa_matching.py data/matching-ii.txt out.json --problem matching-ii --minutes 80 --T0 1.0 --T1 0.01 --seed 7 --warm submissions/matching-ii.json
   ```
3. ILS me "ejection chains": zinxhiri më i mirë "shto → hiq → shto → … " gjendet me programim dinamik në kohë lineare (si shtigjet augmentuese te matching-u 2D):
   ```bash
   python src/chain_ils.py data/matching-i.txt out.json --problem matching-i --warm submissions/matching-i.json --minutes 30
   ```
4. Kryqëzim optimal: CP-SAT zgjedh kombinimin më të mirë brenda bashkimit të disa zgjidhjeve:
   ```bash
   python src/crossover.py data/matching-ii.txt out.json --problem matching-ii zgjidhja1.json zgjidhja2.json
   ```

Kufijtë e sipërm (asnjë zgjidhje nuk mund t'i kalojë): Matching I, relaksimi LP: **34,120.5**. Matching II, relaksimi Lagrangian: **75,504.7** (`lagrange_matching.py`).
Metodat që u provuan pa sukses: CP-SAT global me 8 punëtorë (M-II), MIP me HiGHS (M-I; prerjet e klikave nuk e forcojnë LP-në), RINS (LP-ja e M-I është shumë thyesore).

Alternativa ILP (CP-SAT), e dobishme për raportin sepse jep edhe kufirin e sipërm:

```bash
python src/matching.py data/matching-i.txt  submissions/matching-i.json  --problem matching-i  --time-limit 900
python src/matching.py data/matching-ii.txt submissions/matching-ii.json --problem matching-ii --time-limit 1800
```

* Programi shfaq rezultatin e greedy, pastaj të CP-SAT dhe **kufirin e sipërm** (asnjë zgjidhje nuk e kalon).
* Sa më shumë kohë (`--time-limit`, në sekonda) dhe më shumë threads (`--workers 8`), aq më mirë.
* Për ta vazhduar nga zgjidhja e mëparshme: shto `--warm submissions/matching-i.json`.

## 3. Trajectory Matching

Dy lloje transferesh, të kombinuara:

* **Direkt (~4.5 ditë):** nisje tangjenciale nga perigjeu i orbitës E, korrigjim DV1 me Newton, futje analitike DV2 në orbitën L.
* **Me ndihmën e Diellit (~100–135 ditë):** anija shkon deri në ~1.3–1.7 milion km, Dielli ia ngre perigjeun dhe ajo kthehet te Hëna me shpejtësi relative shumë të ulët. Kjo kursen ~50–110 m/s, pra më shumë domate, por meqë zgjat më shumë kapaciteti (200 − ΔT)·c zvogëlohet. Këto trajektore janë shumë të ndjeshme, prandaj `exact.py` i saktëson me **të njëjtin integrator si kodi zyrtar** (heyoka, tol = 1e-16).

```bash
python src/legs.py --workers 8                 # transferet direkte, nisja për çdo E  -> data/legs.json
python src/wsb_legs.py --workers 8             # me ndihmën e Diellit, për çdo E      -> data/wsb_legs.json
python src/wsb_legs.py --workers 8 --redo-bad  # kërkim i plotë për orbitat e dobëta
python src/trajectory_wsb.py --workers 8       # matching + ndërtim (ruan data/traj_cache.pkl)
python src/final_select.py --workers 8         # kontroll zyrtar i çdo transferi + zgjedhja finale
```

**Lloji i tretë: flyby i Hënës + Dielli (~100 ditë).** DV0 është si te transferi direkt. Anija kalon pranë Hënës pas ~5 ditësh, flyby-i e hedh drejt rajonit ~1.3 milion km, dhe Dielli e kthen te Hëna me energji të ulët. Krahasuar me transferin me ndihmën e Diellit pa flyby, DV0 është ~80 m/s më i vogël.

```bash
python src/flyby.py --ids 54 --out data/flyby_legs.json --workers 4 --mode2            # kërkim i plotë (fara)
python src/flyby_chain.py --seeds data/flyby_legs.json --out data/flyby_legs.json --workers 4 --ids 214 182 11 ...
python src/fb_pipeline.py prepare --old data/traj_cache.pkl --fb-builds fbb.pkl --combined comb.pkl
python src/trajectory_wsb.py --cache comb.pkl --wsb-legs data/wsb_legs_fb.json --rounds 2 --no-official
python src/fb_pipeline.py collect --old data/traj_cache.pkl --combined comb.pkl --fb-builds fbb.pkl
python src/fb_pipeline.py final --old data/traj_cache.pkl --fb-builds fbb.pkl --out final.pkl
python src/final_select.py --cache final.pkl --workers 4
```


## 4. Testimi lokal

```bash
python src/evaluate.py submissions/matching-i.json  --instance data/matching-i.txt
python src/evaluate.py submissions/matching-ii.json --instance data/matching-ii.txt
python src/evaluate.py submissions/trajectory.json  --trajectory --verbose
```

`FITNESS` është sasia e domateve (kg ose peshë). Në leaderboard shfaqet **me minus**, sepse PyGMO minimizon.

### Kontrolli me kodin zyrtar

```bash
pip install heyoka        # pykep nuk instalohet me pip; official/_pk_shim.py e zëvendëson
python src/check_official.py submissions/trajectory.json
```

