# Luna Tomato Logistics: optimizim kombinatorik dhe i trajektoreve

Projekt për lëndën **Algoritme**, i ndërtuar mbi sfidën **Luna Tomato Logistics** të Agjencisë Hapësinore Evropiane (ESA Optimise, *Space Optimisation Competition 4*). Projekti përmban implementime në Python për të tre problemet e sfidës: **Matching I**, **Matching II** dhe **Trajectory Matching**.

---

## 1. Tema e projektit

Skenari i sfidës: domatet rriten në **Tokë** dhe duhet të transportohen drejt **Hënës**. Çdo dërgesë përdor tre burime:

* një orbitë rreth Tokës (**E**), nga e cila niset anija,
* një orbitë rreth Hënës (**L**), ku anija mbërrin,
* një destinacion (**D**), ku dorëzohen domatet.

Një dërgesë është pra një treshe **(E, L, D)**. Secila orbitë dhe secili destinacion mund të përdoret **vetëm një herë**. Qëllimi është të zgjidhen treshet në mënyrë që sasia totale e domateve të dorëzuara të jetë sa më e madhe.

Në gjuhën e algoritmeve, ky është problemi i **3D-matching-ut me peshë maksimale** (*maximum weight 3-dimensional matching*), një rast i veçantë i *weighted set packing*. Problemi është **NP-i vështirë**, prandaj për instanca me dhjetëra mijëra tresha nuk ka algoritëm të njohur që gjen optimumin në kohë polinomiale. Duhen kombinuar heuristikat, kërkimi lokal dhe programimi i plotë (ILP/CP).

### Tre problemet

| Problemi | Madhësia | Çka optimizohet |
|---|---|---|
| **Matching I** | 5.000 orbita për secilin lloj, 25.000 tresha të mundshme | shuma e peshave të treshave të zgjedhura |
| **Matching II** | 10.000 orbita për secilin lloj, 92.103 tresha të mundshme | i njëjti problem, më i madh dhe më i dendur |
| **Trajectory Matching** | 400 orbita E, 400 orbita L, 400 destinacione D | trajektoret Tokë→Hënë **dhe** zgjedhja e treshave |

Te **Matching I dhe II** peshat janë dhënë, kështu që problemi është thjesht kombinatorik.

Te **Trajectory Matching** pesha e çdo treshe duhet **llogaritur** duke projektuar vetë trajektoren e anijes në modelin dinamik **Bicircular Problem (BCP)**, ku në anije veprojnë Toka, Hëna dhe Dielli. Për çdo transfer zgjidhen kohët dhe tre impulset e motorit (ΔV0 në nisje, ΔV1 korrigjim gjatë rrugës, ΔV2 futja në orbitën e Hënës). Masa e domateve llogaritet me ekuacionin e raketës:

```
m = 5000 · exp(−ΔV / (311 · g0)) − 500        [kg]
```

dhe kufizohet nga kapaciteti i destinacionit, `(200 − ΔT) · c_LD`, ku ΔT është kohëzgjatja e udhëtimit në ditë. Pra ka një kompromis: trajektoret më të ngadalta kërkojnë më pak karburant (më shumë domate), por ulin kapacitetin.

---

## 2. Qëllimi

1. Të implementohen algoritme efikase për 3D-matching-un me peshë maksimale në instanca të mëdha.
2. Të krahasohen qasje të ndryshme: greedy, metaheuristika, kërkim lokal me lagje të mëdha dhe programim me kufizime.
3. Të projektohen trajektore Tokë→Hënë me sa më pak ΔV dhe të kombinohen me matching-un.


---

## 3. Rezultatet e arritura

Të gjitha vlerat janë kontrolluar me vlerësuesin zyrtar (`src/evaluate.py` për Matching, `src/check_official.py` me kodin zyrtar të ESA-s për Trajectory).

| Problemi | Greedy (pika e nisjes) | Rezultati final | 
|---|---|---|---|---|---|
| Matching I | 29,791.692 | **33,500.753** |
| Matching II | 63,321.970 | **73,150.911** |
| Trajectory Matching | – | **498,099.04 kg** |



---

## 4. Algoritmet e përdorura

### 4.1 Matching I dhe II

Zgjidhja ndërtohet në disa faza. Secila nis nga zgjidhja më e mirë e fazës së mëparshme.

**1. Greedy** (`matching.py`): treshet renditen sipas peshës dhe shtohen një nga një nëse nuk bien ndesh me ato të zgjedhura. Kompleksiteti: O(m log m). Jep një zgjidhje të vlefshme për pak sekonda.

**2. Simulated Annealing me "ejection chains"** (`sa_matching.py`, i përshpejtuar me *numba*). Lëvizja bazë:
* zgjidhet një treshe jashtë zgjidhjes,
* hiqen treshet që bien ndesh me të (më së shumti 3),
* elementet e liruara riparohen me greedy,
* lëvizja pranohet sipas kriterit të Metropolis-it, `exp(Δ/T)`, me temperaturë që ulet gjeometrikisht.

Kjo është metoda më efikase në raport me kohën e shpenzuar. Ekzekutimet e gjata me "ringrohje" (T0 = 1, 80+ minuta) e nxjerrin zgjidhjen nga optimumet lokale. Opsioni `--pf` i fokuson lëvizjet te treshat më premtuese.

**3. Large Neighbourhood Search (LNS) me CP-SAT** (`lns_matching.py`). Në çdo iteracion "lirohet" një lagje me deri në ~4.000 tresha, dhe ky nënproblem zgjidhet **optimalisht** me solver-in CP-SAT të Google OR-Tools, ndërsa pjesa tjetër e zgjidhjes mbetet e fiksuar.

**4. Iterated Local Search me ejection chains të gjata** (`chain_ils.py`). Kërkohet zinxhiri më i mirë "shto → hiq → shto → hiq → …". Zinxhiri optimal gjendet me **programim dinamik në kohë lineare**, në analogji me shtigjet augmentuese te matching-u klasik në grafe dypjesëshe.

**5. Kryqëzim optimal** (`crossover.py`). Merren disa zgjidhje të mira dhe të ndryshme. CP-SAT gjen kombinimin optimal të treshave brenda bashkimit të tyre. Kjo është një formë e *optimal recombination* nga algoritmet gjenetike.

**6. Kufijtë e sipërm**:
* Matching I: relaksimi linear (LP) i modelit ILP më poshtë.
* Matching II: **relaksimi Lagrangian** (`lagrange_matching.py`). Kufizimi "secili D një herë" hiqet dhe futet në funksionin objektiv me shumëzues Lagrange λ_d ≥ 0. Për λ të dhënë, problemi që mbetet është një **matching dypjesësh me peshë maksimale** (E kundër L), që zgjidhet saktësisht dhe shpejt. Shumëzuesit përditësohen me **metodën e subgradientit** (hapi i Polyak-ut).

**Modeli ILP** që përdoret nga CP-SAT dhe nga relaksimet:

```
max  Σ w_t · x_t
     Σ_{t ∋ e} x_t ≤ 1   për çdo orbitë E
     Σ_{t ∋ l} x_t ≤ 1   për çdo orbitë L
     Σ_{t ∋ d} x_t ≤ 1   për çdo destinacion D
     x_t ∈ {0, 1}
```

**Qasje që u provuan dhe nuk dhanë përmirësim** (të dobishme si krahasim):
* CP-SAT mbi gjithë modelin e Matching II (`cpsat_global.py`): modeli është shumë i madh për t'u mbyllur në kohë të arsyeshme.
* MIP me HiGHS dhe prerje klikash për Matching I: prerjet nuk e forcojnë relaksimin LP (mbetet 34,120.5).
* RINS: zgjidhja LP e Matching I është shumë thyesore, kështu që nuk fiksohen mjaft variabla.

**Vëzhgime strukturore** nga analiza e instancave: Matching I është bashkim i 5 matching-ve perfekte. Matching II duket se përmban një matching perfekt "të fshehur" (shkallët e nyjeve ≈ 1 + Poisson(8.2)), por pa avantazh në peshë.

### 4.2 Trajectory Matching

Problemi ndahet në dy nivele: (a) për çdo orbitë E ndërtohen transfere të mira drejt orbitave L, dhe (b) zgjidhet matching-u (E, L, D) që maksimizon masën totale.

**Tre lloje transferesh:**

1. **Transfer direkt (~4.5 ditë):** nisje tangjenciale nga perigjeu i orbitës E. Korrigjimi ΔV1 gjendet me **metodën e Newton-it** (*shooting method*), dhe futja ΔV2 në orbitën L llogaritet analitikisht.
2. **Transfer me ndihmën e Diellit (*Weak Stability Boundary*, ~100–135 ditë):** anija largohet deri në ~1.3–1.7 milionë km. Graviteti i Diellit ia ngre perigjeun dhe ajo kthehet te Hëna me shpejtësi relative shumë të ulët. Kursen ~50–110 m/s ΔV.
3. **Flyby i Hënës + Dielli (~100 ditë):** anija kalon pranë Hënës pas ~5 ditësh, flyby-i e hedh drejt rajonit ku vepron Dielli, dhe ajo kthehet me energji të ulët. Krahasuar me tipin 2, ΔV0 është ~80 m/s më i vogël. Këmbët e para gjenden me kërkim të plotë (`flyby.py`), ndërsa për orbitat e tjera përdoret **continuation** (`flyby_chain.py`): zgjidhja e një orbite fqinje përdoret si pikë nisjeje.

**Matching-u:** problemi (E, L, D) zgjidhet me **algoritmin Hungarian të alternuar**. Fiksohet një dimension, zgjidhet optimalisht *assignment problem* në dy dimensionet e tjera, pastaj alternohet derisa nuk ka më përmirësim. Në fund, çdo transfer i zgjedhur kontrollohet me kodin zyrtar (`final_select.py`) dhe zgjedhja përsëritet vetëm me transferet e verifikuara.

**Saktësia numerike:** trajektoret me ndihmën e Diellit janë **kaotike**, pra gabime shumë të vogla në integrim e ndryshojnë rezultatin. Prandaj `exact.py` i saktëson me të njëjtin integrator si kodi zyrtar (integratori Taylor adaptiv i **heyoka**, tolerancë 1e-16).



---

## 5. Struktura e projektit

```
data/          të dhënat e sfidës dhe rezultatet e ndërmjetme (legs, cache)
src/
  matching.py            greedy + ILP me CP-SAT / HiGHS
  sa_matching.py         Simulated Annealing me ejection chains (numba)
  lns_matching.py        Large Neighbourhood Search me CP-SAT
  cpsat_global.py        CP-SAT mbi gjithë modelin, nisur nga zgjidhja më e mirë
  chain_ils.py           Iterated Local Search me ejection chains (programim dinamik)
  crossover.py           kryqëzim optimal i disa zgjidhjeve me CP-SAT
  lagrange_matching.py   relaksimi Lagrangian (kufiri i sipërm)
  bcp.py                 dinamika BCP + vlerësuesi lokal i trajektoreve
  design.py              projektimi i një transferi direkt Tokë→Hënë
  legs.py                transferet direkte për çdo orbitë E
  wsb.py / wsb_legs.py   transferet me ndihmën e Diellit
  flyby.py               këmbë me flyby të Hënës (kërkim i plotë)
  flyby_chain.py         këmbë flyby me continuation
  fb_pipeline.py         fut këmbët flyby në ndërtimin final
  trajectory_matching.py matching-u i Trajectory (Hungarian i alternuar)
  trajectory_wsb.py      kombinon transferet direkte dhe ato me Diellin
  broad_build.py         alternativa shtesë për matching-un final
  exact.py               saktësimi me integratorin heyoka
  polish_trajectory.py   lëmimi i trajektoreve direkte
  final_select.py        verifikimi zyrtar i çdo transferi + zgjedhja finale
  evaluate.py            vlerësuesi lokal për të tre problemet
  check_official.py      kontroll me kodin zyrtar të ESA-s
official/
  udp_ltl.py             kodi zyrtar i vlerësimit (ESA)
  _pk_shim.py            zëvendësim i vogël për pykep
submissions/
  matching-i.json        zgjidhja finale për Matching I
  matching-ii.json       zgjidhja finale për Matching II
  trajectory.json        zgjidhja finale për Trajectory Matching
```

---

## 6. Instalimi dhe ekzekutimi

### Matching (Python 3.9+)

```bash
python -m venv .venv
source .venv/bin/activate          
pip install -r requirements.txt
```

### Trajectory (kërkon heyoka)

Kodi zyrtar i ESA-s përdor **heyoka**. Në Linux instalohet me `pip install heyoka`. Në macOS dhe Windows instalohet me conda-forge (Miniforge):

```bash
conda create -y -n ltl -c conda-forge python=3.12 heyoka.py numpy scipy numba
conda activate ltl
pip install ortools
```

Mos i mbaj aktive `.venv` dhe `ltl` njëkohësisht.

### Verifikimi i rezultateve

```bash
python src/evaluate.py submissions/matching-i.json  --instance data/matching-i.txt     # 33500.753
python src/evaluate.py submissions/matching-ii.json --instance data/matching-ii.txt    # 73150.911
python src/check_official.py submissions/trajectory.json                              # -498099.04
```

Kodi zyrtar e kthen vlerën **me minus**, sepse biblioteka PyGMO e minimizon funksionin objektiv. Vlerësuesi lokal i trajektoreve (`evaluate.py --trajectory`, me scipy) jep vlerë pak më të ulët për shkak të ndjeshmërisë kaotike. Vlera e saktë është ajo e kodit zyrtar.

### Rindërtimi i zgjidhjeve

**Matching** (ekzekuto disa herë me `--seed` të ndryshëm dhe mbaje më të mirën):

```bash
python src/sa_matching.py  data/matching-i.txt  out.json --problem matching-i  --minutes 30 --T0 2 --T1 0.01
python src/lns_matching.py data/matching-i.txt  out.json --problem matching-i  --warm out.json
python src/sa_matching.py  data/matching-ii.txt out.json --problem matching-ii --minutes 80 --T0 1.0 --T1 0.01 --seed 7 --warm out.json
python src/chain_ils.py    data/matching-i.txt  out.json --problem matching-i  --warm out.json --minutes 30
python src/crossover.py    data/matching-ii.txt out.json --problem matching-ii zgjidhja1.json zgjidhja2.json
python src/lagrange_matching.py data/matching-ii.txt lag.json --problem matching-ii --iters 600   # kufiri i sipërm
```

**Trajectory:**

```bash
python src/legs.py --workers 8                 # transferet direkte          -> data/legs.json
python src/wsb_legs.py --workers 8             # transferet me Diellin       -> data/wsb_legs.json
python src/trajectory_wsb.py --workers 8       # matching + ndërtim          -> data/traj_cache.pkl
python src/final_select.py --workers 8         # verifikimi zyrtar + zgjedhja finale
```

Pipeline-i me flyby:

```bash
python src/flyby.py --ids 54 --out data/flyby_legs.json --workers 4 --mode2
python src/flyby_chain.py --seeds data/flyby_legs.json --out data/flyby_legs.json --workers 4 --ids 214 182 11 ...
python src/fb_pipeline.py prepare --old data/traj_cache.pkl --fb-builds fbb.pkl --combined comb.pkl
python src/trajectory_wsb.py --cache comb.pkl --wsb-legs data/wsb_legs_fb.json --rounds 2 --no-official
python src/fb_pipeline.py collect --old data/traj_cache.pkl --combined comb.pkl --fb-builds fbb.pkl
python src/fb_pipeline.py final --old data/traj_cache.pkl --fb-builds fbb.pkl --out final.pkl
python src/final_select.py --cache final.pkl --workers 4
```

Rezultatet e ndërmjetme janë tashmë në `data/`, kështu që për rezultatin final mjafton `python src/final_select.py`.

---

## 7. Përfundime

* Për 3D-matching-un në instanca të mëdha, **metaheuristikat me kërkim lokal** (Simulated Annealing, ILS) janë shumë më efikase se solver-ët e plotë ILP, të cilët nuk arrijnë ta mbyllin modelin. Megjithatë, solver-ët e plotë janë të dobishëm si nënrutina (LNS, kryqëzim optimal) dhe për **kufijtë e sipërm**, që tregojnë sa larg optimumit jemi.
* Kombinimi i disa algoritmeve, ku secili nis nga zgjidhja e tjetrit, dha përmirësim prej 12–15% mbi greedy dhe zgjidhje brenda 2–3% nga optimumi teorik.
* Te Trajectory Matching, fitimi më i madh erdhi nga **ndryshimi i llojit të trajektores** (ndihma e Diellit dhe flyby-i i Hënës), jo nga matching-u. Kjo tregon rëndësinë e modelimit të mirë të problemit para optimizimit.

## Referenca

* ESA Optimise, Space Optimisation Competition 4: Luna Tomato Logistics. https://optimise.esa.int
* Google OR-Tools (CP-SAT). https://developers.google.com/optimization
* heyoka: integrator Taylor adaptiv. https://bluescarni.github.io/heyoka.py
