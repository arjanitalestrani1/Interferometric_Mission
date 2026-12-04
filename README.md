# Interferometric Mission – optimizimi i formacionit te sateliteve

Projekt kursi ne lenden Dizajni i Algoritmeve, i bazuar ne sfiden **SpOC 3: Interferometric Mission** te ESA-s.

Nje grup satelitesh fluturon prane nje anije meme ne orbite ne sistemin Toke–Hene dhe formon nje teleskop interferometrik.
Per secilin satelit gjenden pozicioni dhe shpejtesia fillestare (6 numra), ne menyre qe distancat mes sateliteve
te jene sa me te ndryshme ne t = 0, pas 1 dhe pas 2 periudhash. Zgjidhjet kerkohen me algoritem gjenetik (GA)
dhe Differential Evolution (DE), me dhe pa nje transformim te hapesires se kerkimit.

## Instalimi
```
conda env create -f environment.yml
conda activate grail
```

## Burimet
Kodi i vleresimit (`src/evaluation/spoc_esa.py`) dhe imazhi testues jane te ESA Advanced Concepts Team
(SpOC 3, GECCO 2024), nen licencen Mozilla Public License 2.0.


## Struktura
```
src/evaluation/     spoc_esa.py (kodi zyrtar i vleresimit te ESA-s)
src/optimization/   ga.py (algoritmi gjenetik), de.py (Differential Evolution, jDE),
                    transformimi.py (transformimi i hapesires se kerkimit)
experiments/        test_problem.py (zgjidhje te rastesishme), run_ga.py, krahaso.py (GA kundrejt DE),
                    eksperimenti.py (eksperimenti i plote), kontrollo_zgjidhjen.py, vizualizo_zgjidhjen.py
results/            grafiket, tabelat CSV dhe zgjidhjet JSON per secilin problem
data/               nebula.jpg (imazhi per rindertimin)
```


## Ekzekutimi
```
python -m experiments.test_problem      # vlereson zgjidhje te rastesishme dhe mat kohen
python -m experiments.krahaso           # GA dhe DE, me dhe pa transformim, ne problemin e lehte

# Eksperimenti i plote: 4 variante x 3 seed-e, 20 000 vleresime secili
python -m experiments.eksperimenti --orbita DRO  --N 5  --grid 11
python -m experiments.eksperimenti --orbita DRO  --N 40 --grid 21
python -m experiments.eksperimenti --orbita HALO --N 40 --grid 21

# Kontrolli dhe vizualizimi i zgjidhjes me te mire
python -m experiments.kontrollo_zgjidhjen results/DRO_N40_grid21_zgjidhja.json
python -m experiments.vizualizo_zgjidhjen results/DRO_N40_grid21_zgjidhja.json
```



## Transformimi
Levizja relative e sateliteve eshte lineare: pozicioni pas nje periode eshte `r1 = A1·p + B1·v`,
ku `A1` dhe `B1` vijne nga matrica e kalimit te gjendjes qe llogarit ESA me heyoka.
Ne vend te shpejtesise `v`, algoritmi kerkon pozicionin pas nje periode `q1 ∈ [−1, 1]`, dhe shpejtesia llogaritet:

```
v = B1⁻¹ · (1.23 · q1 − A1 · p)
```

Keshtu satelitet jane gjithmone brenda rrjetes ne dy matjet e para. Zgjidhja kthehet ne formatin e ESA-s
para cdo vleresimi, pra fitness-i llogaritet gjithmone me kodin zyrtar.



## Rezultatet
Mesatarja e 3 seed-eve, 20 000 vleresime per ekzekutim (vlera me e ulet eshte me e mire). "+ T" = me transformim.

| Problemi | Satelite | GA | DE | GA + T | DE + T |
|---|---|---|---|---|---|
| DRO, grid 11 | 5 | −0.101 | −0.007 | **−0.143** | **−0.143** |
| DRO, grid 21 | 40 | −0.181 | −0.010 | **−0.785** | −0.735 |
| HALO, grid 21 | 40 | −0.059 | −0.002 | **−0.690** | −0.421 |

Zgjidhjet me te mira: **−0.14286** (optimumi teorik), **−0.80726** dhe **−0.70970**, te gjitha me GA + T.
Ruhen ne `results/*_zgjidhja.json` ne formatin e dorezimit te ESA-s.

![Problemi i lehte](results/krahasimi.png)

![DRO, 40 satelite](results/DRO_N40_grid21.png)

![HALO, 40 satelite](results/HALO_N40_grid21.png)



## Gjetjet kryesore
- **Zgjidhjet e rastesishme deshtojne.** Me pozicione dhe shpejtesi te rastesishme mbetet te shumten 1 satelit
  ne rrjete (fitness −0.0068). Shpejtesite e mira jane rreth ±0.02, ndersa kufijte jane ±10.
- **GA ngec ne rreth 70% te optimumit, DE deshton (5%).** Kryqezimi i GA-se merr mesataren e prinderve
  dhe pa dashje i afron shpejtesite drejt zeros. DE e ruan shperndarjen, keshtu qe satelitet ikin.
- **Transformimi dha permiresimin me te madh:** optimumi i sakte ne problemin e lehte ne te gjitha ekzekutimet,
  4 here me mire ne DRO dhe 11 here me mire ne HALO me 40 satelite.
- **GA + T eshte me i qendrueshem se DE + T.** Ne HALO devijimi i DE + T eshte rreth 5 here me i madh (0.086 kundrejt 0.018).
- **Kurbat ende zbresin ne fund te buxhetit**, pra me me shume vleresime rezultatet do te permiresoheshin.
- **Objektivi:** pershkrimi i sfides perdor `max`, ndersa kodi zyrtar `min` (matja me e keqe). Projekti perdor kodin zyrtar.

![Formacioni](results/DRO_N40_grid21_formacioni.png)

![Rindertimi](results/DRO_N40_grid21_rindertimi_XY.png)



## Autorja
Arjanita Lestrani