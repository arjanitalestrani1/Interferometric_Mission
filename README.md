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