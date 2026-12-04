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