"""
Kontrollon nje zgjidhje te ruajtur: e lexon nga JSON, e vlereson perseri me kodin e ESA-s
dhe verteton qe vektori ka formatin e sakte.

Ekzekutimi:
    python -m experiments.kontrollo_zgjidhjen results/DRO_N5_grid11_zgjidhja.json
"""
import json
import sys
import numpy as np
from src.evaluation.spoc_esa import orbital_golomb_array

ORBITAT = {
    "DRO": dict(ic=[0.896508460944940632764, 0., 0.,
                    0.000000000000013951082, 0.474817948848534454598, 0.],
                period=2.6905181697222775),
    "HALO": dict(ic=[1.0829551779304256e+00, -6.9232801936027592e-27, -2.0231744561698364e-01,
                     9.7888791827480806e-15, -2.0102644884016105e-01, 2.4744866465838825e-14],
                 period=2.383491010514447),
}
PROBLEMET = {"tiny-observatory-in-dro": ("DRO", 5, 11),
             "large-observatory-in-dro": ("DRO", 40, 21),
             "large-observatory-in-halo": ("HALO", 40, 21)}

with open(sys.argv[1]) as f:
    dorezimi = json.load(f)[0]

orbita, N, grid = PROBLEMET[dorezimi["problem"]]
x = np.array(dorezimi["decisionVector"])

M = 3
udp = orbital_golomb_array(
    n_sat=N, ic=ORBITAT[orbita]["ic"], T=ORBITAT[orbita]["period"] * (M - 1), grid_size=grid,
    scaling_factor=1e-4, n_meas=M, inflation_factor=1.23, verbose=False,
)
lb, ub = map(np.array, udp.get_bounds())

print(f"Problemi:  {dorezimi['problem']}  ({orbita}, N={N}, grid {grid})")
print(f"Gjatesia e vektorit: {len(x)}  (pritet {6 * N})  ->  {'OK' if len(x) == 6 * N else 'GABIM'}")
brenda = np.all((x >= lb) & (x <= ub))
print(f"Te gjitha vlerat brenda kufijve te ESA-s  ->  {'OK' if brenda else 'GABIM'}")
print(f"Fitness sipas kodit te ESA-s: {udp.fitness(x)[0]:.5f}")