"""
Vizualizon nje zgjidhje te ruajtur me funksionet e ESA-s:
  1. formacioni i sateliteve ne te 3 matjet dhe hartat e distancave (fill factor)
  2. imazhi i nebulozes i rindertuar nga formacioni (ne planet XY, XZ, YZ)

Ekzekutimi:
    python -m experiments.vizualizo_zgjidhjen results/DRO_N5_grid11_zgjidhja.json

Figurat ruhen ne results/ me te njejtin emer si zgjidhja.
"""
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")                      # figurat ruhen ne skedar, pa hapur dritare
import matplotlib.pyplot as plt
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

skedari = sys.argv[1]
with open(skedari) as f:
    dorezimi = json.load(f)[0]

orbita, N, grid = PROBLEMET[dorezimi["problem"]]
x = np.array(dorezimi["decisionVector"])
emri = os.path.basename(skedari).replace("_zgjidhja.json", "")

M = 3
udp = orbital_golomb_array(
    n_sat=N, ic=ORBITAT[orbita]["ic"], T=ORBITAT[orbita]["period"] * (M - 1), grid_size=grid,
    scaling_factor=1e-4, n_meas=M, inflation_factor=1.23, verbose=False,
)
print(f"Problemi: {dorezimi['problem']}   fitness: {udp.fitness(x)[0]:.5f}")

# 1. Formacioni: rreshti i pare tregon satelitet ne rrjete, i dyti hartat e distancave
udp.plot(x)
plt.gcf().set_size_inches(18, 6)          # me kompakte se madhesia fillestare e ESA-s
plt.savefig(f"results/{emri}_formacioni.png", dpi=150, bbox_inches="tight")
plt.close("all")
print(f"U ruajt: results/{emri}_formacioni.png")

# 2. Rindertimi i imazhit. Funksioni i ESA-s thirr plt.show() per secilin plan (XY, XZ, YZ);
#    e zevendesojme perkohesisht qe secila figure te ruhet ne skedar.
planet = iter(["XY", "XZ", "YZ"])

def ruaj_figuren():
    plani = next(planet)
    plt.savefig(f"results/{emri}_rindertimi_{plani}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"U ruajt: results/{emri}_rindertimi_{plani}.png")

plt.show = ruaj_figuren
udp.plot_simulated_reconstruction(x, M=M, grid_size=256, image_path="data/nebula.jpg")
