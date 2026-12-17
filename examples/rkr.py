"""The X and B states of molecular iodine as RKR potentials, made from the
published vibrational and rotational constants up to v = 50 and v = 20, with
their turning points marked, against the Morse potentials made from the
harmonic wavenumbers and the dissociation limits."""

import matplotlib.pyplot as plt

from vibronic import Diagram, Molecule

morse = Molecule.load("I2")
rkr = Molecule.load(
    "I2",
    potentials={"X": {"model": "rkr", "vmax": 50}, "B": {"model": "rkr", "vmax": 20}},
)

fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
d = Diagram(ax)
d.potential(morse["X"], morse["B"], color="0.6", linestyle="--", label="Morse")
d.potential(rkr["X"], rkr["B"], label="RKR")
d.points(rkr["X"], rkr["B"], markevery=8, label="RKR turning points")
d.label(rkr["X"], rkr["B"], where="minimum")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::2], labels[::2], loc="lower right")
ax.set_xlim(2.2, 5.5)
ax.set_ylim(-1500, 21500)
fig.savefig("rkr.png", dpi=100)
plt.show()
