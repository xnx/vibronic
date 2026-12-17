"""The ground state of H35Cl as a Morse oscillator: its potential energy curve,
its vibrational levels and the wavefunctions of two of them, the figure of the
scipython.com post on the Morse oscillator."""

import matplotlib.pyplot as plt

from vibronic import Diagram, Molecule

hcl = Molecule.load("HCl")
X = hcl["X"]

fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
d = Diagram(ax)
d.potential(X)
d.levels(X)
d.wavefunction(X[2], X[14])
d.label(X[2], X[14])
ax.set_xlim(0.7, 4.0)
fig.savefig("hcl.png", dpi=100)
plt.show()
