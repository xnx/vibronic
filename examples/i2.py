"""The B <- X absorption of molecular iodine, the visible absorption spectrum of
the undergraduate laboratory: the potential energy curves of the two states,
some of their levels, and the transitions from v'' = 0 to v' = 0 and to the
B-state level with the largest Franck–Condon factor, with the Franck–Condon
factors from v'' = 0 to every level of B alongside."""

import matplotlib.pyplot as plt
import numpy as np

from vibronic import Diagram, Molecule

i2 = Molecule.load("I2")
X, B = i2["X"], i2["B"]
v_best = int(np.argmax(i2.franck_condon_factors(X, B)[0]))

fig, (ax, ax_fc) = plt.subplots(
    1, 2, sharey=True, width_ratios=(4, 1), figsize=(7, 5), layout="constrained"
)
d = Diagram(ax)
d.potential(X, B)
d.levels(X, v=range(0, len(X), 10))
d.levels(B, v=range(0, len(B), 4))
d.wavefunction(X[0], B[0], B[v_best])
d.transition(
    X[0], B[v_best], label="{wavelength:.0f} nm", label_pos=0.72, label_side="left"
)
d.transition(X[0], B[0], label="{wavelength:.0f} nm", label_pos=0.86)
d.label(X[0], text="$v'' = {v}$")
d.label(B[0], B[v_best], text="$v' = {v}$")
d.label(X)
d.label(B, height=0.3)
d.franck_condon(X[0], B, ax=ax_fc)
ax.set_xlim(2.2, 5.5)
ax.set_ylim(-1000, 21500)
fig.savefig("i2.png", dpi=100)
plt.show()
