# vibronic

[![PyPI](https://img.shields.io/pypi/v/vibronic)](https://pypi.org/project/vibronic/)
[![Python versions](https://img.shields.io/pypi/pyversions/vibronic)](https://pypi.org/project/vibronic/)
[![CI](https://github.com/xnx/vibronic/actions/workflows/ci.yml/badge.svg)](https://github.com/xnx/vibronic/actions/workflows/ci.yml)

The vibronic package finds the vibrational levels and wavefunctions of a diatomic molecule in one or more electronic states, and the Franck–Condon factors of the transitions between them. It draws them with Matplotlib: potential energy curves, levels between their classical turning points, wavefunctions about their levels' energies, transitions as vertical arrows, and Franck–Condon factors as bars beside the levels to which they lead.

![The potential energy curves of the X and B states of molecular iodine, with some of their levels, the wavefunctions of v'' = 0 and of two levels of B, arrows for the absorptions at 636 nm and 528 nm, and the Franck–Condon factors from v'' = 0 to every level of B as bars on a separate axis](https://raw.githubusercontent.com/xnx/vibronic/master/examples/i2.png)

## Installation

```bash
pip install vibronic
```

It needs Python 3.11 or later, NumPy, SciPy, Matplotlib and [pyvalem](https://github.com/xnx/pyvalem), which gives the masses of the isotopes and parses term symbols.

## Usage

The figure above is drawn by [`examples/i2.py`](examples/i2.py):

```python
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
plt.show()
```

A `Molecule` is one isotopologue and its electronic states; `i2["X"]` is a `State`, and `X[0]` its level with v = 0, a `Level`. A `Diagram` draws on a Matplotlib Axes: each of its methods draws at once, takes Matplotlib's keyword arguments, and returns the artists that it makes. [`examples/hcl.py`](examples/hcl.py) draws the levels of H³⁵Cl and the wavefunctions of two of them.

## Units

Energies are in cm⁻¹, measured from the minimum of the potential of the lowest state; internuclear separations are in Å; masses are in u. These are the units of Huber and Herzberg's tables and of most of the spectroscopic literature, and with them the only constant needed is ħ²/2 = h/(8π²c) = 16.857629 cm⁻¹ Å² u: a rigid rotor of reduced mass μ and bond length r, for example, has the rotational constant B = 16.857629/(μr²). `vibronic.units` holds constants for other units: `9.759 * units.eV` is an energy in cm⁻¹, and `E / units.eV` is the energy `E` in eV. A `Diagram` can show its energies in cm⁻¹, eV, kJ mol⁻¹, kcal mol⁻¹ or hartree, and its lengths in Å, pm, nm or bohr.

## Molecules and their constants

The molecules whose constants come with the package are listed by `Molecule.bundled()`:

| Molecule | States | Constants |
| --- | --- | --- |
| `HCl` | X ¹Σ⁺ | Huber and Herzberg; D₀ from Shenyavskaya and Yungman (2004) |
| `N2` | X ¹Σg⁺, A ³Σu⁺ | Huber and Herzberg |
| `I2` | X ¹Σg⁺, B ³Π(0u⁺) | Huber and Herzberg; the B state's limit from Barrow and Yee (1973) |
| `O2` | X ³Σg⁻, B ³Σu⁻ | Huber and Herzberg; D₀ from Wang, Gong and Mo (2024) |

Each is a TOML file, which gives its references in full. A molecule of one's own is loaded from a file of the same form by `Molecule.load("path/to/file.toml")`:

```toml
name = "N2"
isotopologue = "(14N)2"           # the isotopologue to which the constants refer

[limits]                          # dissociation limits, cm-1 above the minimum of X
"N(4S) + N(4S)" = 79890.70

[states.X]
term = "X(1SIGMA+g)"              # parsed by pyvalem for the state's label
Te = 0.0
re = 1.097685
we = 2358.57
wexe = 14.324
limit = "N(4S) + N(4S)"
potential = { model = "morse", using = ["we", "limit"] }

[states.A]
term = "A(3SIGMA+u)"
Te = 50203.63
re = 1.2866
we = 1460.64
wexe = 13.872
limit = "N(4S) + N(4S)"
potential = { model = "morse", using = ["we", "limit"] }
```

A state's published constants are `re`, `we`, `wexe`, `weye`, `weze`, `Be`, `alpha_e`, `gamma_e`, `D0` (the energy from its v = 0 level to its dissociation limit) and `well_depth`. Its potential is made from some of them by a model: `morse`, `harmonic` or `rkr` (see *RKR potentials* below). A Morse potential has three parameters, re, its well depth De and a. The literature gives four numbers, re, ωe, ωexe and a dissociation energy, which a real molecule's potential does not relate as a Morse potential's do (De = ωe²/4ωexe). `using` therefore names the two, besides re, that define it: two of `we`, `wexe` and one form of the well depth, which is `limit` (the state's dissociation limit, so that De = limit − Te), `D0` or `well_depth`.

Fitted to ωe and its limit, as in the bundled files, each state goes to its correct asymptote, and states that share a limit share an asymptote. Fitted to ωe and ωexe, a state's lowest levels are correct but its asymptote is not, and is usually much too high. `summary()` compares the published constants with the model's, here for `Molecule.load("N2", using=("we", "wexe"))`, whose two states go to asymptotes 8400 cm⁻¹ apart instead of to their shared limit:

```text
N2: (14N)2, μ = 7.00153700 u
Energies in cm-1, re in Å; published constants are for (14N)2.

                        re            we          wexe            Be            D0            De     asymptote        levels
X published        1.09769       2358.57        14.324       1.99824         78715                     79890.7
X model            1.09769       2358.57        14.324       1.99824         95914       97089.7       97089.7            81
A published         1.2866       1460.64        13.872        1.4546                                   79890.7
A model             1.2866       1460.64        13.872       1.45451       37722.3       38449.2       88652.8            52
```

`Molecule.load("N2", potentials={"A": {"model": "rkr", "vmax": 20}})` replaces a state's model by another. The same structure is written in Python as `State` and `Molecule` objects, with a state's model as a dictionary:

```python
from vibronic import Molecule, State

X = State(
    "X",
    term="X(1SIGMA+)",
    re=1.274552,
    we=2990.9463,
    wexe=52.8186,
    potential={"model": "morse", "using": ["we", "wexe"]},
)
hcl = Molecule("(1H)(35Cl)", [X])
```

A state's potential may also be given directly: a `Morse(re, De, a)`, a `Harmonic(re, k)`, or a `Pointwise(r, V)`, which interpolates the results of an ab initio calculation (arrays of r in Å and V in cm⁻¹) by a cubic spline, as in `State("X", potential=Pointwise(r, V))`. Inside its first point a `Pointwise` potential continues as the exponential wall C + A exp(−br) through its first three points, and beyond its last point it approaches its well depth exponentially.

In the Born–Oppenheimer approximation a state's potential is the same for every isotopologue, and so `Molecule.load("HCl", "(2H)(35Cl)")`, or `with_isotopologue("(2H)(35Cl)")`, gives the levels of D³⁵Cl in the potential made from the constants of H³⁵Cl.

## RKR potentials

An RKR potential is made from a state's vibrational term values G(v) and rotational constants B(v) by the Rydberg–Klein–Rees method, which gives the classical turning points r₋(v) and r₊(v) at the energy G(v) of each v, not necessarily an integer, from two integrals over G and B. The model `{ model = "rkr", vmax = 20 }` makes G(v) and B(v) from whichever of `we`, `wexe`, `weye`, `weze` and `Be`, `alpha_e`, `gamma_e` the state has, and finds the turning points up to `vmax`, which should be no higher than the highest level from which the constants were found. Between the turning points the potential is a cubic spline. Beyond the outermost it approaches the state's asymptote (from its limit, its `well_depth` or its `D0` + G(0)) exponentially, and without one it stays at G(vmax). `RKR(G, B, mu, vmax)` makes one from any functions G(v) and B(v), and `Diagram.points` marks its turning points, as in [`examples/rkr.py`](examples/rkr.py):

![The potential energy curves of the X and B states of molecular iodine as RKR potentials, with their turning points marked, and as the Morse potentials of the bundled file: the two agree near their minima, but the Morse outer wall of the X state lies well outside the RKR one](https://raw.githubusercontent.com/xnx/vibronic/master/examples/rkr.png)

The RKR method inverts the first-order semiclassical (WKB) quantisation of the levels, and so it recovers a Morse potential, whose levels this quantisation gives exactly, from its levels and its classical B(v) exactly. For a real molecule, the quantum levels of the RKR potential differ from the G(v) from which it was made. For I₂ they differ by at most 0.15 cm⁻¹ up to v = 48, but for a light hydride the difference is a few cm⁻¹: partly the zero-point term, Dunham's Y₀₀, and partly the effect of cutting B(v) off after αe, which misplaces the walls. From Huber and Herzberg's constants for H³⁵Cl, which have no γe, the levels lie from 1.8 cm⁻¹ above G(v) at v = 0 to 10 cm⁻¹ above it at v = 9.

*A short warning:* constants used beyond the levels from which they were found can give an inner wall that bends outwards, which a repulsive wall cannot do. The package then warns that G(v) or B(v) is unreliable there, and vmax should be lowered.

## Levels and wavefunctions

The levels of every state of a molecule are found on one grid of internuclear separations, so that the overlap of two levels of different states is a sum over the same points. The method is the sinc discrete variable representation of Colbert and Miller ([doi:10.1063/1.462100](https://doi.org/10.1063/1.462100)). Its error falls exponentially once the grid has a few points in the shortest de Broglie wavelength in the problem, and between the grid's points the wavefunctions follow exactly from sinc interpolation. Each state's levels are found in a fraction of a second, and for the bundled molecules they agree with the exact Morse levels to 10⁻⁸ cm⁻¹, but for the highest one or two, which agree to 10⁻⁴ cm⁻¹. The grid extends to where each potential is within 10⁻⁶ of its asymptote. A level so close to its limit that its wavefunction has not decayed by then is left out; for the bundled molecules this is at most the highest level of a state, and it is found by extending the grid with `rmax`.

A `Level` has its vibrational quantum number `v`, its energy `E` and term value `G` (from its state's minimum), its wavefunction `psi(r)`, its classical `turning_points`, its mean bond length `mean_r` and its rotational constant `B`. `State.solve(J)` gives the levels of rotational quantum number J, with the centrifugal term added to the potential. A `Transition(initial, final)` has its `wavenumber`, `wavelength`, `overlap`, `franck_condon_factor` and `r_centroid`, the internuclear separation at which, by the Franck–Condon principle, it takes place; `Molecule.franck_condon_factors(lower, upper)` gives those of every pair of levels of two states as an array.

## Diagrams

| Method | Draws |
| --- | --- |
| `potential(*states)` | Each state's potential energy curve, from its inner wall at the height of its asymptote. |
| `points(*states)` | The points through which a `Pointwise` or `RKR` potential passes, such as its turning points. |
| `levels(state, v=None)` | Its levels (all of them, or those in `v`) as lines between their classical turning points. |
| `wavefunction(*levels, kind="psi")` | Each level's wavefunction, or its probability density if `kind="density"`, about the line of its energy; `fill` fills it in one colour, or in one for its positive and one for its negative parts. |
| `transition(initial, final)` | An arrow from one level to the other, at their r-centroid; `label`, a format string, writes its wavelength, wavenumber or Franck–Condon factor beside it. |
| `franck_condon(initial, state, ax=...)` | The Franck–Condon factors from one level to each level of a state, as horizontal bars on another Axes that shares the energy axis. |
| `label(*items)` | States, by their term symbols beside their outer walls, and levels, by their quantum numbers beyond their turning points or wavefunctions. |

Every wavefunction in a diagram is drawn to one scale, so that their amplitudes can be compared across levels and states: by default the peak of the v = 0 wavefunction of the lowest state is 0.08 of that state's well depth, and `wavefunction(..., scale=2)` doubles it for the levels drawn. Curves and levels are drawn in the colour of text, and wavefunctions and transitions in the colours of Matplotlib's property cycle, so that a style sheet applies to them unchanged. The arguments are described in full in the docstrings.

## Development

```bash
uv sync
uv run pytest
uvx ruff check . && uvx ruff format --check .
```

## Licence

Apache 2.0: see [LICENSE](LICENSE).
