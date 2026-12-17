# Changelog

## 0.1.1 (17 December 2026)

The first release on PyPI.

- `Molecule`, `State`, `Level` and `Transition`: an isotopologue and its electronic states, their levels (found by a sinc discrete variable representation on a grid shared by all of a molecule's states) and the transitions between them, with Franck–Condon factors and r-centroids.
- `Harmonic`, `Morse` and `Pointwise` potentials, independent of the isotopologue; the harmonic and Morse potentials' levels and wavefunctions in closed form, the Morse wavefunctions computed as logarithms so that they do not overflow for heavy molecules.
- `RKR` potentials, by the Rydberg–Klein–Rees inversion of G(v) and B(v), from published constants or from any functions; a warning when an inner wall bends outwards.
- Constants in TOML files, with named dissociation limits shared by the states that go to them; bundled constants for HCl, N2, I2 and O2.
- `Diagram`: potential energy curves and their points, levels, wavefunctions and probability densities, transitions, Franck–Condon factors and labels, drawn with Matplotlib.
