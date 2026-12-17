# Changelog

## Unreleased

The first version.

- `Molecule`, `State`, `Level` and `Transition`: an isotopologue and its electronic states, their levels (found by a sinc discrete variable representation on a grid shared by all of a molecule's states) and the transitions between them, with Franck–Condon factors and r-centroids.
- `Harmonic`, `Morse` and `Pointwise` potentials, independent of the isotopologue; the harmonic and Morse potentials' levels and wavefunctions in closed form, the Morse wavefunctions computed as logarithms so that they do not overflow for heavy molecules.
- Constants in TOML files, with named dissociation limits shared by the states that go to them; bundled constants for HCl, N2, I2 and O2.
- `Diagram`: potential energy curves, levels, wavefunctions and probability densities, transitions, Franck–Condon factors and labels, drawn with Matplotlib.
