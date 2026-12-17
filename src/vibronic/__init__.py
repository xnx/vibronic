"""Potential energy curves, vibrational levels, wavefunctions and transitions of
diatomic molecules, and figures of them with Matplotlib.

Energies are in cm-1, lengths in Å and masses in u; vibronic.units has
constants for converting other units to these.
"""

from importlib.metadata import PackageNotFoundError, version

from . import units
from .molecule import Level, Molecule, State, Transition, reduced_mass, term_label
from .potentials import RKR, Harmonic, Morse, Pointwise, Potential

try:
    __version__ = version("vibronic")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

__all__ = [
    "Diagram",
    "Harmonic",
    "Level",
    "Molecule",
    "Morse",
    "Pointwise",
    "Potential",
    "RKR",
    "State",
    "Transition",
    "reduced_mass",
    "term_label",
    "units",
]


def __getattr__(name):
    # Diagram imports Matplotlib's pyplot, which the rest of the package does
    # not need, so it is imported only when first used.
    if name == "Diagram":
        from .diagram import Diagram

        return Diagram
    raise AttributeError(f"module 'vibronic' has no attribute {name!r}")
