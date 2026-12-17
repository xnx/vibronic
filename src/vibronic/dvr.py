"""The radial Schrödinger equation, solved by a discrete variable representation.

The method is the sinc DVR of D. T. Colbert and W. H. Miller, J. Chem. Phys.
96, 1982 (1992), doi:10.1063/1.462100, on a uniform grid of internuclear
separations. The Hamiltonian matrix is the potential, which is diagonal, plus
the kinetic energy, which has a closed form; its eigenvalues are the levels and
its eigenvectors the wavefunctions at the grid points. Its error falls
exponentially once the grid is finer than half the shortest de Broglie
wavelength in the problem, so a modest grid gives the levels very precisely,
and the wavefunctions between the points follow exactly from sinc
interpolation.
"""

import math

import numpy as np
from scipy.linalg import eigh

from .units import HBAR2_2


def grid_spacing(mu, max_kinetic, points_per_wavelength=4):
    """The spacing (Å) of a grid with points_per_wavelength points in the
    shortest de Broglie wavelength of a particle of reduced mass mu (u) whose
    kinetic energy is at most max_kinetic (cm-1)."""
    k_max = math.sqrt(mu * max_kinetic / HBAR2_2)
    return 2 * math.pi / (points_per_wavelength * k_max)


def solve(r, V, mu, Emax, edge=1e-3):
    """Return the levels and wavefunctions below Emax.

    r is a uniform grid of internuclear separations (Å), V the potential at
    those points (cm-1, including any centrifugal term), mu the reduced mass
    (u) and Emax the energy below which levels are sought (cm-1).

    A level just below a dissociation limit extends far beyond its outer
    turning point, and if its wavefunction has not decayed by the end of the
    grid its energy is wrong. Unless edge is None, the levels are therefore
    returned only up to the first whose largest magnitude over the last 2% of
    the grid exceeds edge times its largest magnitude anywhere: with the
    default, 1e-3, the energies of those returned are correct to about 1e-4
    cm-1.

    Returns E, an array of the n levels' energies in increasing order, and psi,
    an array of shape (len(r), n) of their wavefunctions at the points of r, in
    Å^-1/2, normalised so that sum(psi**2) * dr = 1. The sign of each is chosen
    to make its outermost lobe positive, as for the exact Morse and harmonic
    wavefunctions.
    """
    r = np.asarray(r, dtype=float)
    dr = r[1] - r[0]
    if not np.allclose(np.diff(r), dr, rtol=1e-9, atol=0):
        raise ValueError("The grid r must be uniform")
    if Emax <= np.min(V):
        return np.empty(0), np.empty((len(r), 0))
    i = np.arange(len(r))
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore"):
        T = np.where(d == 0, math.pi**2 / 3, 2.0 * (-1.0) ** d / d.astype(float) ** 2)
    H = T * (HBAR2_2 / (mu * dr**2))
    H[i, i] += V
    E, psi = eigh(H, subset_by_value=(-np.inf, Emax), overwrite_a=True)
    psi /= math.sqrt(dr)
    if psi.size:
        # The sign of the last point at which |psi| is at least 1% of its
        # largest value: the tail beyond has no node.
        big = np.abs(psi) >= 0.01 * np.abs(psi).max(axis=0)
        last = len(r) - 1 - np.argmax(big[::-1], axis=0)
        psi *= np.sign(psi[last, np.arange(psi.shape[1])])
    if edge is not None and psi.size:
        k = max(3, len(r) // 50)
        tail = np.abs(psi[-k:]).max(axis=0) / np.abs(psi).max(axis=0)
        bad = np.nonzero(tail > edge)[0]
        if bad.size:
            E, psi = E[: bad[0]], psi[:, : bad[0]]
    return E, psi


def interpolate(r_grid, psi_grid, r):
    """Interpolate wavefunctions known at the points of the uniform grid r_grid
    to the points r by sinc interpolation, which is exact for the DVR's basis.

    psi_grid has shape (len(r_grid),) or (len(r_grid), n); outside the grid the
    result is zero.
    """
    r_grid = np.asarray(r_grid, dtype=float)
    r = np.asarray(r, dtype=float)
    dr = r_grid[1] - r_grid[0]
    S = np.sinc((r[:, None] - r_grid[None, :]) / dr)
    out = S @ psi_grid
    outside = (r < r_grid[0] - dr) | (r > r_grid[-1] + dr)
    out[outside] = 0.0
    return out
