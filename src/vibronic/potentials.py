"""Potential energy curves of diatomic molecules.

A potential is a function V(r) of the internuclear separation r (in Å), in
cm-1, with its minimum, V(re) = 0, at the equilibrium bond length re. In the
Born–Oppenheimer approximation it depends on the electronic state but not on
the masses of the nuclei, and so the same potential serves every isotopologue.
A bound potential tends to its well depth, De, as r tends to infinity.

The harmonic and Morse potentials also give their vibrational levels and
wavefunctions in closed form, for a reduced mass μ (in u); these are exact, and
are used to check the numerical solutions.
"""

import math
from abc import ABC, abstractmethod

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from scipy.special import eval_genlaguerre, gammaln

from .units import HBAR2_2


class Potential(ABC):
    """A potential energy curve, V(r) in cm-1 with r in Å and V(re) = 0."""

    #: The equilibrium bond length, Å.
    re: float
    #: The well depth, cm-1: the limit of V(r) as r tends to infinity, or
    #: math.inf for a potential that rises without limit.
    De: float = math.inf

    @abstractmethod
    def __call__(self, r):
        """Return V(r), in cm-1, for r in Å (a number or an array)."""

    def top(self, mu):
        """Return the energy (cm-1, above the minimum) up to which levels are
        sought for a reduced mass mu: the well depth of a bound potential."""
        if math.isinf(self.De):
            raise NotImplementedError(
                f"{type(self).__name__} has no well depth, and must define top()"
            )
        return self.De

    def turning_points(self, E):
        """Return the classical turning points (r-, r+) at energy E (cm-1).

        r+ is math.inf if E is at or above the well depth.
        """
        if E < 0:
            raise ValueError(f"E = {E} cm-1 is below the minimum of the potential")
        if E == 0:
            return self.re, self.re
        f = lambda r: self(r) - E  # noqa: E731
        # Step inwards from re, doubling the step, until V(r) > E.
        h = 0.05 * self.re
        r_in = self.re - h
        while f(r_in) <= 0:
            h *= 2
            r_in = self.re - h
            if r_in <= 0:
                r_in = 1e-6 * self.re
                if f(r_in) <= 0:
                    raise ValueError(f"No inner turning point at E = {E} cm-1")
                break
        r_minus = brentq(f, r_in, self.re)
        if E >= self.De:
            return r_minus, math.inf
        h = 0.05 * self.re
        r_out = self.re + h
        while f(r_out) <= 0:
            h *= 2
            r_out = self.re + h
            if h > 1e4 * self.re:
                return r_minus, math.inf
        return r_minus, brentq(f, self.re, r_out)


class Harmonic(Potential):
    """The harmonic potential, V(r) = k (r - re)² / 2.

    re is in Å and the force constant k in cm-1 Å-2. Harmonic.from_constants
    makes one from the harmonic wavenumber, ωe, of a given isotopologue.
    """

    #: The number of levels sought by the numerical solution, which would
    #: otherwise have no top.
    nlevels = 20

    def __init__(self, re, k):
        if re <= 0 or k <= 0:
            raise ValueError("re and k must be positive")
        self.re, self.k = float(re), float(k)

    @classmethod
    def from_constants(cls, mu, re, we):
        """The harmonic potential with wavenumber we (cm-1) for reduced mass mu
        (u) and equilibrium bond length re (Å)."""
        return cls(re, mu * we**2 / (2 * HBAR2_2))

    def __repr__(self):
        return f"Harmonic(re={self.re:g}, k={self.k:g})"

    def __call__(self, r):
        return 0.5 * self.k * (np.asarray(r) - self.re) ** 2

    def top(self, mu):
        return self.nlevels * self.we(mu)

    def we(self, mu):
        """The harmonic wavenumber, cm-1, for reduced mass mu (u)."""
        return math.sqrt(2 * HBAR2_2 * self.k / mu)

    def length_scale(self, mu):
        """The unit of the reduced coordinate q = (r - re) / α: α in Å."""
        return (2 * HBAR2_2 / (mu * self.k)) ** 0.25

    def term_values(self, mu, v):
        """The vibrational term values G(v) = ωe (v + 1/2), cm-1."""
        return self.we(mu) * (np.asarray(v) + 0.5)

    def turning_points(self, E):
        if E < 0:
            raise ValueError(f"E = {E} cm-1 is below the minimum of the potential")
        d = math.sqrt(2 * E / self.k)
        return self.re - d, self.re + d

    def wavefunction(self, mu, v, r):
        """The normalised wavefunction ψ_v(r), in Å^-1/2.

        It is computed by the recurrence of the normalised functions,
        ψ_{n+1} = √(2/(n+1)) q ψ_n - √(n/(n+1)) ψ_{n-1}, which, unlike the
        Hermite polynomials and their normalisation constants, neither
        overflows nor loses precision for large v.
        """
        alpha = self.length_scale(mu)
        q = (np.asarray(r, dtype=float) - self.re) / alpha
        psi_prev = np.zeros_like(q)
        psi = np.pi**-0.25 * np.exp(-(q**2) / 2)
        for n in range(v):
            psi, psi_prev = (
                math.sqrt(2 / (n + 1)) * q * psi - math.sqrt(n / (n + 1)) * psi_prev,
                psi,
            )
        return psi / math.sqrt(alpha)


class Morse(Potential):
    """The Morse potential, V(r) = De [1 - exp(-a (r - re))]².

    re is in Å, the well depth De in cm-1 and a in Å-1. Morse.from_constants
    makes one from the spectroscopic constants of a given isotopologue.
    """

    def __init__(self, re, De, a):
        if re <= 0 or De <= 0 or a <= 0:
            raise ValueError("re, De and a must be positive")
        self.re, self.De, self.a = float(re), float(De), float(a)

    @classmethod
    def from_constants(cls, mu, re, *, we=None, wexe=None, De=None):
        """The Morse potential for reduced mass mu (u) and equilibrium bond
        length re (Å) that has exactly two of the harmonic wavenumber we, the
        anharmonicity constant wexe (both cm-1) and the well depth De (cm-1).

        The three are related by De = we² / (4 wexe), so the third follows from
        the other two, and need not equal its published value.
        """
        given = [x is not None for x in (we, wexe, De)]
        if sum(given) != 2:
            raise ValueError("Give exactly two of we, wexe and De")
        if De is None:
            De = we**2 / (4 * wexe)
        elif we is None:
            we = math.sqrt(4 * De * wexe)
        return cls(re, De, we * math.sqrt(mu / (4 * HBAR2_2 * De)))

    def __repr__(self):
        return f"Morse(re={self.re:g}, De={self.De:g}, a={self.a:g})"

    def __call__(self, r):
        return self.De * (1 - np.exp(-self.a * (np.asarray(r) - self.re))) ** 2

    def we(self, mu):
        """The harmonic wavenumber ωe, cm-1, for reduced mass mu (u)."""
        return 2 * self.a * math.sqrt(HBAR2_2 * self.De / mu)

    def wexe(self, mu):
        """The anharmonicity constant ωe xe, cm-1, for reduced mass mu (u)."""
        return self.a**2 * HBAR2_2 / mu

    def lam(self, mu):
        """Morse's parameter λ = √(2 μ De) / (a ħ) = 2 De / ωe."""
        return math.sqrt(mu * self.De / HBAR2_2) / self.a

    def vmax(self, mu):
        """The highest vibrational quantum number: the largest v < λ - 1/2."""
        return math.ceil(self.lam(mu) - 0.5) - 1

    def term_values(self, mu, v):
        """The vibrational term values G(v) = ωe (v+1/2) - ωe xe (v+1/2)², cm-1."""
        vh = np.asarray(v) + 0.5
        return self.we(mu) * vh - self.wexe(mu) * vh**2

    def turning_points(self, E):
        if E < 0:
            raise ValueError(f"E = {E} cm-1 is below the minimum of the potential")
        b = math.sqrt(E / self.De)
        r_minus = self.re - math.log(1 + b) / self.a
        if b >= 1:
            return r_minus, math.inf
        return r_minus, self.re - math.log(1 - b) / self.a

    def wavefunction(self, mu, v, r):
        """The normalised wavefunction ψ_v(r), in Å^-1/2.

        ψ_v = N_v z^(λ-v-1/2) exp(-z/2) L_v^(2λ-2v-1)(z), with z = 2λ exp(-a(r-re)),
        is computed with its normalisation constant and power of z as logarithms,
        which would otherwise overflow for a heavy molecule such as I2.
        """
        lam = self.lam(mu)
        if not 0 <= v <= self.vmax(mu):
            raise ValueError(f"v must be between 0 and {self.vmax(mu)}")
        alpha = 2 * lam - 2 * v - 1
        z = 2 * lam * np.exp(-self.a * (np.asarray(r, dtype=float) - self.re))
        log_N = 0.5 * (gammaln(v + 1) + math.log(alpha * self.a) - gammaln(2 * lam - v))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            prefactor = np.exp(log_N + (lam - v - 0.5) * np.log(z) - z / 2)
            psi = prefactor * eval_genlaguerre(v, alpha, z)
        # Deep in the repulsive wall the prefactor underflows to zero while the
        # Laguerre polynomial may overflow: the wavefunction is zero there.
        return np.where(prefactor == 0, 0.0, psi)


class Pointwise(Potential):
    """A potential given at points, such as the results of ab initio
    calculations or of an RKR inversion, interpolated by a cubic spline.

    r (Å) must increase; V (cm-1) may have any zero, since the potential is
    shifted to put its minimum at zero. The well depth De is the limit of V as
    r tends to infinity, measured from the minimum; by default it is the last
    point's value. Inside the first point the potential is continued by an
    exponential wall that matches the spline's value, slope and curvature
    there; beyond the last point it approaches De exponentially, matching the
    spline's value and slope (or stays at De if the last point is at De).
    """

    def __init__(self, r, V, *, De=None):
        r = np.asarray(r, dtype=float)
        V = np.asarray(V, dtype=float)
        if r.ndim != 1 or r.shape != V.shape or len(r) < 4:
            raise ValueError("r and V must be one-dimensional, of the same length, ≥ 4")
        if np.any(np.diff(r) <= 0):
            raise ValueError("r must increase")
        spline = CubicSpline(r, V)
        i = int(np.argmin(V))
        if i == 0 or i == len(r) - 1:
            raise ValueError(
                "The minimum of V must lie between the first and last points"
            )
        res = minimize_scalar(spline, bounds=(r[i - 1], r[i + 1]), method="bounded")
        self.re, V_min = float(res.x), float(res.fun)
        self._spline = CubicSpline(r, V - V_min)
        self._r = r
        self.De = float(V[-1] - V_min) if De is None else float(De)
        if self.De <= 0:
            raise ValueError("The well depth must be positive")
        # The inner wall: V0 + (s0/b)(1 - exp(-b(r - r0))), with s0 < 0.
        self._V0, self._s0 = float(self._spline(r[0])), float(self._spline(r[0], 1))
        curvature = float(self._spline(r[0], 2))
        if self._s0 >= 0:
            raise ValueError("V must decrease at the first point")
        self._b0 = -curvature / self._s0 if curvature > 0 else 2 / (r[1] - r[0])
        # The approach to De: De - (De - V1) exp(-c (r - r1)).
        self._V1, s1 = float(self._spline(r[-1])), float(self._spline(r[-1], 1))
        gap = self.De - self._V1
        self._c1 = s1 / gap if gap > 0 and s1 > 0 else 0.0

    def __repr__(self):
        return f"Pointwise({len(self._r)} points, re={self.re:g}, De={self.De:g})"

    def __call__(self, r):
        r = np.asarray(r, dtype=float)
        r0, r1 = self._r[0], self._r[-1]
        inner = self._V0 + self._s0 / self._b0 * (1 - np.exp(-self._b0 * (r - r0)))
        outer = self.De - (self.De - self._V1) * np.exp(-self._c1 * (r - r1))
        middle = self._spline(np.clip(r, r0, r1))
        return np.where(r < r0, inner, np.where(r > r1, outer, middle))
