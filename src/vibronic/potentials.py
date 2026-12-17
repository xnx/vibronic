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
import warnings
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
    point's value. Inside the first point the potential is continued by the
    exponential wall C + A exp(-b r) through the first three points, the usual
    continuation of an RKR potential, or, if they bend outwards so that there
    is none, by V0 exp(-b (r - r0)), which matches the spline's value V0 and
    slope at the first point. Beyond the last point the potential approaches
    De exponentially, matching the spline's value and slope (or stays at De if
    the last point is at De).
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
        #: The points through which the potential passes: r (Å) and V (cm-1,
        #: from the minimum).
        self.r_points, self.V_points = r, V - V_min
        self.De = float(V[-1] - V_min) if De is None else float(De)
        if self.De <= 0:
            raise ValueError("The well depth must be positive")
        # The inner wall, C + A0 exp(-b (r - r0)).
        V0, s0 = float(self._spline(r[0])), float(self._spline(r[0], 1))
        if s0 >= 0 or V0 <= 0:
            raise ValueError(
                "V must decrease at the first point, and lie above the minimum"
            )
        self._wall = _exponential_through(r[:3], V[:3] - V_min) or (0.0, V0, -s0 / V0)
        # The approach to De: De - (De - V1) exp(-c (r - r1)).
        self._V1, s1 = float(self._spline(r[-1])), float(self._spline(r[-1], 1))
        gap = self.De - self._V1
        self._c1 = s1 / gap if gap > 0 and s1 > 0 else 0.0

    def __repr__(self):
        return f"Pointwise({len(self._r)} points, re={self.re:g}, De={self.De:g})"

    def __call__(self, r):
        r = np.asarray(r, dtype=float)
        r0, r1 = self._r[0], self._r[-1]
        C, A0, b = self._wall
        inner = C + A0 * np.exp(-b * (r - r0))
        outer = self.De - (self.De - self._V1) * np.exp(-self._c1 * (r - r1))
        middle = self._spline(np.clip(r, r0, r1))
        return np.where(r < r0, inner, np.where(r > r1, outer, middle))


def _exponential_through(r, V):
    """(C, A0, b) for the curve C + A0 exp(-b (r - r[0])), with b > 0, through
    the three points (r, V), where r increases and V decreases, or None if
    there is none, because the points do not lie on a convex curve."""
    (r0, r1, r2), (V0, V1, V2) = r, V
    if not V0 > V1 > V2:
        return None
    ratio = (V0 - V1) / (V1 - V2)

    def mismatch(b):
        # (e^{-b(r0-r0)} - e^{-b(r1-r0)}) / (e^{-b(r1-r0)} - e^{-b(r2-r0)}) - ratio
        e1, e2 = np.exp(-b * (r1 - r0)), np.exp(-b * (r2 - r0))
        return (1 - e1) / (e1 - e2) - ratio

    # As b tends to 0 the left-hand side tends to (r1 - r0)/(r2 - r1), its
    # least value, which the ratio exceeds only if the points are convex.
    lo, hi = 1e-9 / (r2 - r0), 50 / (r1 - r0)
    if mismatch(lo) >= 0 or mismatch(hi) <= 0:
        return None
    b = brentq(mismatch, lo, hi)
    A0 = (V0 - V1) / (1 - np.exp(-b * (r1 - r0)))
    return V0 - A0, A0, b


class RKR(Pointwise):
    """A potential from the Rydberg–Klein–Rees inversion of a state's
    vibrational term values G(v) and rotational constants B(v).

    The RKR method gives the classical turning points r-(v) and r+(v) at the
    energy G(v), for v not necessarily an integer, as

        r± = √(f/g + f²) ± f,

    where, with the integrals from vmin (at which G = 0) to v,

        f = (r+ - r-)/2 = √(ħ²/2μ) ∫ dv' / √(G(v) - G(v')),
        g = (1/r- - 1/r+)/2 = √(2μ/ħ²) ∫ B(v') dv' / √(G(v) - G(v')).

    These invert the first-order semiclassical (WKB) quantisation of the
    levels, and are exact for a potential whose levels that quantisation gives
    exactly, such as the Morse potential. The integrands' singularity at
    v' = v is removed by the substitution v' = v - (v - vmin) s², and the
    integrals over s are done by Gauss–Legendre quadrature with n_quad points.

    G and B are functions of v (accepting arrays) giving cm-1, for the
    isotopologue of reduced mass mu (u). The turning points are found for
    n_points values of v between vmin and vmax, closer together near the
    minimum, and the potential between them is a cubic spline (see
    Pointwise). G and B describe only the levels from which they were found,
    and so vmax should be no higher than the highest of these; inside the
    turning point r-(vmax) the potential continues as an exponential wall,
    and beyond r+(vmax) it approaches De, by default G(vmax), exponentially.
    RKR.from_constants makes the functions from Dunham-type constants.
    """

    def __init__(
        self, G, B, mu, vmax, *, De=None, vmin=-0.5, n_points=None, n_quad=100
    ):
        if vmax <= vmin:
            raise ValueError("vmax must be greater than vmin")
        G_max = np.asarray(G(vmax), dtype=float).item()
        G_min = np.asarray(G(vmin), dtype=float).item()
        if abs(G_min) > 1e-9 * abs(G_max):
            raise ValueError(f"G(vmin) must be 0, not {G_min}")
        v_check = np.linspace(vmin, vmax, 2001)
        if np.any(np.diff(G(v_check)) <= 0):
            raise ValueError(
                f"G(v) does not increase all the way to vmax = {vmax}: lower vmax"
            )
        if np.any(B(v_check) <= 0):
            raise ValueError(f"B(v) is not positive all the way to vmax = {vmax}")
        if n_points is None:
            n_points = max(50, math.ceil(4 * (vmax - vmin)))
        t = np.linspace(0, 1, n_points + 1)[1:]
        v = vmin + (vmax - vmin) * t**2
        x, w = np.polynomial.legendre.leggauss(n_quad)
        s, w = (x + 1) / 2, w / 2
        vv = v[:, None]
        vp = vv - (vv - vmin) * s**2
        kernel = 2 * (vv - vmin) * s / np.sqrt(G(vv) - G(vp))
        f = math.sqrt(HBAR2_2 / mu) * np.sum(w * kernel, axis=1)
        g = math.sqrt(mu / HBAR2_2) * np.sum(w * B(vp) * kernel, axis=1)
        root = np.sqrt(f / g + f**2)
        r_minus, r_plus = root - f, root + f
        if np.any(np.diff(r_minus) >= 0) or np.any(np.diff(r_plus) <= 0):
            raise ValueError(
                f"The turning points do not move apart as v rises to vmax = {vmax}: "
                "lower vmax"
            )
        if r_minus[-1] <= 0:
            raise ValueError("The inner turning points reach r = 0: lower vmax")
        # A repulsive wall steepens as r falls; one that bends outwards is a
        # sign that G(v) or B(v) is unreliable at those energies.
        Gv = G(v)
        steepening = np.diff(np.diff(Gv) / np.diff(r_minus))
        bends = np.nonzero(steepening >= 0)[0]
        if bends.size:
            warnings.warn(
                f"The inner wall bends outwards above v = {v[bends[0] + 1]:.1f}, "
                f"which suggests that G(v) or B(v) is unreliable there: lower vmax",
                stacklevel=2,
            )
        if De is not None and De <= G_max:
            raise ValueError(f"De = {De} cm-1 is not above G(vmax) = {G_max:g} cm-1")
        re = math.sqrt(HBAR2_2 / (mu * np.asarray(B(vmin), dtype=float).item()))
        super().__init__(
            np.concatenate((r_minus[::-1], [re], r_plus)),
            np.concatenate((Gv[::-1], [0.0], Gv)),
            De=De,
        )
        self.mu, self.vmin, self.vmax = mu, vmin, vmax
        #: The values of v, their term values G(v) (cm-1), and the inner and
        #: outer turning points (Å) at those energies.
        self.v, self.G, self.r_minus, self.r_plus = v, Gv, r_minus, r_plus

    @classmethod
    def from_constants(
        cls,
        mu,
        *,
        we,
        Be,
        vmax,
        wexe=0.0,
        weye=0.0,
        weze=0.0,
        alpha_e=0.0,
        gamma_e=0.0,
        **kwargs,
    ):
        """The RKR potential for reduced mass mu (u) from the constants of the
        expansions G(v) = we x - wexe x² + weye x³ + weze x⁴ and
        B(v) = Be - alpha_e x + gamma_e x², with x = v + 1/2 (all in cm-1).
        Other keyword arguments, such as De, are passed to RKR."""

        def G(v):
            x = np.asarray(v) + 0.5
            return x * (we + x * (-wexe + x * (weye + x * weze)))

        def B(v):
            x = np.asarray(v) + 0.5
            return Be + x * (-alpha_e + x * gamma_e)

        return cls(G, B, mu, vmax, **kwargs)

    def __repr__(self):
        return f"RKR(vmax={self.vmax:g}, re={self.re:g}, De={self.De:g})"
