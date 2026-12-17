import math

import numpy as np
import pytest
from scipy.integrate import simpson

from vibronic import Harmonic, Morse, Pointwise, Potential, units

MU_HCL = 1.0078250322 * 34.968852694 / (1.0078250322 + 34.968852694)
MU_I2 = 126.904473 / 2


def test_hbar2_2():
    # h / (8 pi^2 c u), the constant B = HBAR2_2 / (mu r^2).
    assert units.HBAR2_2 == pytest.approx(16.857629, abs=1e-6)
    # The rotational constant of H35Cl from its equilibrium bond length.
    assert units.HBAR2_2 / (MU_HCL * 1.274552**2) == pytest.approx(10.593416, abs=2e-4)


def test_energy_units():
    assert units.eV == pytest.approx(8065.544, abs=1e-3)
    assert units.kJ_mol == pytest.approx(83.5935, abs=1e-4)
    assert units.hartree == pytest.approx(219474.6314, abs=1e-3)


def test_morse_from_constants():
    m = Morse.from_constants(MU_HCL, 1.27455, we=2990.9463, wexe=52.8186)
    assert m.we(MU_HCL) == pytest.approx(2990.9463)
    assert m.wexe(MU_HCL) == pytest.approx(52.8186)
    assert m.De == pytest.approx(2990.9463**2 / (4 * 52.8186))
    # The same potential from the other pairs of constants.
    for kwargs in ({"we": 2990.9463, "De": m.De}, {"wexe": 52.8186, "De": m.De}):
        other = Morse.from_constants(MU_HCL, 1.27455, **kwargs)
        assert other.a == pytest.approx(m.a)
    # lambda = 2 De / we.
    assert m.lam(MU_HCL) == pytest.approx(2 * m.De / m.we(MU_HCL))


@pytest.mark.parametrize("kwargs", [{"we": 1.0}, {"we": 1.0, "wexe": 1.0, "De": 1.0}])
def test_morse_from_constants_needs_two(kwargs):
    with pytest.raises(ValueError):
        Morse.from_constants(1.0, 1.0, **kwargs)


def test_morse_turning_points():
    m = Morse(1.2, 30000.0, 2.0)
    for E in (100.0, 15000.0, 29999.0):
        r_minus, r_plus = m.turning_points(E)
        assert r_minus < m.re < r_plus
        assert m(r_minus) == pytest.approx(E)
        assert m(r_plus) == pytest.approx(E)
        # The general method, which finds them numerically, agrees.
        assert Potential.turning_points(m, E) == pytest.approx((r_minus, r_plus))
    assert math.isinf(m.turning_points(30000.0)[1])


@pytest.mark.parametrize(
    "mu, we, wexe, re, vs",
    [
        (MU_HCL, 2990.9463, 52.8186, 1.27455, (0, 10, 25)),
        (MU_I2, 214.502, 0.6147, 2.6663, (0, 100)),
    ],
)
def test_morse_wavefunctions_normalised(mu, we, wexe, re, vs):
    # For I2, lambda = 174: the wavefunctions overflow unless computed as logarithms.
    m = Morse.from_constants(mu, re, we=we, wexe=wexe)
    r = np.linspace(re - 1.5 / m.a, re + 30 / m.a, 200001)
    psis = [m.wavefunction(mu, v, r) for v in vs]
    for i, psi in enumerate(psis):
        assert np.all(np.isfinite(psi))
        assert simpson(psi**2, x=r) == pytest.approx(1, abs=1e-6)
        # Positive at large r, the package's sign convention.
        assert psi[np.nonzero(np.abs(psi) > 1e-3 * np.abs(psi).max())[0][-1]] > 0
        for other in psis[:i]:
            assert simpson(psi * other, x=r) == pytest.approx(0, abs=1e-6)


def test_morse_wavefunction_bounds():
    m = Morse.from_constants(MU_HCL, 1.27455, we=2990.9463, wexe=52.8186)
    with pytest.raises(ValueError):
        m.wavefunction(MU_HCL, m.vmax(MU_HCL) + 1, [1.0])


def test_harmonic():
    h = Harmonic.from_constants(MU_HCL, 1.27455, 2990.9463)
    assert h.we(MU_HCL) == pytest.approx(2990.9463)
    assert h.term_values(MU_HCL, [0, 1]) == pytest.approx(
        [2990.9463 / 2, 1.5 * 2990.9463]
    )
    r = np.linspace(0, 2.6, 100001)
    for v in (0, 1, 7):
        psi = h.wavefunction(MU_HCL, v, r)
        assert simpson(psi**2, x=r) == pytest.approx(1, abs=1e-8)
    # The recurrence stays finite and normalised far beyond where the Hermite
    # polynomials' coefficients and normalisation constants overflow.
    alpha = h.length_scale(MU_HCL)
    r = h.re + alpha * np.linspace(-30, 30, 200001)
    psi = h.wavefunction(MU_HCL, 300, r)
    assert simpson(psi**2, x=r) == pytest.approx(1, abs=1e-6)
    # The ground state's classical amplitude, which is the length scale.
    assert h.turning_points(h.term_values(MU_HCL, 0))[1] - h.re == pytest.approx(alpha)


def test_pointwise_follows_morse():
    m = Morse(1.2, 30000.0, 2.0)
    r = np.linspace(0.9, 4.0, 300)
    p = Pointwise(r, m(r) - 5000.0, De=m.De)
    assert p.re == pytest.approx(m.re, abs=1e-5)
    fine = np.linspace(0.95, 3.9, 1000)
    assert p(fine) == pytest.approx(m(fine), abs=0.5)
    # Continuous where the spline meets its extrapolations.
    for edge in (r[0], r[-1]):
        assert p(edge - 1e-9) == pytest.approx(p(edge + 1e-9), abs=1e-3)
    # The inner wall keeps rising, and the potential approaches De outside.
    assert p(0.5) > p(0.8) > p(0.9)
    assert p(4.0) < p(6.0) < m.De


def test_pointwise_validation():
    with pytest.raises(ValueError):
        Pointwise([1, 2, 3], [3, 1, 2])
    with pytest.raises(ValueError):
        Pointwise([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])  # no minimum inside
