import math

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from vibronic import RKR, Molecule, Morse, Pointwise, State
from vibronic.units import HBAR2_2

MU_HCL = 0.97959254
MORSE = Morse.from_constants(MU_HCL, 1.27455, we=2990.9463, De=37241.3)

_x, _w = leggauss(200)
_THETA, _W = (_x + 1) * math.pi / 2, _w * math.pi / 2


def _orbit_average(p, E, f):
    """The classical time average of f(r) over the orbit of energy E in p."""
    r_minus, r_plus = p.turning_points(E)
    c, h = (r_plus + r_minus) / 2, (r_plus - r_minus) / 2
    r = c + h * np.cos(_THETA)
    dt = h * np.sin(_THETA) / np.sqrt(np.maximum(E - p(r), 1e-300))
    return np.sum(_W * dt * f(r)) / np.sum(_W * dt)


def morse_G(v):
    return MORSE.term_values(MU_HCL, v)


def morse_B(v):
    """B(v) as the classical average of ħ²/(2μr²), which RKR assumes."""
    out = []
    for E in np.atleast_1d(morse_G(v)).ravel():
        if E <= 0:
            out.append(HBAR2_2 / (MU_HCL * MORSE.re**2))
        else:
            out.append(HBAR2_2 / MU_HCL * _orbit_average(MORSE, E, lambda r: r**-2.0))
    return np.reshape(out, np.shape(v))


def wkb_v(p, mu, E):
    """The v for which the first-order WKB quantisation is satisfied at E."""
    r_minus, r_plus = p.turning_points(E)
    c, h = (r_plus + r_minus) / 2, (r_plus - r_minus) / 2
    r = c + h * np.cos(_THETA)
    k = np.sqrt(np.maximum(mu * (E - p(r)) / HBAR2_2, 0))
    return np.sum(_W * k * h * np.sin(_THETA)) / math.pi - 0.5


def test_inverts_morse_exactly():
    # First-order WKB quantisation gives the Morse levels exactly, so from them
    # and the classical B(v) the RKR method recovers the Morse turning points.
    p = RKR(morse_G, morse_B, MU_HCL, 20, De=MORSE.De)
    exact = np.array([MORSE.turning_points(E) for E in p.G])
    assert p.r_minus == pytest.approx(exact[:, 0], abs=1e-9)
    assert p.r_plus == pytest.approx(exact[:, 1], abs=1e-9)
    assert p.re == pytest.approx(MORSE.re, abs=1e-6)
    r = np.linspace(p.r_minus[-1], p.r_plus[-1], 1000)
    assert p(r) == pytest.approx(MORSE(r), abs=0.1)
    # And so its levels are the Morse levels, to within the effect of the
    # spline and the continuations beyond the last points.
    state = Molecule("(1H)(35Cl)", [State("X", potential=p)])["X"]
    G = np.array([level.G for level in state.levels[:21]])
    assert G == pytest.approx(morse_G(np.arange(21)), abs=0.05)


def test_width_depends_only_on_G():
    # r+ - r- = 2f depends on G(v) alone: B(v) only divides it between the walls.
    # So unphysical a B(v) also bends the inner wall outwards.
    with pytest.warns(UserWarning, match="bends outwards"):
        p = RKR(morse_G, lambda v: np.full(np.shape(v), 10.5), MU_HCL, 20)
    widths = np.array([np.diff(MORSE.turning_points(E))[0] for E in p.G])
    assert p.r_plus - p.r_minus == pytest.approx(widths, abs=1e-9)
    assert p.r_minus != pytest.approx([MORSE.turning_points(E)[0] for E in p.G])


def test_wkb_quantisation():
    # The RKR potential from published constants satisfies the first-order
    # WKB quantisation at the term values from which it was made.
    hcl = Molecule.load("HCl", potentials={"X": {"model": "rkr", "vmax": 10}})
    X, c = hcl["X"], hcl["X"].constants
    for v in (0, 3, 7, 10):
        x = v + 0.5
        G = x * (c["we"] + x * (-c["wexe"] + x * c["weye"]))
        assert wkb_v(X.potential, hcl.mu, G) == pytest.approx(v, abs=1e-6)


def test_heavy_molecule_levels():
    # For a heavy molecule the quantum levels of the RKR potential reproduce
    # the term values closely: the semiclassical approximation is good.
    i2 = Molecule.load("I2", potentials={"X": {"model": "rkr", "vmax": 50}})
    X, c = i2["X"], i2["X"].constants
    x = np.arange(49) + 0.5
    G = x * (c["we"] - x * c["wexe"])
    B = c["Be"] - c["alpha_e"] * x
    assert [level.G for level in X.levels[:49]] == pytest.approx(G, abs=0.15)
    assert [level.B for level in X.levels[:49]] == pytest.approx(B, rel=1e-3)
    assert X.asymptote == pytest.approx(i2.limits["I(2P3/2) + I(2P3/2)"])


def test_from_constants_matches_explicit_functions():
    a = RKR.from_constants(
        MU_HCL, we=2990.9, wexe=52.8, Be=10.59, alpha_e=0.307, vmax=8
    )
    b = RKR(
        lambda v: (v + 0.5) * (2990.9 - 52.8 * (v + 0.5)),
        lambda v: 10.59 - 0.307 * (v + 0.5),
        MU_HCL,
        8,
    )
    assert a.r_minus == pytest.approx(b.r_minus) and a.r_plus == pytest.approx(b.r_plus)
    # Without De, the potential stays at G(vmax) beyond the last turning point.
    assert a.De == pytest.approx(a.G[-1])
    assert a(10.0) == pytest.approx(a.G[-1])


def test_errors():
    kwargs = {"we": 2990.9, "wexe": 52.8, "Be": 10.59, "alpha_e": 0.307}
    with pytest.raises(ValueError, match="does not increase"):
        RKR.from_constants(MU_HCL, vmax=30, **kwargs)
    with pytest.raises(ValueError, match="not above G"):
        RKR.from_constants(MU_HCL, vmax=10, De=1000.0, **kwargs)
    with pytest.raises(ValueError, match="G\\(vmin\\) must be 0"):
        RKR(lambda v: np.asarray(v) + 1.0, lambda v: np.ones(np.shape(v)), MU_HCL, 5)
    with pytest.raises(ValueError, match="greater than vmin"):
        RKR.from_constants(MU_HCL, vmax=-1, **kwargs)


def test_inner_wall_that_bends_outwards_warns():
    with pytest.warns(UserWarning, match="bends outwards above v = 24"):
        Molecule.load("I2", potentials={"B": {"model": "rkr", "vmax": 30}})
    with pytest.warns(UserWarning, match="^State B: "):
        Molecule.load("I2", potentials={"B": {"model": "rkr", "vmax": 30}})


def test_states_share_their_limit():
    rkr = {"model": "rkr", "vmax": 20}
    n2 = Molecule.load("N2", potentials={"X": rkr, "A": rkr})
    assert n2["X"].asymptote == pytest.approx(n2.limits["N(4S) + N(4S)"])
    assert n2["A"].asymptote == pytest.approx(n2.limits["N(4S) + N(4S)"])
    assert "X model" in n2.summary()


def test_asymptote_from_D0():
    constants = {"we": 2990.9463, "wexe": 52.8186, "Be": 10.593416, "alpha_e": 0.307181}
    state = State("X", potential={"model": "rkr", "vmax": 10}, D0=35759.0, **constants)
    Molecule("(1H)(35Cl)", [state])
    G0 = 0.5 * 2990.9463 - 0.25 * 52.8186
    assert state.potential.De == pytest.approx(35759.0 + G0)


def test_pointwise_inner_wall():
    # Through points on a Morse curve, the exponential through the first three
    # continues the wall closely; the points are available for drawing.
    r = np.linspace(0.95, 3.0, 206)
    p = Pointwise(r, MORSE(r), De=MORSE.De)
    assert p.r_points == pytest.approx(r)
    # (shifted by the spline's minimum, which lies between two points)
    assert p.V_points == pytest.approx(MORSE(r), abs=1e-3)
    # Within 0.5% to 0.05 Å inside the first point (and 1% to 0.1 Å).
    for inside in (0.94, 0.93, 0.9):
        assert p(inside) == pytest.approx(MORSE(inside), rel=0.005)
