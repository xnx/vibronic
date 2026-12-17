import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D
from matplotlib.text import Annotation

from vibronic import Diagram, Molecule, Transition, units


@pytest.fixture(scope="module")
def i2():
    return Molecule.load("I2")


def test_axis_labels():
    fig, ax = plt.subplots()
    Diagram(ax, energy_unit="eV", length_unit="pm")
    assert ax.get_xlabel() == "$r$ / pm"
    assert ax.get_ylabel() == "$E$ / eV"
    ax.set_xlabel("mine")
    Diagram(ax)
    assert ax.get_xlabel() == "mine"
    with pytest.raises(ValueError):
        Diagram(ax, energy_unit="J")


def test_units_and_zero(i2):
    fig, ax = plt.subplots()
    d = Diagram(ax, energy_unit="eV", length_unit="pm", zero=1000.0)
    (line,) = d.potential(i2["X"])
    x, y = line.get_data()
    p = i2["X"].potential
    assert y == pytest.approx((p(x * units.pm) - 1000.0) / units.eV)
    # The curve starts on the inner wall at the asymptote.
    assert y[0] == pytest.approx((p.De - 1000.0) / units.eV)


def test_levels(i2):
    fig, ax = plt.subplots()
    d = Diagram(ax)
    lines = d.levels(i2["B"], v=[0, 5])
    assert isinstance(lines, LineCollection)
    segments = lines.get_segments()
    assert len(segments) == 2
    (x0, y0), (x1, y1) = segments[1]
    level = i2["B"][5]
    assert y0 == y1 == pytest.approx(level.E)
    assert (x0, x1) == pytest.approx(level.turning_points)
    assert len(d.levels(i2["X"]).get_segments()) == len(i2["X"])


def test_wavefunction(i2):
    fig, ax = plt.subplots()
    d = Diagram(ax)
    X0 = i2["X"][0]
    artists = d.wavefunction(X0, i2["B"][20], fill=("red", "blue"))
    lines = [a for a in artists if isinstance(a, Line2D)]
    assert len(lines) == 2 and len(artists) == 6
    # One scale for the figure: 0.08 of X's well depth at the peak of its v = 0.
    x, y = lines[0].get_data()
    assert np.max(y) - X0.E == pytest.approx(0.08 * i2["X"].potential.De, rel=1e-3)
    assert lines[0].get_color() != lines[1].get_color()
    densities = d.wavefunction(X0, kind="density", scale=2, color="k")
    assert densities[0].get_color() == "k"
    with pytest.raises(ValueError):
        d.wavefunction(X0, kind="amplitude")


def test_transition(i2):
    fig, ax = plt.subplots()
    d = Diagram(ax)
    X, B = i2["X"], i2["B"]
    t = Transition(X[0], B[30])
    arrow, text = d.transition(
        X[0], B[30], label="{wavelength:.1f} nm", label_side="left"
    )
    assert isinstance(arrow, Annotation) and isinstance(text, Annotation)
    assert arrow.xy == pytest.approx((t.r_centroid, B[30].E))
    assert arrow.xyann == pytest.approx((t.r_centroid, X[0].E))
    assert text.get_text() == f"{t.wavelength:.1f} nm"
    assert text.get_horizontalalignment() == "right"
    (arrow,) = d.transition(B[0], X[3], at=3.0, color="g")
    assert arrow.xy[0] == 3.0
    with pytest.raises(ValueError):
        d.transition(X[0], B[0], label="x", label_side="up")


def test_franck_condon(i2):
    fig, (ax, ax_fc) = plt.subplots(1, 2, sharey=True)
    d = Diagram(ax)
    bars = d.franck_condon(i2["X"][0], i2["B"], ax=ax_fc)
    assert isinstance(bars, BarContainer)
    widths = [bar.get_width() for bar in bars]
    assert widths == pytest.approx(i2.franck_condon_factors("X", "B")[0])
    assert ax_fc.get_xlabel()


def test_label(i2):
    fig, ax = plt.subplots()
    d = Diagram(ax)
    X, B = i2["X"], i2["B"]
    (state_label,) = d.label(X)
    assert state_label.get_text() == X.label
    # Beside the outer wall at half the well depth.
    E = 0.5 * X.potential.De
    assert state_label.xy == pytest.approx((X.potential.turning_points(E)[1], E))
    (b,) = d.label(B, where="minimum")
    assert b.xy == pytest.approx((B.potential.re, B.Te))
    # A level's label clears its wavefunction, once that has been drawn.
    (before,) = d.label(B[10], text="$v' = {v}$")
    assert before.get_text() == "$v' = 10$"
    d.wavefunction(B[10])
    (after,) = d.label(B[10])
    assert after.xy[0] > before.xy[0]
    with pytest.raises(TypeError):
        d.label("X")


def test_points(i2):
    fig, ax = plt.subplots()
    d = Diagram(ax)
    rkr = Molecule.load("I2", potentials={"X": {"model": "rkr", "vmax": 20}})
    (line,) = d.points(rkr["X"])
    x, y = line.get_data()
    p = rkr["X"].potential
    assert x == pytest.approx(p.r_points) and y == pytest.approx(p.V_points)
    assert line.get_linestyle() == "None"
    with pytest.raises(TypeError, match="no points"):
        d.points(i2["X"])
