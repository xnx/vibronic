import numpy as np
import pytest

from vibronic import Molecule, Morse, State, Transition, dvr, reduced_mass, term_label


@pytest.fixture(scope="module")
def hcl():
    return Molecule.load("HCl")


@pytest.fixture(scope="module")
def i2():
    return Molecule.load("I2")


def test_reduced_mass():
    assert reduced_mass("(1H)(35Cl)") == pytest.approx(0.97959254, abs=1e-8)
    assert reduced_mass("(14N)2") == pytest.approx(7.00153700, abs=1e-8)
    assert reduced_mass("D(35Cl)") == pytest.approx(reduced_mass("(2H)(35Cl)"))
    with pytest.raises(ValueError, match="isotope"):
        reduced_mass("HCl")
    with pytest.raises(ValueError, match="diatomic"):
        reduced_mass("(1H)2(16O)")


def test_term_label():
    assert term_label("X(1SIGMA+g)") == r"$X\,{}^{1}\Sigma^{+}_\mathrm{g}$"
    assert term_label("A(3PI)") == r"$A\,{}^{3}\Pi$"
    assert term_label("b'(1SIGMA-u)") == r"$b'\,{}^{1}\Sigma^{-}_\mathrm{u}$"


def test_bundled():
    assert {"HCl", "I2", "N2", "O2"} <= set(Molecule.bundled())
    with pytest.raises(ValueError, match="No bundled molecule"):
        Molecule.load("XYZ")


@pytest.mark.parametrize("name", ["HCl", "I2", "N2", "O2"])
def test_levels_match_exact_morse(name):
    molecule = Molecule.load(name)
    for state in molecule:
        p = state.potential
        G = np.array([level.G for level in state])
        exact = p.term_values(molecule.mu, np.arange(len(G)))
        # Every bound level is found but at most the top one, within a
        # few cm-1 of the asymptote; all are correct to 1e-5 cm-1 and all but
        # the top two to 1e-8 cm-1.
        assert len(G) >= p.vmax(molecule.mu)
        assert G == pytest.approx(exact, abs=1e-5)
        assert G[:-2] == pytest.approx(exact[:-2], abs=1e-8)
        # So are the wavefunctions, with the same sign.
        v = len(G) // 2
        exact = p.wavefunction(molecule.mu, v, molecule.r)
        assert state[v].psi_grid == pytest.approx(exact, abs=1e-6 * np.abs(exact).max())


def test_sinc_interpolation(hcl):
    level = hcl["X"][10]
    r = np.linspace(1.0, 2.0, 777)
    exact = hcl["X"].potential.wavefunction(hcl.mu, 10, r)
    assert level.psi(r) == pytest.approx(exact, abs=1e-6)


def test_rmax_finds_the_top_level():
    # The last level of HCl, 9.6 cm-1 below the limit, extends beyond the grid
    # by default, and is found on a longer one.
    hcl = Molecule.load("HCl")
    vmax = hcl["X"].potential.vmax(hcl.mu)
    assert len(hcl["X"]) == vmax
    longer = Molecule.load("HCl", rmax=15.0)
    assert len(longer["X"]) == vmax + 1
    top = longer["X"][vmax]
    exact = longer["X"].potential.term_values(longer.mu, vmax)
    assert top.G == pytest.approx(exact, abs=1e-4)


def test_shared_limit():
    n2 = Molecule.load("N2")
    assert n2["X"].asymptote == pytest.approx(n2.limits["N(4S) + N(4S)"])
    assert n2["A"].asymptote == pytest.approx(n2.limits["N(4S) + N(4S)"])


def test_using_override():
    # Fitted to we and wexe, the Morse potential has the published wexe, but
    # not the published dissociation limit.
    hcl = Molecule.load("HCl", using=("we", "wexe"))
    p = hcl["X"].potential
    assert p.wexe(hcl.mu) == pytest.approx(52.8186)
    assert hcl["X"].asymptote == pytest.approx(2990.9463**2 / (4 * 52.8186))
    by_state = Molecule.load("HCl", using={"X": ["we", "wexe"]})
    assert by_state["X"].potential.a == pytest.approx(p.a)


def test_d0():
    # A Morse potential with the published D0 has De - G(0) = D0.
    morse = {"model": "morse", "using": ["we", "D0"]}
    state = State("X", potential=morse, re=1.27455, we=2990.9463, D0=35759.0)
    Molecule("(1H)(35Cl)", [state])
    assert state.potential.De - state[0].G == pytest.approx(35759.0)


def test_isotopologue(hcl):
    dcl = hcl.with_isotopologue("(2H)(35Cl)")
    assert dcl["X"].potential is hcl["X"].potential
    ratio = hcl.mu / dcl.mu
    p = dcl["X"].potential
    assert p.we(dcl.mu) == pytest.approx(p.we(hcl.mu) * ratio**0.5)
    G = np.array([level.G for level in dcl["X"]])
    assert G == pytest.approx(p.term_values(dcl.mu, np.arange(len(G))), abs=1e-5)
    assert len(dcl["X"]) > len(hcl["X"])
    assert Molecule.load("HCl", "(2H)(35Cl)")["X"].potential.a == pytest.approx(p.a)


def morse(*using):
    return {"model": "morse", "using": list(using)}


def test_state_validation():
    with pytest.raises(ValueError, match="give a potential"):
        State("X", re=1.0, we=1.0)
    with pytest.raises(TypeError, match="must be a Potential or a dict"):
        State("X", potential="morse", re=1.0, we=1.0)
    with pytest.raises(ValueError, match="model must be one of"):
        State("X", potential={"model": "lennard-jones"}, re=1.0)
    with pytest.raises(ValueError, match="unknown options"):
        State("X", potential={"model": "morse", "vmax": 3}, re=1.0)
    with pytest.raises(ValueError, match="needs re"):
        State("X", potential=morse("we", "wexe"), we=1.0, wexe=0.01)
    with pytest.raises(ValueError, match="using"):
        State("X", potential={"model": "morse"}, re=1.0, we=1.0, wexe=0.01)
    with pytest.raises(ValueError, match="not given"):
        State("X", potential=morse("we", "wexe"), re=1.0, we=1.0)
    with pytest.raises(ValueError, match="only one"):
        State("X", potential=morse("limit", "D0"), re=1.0, D0=1.0, limit="A + B")
    with pytest.raises(TypeError, match="Unknown constants"):
        State("X", potential={"model": "harmonic"}, re=1.0, we=1.0, omega=1.0)
    with pytest.raises(ValueError, match="needs vmax"):
        State("X", potential={"model": "rkr"}, we=1.0, Be=1.0)
    with pytest.raises(ValueError, match="needs Be"):
        State("X", potential={"model": "rkr", "vmax": 3}, we=1.0)
    with pytest.raises(ValueError, match="no dissociation limit"):
        state = State(
            "X", potential=morse("we", "limit"), re=1.0, we=1.0, limit="A + B"
        )
        Molecule("(1H)(35Cl)", [state])


def test_explicit_potential_must_reach_its_limit():
    state = State("X", potential=Morse(1.27, 37000.0, 1.9), limit="H + Cl")
    with pytest.raises(ValueError, match="goes to"):
        Molecule("(1H)(35Cl)", [state], limits={"H + Cl": 37241.3})


def test_transition(i2):
    X, B = i2["X"], i2["B"]
    t = Transition(X[0], B[30])
    assert t.wavenumber == pytest.approx(B[30].E - X[0].E)
    assert t.wavelength == pytest.approx(1e7 / t.wavenumber)
    assert Transition(B[30], X[0]).wavenumber == pytest.approx(-t.wavenumber)
    assert t.franck_condon_factor == pytest.approx(
        i2.franck_condon_factors(X, B)[0, 30]
    )
    # The r-centroid lies between the two levels' turning points.
    assert X[0].turning_points[0] < t.r_centroid < B[30].turning_points[1]
    # The model's 0-0 band against the measured one (Huber and Herzberg).
    assert Transition(X[0], B[0]).wavenumber == pytest.approx(15724.57, abs=0.5)


def test_franck_condon_sums(i2):
    fcf = i2.franck_condon_factors("X", "B")
    # From v'' = 0, some intensity goes to the continuum above B's limit.
    assert 0.5 < fcf[0].sum() < 1
    # Over every eigenstate of B on the grid, bound or not, the sum is 1.
    r, B = i2.r, i2["B"]
    _, psi_all = dvr.solve(r, B.potential(r), i2.mu, np.inf, edge=None)
    overlaps = i2["X"][0].psi_grid @ psi_all * (r[1] - r[0])
    assert np.sum(overlaps**2) == pytest.approx(1, abs=1e-10)


def test_same_potential_is_diagonal():
    p = Morse(1.2, 30000.0, 2.0)
    m = Molecule(
        "(1H)(35Cl)", [State("X", potential=p), State("Y", potential=p, Te=1e4)]
    )
    assert m.franck_condon_factors("X", "Y") == pytest.approx(
        np.eye(len(m["X"])), abs=1e-10
    )
    assert Transition(m["X"][3], m["Y"][3]).r_centroid == pytest.approx(
        m["X"][3].mean_r
    )


def test_rotation(hcl):
    X = hcl["X"]
    J0, J1 = X.solve(0)[0], X.solve(1)[0]
    # E(J=1) - E(J=0) = 2 B_v, less a little centrifugal distortion.
    assert (J1.G - J0.G) / 2 == pytest.approx(J0.B, rel=1e-3)
    assert J1.turning_points[1] > J0.turning_points[1]


def test_summary(i2):
    text = i2.summary()
    assert "(127I)2" in text and "X published" in text and "B model" in text


def test_load_path(tmp_path):
    path = tmp_path / "hcl.toml"
    path.write_text(
        'isotopologue = "(1H)(35Cl)"\n'
        "[states.X]\n"
        "re = 1.27455\nwe = 2990.9463\nwexe = 52.8186\n"
        'potential = { model = "morse", using = ["we", "wexe"] }\n'
    )
    # 28 bound levels, of which the last, 34 cm-1 below the limit, is found.
    assert len(Molecule.load(path, rmax=12.0)["X"]) == 28
    path.write_text('isotopologue = "(1H)(35Cl)"\ncolour = "red"\n')
    with pytest.raises(ValueError, match="Unknown keys"):
        Molecule.load(path)
