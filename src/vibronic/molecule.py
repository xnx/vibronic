"""Diatomic molecules, their electronic states and levels, and transitions.

A Molecule is one isotopologue, such as (1H)(35Cl), with one or more electronic
states. Each State has a potential energy curve, which, in the Born–Oppenheimer
approximation, is the same for every isotopologue, and its levels, which are
not: they are found, for the Molecule's reduced mass, on a grid of
internuclear separations shared by all of its states, so that the overlap of
two levels of different states is a sum over the same points.

Energies are in cm-1, measured from the minimum of the potential of the
lowest state; lengths are in Å; masses are in u.
"""

import math
import tomllib
import warnings
from importlib import resources

import numpy as np
from pyvalem.formula import Formula
from pyvalem.states import MolecularTermSymbol

from . import dvr
from .potentials import RKR, Harmonic, Morse, Potential
from .units import HBAR2_2

#: The published constants that a State takes (cm-1, except re in Å).
CONSTANTS = (
    "re",
    "we",
    "wexe",
    "weye",
    "weze",
    "Be",
    "alpha_e",
    "gamma_e",
    "D0",
    "well_depth",
)

#: The models from which a State's potential can be made from its constants.
MODELS = {"morse": Morse, "harmonic": Harmonic, "rkr": RKR}

# The options of each model.
_SPEC_KEYS = {
    "morse": {"model", "using"},
    "harmonic": {"model", "using"},
    "rkr": {"model", "vmax"},
}

# What may define a Morse potential, besides re: two of these.
_MORSE_USING = {"we", "wexe", "limit", "D0", "well_depth"}
_DEPTHS = {"limit", "D0", "well_depth"}

# The constants from which an RKR potential is made, when given.
_RKR_CONSTANTS = ("we", "wexe", "weye", "weze", "Be", "alpha_e", "gamma_e")

_GREEK = {"Σ": r"\Sigma", "Π": r"\Pi", "Δ": r"\Delta", "Φ": r"\Phi", "Γ": r"\Gamma"}


def reduced_mass(isotopologue):
    """The reduced mass (u) of a diatomic isotopologue such as "(1H)(35Cl)"."""
    stoich = Formula(isotopologue).atom_stoich
    if sum(stoich.values()) != 2:
        raise ValueError(f"{isotopologue!r} is not a diatomic molecule")
    masses = []
    for atom, n in stoich.items():
        if not atom[0].isdigit():
            raise ValueError(
                f"Give the isotope of each atom in {isotopologue!r}, as in (1H)(35Cl)"
            )
        masses += [Formula(f"({atom})").mass] * n
    m1, m2 = masses
    return m1 * m2 / (m1 + m2)


def term_label(term):
    """A Matplotlib mathtext label for a molecular term symbol such as
    "X(1SIGMA+g)", parsed by pyvalem: the state's letter, a thin space, the
    term symbol, and g or u upright."""
    t = MolecularTermSymbol(term)
    letter, rest = _GREEK[t.irrep[0]], t.irrep[1:]
    s = rf"{{}}^{{{t.Smult}}}{letter}"
    reflection = "".join(c for c in rest if c in "+-")
    parity = "".join(c for c in rest if c in "gu")
    if reflection:
        s += f"^{{{reflection}}}"
    if parity:
        s += rf"_\mathrm{{{parity}}}"
    if t.term_label:
        s = rf"{t.term_label}\,{s}"
    return f"${s}$"


class Level:
    """A level of a State: its vibrational quantum number v, rotational quantum
    number J, term value G (cm-1 above the state's minimum) and wavefunction."""

    def __init__(self, state, v, J, G, psi_grid):
        self.state, self.v, self.J, self.G = state, v, J, float(G)
        self.psi_grid = psi_grid

    def __repr__(self):
        J = f", J={self.J}" if self.J else ""
        return f"Level({self.state.key}, v={self.v}{J}, E={self.E:.4f})"

    @property
    def E(self):
        """The energy, cm-1, above the minimum of the molecule's lowest state."""
        return self.state.Te + self.G

    @property
    def molecule(self):
        return self.state.molecule

    def psi(self, r=None):
        """The wavefunction, Å^-1/2, at the grid points or, by sinc
        interpolation, at the points r (Å)."""
        if r is None:
            return self.psi_grid
        return dvr.interpolate(self.molecule.r, self.psi_grid, r)

    def expectation(self, f):
        """The expectation value of the function f(r)."""
        r = self.molecule.r
        return float(np.sum(self.psi_grid**2 * f(r)) * (r[1] - r[0]))

    @property
    def mean_r(self):
        """The mean internuclear separation, <r>, Å."""
        return self.expectation(lambda r: r)

    @property
    def B(self):
        """The rotational constant, B_v = (ħ²/2μ) <1/r²>, cm-1."""
        return HBAR2_2 / self.molecule.mu * self.expectation(lambda r: r**-2.0)

    @property
    def turning_points(self):
        """The classical turning points (r-, r+), Å."""
        return self.state.effective_potential(self.J).turning_points(self.G)


class _Effective(Potential):
    """A potential plus the centrifugal term of rotational quantum number J."""

    def __init__(self, potential, mu, J):
        self.potential, self.re, self.De = potential, potential.re, potential.De
        self._c = HBAR2_2 * J * (J + 1) / mu

    def __call__(self, r):
        return self.potential(r) + self._c / np.asarray(r) ** 2


class State:
    """An electronic state: its potential energy curve, the energy of its
    minimum (Te, cm-1), its term symbol and its published constants.

    potential is either a Potential or a dictionary naming a model and its
    options, from which the potential is made from the state's constants,
    which are those of the molecule's reference isotopologue:

    {"model": "morse", "using": [two names]}
        A Morse potential with the published re and two of we, wexe and one
        form of the well depth: "limit" (the name of the molecule's
        dissociation limit to which the state goes), "D0" (the energy from the
        state's v = 0 level to its limit) or "well_depth" (from its minimum).
    {"model": "harmonic"}
        A harmonic potential with the published re and we.
    {"model": "rkr", "vmax": v}
        The RKR potential from G(v) and B(v) up to vmax, made from whichever of
        we, wexe, weye, weze, Be, alpha_e and gamma_e are given (we and Be at
        least). Its asymptote is the state's limit, else its well_depth, else
        its D0 + G(0); with none of these the potential stays at G(vmax)
        beyond the last turning point.

    Constants that the model does not use are kept for comparison with the
    model's (see Molecule.summary).
    """

    def __init__(
        self,
        key,
        *,
        Te=0.0,
        term=None,
        label=None,
        potential=None,
        limit=None,
        source=None,
        **constants,
    ):
        unknown = set(constants) - set(CONSTANTS)
        if unknown:
            raise TypeError(f"Unknown constants for state {key}: {sorted(unknown)}")
        self.key, self.Te, self.term, self.limit, self.source = (
            key,
            float(Te),
            term,
            limit,
            source,
        )
        self.label = label if label is not None else (term_label(term) if term else key)
        self.constants = {k: float(v) for k, v in constants.items() if v is not None}
        self.spec = None
        if isinstance(potential, Potential):
            self.potential = potential
        elif isinstance(potential, dict):
            self.potential, self.spec = None, dict(potential)
            self._check_spec()
        elif potential is None:
            raise ValueError(
                f"State {key}: give a potential, either a Potential or a model, such "
                "as {'model': 'morse', 'using': ['we', 'wexe']}"
            )
        else:
            raise TypeError(f"State {key}: potential must be a Potential or a dict")
        self.molecule = None
        self._levels = {}

    def __repr__(self):
        return f"State({self.key}, Te={self.Te:g}, {self.potential!r})"

    def _check_spec(self):
        key, spec, c = self.key, self.spec, self.constants
        model = spec.get("model")
        if model not in MODELS:
            raise ValueError(f"State {key}: model must be one of {sorted(MODELS)}")
        extra = set(spec) - _SPEC_KEYS[model]
        if extra:
            raise ValueError(
                f"State {key}: unknown options for {model}: {sorted(extra)}"
            )
        if model in ("morse", "harmonic") and "re" not in c:
            raise ValueError(f"State {key}: a {model} model needs re")
        if model == "harmonic":
            if tuple(spec.get("using", ("we",))) != ("we",):
                raise ValueError(f"State {key}: a harmonic model uses ['we'] only")
            spec["using"] = ("we",)
        elif model == "morse":
            using = spec.get("using")
            if using is None or len(using) != 2 or not set(using) <= _MORSE_USING:
                raise ValueError(
                    f"State {key}: a Morse model needs `using` two of "
                    f"{sorted(_MORSE_USING)}"
                )
            spec["using"] = tuple(using)
            if len(set(using) & _DEPTHS) > 1:
                raise ValueError(f"State {key}: use only one of {sorted(_DEPTHS)}")
            if "D0" in using and "we" not in using:
                raise ValueError(f"State {key}: D0 can be used only with we")
        else:
            if "vmax" not in spec:
                raise ValueError(f"State {key}: an RKR model needs vmax")
            spec["using"] = tuple(name for name in _RKR_CONSTANTS if name in c)
            for name in ("we", "Be"):
                if name not in c:
                    raise ValueError(f"State {key}: an RKR model needs {name}")
        for name in spec["using"]:
            if name == "limit":
                if self.limit is None:
                    raise ValueError(f"State {key}: `using` limit, but no limit given")
            elif name not in c:
                raise ValueError(f"State {key}: `using` {name}, which is not given")

    def _attach(self, molecule):
        if self.molecule is not None:
            raise ValueError(f"State {self.key} already belongs to a Molecule")
        self.molecule = molecule
        if self.limit is not None and self.limit not in molecule.limits:
            raise ValueError(f"State {self.key}: no dissociation limit {self.limit!r}")
        if self.potential is None:
            self.potential = self._build(molecule.mu_reference, molecule.limits)
        elif self.limit is not None:
            asymptote = self.Te + self.potential.De
            if not math.isclose(asymptote, molecule.limits[self.limit], abs_tol=0.5):
                raise ValueError(
                    f"State {self.key} goes to {asymptote:g} cm-1, not to its limit "
                    f"{self.limit!r} at {molecule.limits[self.limit]:g} cm-1"
                )

    def _build(self, mu, limits):
        c, model, using = self.constants, self.spec["model"], self.spec["using"]
        if model == "harmonic":
            return Harmonic.from_constants(mu, c["re"], c["we"])
        if model == "rkr":
            if self.limit is not None:
                De = limits[self.limit] - self.Te
            elif "well_depth" in c:
                De = c["well_depth"]
            elif "D0" in c:
                x = 0.5
                G0 = x * (
                    c["we"]
                    + x
                    * (
                        -c.get("wexe", 0)
                        + x * (c.get("weye", 0) + x * c.get("weze", 0))
                    )
                )
                De = c["D0"] + G0
            else:
                De = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                potential = RKR.from_constants(
                    mu, vmax=self.spec["vmax"], De=De, **{k: c[k] for k in using}
                )
            for w in caught:
                warnings.warn(
                    f"State {self.key}: {w.message}", w.category, stacklevel=4
                )
            return potential
        args = {name: c.get(name) for name in ("we", "wexe") if name in using}
        if "limit" in using:
            args["De"] = limits[self.limit] - self.Te
        elif "well_depth" in using:
            args["De"] = c["well_depth"]
        elif "D0" in using:
            # De - G(0) = D0, with G(0) = we/2 - we²/(16 De) for a Morse potential.
            s = c["D0"] + c["we"] / 2
            args["De"] = (s + math.sqrt(s**2 - c["we"] ** 2 / 4)) / 2
        return Morse.from_constants(mu, c["re"], **args)

    def _copy(self):
        """An unattached copy with the same potential, for another isotopologue."""
        state = State(
            self.key,
            Te=self.Te,
            term=self.term,
            label=self.label,
            potential=self.potential,
            limit=self.limit,
            source=self.source,
            **self.constants,
        )
        state.spec = self.spec
        return state

    def _need_molecule(self):
        if self.molecule is None:
            raise ValueError(f"State {self.key} is not part of a Molecule")
        return self.molecule

    def effective_potential(self, J=0):
        """The potential plus the centrifugal term for rotational level J."""
        if J == 0:
            return self.potential
        return _Effective(self.potential, self._need_molecule().mu, J)

    def solve(self, J=0):
        """The bound levels of rotational quantum number J, as a list of Level.

        They are found on the molecule's grid, below both the state's
        asymptote (or, for a harmonic potential, its top) and the effective
        potential at the end of the grid; a level whose wavefunction has not
        decayed by the end of the grid is left out, with any above it.
        """
        if J not in self._levels:
            molecule = self._need_molecule()
            r, mu = molecule.r, molecule.mu
            V = self.effective_potential(J)(r)
            Emax = min(self.potential.top(mu), V[-1])
            G, psi = dvr.solve(r, V, mu, Emax)
            self._levels[J] = [
                Level(self, v, J, G[v], psi[:, v]) for v in range(len(G))
            ]
        return self._levels[J]

    @property
    def levels(self):
        """The bound vibrational levels, J = 0."""
        return self.solve(0)

    def __getitem__(self, v):
        return self.levels[v]

    def __len__(self):
        return len(self.levels)

    def __iter__(self):
        return iter(self.levels)

    @property
    def vmax(self):
        """The highest vibrational quantum number found."""
        return len(self.levels) - 1

    @property
    def asymptote(self):
        """The energy of the state's dissociation limit (cm-1), Te + De."""
        return self.Te + self.potential.De


class Transition:
    """A transition from the level initial to the level final, of the same
    molecule: absorption if final lies above initial, emission if below."""

    def __init__(self, initial, final):
        if initial.molecule is not final.molecule:
            raise ValueError("The levels of a Transition must be of the same Molecule")
        self.initial, self.final = initial, final

    def __repr__(self):
        return (
            f"Transition({self.initial.state.key} v={self.initial.v} → "
            f"{self.final.state.key} v={self.final.v}, {self.wavenumber:.4f} cm-1)"
        )

    @property
    def wavenumber(self):
        """final.E - initial.E, cm-1: positive for absorption."""
        return self.final.E - self.initial.E

    @property
    def wavelength(self):
        """The wavelength in vacuum, nm."""
        return 1e7 / abs(self.wavenumber)

    @property
    def overlap(self):
        """The vibrational overlap integral, <final|initial>."""
        r = self.initial.molecule.r
        return float(self.initial.psi_grid @ self.final.psi_grid * (r[1] - r[0]))

    @property
    def franck_condon_factor(self):
        """The Franck–Condon factor, |<final|initial>|²."""
        return self.overlap**2

    @property
    def r_centroid(self):
        """The r-centroid, <final|r|initial> / <final|initial>, Å: the
        internuclear separation at which, by the Franck–Condon principle, the
        transition takes place."""
        r = self.initial.molecule.r
        integral = np.sum(self.initial.psi_grid * r * self.final.psi_grid) * (
            r[1] - r[0]
        )
        return float(integral / self.overlap)


class Molecule:
    """A diatomic isotopologue and its electronic states.

    isotopologue is a formula that pyvalem can parse, with the isotope of each
    atom given, such as "(1H)(35Cl)", "(14N)2" or "D(35Cl)". states is a list of
    State. limits maps the names of dissociation limits, such as
    "N(4S) + N(4S)", to their energies (cm-1 above the minimum of the lowest
    state). reference is the isotopologue that the states' constants refer to,
    if not this one.

    The grid of internuclear separations on which the levels are found is
    chosen to hold the bound levels of every state, with points_per_wavelength
    points in the shortest de Broglie wavelength, unless it is given as grid, a
    uniform array of r (Å). It extends to where each potential is within 1e-6
    of its asymptote, or to rmax (Å) if that is further: a level so close to
    its limit that its wavefunction has not decayed by the end of the grid is
    left out (see dvr.solve), and a larger rmax finds it.
    """

    def __init__(
        self,
        isotopologue,
        states,
        *,
        limits=None,
        reference=None,
        name=None,
        source=None,
        grid=None,
        rmax=None,
        points_per_wavelength=4,
    ):
        self.isotopologue = isotopologue
        self.rmax = rmax
        self.reference = reference or isotopologue
        self.name = name or isotopologue
        self.source = source
        self.mu = reduced_mass(isotopologue)
        self.mu_reference = reduced_mass(self.reference)
        self.limits = {k: float(v) for k, v in (limits or {}).items()}
        self.points_per_wavelength = points_per_wavelength
        self.states = {}
        for state in states:
            if state.key in self.states:
                raise ValueError(f"Two states are called {state.key}")
            self.states[state.key] = state
        if not self.states:
            raise ValueError("A Molecule needs at least one State")
        for state in self.states.values():
            state._attach(self)
        self._r = None if grid is None else np.asarray(grid, dtype=float)

    def __repr__(self):
        return f"Molecule({self.isotopologue!r}, states={list(self.states)})"

    def __getitem__(self, key):
        return self.states[key]

    def __iter__(self):
        return iter(self.states.values())

    @property
    def label(self):
        """A Matplotlib mathtext label for the isotopologue."""
        return f"${Formula(self.isotopologue).latex}$"

    @property
    def lowest(self):
        """The state with the lowest minimum."""
        return min(self.states.values(), key=lambda s: s.Te)

    @property
    def r(self):
        """The grid of internuclear separations, Å."""
        if self._r is None:
            self._r = self._make_grid()
        return self._r

    def _make_grid(self):
        # The grid runs from the inner wall at five times the highest energy
        # sought, where even the highest level of a light molecule has decayed,
        # to where a bound potential is within 1e-6 of its asymptote; for the
        # bundled molecules the levels are then within 1e-9 cm-1 of the exact
        # Morse values.
        lo, hi, dr = math.inf, 0.0, math.inf
        for state in self.states.values():
            p = state.potential
            top = p.top(self.mu)
            lo = min(lo, p.turning_points(5 * top)[0])
            if math.isinf(p.De):
                hi = max(hi, p.turning_points(5 * top)[1])
            else:
                hi = max(hi, p.turning_points((1 - 1e-6) * p.De)[1])
            dr = min(dr, dvr.grid_spacing(self.mu, top, self.points_per_wavelength))
        lo = max(lo, 0.01)
        if self.rmax is not None:
            hi = max(hi, self.rmax)
        n = math.ceil((hi - lo) / dr) + 1
        return np.linspace(lo, hi, n)

    def with_isotopologue(self, isotopologue, **kwargs):
        """The same states, with the same potentials, for another isotopologue.
        Keyword arguments, such as grid, are passed to Molecule."""
        kwargs.setdefault("points_per_wavelength", self.points_per_wavelength)
        kwargs.setdefault("rmax", self.rmax)
        return Molecule(
            isotopologue,
            [state._copy() for state in self.states.values()],
            limits=self.limits,
            reference=self.reference,
            name=self.name,
            source=self.source,
            **kwargs,
        )

    def _state(self, state):
        return self.states[state] if isinstance(state, str) else state

    def overlaps(self, lower, upper):
        """The overlap integrals <upper, v'|lower, v''> of every pair of bound
        levels of two states (State objects or their keys), as an array of
        shape (len(lower), len(upper))."""
        lower, upper = self._state(lower), self._state(upper)
        psi_l = np.column_stack([level.psi_grid for level in lower.levels])
        psi_u = np.column_stack([level.psi_grid for level in upper.levels])
        return psi_l.T @ psi_u * (self.r[1] - self.r[0])

    def franck_condon_factors(self, lower, upper):
        """The Franck–Condon factors |<upper, v'|lower, v''>|², as an array of
        shape (len(lower), len(upper))."""
        return self.overlaps(lower, upper) ** 2

    def model_constants(self, state):
        """The constants of the model: we and wexe from the first three
        levels, Be from re, the well depth De, D0 = De - G(0), the asymptote
        and the number of bound levels found."""
        state = self._state(state)
        G = [level.G for level in state.levels[:3]]
        out = {
            "re": state.potential.re,
            "Be": HBAR2_2 / (self.mu * state.potential.re**2),
        }
        if len(G) == 3:
            dG1, dG2 = G[1] - G[0], G[2] - G[1]
            out["wexe"] = (dG1 - dG2) / 2
            out["we"] = dG1 + 2 * out["wexe"]
        out["De"] = state.potential.De
        out["D0"] = state.potential.De - G[0]
        out["asymptote"] = state.asymptote
        out["levels"] = len(state.levels)
        return out

    def summary(self):
        """A table comparing each state's published constants with its model's."""
        lines = [
            f"{self.name}: {self.isotopologue}, μ = {self.mu:.8f} u",
            f"Energies in cm-1, re in Å; published constants are for {self.reference}.",
            "",
        ]
        names = ("re", "we", "wexe", "Be", "D0", "De", "asymptote", "levels")
        lines.append(f"{'':12}" + "".join(f"{n:>14}" for n in names))
        for state in self.states.values():
            model = self.model_constants(state)
            published = dict(state.constants)
            if state.limit is not None:
                published["asymptote"] = self.limits[state.limit]
            for row, values in (("published", published), ("model", model)):
                cells = []
                for n in names:
                    x = values.get(n)
                    cells.append(f"{'':>14}" if x is None else f"{x:>14.6g}")
                lines.append(f"{state.key + ' ' + row:12}" + "".join(cells))
        return "\n".join(lines)

    # Loading from TOML files.

    @classmethod
    def bundled(cls):
        """The names of the molecules whose constants come with the package."""
        files = resources.files("vibronic").joinpath("data").iterdir()
        return sorted(
            f.name.removesuffix(".toml") for f in files if f.name.endswith(".toml")
        )

    @classmethod
    def load(
        cls, name_or_path, isotopologue=None, *, potentials=None, using=None, **kwargs
    ):
        """A Molecule from a bundled TOML file, by name (such as "HCl"), or
        from the TOML file at a path; for another isotopologue than the
        file's if isotopologue is given.

        potentials replaces the models of the file's states: a dictionary of
        models by state, such as {"X": {"model": "rkr", "vmax": 40}}. using
        replaces the constants from which its Morse models are made: a
        sequence, such as ("we", "wexe"), for every one, or a dictionary of
        them by state. Other keyword arguments are passed to Molecule."""
        path = str(name_or_path)
        if path.endswith(".toml"):
            with open(path, "rb") as f:
                data = tomllib.load(f)
        else:
            file = resources.files("vibronic").joinpath("data", f"{path}.toml")
            if not file.is_file():
                raise ValueError(f"No bundled molecule {path!r}: try {cls.bundled()}")
            data = tomllib.loads(file.read_text(encoding="utf-8"))
        return cls.from_dict(
            data,
            isotopologue=isotopologue,
            potentials=potentials,
            using=using,
            **kwargs,
        )

    @classmethod
    def from_dict(
        cls, data, isotopologue=None, *, potentials=None, using=None, **kwargs
    ):
        """A Molecule from a dictionary with the structure of a TOML file;
        isotopologue, potentials, using and the other keyword arguments are as
        for load."""
        data = dict(data)
        top = {"name", "isotopologue", "source", "limits", "states"}
        unknown = set(data) - top
        if unknown:
            raise ValueError(f"Unknown keys: {sorted(unknown)}")
        states = []
        for key, s in data.get("states", {}).items():
            s = dict(s)
            spec = s.pop("potential", None)
            if potentials is not None and key in potentials:
                spec = potentials[key]
            if not isinstance(spec, dict) or "model" not in spec:
                raise ValueError(
                    f"State {key}: give potential = {{ model = ..., using = [...] }}"
                )
            spec = dict(spec)
            if spec["model"] == "morse":
                if isinstance(using, dict):
                    spec["using"] = using.get(key, spec.get("using"))
                elif using is not None:
                    spec["using"] = using
            states.append(State(key, potential=spec, **s))
        reference = data["isotopologue"]
        same = isotopologue is None or isotopologue == reference
        molecule = cls(
            reference,
            states,
            limits=data.get("limits"),
            name=data.get("name"),
            source=data.get("source"),
            **(kwargs if same else {}),
        )
        return molecule if same else molecule.with_isotopologue(isotopologue, **kwargs)
