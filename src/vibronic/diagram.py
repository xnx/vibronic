"""Figures of potential energy curves, levels, wavefunctions and transitions.

A Diagram draws on a Matplotlib Axes. Each of its methods draws at once and
returns the artists that it makes, takes Matplotlib's keyword arguments for
them, and sets no style beyond its defaults, which follow Matplotlib's
rcParams: potential curves and levels in the colour of text, wavefunctions and
transitions in the colours of the property cycle. What the Diagram keeps is
what its elements share: the units of the axes, the zero of energy, one scale
for every wavefunction (so that their amplitudes can be compared across
levels and states), and how far each wavefunction drawn extends, so that a
level's label clears it.
"""

import itertools
import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .molecule import Level, State, Transition
from .potentials import Pointwise
from .units import ENERGY_UNITS, LENGTH_UNITS


class Diagram:
    """A diagram of potential energy curves and levels on the Axes ax.

    energy_unit is one of "cm-1", "eV", "kJ/mol", "kcal/mol" and "hartree";
    length_unit one of "Å", "pm", "nm" and "bohr". zero is the energy (cm-1,
    above the minimum of the lowest state) drawn as zero. psi_scale (cm-1
    Å^1/2) and density_scale (cm-1 Å) convert a wavefunction or probability
    density to a height on the energy axis; by default each is set when first
    needed, to make the peak of the v = 0 level of the molecule's lowest state
    0.08 of that state's well depth (or, for a harmonic potential, of the top
    of its levels). If axis_labels is true, the
    axes are labelled unless they already are.
    """

    def __init__(
        self,
        ax=None,
        *,
        energy_unit="cm-1",
        length_unit="Å",
        zero=0.0,
        psi_scale=None,
        density_scale=None,
        axis_labels=True,
    ):
        self.ax = ax if ax is not None else plt.gca()
        if energy_unit not in ENERGY_UNITS:
            raise ValueError(f"energy_unit must be one of {list(ENERGY_UNITS)}")
        if length_unit not in LENGTH_UNITS:
            raise ValueError(f"length_unit must be one of {list(LENGTH_UNITS)}")
        self._e, e_label = ENERGY_UNITS[energy_unit]
        self._l, l_label = LENGTH_UNITS[length_unit]
        self.zero = zero
        self.psi_scale, self.density_scale = psi_scale, density_scale
        self._colours = itertools.cycle(
            mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        )
        self._extent = {}
        self._axis_labels = axis_labels
        if axis_labels:
            if not self.ax.get_xlabel():
                self.ax.set_xlabel(f"$r$ / {l_label}")
            if not self.ax.get_ylabel():
                self.ax.set_ylabel(f"$E$ / {e_label}")

    def x(self, r):
        """Internuclear separations (Å) in the diagram's length unit."""
        return np.asarray(r) / self._l

    def y(self, E):
        """Energies (cm-1) in the diagram's energy unit, from its zero."""
        return (np.asarray(E) - self.zero) / self._e

    @staticmethod
    def _ink():
        return mpl.rcParams["text.color"]

    def potential(self, *states, top=None, n=1000, **kwargs):
        """Draw the potential energy curves of states.

        Each is drawn from its inner wall at the height top (cm-1 above its
        minimum; by default its asymptote or, for a harmonic potential, its
        top) to the end of the molecule's grid, or to its outer wall at top.
        Returns a list of Line2D.
        """
        kwargs.setdefault("color", self._ink())
        lines = []
        for state in states:
            p, r_grid = state.potential, state.molecule.r
            height = (
                top
                if top is not None
                else (p.De if math.isfinite(p.De) else p.top(state.molecule.mu))
            )
            r_in, r_out = p.turning_points(height)
            r = np.linspace(max(r_in, r_grid[0]), min(r_out, r_grid[-1]), n)
            (line,) = self.ax.plot(self.x(r), self.y(state.Te + p(r)), **kwargs)
            lines.append(line)
        return lines

    def points(self, *states, **kwargs):
        """Mark the points through which the potentials of states pass, if
        they are Pointwise potentials: the turning points of an RKR potential,
        or the results of an ab initio calculation. Returns a list of Line2D."""
        kwargs.setdefault("linestyle", "none")
        kwargs.setdefault("marker", "o")
        kwargs.setdefault("markersize", 3)
        kwargs.setdefault("color", self._ink())
        lines = []
        for state in states:
            p = state.potential
            if not isinstance(p, Pointwise):
                raise TypeError(f"State {state.key}'s potential has no points")
            (line,) = self.ax.plot(
                self.x(p.r_points), self.y(state.Te + p.V_points), **kwargs
            )
            lines.append(line)
        return lines

    @staticmethod
    def _levels(state, v):
        if v is None:
            return state.levels
        return [state.levels[i] for i in np.atleast_1d(v)]

    def levels(self, state, v=None, **kwargs):
        """Draw levels of state, all of them unless v (an int or a sequence)
        is given, as lines between their classical turning points. Returns a
        LineCollection."""
        kwargs.setdefault("colors", self._ink())
        kwargs.setdefault("linewidths", 0.5 * mpl.rcParams["lines.linewidth"])
        levels = self._levels(state, v)
        tp = np.array([level.turning_points for level in levels]).reshape(-1, 2)
        E = [level.E for level in levels]
        return self.ax.hlines(self.y(E), self.x(tp[:, 0]), self.x(tp[:, 1]), **kwargs)

    def _scale(self, level, kind):
        attr = "psi_scale" if kind == "psi" else "density_scale"
        if getattr(self, attr) is None:
            lowest = level.molecule.lowest
            p = lowest.potential
            depth = p.De if math.isfinite(p.De) else p.top(level.molecule.mu)
            psi0 = lowest.levels[0].psi_grid
            peak = np.max(np.abs(psi0)) if kind == "psi" else np.max(psi0**2)
            setattr(self, attr, 0.08 * depth / peak)
        return getattr(self, attr)

    def wavefunction(
        self,
        *levels,
        kind="psi",
        scale=1.0,
        fill=None,
        fill_alpha=0.4,
        threshold=1e-2,
        **kwargs,
    ):
        """Draw the wavefunctions (kind="psi") or probability densities
        (kind="density") of levels, each about the line of its energy.

        scale multiplies the diagram's scale. Each is drawn where it is at
        least threshold of its largest magnitude, which includes its tails in
        the classically forbidden regions. fill may be True (to fill between
        the curve and its baseline in the curve's colour), a colour, or a pair
        of colours for its positive and negative parts. Returns a list of the
        artists made: for each level, its Line2D and any fills.
        """
        if kind not in ("psi", "density"):
            raise ValueError('kind must be "psi" or "density"')
        artists = []
        for level in levels:
            kw = dict(kwargs)
            colour = kw.pop("color", None) or kw.pop("c", None) or next(self._colours)
            r_grid, f = level.molecule.r, level.psi_grid
            big = np.nonzero(np.abs(f) >= threshold * np.max(np.abs(f)))[0]
            r0, r1 = r_grid[big[0]], r_grid[big[-1]]
            r = np.linspace(r0, r1, 300 + 40 * level.v)
            psi = level.psi(r)
            g = psi if kind == "psi" else psi**2
            s = self._scale(level, kind) * scale
            x, y, base = self.x(r), self.y(level.E + s * g), self.y(level.E)
            (line,) = self.ax.plot(x, y, color=colour, **kw)
            artists.append(line)
            self._extent[level] = max(self._extent.get(level, -math.inf), r1)
            if fill:
                if fill is True:
                    pos = neg = colour
                elif isinstance(fill, str) or len(fill) != 2:
                    pos = neg = fill
                else:
                    pos, neg = fill
                for where, c in ((g >= 0, pos), (g <= 0, neg)):
                    artists.append(
                        self.ax.fill_between(
                            x,
                            y,
                            base,
                            where=where,
                            color=c,
                            alpha=fill_alpha,
                            linewidth=0,
                            interpolate=True,
                        )
                    )
        return artists

    def transition(
        self,
        initial,
        final,
        *,
        at="centroid",
        label=None,
        label_pos=0.5,
        label_side="right",
        **arrowprops,
    ):
        """Draw the transition from the level initial to the level final as a
        vertical arrow.

        at is where to draw it: "centroid", at its r-centroid (or, if its
        overlap is negligible, at the initial level's mean r); "mean", at the
        initial level's mean r; or an internuclear separation in Å. label, if
        given, is a format string with the fields wavenumber (cm-1),
        wavelength (nm), fcf (the Franck–Condon factor), overlap and
        r_centroid, or a function of the Transition that returns a string; it
        is written beside the arrow, on label_side ("right" or "left"),
        label_pos of the way along it.
        Other keyword arguments are Matplotlib's arrowprops. Returns a list of
        the Annotations made.
        """
        t = Transition(initial, final)
        if at == "centroid":
            r = t.r_centroid if abs(t.overlap) > 1e-6 else initial.mean_r
        elif at == "mean":
            r = initial.mean_r
        else:
            r = float(at)
        props = {
            "arrowstyle": "-|>",
            "color": next(self._colours),
            "shrinkA": 0,
            "shrinkB": 0,
            "linewidth": mpl.rcParams["lines.linewidth"],
        }
        props.update(arrowprops)
        x, y0, y1 = self.x(r), self.y(initial.E), self.y(final.E)
        artists = [self.ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=props)]
        if label_side not in ("right", "left"):
            raise ValueError('label_side must be "right" or "left"')
        if label is not None:
            if callable(label):
                text = label(t)
            else:
                text = label.format(
                    wavenumber=abs(t.wavenumber),
                    wavelength=t.wavelength,
                    fcf=t.franck_condon_factor,
                    overlap=t.overlap,
                    r_centroid=t.r_centroid,
                )
            artists.append(
                self.ax.annotate(
                    text,
                    xy=(x, y0 + label_pos * (y1 - y0)),
                    xytext=(4 if label_side == "right" else -4, 0),
                    textcoords="offset points",
                    ha="left" if label_side == "right" else "right",
                    va="center",
                    color=props["color"],
                )
            )
        return artists

    def franck_condon(self, initial, state, *, ax, height=0.6, **kwargs):
        """Draw the Franck–Condon factors from the level initial to each level
        of state as horizontal bars at the levels' energies on ax, an Axes
        that shares the diagram's energy axis, such as the second of
        plt.subplots(1, 2, sharey=True, width_ratios=(4, 1)). height is the
        bars' height as a fraction of the spacing of the levels. Returns the
        BarContainer."""
        levels = state.levels
        fcf = [Transition(initial, level).franck_condon_factor for level in levels]
        y = self.y([level.E for level in levels])
        spacing = np.abs(np.gradient(y)) if len(y) > 1 else np.array([1.0])
        if self._axis_labels and not ax.get_xlabel():
            ax.set_xlabel("Franck–Condon\nfactor")
        kwargs.setdefault("color", next(self._colours))
        return ax.barh(y, fcf, height=height * spacing, **kwargs)

    def label(self, *items, text=None, where="outer", height=0.5, pad=4, **kwargs):
        """Label states and levels.

        A State is labelled by text or its label (from its term symbol): by
        default (where="outer") outside its well, below and to the right of
        the point on its outer wall at height (as a fraction of its well depth)
        above its minimum, where the wall cannot cross it; if
        where is "minimum", below its minimum; if where is a number, above its
        curve at that internuclear separation (Å). A Level is labelled
        by text (a format string with the fields v and J; by default
        "$v = {v}$") to the right of its outer turning point or, if its
        wavefunction has been drawn, of where that ends. pad is the gap in
        points. Returns a list of Annotation.
        """
        kwargs.setdefault("color", self._ink())
        out = []
        for item in items:
            if isinstance(item, State):
                s = text if text is not None else item.label
                p = item.potential
                depth = p.De if math.isfinite(p.De) else p.top(item.molecule.mu)
                if where == "outer":
                    E = height * depth
                    xy, off, ha, va = (
                        (p.turning_points(E)[1], item.Te + E),
                        (pad, 0),
                        "left",
                        "top",
                    )
                elif where == "minimum":
                    xy, off, ha, va = (p.re, item.Te), (0, -pad), "center", "top"
                elif isinstance(where, int | float):
                    xy, off, ha, va = (
                        (where, item.Te + p(where)),
                        (0, pad),
                        "center",
                        "bottom",
                    )
                else:
                    raise ValueError('where must be "outer", "minimum" or a number')
            elif isinstance(item, Level):
                s = (text or "$v = {v}$").format(v=item.v, J=item.J)
                r_right = max(item.turning_points[1], self._extent.get(item, -math.inf))
                xy, off, ha, va = (r_right, item.E), (pad, 0), "left", "center"
            else:
                raise TypeError("Only a State or a Level can be labelled")
            out.append(
                self.ax.annotate(
                    s,
                    xy=(self.x(xy[0]), self.y(xy[1])),
                    xytext=off,
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    **kwargs,
                )
            )
        return out
