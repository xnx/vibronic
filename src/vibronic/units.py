"""The package's units, and constants for converting other units to them.

Energies are in cm-1, lengths in Å and masses in u (daltons), the units of
Huber and Herzberg's tables and of most of the spectroscopic literature. A
value in another unit is converted by multiplying it by that unit's constant,
and converted back by dividing: ``9.759 * eV`` is an energy in cm-1, and
``E / eV`` is the energy ``E`` in eV.
"""

from scipy import constants as _c

#: ħ²/2 in cm-1 Å² u: the kinetic energy operator of a particle of mass μ (in
#: u) is -(HBAR2_2 / μ) d²/dr², and a rigid rotor of bond length r has the
#: rotational constant B = HBAR2_2 / (μ r²).
HBAR2_2 = _c.h / (8 * _c.pi**2 * _c.c * 100 * _c.atomic_mass) * 1e20

# Energies, in cm-1.
cm_1 = 1.0
eV = _c.e / (_c.h * _c.c * 100)
kJ_mol = 1e3 / (_c.N_A * _c.h * _c.c * 100)
kcal_mol = 4.184 * kJ_mol
hartree = _c.physical_constants["hartree-inverse meter relationship"][0] / 100
MHz = 1e6 / (_c.c * 100)

# Lengths, in Å.
angstrom = 1.0
pm = 0.01
nm = 10.0
bohr = _c.physical_constants["Bohr radius"][0] * 1e10

#: The energy units that a Diagram can show, and their axis labels.
ENERGY_UNITS = {
    "cm-1": (cm_1, r"cm$^{-1}$"),
    "eV": (eV, "eV"),
    "kJ/mol": (kJ_mol, r"kJ$\,$mol$^{-1}$"),
    "kcal/mol": (kcal_mol, r"kcal$\,$mol$^{-1}$"),
    "hartree": (hartree, r"$E_\mathrm{h}$"),
}

#: The length units that a Diagram can show, and their axis labels.
LENGTH_UNITS = {
    "Å": (angstrom, "Å"),
    "angstrom": (angstrom, "Å"),
    "pm": (pm, "pm"),
    "nm": (nm, "nm"),
    "bohr": (bohr, r"$a_0$"),
}
