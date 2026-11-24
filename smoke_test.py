"""Quick check that the predictor installs and runs (no browser needed).

    python smoke_test.py

Builds rock-salt TiC from scratch, relaxes it, predicts hardness and toughness, and checks the numbers are sensible.
First run downloads the JARVIS table and the ALIGNN models (a few minutes).
"""

import predictor as P

params, rows = P.STARTERS["Cubic (rock salt, e.g. TiC)"]
atoms = P.atoms_from_cell(params, rows)
print("built", atoms.composition.reduced_formula, atoms.num_atoms, "atoms")

relaxed, info = P.relax(atoms, cell=True)
print("relaxed:", info)

res = P.predict(relaxed)
print(f"TiC: hardness {res['H']:.1f} GPa, toughness {res['KIC']:.2f} MPa·m½, "
      f"K {res['K']:.0f} / G {res['G']:.0f} GPa, energy above hull {res['e_hull']:.3f} eV/atom")

assert 10 < res["H"] < 35, "hardness outside the expected range for TiC"
assert 1.5 < res["KIC"] < 4.5, "toughness outside the expected range for TiC"
print("OK")
