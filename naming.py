"""Readable chemical names for formulas, e.g. VN -> 'vanadium nitride'.

Systematic rule: metal (cation) names in formula order + an anion word. Well-known ceramics
get their common name in brackets. Stoichiometry is not spelled out; the formula shows it.
"""

from pymatgen.core import Composition, Element

COMMON_NAMES = {
    "Al2O3": "aluminum oxide (alumina)", "SiC": "silicon carbide", "ZrO2": "zirconium oxide (zirconia)",
    "MgO": "magnesium oxide (magnesia)", "SiO2": "silicon oxide (silica)",
    "TiO2": "titanium oxide (titania)", "B4C": "boron carbide", "BN": "boron nitride",
    "Si3N4": "silicon nitride", "B6O": "boron suboxide", "WC": "tungsten carbide",
    "MgAl2O4": "magnesium aluminate (spinel)", "Y3Al5O12": "yttrium aluminum garnet (YAG)",
    "YAlO3": "yttrium aluminum perovskite (YAP)", "AlN": "aluminum nitride",
}

ANION_WORDS = {
    "O": "oxide", "C": "carbide", "N": "nitride", "B": "boride", "F": "fluoride",
    "Cl": "chloride", "Br": "bromide", "I": "iodide", "S": "sulfide", "Se": "selenide",
    "Te": "telluride", "P": "phosphide",
}

# Two of the main ceramic non-metals together get one combined word.
PAIR_WORDS = {
    frozenset({"C", "N"}): "carbonitride", frozenset({"B", "C"}): "borocarbide",
    frozenset({"O", "N"}): "oxynitride", frozenset({"O", "C"}): "oxycarbide",
    frozenset({"B", "N"}): "boronitride", frozenset({"B", "O"}): "oxyboride",
}


def _anion_phrase(anions, comp):
    """Word(s) for the non-metal part; oxygen-rich C/N/B groups become carbonate/nitrate/borate."""
    a = set(anions)
    if a == {"C", "O"} and comp["O"] >= 2.5 * comp["C"]:
        return "carbonate"
    if a == {"N", "O"} and comp["O"] >= 2.5 * comp["N"]:
        return "nitrate"
    if a == {"B", "O"} and comp["O"] >= 1.5 * comp["B"]:
        return "borate"
    main = [x for x in anions if x in {"O", "C", "N", "B"}]
    words, rest = [], list(anions)
    if len(main) == 2:
        words.append(PAIR_WORDS[frozenset(main)])
        rest = [x for x in anions if x not in main]
    return " ".join(words + [ANION_WORDS[x] for x in rest])


def chemical_name(formula):
    comp = Composition(formula)
    if comp.reduced_formula in COMMON_NAMES:
        return COMMON_NAMES[comp.reduced_formula]
    symbols = [el.symbol for el in comp.elements]          # keeps formula order
    cations = [s for s in symbols if s not in ANION_WORDS]
    anions = [s for s in symbols if s in ANION_WORDS]
    if not cations:
        # only non-metals (e.g. C3N4): the least electronegative one acts as the cation
        lead = min(anions, key=lambda s: Element(s).X)
        cations, anions = [lead], [s for s in anions if s != lead]
    metal_part = " ".join(Element(s).long_name.lower() for s in cations)
    if not anions:
        return metal_part
    return f"{metal_part} {_anion_phrase(anions, comp.reduced_composition)}"
