"""Prediction engine for the ceramic predictor app (no user interface here; app.py is the interface).

For one crystal structure it predicts: bulk and shear modulus (ALIGNN), Young's modulus, Poisson's ratio,
Vickers hardness (Mazhnik & Oganov 2019), fracture toughness (Niu et al. 2019), Pugh ratio, formation
energy and band gap (ALIGNN), and energy above the convex hull against every JARVIS-DFT compound.

Structures can come from (1) JARVIS itself, (2) a template ceramic with elements swapped in, then relaxed
with the ALIGNN force field, or (3) an uploaded CIF/POSCAR file (also relaxed).
"""

import io
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# ALIGNN 2.0 pretrained models (github.com/usnistgov/alignn), all trained on JARVIS-DFT (OptB88vdW).
MODELS = {"Kv": "bulk_modulus_kv_knn", "Gv": "shear_modulus_gv_knn",
          "Ef": "formation_energy_peratom_knn", "gap": "optb88vdw_bandgap_knn"}

# VRH / Voigt ratios fitted on 5,042 JARVIS ceramic tensors (ceramic_discovery_program/alignn_fill.py).
VRH_OVER_VOIGT = {"K": 0.9907, "G": 0.9371}
# Typical error of the ALIGNN route, measured on 2,056 ceramics ALIGNN never trained on (same script).
EXPECTED_ERROR = {"K": 11.2, "G": 11.8, "H": 1.5, "KIC": 0.19}
METALLIC_GAP_EV = 0.05
GPA_TO_HV = 101.97
CERAMIC_ANIONS = {"C", "N", "B", "O"}

# Template ceramics: a well-known compound per structure type; the user swaps elements into its sites.
TEMPLATES = [
    ("Rock salt (NaCl-type)", "TiC", "Fm-3m", "TiC, ZrC, HfC, TiN, ZrN, VN, MgO"),
    ("Zinc blende", "SiC", "F-43m", "3C-SiC, c-BN"),
    ("Wurtzite", "AlN", "P6_3mc", "AlN, GaN, ZnO, 2H-SiC"),
    ("Hexagonal WC-type", "WC", "P-6m2", "WC, MoC"),
    ("AlB2-type diboride", "TiB2", "P6/mmm", "TiB2, ZrB2, HfB2"),
    ("Corundum", "Al2O3", "R-3c", "Al2O3, Cr2O3, Fe2O3"),
    ("Rutile", "TiO2", "P4_2/mnm", "TiO2, SnO2, SiO2 (stishovite)"),
    ("Fluorite", "ZrO2", "Fm-3m", "cubic ZrO2, CeO2, HfO2"),
    ("Spinel", "MgAl2O4", "Fd-3m", "MgAl2O4"),
    ("Perovskite (cubic)", "SrTiO3", "Pm-3m", "SrTiO3, BaTiO3"),
    ("beta-Si3N4", "Si3N4", "P6_3/m", "Si3N4, Ge3N4"),
]


# ------------------------------------------------------------------------------------------ data
@lru_cache(maxsize=1)
def jarvis():
    """JARVIS dft_3d with the columns the app needs (cached zip in data/)."""
    from jarvis.db.figshare import data as jdata
    df = pd.DataFrame(jdata("dft_3d", store_dir=str(DATA)))
    for c in ("formation_energy_peratom", "optb88vdw_bandgap", "bulk_modulus_kv", "shear_modulus_gv"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["elements"] = df["atoms"].apply(lambda a: tuple(sorted(set(a["elements"]))))
    return df


@lru_cache(maxsize=1)
def scored_tables():
    """Hardness/toughness already computed by the main program (for the map and for known compounds)."""
    dft = pd.read_csv(DATA / "jarvis_ceramics.csv"); dft["stiffness_source"] = "DFT"
    ml = pd.read_csv(DATA / "jarvis_ceramics_alignn.csv")
    return pd.concat([dft, ml], ignore_index=True)


# ------------------------------------------------------------------------------------------ candidate database
# Built-in tables (from the ceramic_discovery_program) + compounds users add from the predictor.
#   DFT        JARVIS compound, stiffness from the DFT elastic tensor
#   ALIGNN     JARVIS compound without a tensor, stiffness from ALIGNN
#   Generated  new compound from an element swap into a known structure (generate_candidates.py)
#   User-added structures predicted in this app and saved with "Add to database"
USER_DB = DATA / "user_added.csv"
USER_STRUCT = DATA / "user_structures"
SOURCES = ["DFT", "ALIGNN", "Generated", "User-added"]
FAMILIES = {"Oxide": "O", "Carbide": "C", "Nitride": "N", "Boride": "B"}
DB_COLUMNS = ["jid", "formula", "spg_symbol", "e_above_hull", "formation_energy_peratom", "optb88vdw_bandgap",
              "metallic", "density", "vol_per_atom_A3", "K_vrh_GPa", "G_vrh_GPa", "E_GPa", "poisson",
              "pugh_G_over_B", "hardness_GPa", "toughness_MPa_m05", "stiffness_source", "made_from"]


@lru_cache(maxsize=1)
def builtin_candidates():
    """DFT + ALIGNN + Generated rows with readable names and element lists (cached; they never change)."""
    gen = pd.read_csv(DATA / "generated_ceramics.csv")
    gen["made_from"] = gen["parent_formula"].astype(str) + " " + gen["swap"].astype(str).str.replace("->", " → ")
    df = pd.concat([scored_tables(), gen], ignore_index=True)
    return _finish(df)


def user_candidates():
    """Rows saved with 'Add to database' (read fresh each time, so new entries show at once)."""
    if not USER_DB.exists():
        return pd.DataFrame(columns=DB_COLUMNS + ["added", "note"])
    return _finish(pd.read_csv(USER_DB))


def all_candidates():
    return pd.concat([builtin_candidates(), user_candidates()], ignore_index=True)


def _finish(df):
    from naming import chemical_name
    df = df.copy()
    if "made_from" not in df:
        df["made_from"] = ""
    df["made_from"] = df["made_from"].fillna("")
    df["metallic"] = df["metallic"].astype(str).str.lower().isin(["true", "1"])
    df["elements"] = df["formula"].apply(_elements)
    names = {f: _safe_name(chemical_name, f) for f in df["formula"].unique()}
    df["name"] = df["formula"].map(names)
    return df


def _elements(formula):
    from pymatgen.core import Composition
    try:
        return tuple(sorted(el.symbol for el in Composition(formula).elements))
    except Exception:
        return ()


def _safe_name(fn, formula):
    try:
        return fn(formula)
    except Exception:
        return formula


def search(df, families=None, element=None, min_h=None, min_k=None, max_ehull=None, electrical=None,
           sources=None, sort="hardness"):
    """Filter and rank candidates (same logic as find_materials.py in the main program)."""
    out = df
    if sources:
        out = out[out["stiffness_source"].isin(sources)]
    if families:
        anions = {FAMILIES[f] for f in families}
        out = out[out["elements"].apply(lambda e: bool(anions & set(e)))]
    if element:
        out = out[out["elements"].apply(lambda e: element in e)]
    if min_h is not None:
        out = out[out["hardness_GPa"] >= min_h]
    if min_k is not None:
        out = out[out["toughness_MPa_m05"] >= min_k]
    if max_ehull is not None:
        out = out[out["e_above_hull"] <= max_ehull]
    if electrical == "insulator":
        out = out[~out["metallic"]]
    elif electrical == "metallic":
        out = out[out["metallic"]]
    # same compound listed twice (same formula + structure): keep the most stable entry.
    # User-added rows are always kept: they are the user's own saved predictions.
    mine = out["stiffness_source"] == "User-added"
    out = pd.concat([out[~mine].sort_values("e_above_hull").drop_duplicates(["formula", "spg_symbol"]),
                     out[mine]]).copy()
    if sort == "toughness":
        return out.sort_values("toughness_MPa_m05", ascending=False)
    if sort == "balanced" and len(out):
        h, k = out["hardness_GPa"], out["toughness_MPa_m05"]
        out["score"] = ((h - h.min()) / ((h.max() - h.min()) or 1) + (k - k.min()) / ((k.max() - k.min()) or 1)) / 2
        return out.sort_values("score", ascending=False)
    return out.sort_values("hardness_GPa", ascending=False)


def spacegroup(atoms):
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    try:
        s = Structure(Lattice(atoms.lattice_mat), atoms.elements, atoms.frac_coords)
        return SpacegroupAnalyzer(s, symprec=0.1).get_space_group_symbol()
    except Exception:
        return "?"


def add_user_entry(res, atoms, origin, note=""):
    """Save one prediction (dict from predict()) + its structure. Returns the new ID, e.g. USER-0003."""
    import datetime as dt
    USER_STRUCT.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(USER_DB) if USER_DB.exists() else pd.DataFrame(columns=DB_COLUMNS)
    used = [int(j.split("-")[1]) for j in old.get("jid", []) if str(j).startswith("USER-")]
    uid = f"USER-{(max(used) + 1 if used else 1):04d}"
    row = {"jid": uid, "formula": res["formula"], "spg_symbol": spacegroup(atoms), "e_above_hull": res["e_hull"],
           "formation_energy_peratom": res["Ef"], "optb88vdw_bandgap": res["gap"], "metallic": res["metallic"],
           "density": res["density"], "vol_per_atom_A3": res["vol_per_atom"], "K_vrh_GPa": res["K"],
           "G_vrh_GPa": res["G"], "E_GPa": res["E"], "poisson": res["nu"], "pugh_G_over_B": res["GB"],
           "hardness_GPa": res["H"], "toughness_MPa_m05": res["KIC"], "stiffness_source": "User-added",
           "made_from": origin, "added": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "note": note,
           "stiffness_model": res["source"]}
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(USER_DB, index=False, float_format="%.5g")
    cif, _ = structure_files(atoms)
    (USER_STRUCT / f"{uid}.cif").write_text(cif, encoding="utf-8")
    return uid


def remove_user_entry(uid):
    if USER_DB.exists():
        old = pd.read_csv(USER_DB)
        old[old["jid"] != uid].to_csv(USER_DB, index=False, float_format="%.5g")
    f = USER_STRUCT / f"{uid}.cif"
    if f.exists():
        f.unlink()


@lru_cache(maxsize=1)
def _generated_structures():
    return json.loads((DATA / "generated_structures.json").read_text())


def structure_for(jid):
    """(atoms, jarvis_row or None, origin text) for any candidate ID, to open it in the predictor."""
    from jarvis.core.atoms import Atoms
    if jid.startswith("JVASP"):
        atoms, row = from_jarvis(jid)
        return atoms, row, f"JARVIS {jid} ({row['spg_symbol']}), DFT-relaxed"
    if jid.startswith("GEN"):
        return Atoms.from_dict(_generated_structures()[jid]), None, f"generated compound {jid} (relaxed by ALIGNN-FF)"
    if jid.startswith("USER"):
        cif = (USER_STRUCT / f"{jid}.cif").read_bytes()
        return read_structure_file(f"{jid}.cif", cif), None, f"your saved compound {jid}"
    raise KeyError(jid)


def known_structures(formula):
    """All JARVIS entries with this reduced formula, most stable first."""
    from pymatgen.core import Composition
    f = Composition(formula).reduced_formula
    df = jarvis()
    hits = df[df["formula"] == f].copy()
    if hits.empty:
        return hits
    hits["e_above_hull"] = [e_above_hull(dict(Composition(f).as_dict()), ef) for ef in hits["formation_energy_peratom"]]
    hits["has_dft_tensor"] = hits["elastic_tensor"].apply(lambda t: isinstance(t, list) and len(t) == 6)
    return hits.sort_values("e_above_hull")


# ------------------------------------------------------------------------------------------ models
@lru_cache(maxsize=1)
def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def models():
    """Load the four ALIGNN property models once; returns {key: (zoo, graph settings)}."""
    from alignn.models.model_zoo import ModelZoo
    from alignn.pretrained import get_alignn2_model
    out = {}
    for key, name in MODELS.items():
        files = get_alignn2_model(name)
        mdir = str(Path(files["config.json"]).parent)
        cfg = json.load(open(files["config.json"]))
        zoo = ModelZoo.from_model_dirs({key: mdir}, map_location=device())
        zoo._materialize(key)
        zoo.to(device())
        out[key] = (zoo, dict(cutoff=cfg["cutoff"], three_body=cfg.get("three_body_cutoff", cfg["cutoff"]),
                              max_neighbors=cfg["max_neighbors"]))
    return out


def alignn_properties(atoms):
    """ALIGNN predictions for one jarvis Atoms: Kv, Gv (GPa), Ef (eV/atom), gap (eV)."""
    import torch
    from alignn.torch_graph_builder import batch_torch_graph_pairs, build_pure_torch_graph
    res, graphs = {}, {}
    lat = torch.tensor(atoms.lattice_mat).type(torch.get_default_dtype()).unsqueeze(0).to(device())
    for key, (zoo, g) in models().items():
        gk = (g["cutoff"], g["three_body"], g["max_neighbors"])
        if gk not in graphs:
            pair = build_pure_torch_graph(atoms=atoms, two_body_cutoff=g["cutoff"], three_body_cutoff=g["three_body"],
                                          max_neighbors=g["max_neighbors"], atom_features="cgcnn",
                                          compute_line_graph=True)
            gb, lgb = batch_torch_graph_pairs([pair])
            graphs[gk] = [gb.to(device()), lgb.to(device()), lat]
        with torch.no_grad():
            res[key] = float(zoo.predict(graphs[gk], key)["value"].detach().cpu().numpy().ravel()[0])
    return res


# ------------------------------------------------------------------------------------------ structures
def from_jarvis(jid):
    from jarvis.core.atoms import Atoms
    row = jarvis().loc[jarvis()["jid"] == jid].iloc[0]
    return Atoms.from_dict(row["atoms"]), row


def template_atoms(template_formula, spg):
    """Lowest-energy JARVIS entry for a template (formula + space group)."""
    df = jarvis()
    hit = df[(df["formula"] == template_formula) & (df["spg_symbol"] == spg)]
    if hit.empty:
        raise ValueError(f"Template {template_formula} ({spg}) not found in JARVIS")
    jid = hit.sort_values("formation_energy_peratom").iloc[0]["jid"]
    return from_jarvis(jid)[0], jid


def parse_site(text):
    """'Ti' -> {'Ti': 1}; 'Ti:0.5, Zr:0.5' -> {'Ti': 0.5, 'Zr': 0.5} (fractions normalised)."""
    from pymatgen.core import Element
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    spec = {}
    for p in parts:
        el, _, frac = p.partition(":")
        el = el.strip().capitalize()
        Element(el)                                            # raises if not an element
        spec[el] = float(frac) if frac.strip() else 1.0
    tot = sum(spec.values())
    return {k: v / tot for k, v in spec.items()}


def substitute(atoms, site_map, seed=7):
    """Swap elements into a template. site_map: {template element: {new element: fraction}}.

    Mixed sites (e.g. Ti 50 % + Zr 50 %) use a supercell with the elements placed at random
    (a simple stand-in for special quasi-random structures). The cell is pre-scaled with atomic radii
    so the relaxation starts close to the right size.
    """
    from jarvis.core.atoms import Atoms
    from pymatgen.core import Element
    mixed = any(len(v) > 1 for v in site_map.values())
    if mixed:
        n = 1
        while min(atoms.elements.count(el) for el in site_map) * n ** 3 < 8:
            n += 1
        atoms = atoms.make_supercell([n, n, n])
    rng = random.Random(seed)
    new = list(atoms.elements)
    for old_el, spec in site_map.items():
        idx = [i for i, e in enumerate(atoms.elements) if e == old_el]
        counts = {el: int(round(f * len(idx))) for el, f in spec.items()}
        diff = len(idx) - sum(counts.values())
        counts[max(spec, key=spec.get)] += diff
        labels = [el for el, c in counts.items() for _ in range(c)]
        rng.shuffle(labels)
        for i, el in zip(idx, labels):
            new[i] = el
    r = lambda e: Element(e).atomic_radius or Element(e).atomic_radius_calculated or 1.5
    scale = (sum(r(e) ** 3 for e in new) / sum(r(e) ** 3 for e in atoms.elements)) ** (1 / 3)
    return Atoms(lattice_mat=np.asarray(atoms.lattice_mat) * scale, coords=atoms.frac_coords,
                 elements=new, cartesian=False)


def read_structure_file(name, raw_bytes):
    """CIF or POSCAR -> jarvis Atoms."""
    from pymatgen.core import Structure
    from jarvis.core.atoms import Atoms
    text = raw_bytes.decode("utf-8", errors="replace")
    fmt = "cif" if name.lower().endswith(".cif") else "poscar"
    s = Structure.from_str(text, fmt=fmt)
    return Atoms(lattice_mat=s.lattice.matrix, coords=s.frac_coords,
                 elements=[sp.symbol for sp in s.species], cartesian=False)


# ------------------------------------------------------------------------------------------ editing structures
# Starting points for "build from scratch": crystal system -> (a, b, c, alpha, beta, gamma), example atoms
STARTERS = {
    "Cubic (rock salt, e.g. TiC)": ((4.33, 4.33, 4.33, 90, 90, 90),
                                    [("Ti", 0, 0, 0), ("Ti", 0, .5, .5), ("Ti", .5, 0, .5), ("Ti", .5, .5, 0),
                                     ("C", .5, .5, .5), ("C", .5, 0, 0), ("C", 0, .5, 0), ("C", 0, 0, .5)]),
    "Hexagonal (AlB2-type, e.g. TiB2)": ((3.03, 3.03, 3.23, 90, 90, 120),
                                         [("Ti", 0, 0, 0), ("B", 1 / 3, 2 / 3, .5), ("B", 2 / 3, 1 / 3, .5)]),
    "Tetragonal (rutile, e.g. TiO2)": ((4.59, 4.59, 2.96, 90, 90, 90),
                                       [("Ti", 0, 0, 0), ("Ti", .5, .5, .5), ("O", .305, .305, 0), ("O", .695, .695, 0),
                                        ("O", .805, .195, .5), ("O", .195, .805, .5)]),
    "Orthorhombic (empty, add atoms)": ((4.0, 5.0, 6.0, 90, 90, 90), [("Si", 0, 0, 0), ("C", .5, .5, .5)]),
    "Monoclinic (empty, add atoms)": ((5.1, 5.2, 5.3, 90, 99, 90), [("Zr", 0, 0, 0), ("O", .5, .5, .5)]),
    "Triclinic (empty, add atoms)": ((5.0, 5.5, 6.0, 85, 95, 100), [("Al", 0, 0, 0), ("N", .5, .5, .5)]),
}


def cell_parameters(atoms):
    """(a, b, c, alpha, beta, gamma) in Å and degrees."""
    from pymatgen.core import Lattice
    return tuple(float(v) for v in Lattice(atoms.lattice_mat).parameters)


def atom_rows(atoms):
    """[(element, x, y, z)] with fractional coordinates."""
    return [(e, *[float(v) for v in f]) for e, f in zip(atoms.elements, np.asarray(atoms.frac_coords))]


def atoms_from_cell(params, rows):
    """Build a jarvis Atoms from cell lengths/angles and [(element, x, y, z)] fractional rows.

    Raises ValueError with a plain-language message if the input cannot be a crystal.
    """
    from pymatgen.core import Element, Lattice
    from jarvis.core.atoms import Atoms
    a, b, c, al, be, ga = [float(v) for v in params]
    if min(a, b, c) <= 0:
        raise ValueError("Cell lengths must be positive.")
    lat = Lattice.from_parameters(a, b, c, al, be, ga)
    if not np.isfinite(lat.volume) or lat.volume < 1:
        raise ValueError("These three angles cannot form a cell (volume is zero). Try angles closer to 90°.")
    els, fr = [], []
    for el, x, y, z in rows:
        el = str(el).strip().capitalize()
        if not el:
            continue
        try:
            Element(el)
        except Exception:
            raise ValueError(f"'{el}' is not an element symbol.")
        xyz = [float(v) if v is not None else np.nan for v in (x, y, z)]
        if not all(np.isfinite(xyz)):
            raise ValueError(f"Atom {el} needs all three positions x, y and z.")
        els.append(el); fr.append([v % 1.0 for v in xyz])
    if not els:
        raise ValueError("Add at least one atom.")
    return Atoms(lattice_mat=lat.matrix, coords=np.array(fr), elements=els, cartesian=False)


def shortest_distance(atoms):
    """Shortest distance between two atoms (Å), counting neighbouring cells."""
    from pymatgen.core import Lattice, Structure
    s = Structure(Lattice(atoms.lattice_mat), atoms.elements, atoms.frac_coords)
    if len(s) == 1:
        return float(min(s.lattice.abc))
    d = s.distance_matrix + np.eye(len(s)) * 1e9
    return float(min(d.min(), min(s.lattice.abc)))


def relax(atoms, fmax=0.05, steps=300, cell=True):
    """Relax with the default ALIGNN force field (MPtrj-trained).

    cell=True moves atoms AND changes the cell lengths/angles to the lowest-energy shape;
    cell=False moves only the atoms and keeps the cell exactly as given.
    """
    from alignn.ff.calculators import AlignnAtomwiseCalculator
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from jarvis.core.atoms import Atoms
    a = atoms.ase_converter()
    try:
        calc = AlignnAtomwiseCalculator(device=device())
    except PermissionError:
        # alignn's first download on Windows extracts the model, then fails to delete the open zip;
        # the model files are already in place, so a second call works.
        calc = AlignnAtomwiseCalculator(device=device())
    a.calc = calc
    opt = FIRE(FrechetCellFilter(a) if cell else a, logfile=None)
    converged = opt.run(fmax=fmax, steps=steps)
    out = Atoms(lattice_mat=np.array(a.get_cell()), coords=a.get_positions(),
                elements=a.get_chemical_symbols(), cartesian=True)
    return out, dict(converged=bool(converged), steps=int(opt.nsteps),
                     volume_change_pct=round(100 * (out.volume / atoms.volume - 1), 1))


# ------------------------------------------------------------------------------------------ physics
def mechanics(k, g, vol_per_atom):
    """Same formulas as the main program (mechanics.py)."""
    e = 9 * k * g / (3 * k + g)
    nu = (3 * k - 2 * g) / (2 * (3 * k + g))
    chi = (1 - 8.5 * nu + 19.5 * nu ** 2) / (1 - 7.5 * nu + 12.2 * nu ** 2 + 19.6 * nu ** 3)
    h = 0.096 * chi * e
    kic = (vol_per_atom * 1e-30) ** (1 / 6) * (g * 1e9) * np.sqrt(k / g) / 1e6
    return dict(E=e, nu=nu, H=h, HV=h * GPA_TO_HV, KIC=kic, GB=g / k)


def vrh_from_tensor(c):
    c = np.asarray(c, float); s = np.linalg.inv(c)
    kv = (c[0, 0] + c[1, 1] + c[2, 2] + 2 * (c[0, 1] + c[1, 2] + c[0, 2])) / 9
    gv = (c[0, 0] + c[1, 1] + c[2, 2] - (c[0, 1] + c[1, 2] + c[0, 2]) + 3 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15
    kr = 1 / (s[0, 0] + s[1, 1] + s[2, 2] + 2 * (s[0, 1] + s[1, 2] + s[0, 2]))
    gr = 15 / (4 * (s[0, 0] + s[1, 1] + s[2, 2]) - 4 * (s[0, 1] + s[1, 2] + s[0, 2]) + 3 * (s[3, 3] + s[4, 4] + s[5, 5]))
    born = bool(np.all(np.linalg.eigvalsh((c + c.T) / 2) > 0))
    return (kv + kr) / 2, (gv + gr) / 2, born


@lru_cache(maxsize=256)
def _phase_diagram(chemsys):
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition
    els = set(chemsys)
    df = jarvis()
    sub = df[df["elements"].apply(lambda e: set(e) <= els) & df["formation_energy_peratom"].notna()]
    entries = []
    for a, ef, jid in zip(sub["atoms"], sub["formation_energy_peratom"], sub["jid"]):
        comp = Composition(dict(pd.Series(a["elements"]).value_counts()))
        entries.append(PDEntry(comp, ef * comp.num_atoms, name=jid))
    entries += [PDEntry(Composition({el: 1}), 0.0, name=f"ref_{el}") for el in els]
    return PhaseDiagram(entries)


def e_above_hull(comp_dict, ef_per_atom):
    """Energy above hull (eV/atom) of a composition with this formation energy, vs all JARVIS compounds."""
    from pymatgen.analysis.phase_diagram import PDEntry
    from pymatgen.core import Composition
    comp = Composition(comp_dict)
    pdg = _phase_diagram(tuple(sorted(el.symbol for el in comp.elements)))
    _, eh = pdg.get_decomp_and_e_above_hull(PDEntry(comp, ef_per_atom * comp.num_atoms), allow_negative=True)
    return float(eh)


# ------------------------------------------------------------------------------------------ main entry
def predict(atoms, jarvis_row=None):
    """Everything the app shows, for one structure. jarvis_row: the JARVIS entry if the structure is from JARVIS."""
    from pymatgen.core import Composition
    ml = alignn_properties(atoms)
    comp = Composition(dict(pd.Series(atoms.elements).value_counts()))
    vpa = atoms.volume / atoms.num_atoms
    out = dict(formula=comp.reduced_formula, n_atoms=atoms.num_atoms, vol_per_atom=vpa,
               density=float(atoms.density), alignn=ml, source="ALIGNN", born=None)
    k, g = ml["Kv"] * VRH_OVER_VOIGT["K"], ml["Gv"] * VRH_OVER_VOIGT["G"]
    ef, gap = ml["Ef"], ml["gap"]
    if jarvis_row is not None:
        ef = jarvis_row["formation_energy_peratom"]
        gap = jarvis_row["optb88vdw_bandgap"] if pd.notna(jarvis_row["optb88vdw_bandgap"]) else gap
        t = jarvis_row["elastic_tensor"]
        if isinstance(t, list) and len(t) == 6:
            k, g, born = vrh_from_tensor(t)
            out.update(source="DFT", born=born)
    out.update(K=k, G=g, Ef=ef, gap=gap, metallic=bool(gap < METALLIC_GAP_EV),
               e_hull=e_above_hull(comp.as_dict(), ef),
               energy_source="DFT" if jarvis_row is not None else "ALIGNN",
               ceramic=bool(set(comp.as_dict()) & CERAMIC_ANIONS))
    if k > 0 and g > 0:
        out.update(mechanics(k, g, vpa))
    return out


def structure_files(atoms):
    """CIF and POSCAR text of a structure, for download."""
    from pymatgen.core import Lattice, Structure
    s = Structure(Lattice(atoms.lattice_mat), atoms.elements, atoms.frac_coords)
    return s.to(fmt="cif"), s.to(fmt="poscar")
