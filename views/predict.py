"""Page 1 · Predict a structure: give a crystal structure, get hardness, toughness and stability.

Step 1  load a structure (JARVIS, template + element swap, file upload, or build from scratch)
Step 2  check or adjust it: cell lengths a, b, c, angles alpha, beta, gamma, and the atom list
Step 3  predict: ALIGNN stiffness (K, G) -> Mazhnik-Oganov hardness and Niu toughness, plus stability
Then    optionally add the result to your database, so it shows up on the Search page
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import predictor as P

TEAL, AMBER, NAVY, GREY = "#1F7A8C", "#C98A2E", "#222D40", "#B9BEC6"
PALETTE = ["#1F7A8C", "#C98A2E", "#A83A32", "#2E8B57", "#6A5ACD", "#222D40"]
RELAX_OPTS = ["Relax atoms and cell (lowest-energy shape; changes your cell edits)",
              "Relax atoms only (keep my cell lengths and angles)",
              "No relaxation (use exactly as entered)"]


# ------------------------------------------------------------------ cached loaders
@st.cache_resource(show_spinner="Loading JARVIS-DFT database (first time only)…")
def load_db():
    P.jarvis(); return True


@st.cache_resource(show_spinner="Loading ALIGNN models (first time only)…")
def load_models():
    P.models(); return True


@st.cache_data(show_spinner=False)
def map_data():
    t = P.scored_tables()
    return t[t["e_above_hull"] <= 0.01][["formula", "spg_symbol", "hardness_GPa", "toughness_MPa_m05", "stiffness_source"]]


@st.cache_data(show_spinner=False)
def references():
    t = P.scored_tables()
    ref = {}
    for jid, name in (("JVASP-32", "Alumina (Al₂O₃)"), ("JVASP-8158", "Silicon carbide (3C-SiC)")):
        r = t[t["jid"] == jid].iloc[0]
        ref[name] = (float(r.hardness_GPa), float(r.toughness_MPa_m05))
    return ref


@st.cache_data(show_spinner=False)
def known(formula):
    return P.known_structures(formula)


def structure_fig(atoms, title, height=420):
    """3D view of the unit cell: atoms coloured by element, cell edges in grey."""
    cart = np.asarray(atoms.cart_coords); lat = np.asarray(atoms.lattice_mat)
    fig = go.Figure()
    for j, el in enumerate(sorted(set(atoms.elements))):
        idx = [i for i, e in enumerate(atoms.elements) if e == el]
        fig.add_trace(go.Scatter3d(x=cart[idx, 0], y=cart[idx, 1], z=cart[idx, 2], mode="markers", name=el,
                                   marker=dict(size=9, color=PALETTE[j % len(PALETTE)], line=dict(width=0))))
    frac = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).T.reshape(-1, 3)
    corners = frac @ lat
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(frac[a] - frac[b]).sum() == 1:
                p, q = corners[a], corners[b]
                fig.add_trace(go.Scatter3d(x=[p[0], q[0]], y=[p[1], q[1]], z=[p[2], q[2]], mode="lines",
                                           line=dict(color="#999", width=2), showlegend=False, hoverinfo="skip"))
    fig.update_layout(title=title, height=height, margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h"),
                      scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, aspectmode="data"))
    return fig


def load(atoms, row, info):
    """Store a freshly loaded structure; every editor widget is keyed to its id so it resets."""
    st.session_state["struct"] = dict(atoms=atoms, row=row, info=info, id=st.session_state.get("sid", 0) + 1)
    st.session_state["sid"] = st.session_state["struct"]["id"]
    st.session_state.pop("result", None)


load_db(); load_models()

st.title("Predict a structure")
st.caption("Load a crystal structure, adjust it if you like, and predict its hardness, toughness and stability. "
           "Results can be added to your database and found again on the Search page.")

# ================================================================== STEP 1: load
st.subheader("1 · Load a crystal structure")
mode = st.radio("Structure source", ["Known compound (JARVIS)", "Template + element swap",
                                     "Upload a file (CIF / POSCAR)", "Build from scratch"], horizontal=True)
if st.session_state.get("mode") != mode:          # switching source clears the previous structure and result
    st.session_state["mode"] = mode
    st.session_state.pop("struct", None); st.session_state.pop("result", None)

# a candidate sent here from the Search page ("Open in predictor") arrives as a ready-loaded structure
if "handoff" in st.session_state:
    h_atoms, h_row, h_info = st.session_state.pop("handoff")
    load(h_atoms, h_row, h_info)
    st.info(f"Loaded from Search: {h_info['origin']}. Adjust it below or press Predict.")

if mode == "Known compound (JARVIS)":
    c1, c2 = st.columns([1, 2])
    formula = c1.text_input("Composition (formula)", "ZrB2", help="e.g. Al2O3, SiC, TiB2, ZrO2, HfC")
    try:
        hits = known(formula) if formula.strip() else pd.DataFrame()
    except Exception:
        hits = pd.DataFrame(); c2.error("Could not read that formula.")
    if formula.strip() and hits.empty:
        c2.warning(f"{formula} is not in JARVIS. Try a template, a file, or build it from scratch.")
    elif not hits.empty:
        labels = [f"{r.jid} · {r.spg_symbol} · {r.dimensionality} · E_hull {r.e_above_hull:.3f} eV/atom · "
                  f"{'DFT stiffness' if r.has_dft_tensor else 'no DFT stiffness'}" for r in hits.itertuples()]
        pick = c2.selectbox(f"{len(hits)} known structure(s), most stable first", labels)
        if st.button("Load structure"):
            jid = pick.split(" · ")[0]
            atoms, row = P.from_jarvis(jid)
            load(atoms, row, {"origin": f"JARVIS {jid} ({row['spg_symbol']}), DFT-relaxed", "source": "jarvis"})

elif mode == "Template + element swap":
    names = [f"{n}  —  e.g. {ex}" for n, _, _, ex in P.TEMPLATES]
    c1, c2 = st.columns([1, 1])
    i = c1.selectbox("Template structure", range(len(names)), format_func=lambda k: names[k])
    tname, tform, tspg, _ = P.TEMPLATES[i]
    tpl, tjid = P.template_atoms(tform, tspg)
    sites = sorted(set(tpl.elements), key=tpl.elements.index)
    c1.caption(f"Template: {tform} ({tspg}, JARVIS {tjid}). Replace each element; for a mixed site type "
               "fractions, e.g. `Ti:0.5, Zr:0.5`.")
    site_map, ok = {}, True
    for col, el in zip(c2.columns(len(sites)), sites):
        txt = col.text_input(f"{el} site → ", el, key=f"site_{tform}_{el}")
        try:
            site_map[el] = P.parse_site(txt)
        except Exception:
            ok = False; col.error("Not an element")
    if st.button("Load structure", disabled=not ok):
        atoms = P.substitute(tpl, site_map)
        load(atoms, None, {"origin": f"{tname} template ({tform}) with elements swapped", "source": "template",
                           "mixed": any(len(v) > 1 for v in site_map.values())})

elif mode == "Upload a file (CIF / POSCAR)":
    up = st.file_uploader("Structure file", type=["cif", "vasp", "poscar", "txt"],
                          help="CIF from a paper or database, or a VASP POSCAR")
    if up is not None and st.button("Load structure"):
        try:
            load(P.read_structure_file(up.name, up.getvalue()), None, {"origin": f"uploaded file {up.name}", "source": "file"})
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")

else:
    starter = st.selectbox("Starting point (you can change everything in step 2)", list(P.STARTERS))
    if st.button("Load structure"):
        params, rows = P.STARTERS[starter]
        load(P.atoms_from_cell(params, rows), None, {"origin": f"built from scratch ({starter.split(' (')[0]})",
                                                     "source": "scratch"})

if "struct" not in st.session_state:
    st.stop()

# ================================================================== STEP 2: check / adjust
S = st.session_state["struct"]; sid = S["id"]; base = S["atoms"]
st.subheader("2 · Check or adjust the structure")
st.caption("Cell lengths in Å, angles in degrees, atom positions as fractions of the cell (0–1). "
           "Add or delete atoms with the table's + and 🗑 buttons.")
c_edit, c_view = st.columns([3, 2])
with c_edit:
    a0, b0, cc0, al0, be0, ga0 = P.cell_parameters(base)
    cols = st.columns(6)
    a = cols[0].number_input("a (Å)", 0.5, 50.0, round(a0, 4), 0.01, format="%.4f", key=f"a_{sid}")
    b = cols[1].number_input("b (Å)", 0.5, 50.0, round(b0, 4), 0.01, format="%.4f", key=f"b_{sid}")
    c = cols[2].number_input("c (Å)", 0.5, 50.0, round(cc0, 4), 0.01, format="%.4f", key=f"c_{sid}")
    al = cols[3].number_input("α (°)", 30.0, 150.0, round(al0, 3), 0.5, format="%.3f", key=f"al_{sid}")
    be = cols[4].number_input("β (°)", 30.0, 150.0, round(be0, 3), 0.5, format="%.3f", key=f"be_{sid}")
    ga = cols[5].number_input("γ (°)", 30.0, 150.0, round(ga0, 3), 0.5, format="%.3f", key=f"ga_{sid}")
    scale = st.slider("Scale the whole cell (%)", 80, 120, 100, 1, key=f"scale_{sid}",
                      help="Shrinks or stretches all three lengths together, keeping the angles")
    rows0 = pd.DataFrame(P.atom_rows(base), columns=["element", "x", "y", "z"])
    edited = st.data_editor(rows0, num_rows="dynamic", width="stretch", key=f"atoms_{sid}",
                            column_config={c_: st.column_config.NumberColumn(format="%.4f") for c_ in "xyz"},
                            height=min(38 + 35 * (len(rows0) + 1), 320))
    params = (a * scale / 100, b * scale / 100, c * scale / 100, al, be, ga)
    try:
        atoms_ed = P.atoms_from_cell(params, edited.dropna(subset=["element"]).itertuples(index=False))
        problem = None
    except Exception as exc:
        atoms_ed, problem = None, str(exc)

if problem:
    st.error(f"This structure can't be used yet: {problem}")
    st.stop()

changed = (not np.allclose(P.cell_parameters(atoms_ed), P.cell_parameters(base), atol=1e-3)
           or atoms_ed.elements != base.elements
           or not np.allclose(np.asarray(atoms_ed.frac_coords) % 1, np.asarray(base.frac_coords) % 1, atol=1e-4))
dmin = P.shortest_distance(atoms_ed)
with c_view:
    st.plotly_chart(structure_fig(atoms_ed, "Preview"), width="stretch", key=f"preview_{sid}")
    st.caption(f"{atoms_ed.composition.reduced_formula} · {atoms_ed.num_atoms} atoms · "
               f"volume {atoms_ed.volume:.1f} Å³ · density {atoms_ed.density:.2f} g/cm³ · "
               f"shortest distance {dmin:.2f} Å" + (" · edited" if changed else ""))
if dmin < 0.9:
    st.warning(f"Two atoms are only {dmin:.2f} Å apart, which is closer than any real bond. Check the positions; "
               "relaxation may fail or give nonsense.")

# ================================================================== STEP 3: predict
st.subheader("3 · Predict")
from_db = S["info"]["source"] == "jarvis" and not changed
relax_choice = st.radio("Relaxation (ALIGNN force field)", RELAX_OPTS, index=2 if from_db else 0,
                        help="Relaxing moves atoms (and optionally the cell) to their lowest-energy positions. "
                             "Structures from JARVIS are already relaxed by DFT.")
if st.button("Predict", type="primary"):
    info = dict(S["info"])
    if changed:
        info["origin"] += ", edited by hand"
    atoms = atoms_ed
    with st.spinner("Relaxing and predicting…"):
        if relax_choice != RELAX_OPTS[2]:
            atoms, info["relax"] = P.relax(atoms_ed, cell=relax_choice == RELAX_OPTS[0])
            info["relax"]["cell"] = relax_choice == RELAX_OPTS[0]
        res = P.predict(atoms, S["row"] if (from_db and relax_choice == RELAX_OPTS[2]) else None)
    st.session_state["result"] = (res, atoms, info)
    st.session_state["result_n"] = st.session_state.get("result_n", 0) + 1

if "result" not in st.session_state:
    st.stop()

res, atoms, info = st.session_state["result"]
st.divider()

# ------------------------------------------------------------------ results header
src = "DFT stiffness tensor (JARVIS)" if res["source"] == "DFT" else "ALIGNN machine-learning estimate"
st.subheader(f"Results · {res['formula']}")
st.caption(f"Structure: {info['origin']} · {res['n_atoms']} atoms in the cell · stiffness from: **{src}**")
if "relax" in info:
    r = info["relax"]
    st.caption(f"Relaxation ({'atoms and cell' if r['cell'] else 'atoms only'}): "
               f"{'converged' if r['converged'] else 'NOT fully converged'} in {r['steps']} steps, "
               f"cell volume changed {r['volume_change_pct']:+.1f} %")

if "H" not in res:
    st.error("The predicted stiffness is not physical (K or G ≤ 0): this structure is likely unstable.")
    st.stop()

eh = res["e_hull"]
stab = ("stable" if eh <= 0.01 else "nearly stable" if eh <= 0.05 else "possibly makeable" if eh <= 0.1
        else "unlikely to form")
m = st.columns(4)
m[0].metric("Vickers hardness (GPa)", f"{res['H']:.1f}", f"{res['HV']:.0f} HV", delta_color="off", delta_arrow="off")
m[1].metric("Fracture toughness K_IC (MPa·m½)", f"{res['KIC']:.2f}")
m[2].metric("Energy above hull (eV/atom)", f"{0.0 if abs(eh) < 0.0005 else eh:.3f}", stab,
            delta_color="normal" if eh <= 0.05 else "inverse", delta_arrow="off")
m[3].metric("Electrical type", "metallic" if res["metallic"] else "insulator",
            f"band gap {max(res['gap'], 0):.2f} eV", delta_color="off", delta_arrow="off")
m = st.columns(6)
m[0].metric("Bulk modulus K (GPa)", f"{res['K']:.0f}")
m[1].metric("Shear modulus G (GPa)", f"{res['G']:.0f}")
m[2].metric("Young's E (GPa)", f"{res['E']:.0f}")
m[3].metric("Poisson's ratio", f"{res['nu']:.3f}")
m[4].metric("Pugh ratio G/B", f"{res['GB']:.2f}", "less brittle" if res["GB"] < 0.5 else "brittle",
            delta_color="off", delta_arrow="off")
m[5].metric("Density (g/cm³)", f"{res['density']:.2f}")

with st.expander("How hardness and toughness are calculated from ALIGNN's stiffness"):
    st.markdown(
        "1. ALIGNN predicts the bulk modulus **K** and shear modulus **G** from the structure "
        "(converted from Voigt to Voigt-Reuss-Hill averages: × 0.991 and × 0.937).\n"
        "2. Young's modulus and Poisson's ratio: **E = 9KG / (3K + G)**, **ν = (3K − 2G) / (2(3K + G))**\n"
        "3. Hardness (Mazhnik & Oganov 2019): **H = 0.096 · χ(ν) · E**, "
        "χ(ν) = (1 − 8.5ν + 19.5ν²) / (1 − 7.5ν + 12.2ν² + 19.6ν³)\n"
        "4. Toughness (Niu, Niu & Oganov 2019): **K_IC = V₀^(1/6) · G · (K/G)^(1/2)**, V₀ = volume per atom")

ref = references()
al_h, al_k = ref["Alumina (Al₂O₃)"]
cmp_h = "harder than" if res["H"] > al_h * 1.1 else "softer than" if res["H"] < al_h * 0.9 else "about as hard as"
cmp_k = "tougher than" if res["KIC"] > al_k * 1.1 else "more brittle than" if res["KIC"] < al_k * 0.9 else "about as tough as"
st.info(f"**In plain terms:** {res['formula']} is predicted to be **{cmp_h} alumina** ({al_h:.1f} GPa), "
        f"**{cmp_k} alumina** ({al_k:.2f} MPa·m½), and **{stab}**.")

notes = []
if res["source"] == "ALIGNN":
    notes.append(f"Stiffness is an ML estimate: expect about ±{P.EXPECTED_ERROR['H']} GPa on hardness and "
                 f"±{P.EXPECTED_ERROR['KIC']} on K_IC compared with DFT. No Born stability check (needs a DFT tensor).")
if res["energy_source"] == "ALIGNN":
    notes.append("Formation energy is an ML estimate (±0.03 eV/atom typical), so the stability is approximate.")
if info.get("relax") is None and info["source"] != "jarvis":
    notes.append("No relaxation: the structure was used exactly as entered. If it is far from its natural shape, "
                 "the stiffness and stability will be off.")
if info.get("relax") and not info["relax"]["cell"]:
    notes.append("Cell kept as entered: a squeezed or stretched cell gives stiffer or softer predictions than the "
                 "relaxed crystal.")
if info.get("mixed"):
    notes.append("Mixed site: the elements were placed at random in a supercell. Mixtures usually sit a little above "
                 "the hull at 0 K and can still form at high temperature (entropy).")
if res["metallic"]:
    notes.append("Metallic: the toughness formula has no metallic correction, so K_IC is likely under-predicted.")
if not res["ceramic"]:
    notes.append("No C, N, B or O: not a ceramic in this program's definition; the formulas may not apply.")
if info.get("relax") and not info["relax"]["converged"]:
    notes.append("The relaxation did not fully converge; treat the numbers with extra caution.")
for n in notes:
    st.warning(n)

c1, c2 = st.columns([3, 2])
with c1:
    md = map_data()
    fig = go.Figure()
    for srcname, col, name in (("DFT", GREY, "stable ceramics (DFT stiffness)"),
                               ("ALIGNN", "#D9DCE1", "stable ceramics (ALIGNN stiffness)")):
        d = md[md["stiffness_source"] == srcname]
        fig.add_trace(go.Scattergl(x=d["toughness_MPa_m05"], y=d["hardness_GPa"], mode="markers", name=name,
                                   marker=dict(size=5, color=col), text=d["formula"] + " " + d["spg_symbol"],
                                   hovertemplate="%{text}<br>H %{y:.1f} GPa, K_IC %{x:.2f}<extra></extra>"))
    for name, (h, k) in ref.items():
        fig.add_trace(go.Scatter(x=[k], y=[h], mode="markers+text", text=[name.split(" (")[0]], textposition="top left",
                                 marker=dict(size=11, color=TEAL, line=dict(color="white", width=1)), name=name))
    fig.add_trace(go.Scatter(x=[res["KIC"]], y=[res["H"]], mode="markers+text", text=[res["formula"]],
                             textposition="top right", textfont=dict(size=14, color=AMBER),
                             marker=dict(size=18, color=AMBER, symbol="star", line=dict(color=NAVY, width=1)),
                             name="your structure"))
    fig.update_layout(title="Where it sits among stable ceramics", height=460, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title="Fracture toughness K_IC (MPa·m½)", yaxis_title="Vickers hardness (GPa)",
                      xaxis_range=[0, max(6, res["KIC"] * 1.15)], yaxis_range=[0, max(45, res["H"] * 1.15)],
                      legend=dict(orientation="h", y=-0.2), plot_bgcolor="white")
    fig.update_xaxes(gridcolor="#EEE"); fig.update_yaxes(gridcolor="#EEE")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.plotly_chart(structure_fig(atoms, "Structure used for the prediction", 460), width="stretch")

cif, poscar = P.structure_files(atoms)
table = {"formula": res["formula"], "stiffness_source": res["source"], "structure": info["origin"],
         "hardness_GPa": round(res["H"], 2), "hardness_HV": round(res["HV"]), "toughness_MPa_m05": round(res["KIC"], 3),
         "K_GPa": round(res["K"], 1), "G_GPa": round(res["G"], 1), "E_GPa": round(res["E"], 1),
         "poisson": round(res["nu"], 3), "pugh_G_over_B": round(res["GB"], 3),
         "formation_energy_eV_atom": round(res["Ef"], 4), "e_above_hull_eV_atom": round(eh, 4),
         "band_gap_eV": round(res["gap"], 3), "metallic": res["metallic"], "density_g_cm3": round(res["density"], 3)}
d = st.columns(3)
d[0].download_button("Download results (CSV)", pd.DataFrame([table]).to_csv(index=False), f"{res['formula']}_results.csv")
d[1].download_button("Download structure (CIF)", cif, f"{res['formula']}.cif")
d[2].download_button("Download structure (POSCAR)", poscar, f"{res['formula']}_POSCAR")
with st.expander("All numbers and raw ALIGNN outputs"):
    st.json({**table, "alignn_raw": {k: round(v, 4) for k, v in res["alignn"].items()}})

# ------------------------------------------------------------------ add to database
st.divider()
st.subheader("Add to your database")
saved = st.session_state.get("saved_ids", {})
key = st.session_state.get("result_n", 0)
if key in saved:
    st.success(f"Saved as **{saved[key]}**. Find it on the Search page (source: User-added).")
    st.page_link("views/search.py", label="Go to Search candidates", icon=":material/search:")
else:
    st.caption("Saves this result and its structure (CIF) so it appears on the Search page next to the database "
               "compounds, labelled User-added. Everything is stored in this app's data folder.")
    c1, c2 = st.columns([3, 1])
    note = c1.text_input("Note (optional)", placeholder="e.g. TiC with γ = 100°, relaxed atoms only",
                         key=f"note_{key}")
    c2.write("")
    if c2.button("Add to database", type="primary", width="stretch"):
        uid = P.add_user_entry(res, atoms, info["origin"], note)
        saved[key] = uid
        st.session_state["saved_ids"] = saved
        st.rerun()
