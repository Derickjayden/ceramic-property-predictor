"""Page 2 · Search candidates: find ceramics by hardness, fracture toughness, stability and chemistry.

Same filters as find_materials.py in the ceramic discovery program, over
  DFT (JARVIS + DFT stiffness) · ALIGNN (JARVIS, ML stiffness) · Generated (element swaps) · User-added (saved here).
Pick a row to open it in the predictor (to check or edit it) or, for your own entries, to remove it.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import predictor as P

TEAL, AMBER, NAVY = "#1F7A8C", "#C98A2E", "#222D40"
SRC_COLOURS = {"DFT": "#1F7A8C", "ALIGNN": "#7FB8C4", "Generated": "#C98A2E", "User-added": "#A83A32"}
STABILITY = {"Stable (≤ 0.01 eV/atom)": 0.01, "Nearly stable (≤ 0.05)": 0.05,
             "Possibly makeable (≤ 0.1)": 0.10, "Any": None}
SORTS = {"Hardness": "hardness", "Toughness": "toughness", "Balance of both": "balanced"}


@st.cache_resource(show_spinner="Loading the candidate database…")
def builtin():
    return P.builtin_candidates()


st.title("Search candidates")
db = pd.concat([builtin(), P.user_candidates()], ignore_index=True)
counts = db["stiffness_source"].value_counts()
st.caption(" · ".join(f"**{counts.get(s, 0):,}** {s}" for s in P.SOURCES) +
           " ceramics. DFT = stiffness from a DFT tensor (most reliable); ALIGNN = machine-learning stiffness for "
           "JARVIS compounds; Generated = new compounds from element swaps; User-added = your saved predictions.")

# ------------------------------------------------------------------ filters
with st.form("filters"):
    c = st.columns([2, 1.2, 2.4])
    families = c[0].multiselect("Ceramic family", list(P.FAMILIES), placeholder="Any",
                                help="Dominant non-metal: oxide (O), carbide (C), nitride (N), boride (B)")
    element = c[1].text_input("Must contain element", placeholder="e.g. Si, Ti, Zr")
    sources = c[2].multiselect("Include", P.SOURCES, default=P.SOURCES)
    c = st.columns(5)
    min_h = c[0].number_input("Min hardness (GPa)", 0.0, 80.0, 14.7, 0.5,
                              help="1 GPa ≈ 102 HV. Alumina ≈ 17.6 GPa, SiC ≈ 31 GPa, 39 GPa ≈ superhard")
    min_k = c[1].number_input("Min toughness K_IC (MPa·m½)", 0.0, 10.0, 0.0, 0.25)
    stab = c[2].selectbox("Stability (energy above hull)", list(STABILITY))
    elec = c[3].selectbox("Electrical type", ["Any", "Insulator / semiconductor", "Metallic"],
                          help="The toughness formula is most reliable for insulators")
    sort = c[4].selectbox("Sort by", list(SORTS), index=2)
    go_ = st.form_submit_button("Search", type="primary")

el = element.strip().capitalize() or None
res = P.search(db, families=families or None, element=el, min_h=min_h or None, min_k=min_k or None,
               max_ehull=STABILITY[stab], sources=sources or None,
               electrical={"Insulator / semiconductor": "insulator", "Metallic": "metallic"}.get(elec),
               sort=SORTS[sort])

st.subheader(f"{len(res):,} matches")
if res.empty:
    st.info("No ceramics match. Try lowering the hardness or toughness, or allowing less stable compounds.")
    st.stop()

# ------------------------------------------------------------------ plot
fig = go.Figure()
for src in P.SOURCES:
    d = res[res["stiffness_source"] == src]
    if len(d):
        fig.add_trace(go.Scattergl(
            x=d["toughness_MPa_m05"], y=d["hardness_GPa"], mode="markers", name=f"{src} ({len(d)})",
            marker=dict(size=9 if src == "User-added" else 6, color=SRC_COLOURS[src],
                        symbol="star" if src == "User-added" else "circle"),
            text=d["formula"] + " · " + d["spg_symbol"].astype(str) + " · " + d["jid"].astype(str),
            hovertemplate="%{text}<br>H %{y:.1f} GPa, K_IC %{x:.2f} MPa·m½<extra></extra>"))
ref = P.scored_tables().set_index("jid")
for jid, name in (("JVASP-32", "Alumina"), ("JVASP-8158", "SiC")):
    r = ref.loc[jid]
    fig.add_trace(go.Scatter(x=[r.toughness_MPa_m05], y=[r.hardness_GPa], mode="markers+text", text=[name],
                             textposition="top left", showlegend=False,
                             marker=dict(size=12, color=NAVY, symbol="diamond")))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                  xaxis_title="Fracture toughness K_IC (MPa·m½)", yaxis_title="Vickers hardness (GPa)",
                  legend=dict(orientation="h", y=1.08), title="Matches: hardness vs toughness (up and right is better)")
fig.update_xaxes(gridcolor="#EEE"); fig.update_yaxes(gridcolor="#EEE")
st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ table
show = st.selectbox("Rows to show", ["25", "50", "100", "all"], index=1)
view = res if show == "all" else res.head(int(show))
table = pd.DataFrame({
    "Name": view["name"], "Formula": view["formula"], "Structure": view["spg_symbol"],
    "Hardness (GPa)": view["hardness_GPa"].round(1), "Hardness (HV)": (view["hardness_GPa"] * P.GPA_TO_HV).round(0),
    "K_IC (MPa·m½)": view["toughness_MPa_m05"].round(2), "E_hull (eV/atom)": view["e_above_hull"].round(3),
    "G/B": view["pugh_G_over_B"].round(2), "Metallic": view["metallic"].map({True: "yes", False: "no"}),
    "Source": view["stiffness_source"], "Made from": view["made_from"], "ID": view["jid"]})
st.caption("Click a row to open it in the predictor (to check, edit or re-predict it).")
sel = st.dataframe(table, hide_index=True, width="stretch", height=min(38 + 35 * len(table), 560),
                   on_select="rerun", selection_mode="single-row", key="results_table")

rows = sel.selection.rows if sel and sel.selection else []
if rows:
    pick = view.iloc[rows[0]]
    jid = str(pick["jid"])
    c = st.columns([2.2, 1.4, 1.4, 3])
    c[0].markdown(f"**{pick['formula']}** ({pick['spg_symbol']}) · {jid}")
    if c[1].button("Open in predictor", type="primary"):
        try:
            atoms, row, origin = P.structure_for(jid)
            st.session_state["handoff"] = (atoms, row, {"origin": origin,
                                                        "source": "jarvis" if jid.startswith("JVASP") else "file"})
            st.switch_page("views/predict.py")
        except Exception as exc:
            st.error(f"Could not load this structure: {exc}")
    if jid.startswith("USER"):
        if c[2].button("Remove from database"):
            P.remove_user_entry(jid)
            st.success(f"Removed {jid}.")
            st.rerun()

st.download_button("Download all matches (CSV)", res.drop(columns=["elements"], errors="ignore").to_csv(index=False),
                   "ceramic_search_results.csv")
st.caption("Predictions are for dense, perfect crystals. DFT rows are the most reliable; ALIGNN, Generated and "
           "User-added rows carry larger errors (about ±1.5 GPa hardness vs DFT). Confirm the best few with DFT "
           "and lab tests.")
