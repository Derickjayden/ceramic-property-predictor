"""Ceramic Property Predictor: two pages.

  Predict a structure   load / build / edit a crystal, predict hardness, toughness and stability,
                        and add the result to your database
  Search candidates     find ceramics by hardness, fracture toughness, stability and chemistry across
                        DFT, ALIGNN, generated and user-added compounds

Run locally:  double-click run_app.bat   (or: streamlit run app.py)
"""

import streamlit as st

import predictor as P

st.set_page_config(page_title="Ceramic Property Predictor", page_icon="💎", layout="wide")

pages = st.navigation([
    st.Page("views/predict.py", title="Predict a structure", icon=":material/science:", default=True),
    st.Page("views/search.py", title="Search candidates", icon=":material/search:"),
])

with st.sidebar:
    st.markdown("## 💎 Ceramic Property Predictor")
    st.markdown("Predicts **Vickers hardness**, **fracture toughness** and **stability** of a ceramic from its "
                "crystal structure, and searches ~23,000 ceramics for the best candidates.")
    st.markdown("**How it works**")
    st.markdown(
        "1. Load a structure (database, template, file, or build your own)\n"
        "2. Adjust the cell and atoms if you like\n"
        "3. Optional relaxation with the ALIGNN force field\n"
        "4. ALIGNN predicts stiffness (K, G), formation energy and band gap\n"
        "5. Hardness: Mazhnik & Oganov (2019); toughness: Niu et al. (2019)\n"
        "6. Stability: energy above the convex hull of all JARVIS-DFT compounds")
    st.markdown("**Typical error of ML estimates** (vs DFT, 2,056 unseen ceramics)")
    st.markdown(f"- Hardness ±{P.EXPECTED_ERROR['H']} GPa, K_IC ±{P.EXPECTED_ERROR['KIC']} MPa·m½\n"
                "- DFT itself vs lab: hardness ±3.6 GPa, K_IC ±0.44")
    st.caption("Predictions are for dense, perfect single-phase crystals. Use them to rank and shortlist; "
               "confirm with DFT and lab tests. Models: ALIGNN (Choudhary & DeCost, npj Comput. Mater. 2021), "
               "data: JARVIS-DFT (NIST).")

pages.run()
