# Ceramic Property Predictor

Give it a crystal structure; it predicts the **Vickers hardness**, **fracture toughness** and **stability** of the
ceramic, before anything is made.

Stiffness comes from **ALIGNN**, NIST's pretrained graph neural network (used as published, no retraining). Hardness and
toughness are then calculated from that stiffness with two published models. Stability is checked against every
compound in the **JARVIS-DFT** database.

![workflow](https://img.shields.io/badge/structure-%E2%86%92%20ALIGNN%20K%2C%20G%20%E2%86%92%20hardness%20%2B%20toughness-1F7A8C)

## Run it in your browser (GitHub Codespaces, no install)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Derickjayden/ceramic-property-predictor?quickstart=1)

1. Click the button above (or **Code → Codespaces → Create codespace on main**).
2. **First time only:** wait ~10 minutes while it installs the packages and downloads the data and models
   (you can watch the progress in the terminal at the bottom).
3. The app opens in a new browser tab. If it doesn't, open the **Ports** tab at the bottom and click the 🌐 globe
   next to port 8501, or run `streamlit run app.py` in the terminal.
4. When finished, close the tab; the codespace stops by itself after 30 minutes idle. Reopen it later from
   **github.com/codespaces** — it starts in seconds because everything is already installed.

Free personal accounts include about 60 hours a month on the 2-core machine this app uses.

## What you can do
The app has two pages (switch between them in the left sidebar).

### Page 1 · Predict a structure
1. **Load a structure** in one of four ways
   | Source | You give | |
   |---|---|---|
   | Known compound | a formula, e.g. `ZrB2` | picks from every structure JARVIS has for it |
   | Template + element swap | a structure type (rock salt, wurtzite, corundum, AlB₂-type, …) and the element for each site; mixes like `Ti:0.5, Zr:0.5` | swaps your elements into a known ceramic |
   | Upload | a CIF or POSCAR file | |
   | Build from scratch | a crystal system to start from | then set everything yourself in step 2 |
2. **Check or adjust it**: edit the cell lengths *a, b, c* (Å) and angles *α, β, γ* (°), scale the whole cell, and
   add, delete or move atoms (fractional coordinates). A 3D preview updates as you type, and the app warns about
   atoms that sit too close together.
3. **Predict**, with a choice of relaxation (ALIGNN force field):
   - relax atoms **and** cell (lowest-energy shape; undoes your cell edits),
   - relax atoms only (keeps your cell lengths and angles),
   - no relaxation (uses the structure exactly as entered).

**Outputs:** hardness (GPa and HV), fracture toughness K_IC, energy above hull, band gap / metallic flag, bulk, shear
and Young's modulus, Poisson's ratio, Pugh ratio G/B, density, a hardness-vs-toughness map against ~7,800 stable
ceramics, a 3D view, and CSV / CIF / POSCAR downloads.

4. **Add to your database**: one click saves the prediction (with an optional note) as a `USER-####` entry, so it
   shows up on the Search page next to the built-in ceramics.

### Page 2 · Search candidates
Searches ~22,900 ceramics, plus anything you have added:

| Source | Count | Stiffness from |
|---|---|---|
| DFT | 5,042 | DFT elastic tensor (JARVIS), the most reliable |
| ALIGNN | 17,059 | ALIGNN, for JARVIS compounds without a tensor |
| Generated | 785 | new compounds made by element swaps into known ceramics |
| User-added | yours | predictions you saved on page 1 |

- **Filter** by ceramic family (oxide, carbide, nitride, boride), an element it must contain, minimum hardness,
  minimum fracture toughness, stability (energy above hull), electrical type and source.
- **Sort** by hardness, toughness, or a balance of both.
- See the matches on a hardness-vs-toughness map (with alumina and SiC for reference) and in a table.
- **Click a row** to open that structure in the predictor (to check, edit or re-predict it); your own entries can
  also be removed from there.
- Download all matches as CSV.

Your saved entries live in `data/user_added.csv` and `data/user_structures/` on your own computer or codespace and
are not uploaded to GitHub.

## Install and run
Python 3.10–3.12 recommended.
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501. The first start downloads the JARVIS-DFT table (~48 MB) and the ALIGNN models
(~100 MB) and takes a few minutes; after that each prediction takes a few seconds. A GPU is optional: on a normal CPU
it is still seconds per structure. On Windows you can also double-click `run_app.bat` (edit the Python path inside).

Check the install without opening the browser:
```bash
python smoke_test.py
```

## How the numbers are made
| Step | Method |
|---|---|
| Relaxation | ALIGNN-FF (MPtrj model), FIRE optimiser; cell relaxation optional |
| Bulk K, shear G | ALIGNN `bulk_modulus_kv_knn`, `shear_modulus_gv_knn` (Voigt) × 0.991 / 0.937 (Voigt → Voigt-Reuss-Hill, fitted on 5,042 JARVIS ceramic tensors) |
| E, ν | E = 9KG / (3K + G), ν = (3K − 2G) / (2(3K + G)) |
| Hardness | H = 0.096 · χ(ν) · E, χ(ν) = (1 − 8.5ν + 19.5ν²) / (1 − 7.5ν + 12.2ν² + 19.6ν³) (Mazhnik & Oganov 2019) |
| Toughness | K_IC = V₀^(1/6) · G · (K/G)^(1/2), V₀ = volume per atom (Niu, Niu & Oganov 2019) |
| Formation energy, band gap | ALIGNN `formation_energy_peratom_knn`, `optb88vdw_bandgap_knn` |
| Stability | energy above the convex hull of all JARVIS-DFT compounds (pymatgen) |

For compounds JARVIS already has with a DFT elastic tensor (and no edits), the DFT stiffness is used instead of ALIGNN.

**Accuracy** (average miss vs DFT on 2,056 ceramics ALIGNN never trained on): hardness 1.5 GPa, toughness
0.19 MPa·m½. DFT itself vs lab measurements: hardness 3.6 GPa, toughness 0.44 MPa·m½.

## Limits
- Dense, perfect, single-phase crystals at 0 K: no porosity, grains or defects.
- Template and hand-built structures are guesses; the real compound may prefer another structure.
- ALIGNN reads ultra-stiff materials low; no Born (mechanical) stability check without a DFT tensor.
- The toughness formula has no metallic correction, so metallic ceramics read low.
- Use it to rank and shortlist; confirm the best candidates with DFT and lab tests.

## Files
| File | What it is |
|---|---|
| `app.py` | web interface entry point (Streamlit): sidebar and page navigation |
| `views/predict.py` | page 1: load, edit, predict, add to database |
| `views/search.py` | page 2: search candidates by hardness, toughness, stability and chemistry |
| `predictor.py` | engine: structures, editing, relaxation, ALIGNN, formulas, hull, candidate database and search |
| `naming.py` | common chemical names (e.g. TiB₂ → titanium diboride) |
| `smoke_test.py` | quick check that everything installs and runs |
| `data/` | scored ceramic tables and generated compounds (the JARVIS download and your saved entries stay local) |
| `run_app.bat` | Windows launcher |

## Credits
- ALIGNN: K. Choudhary, B. DeCost, *npj Comput. Mater.* 7, 185 (2021); code and models: github.com/usnistgov/alignn
- JARVIS-DFT: K. Choudhary et al., *npj Comput. Mater.* 6, 173 (2020)
- Hardness model: E. Mazhnik, A. R. Oganov, *J. Appl. Phys.* 126, 125109 (2019)
- Toughness model: H. Niu, S. Niu, A. R. Oganov, *J. Appl. Phys.* 125, 065105 (2019)
- pymatgen: S. P. Ong et al., *Comput. Mater. Sci.* 68, 314 (2013)

Developed by Derick Bishop at The University of Texas at El Paso (UTEP) as part of a DFT-guided ceramic discovery
project.

## License
The code in this repository is released under the [MIT License](LICENSE). The ALIGNN models and the JARVIS-DFT data
are downloaded at run time from NIST and remain under their own terms; please cite the works listed above.
