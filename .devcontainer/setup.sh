#!/usr/bin/env bash
# One-time setup for GitHub Codespaces (run automatically by devcontainer.json).
set -e
echo "== Installing CPU-only PyTorch (no GPU in Codespaces) =="
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
echo "== Installing the app's packages =="
pip install --no-cache-dir -r requirements.txt
echo "== Downloading the JARVIS-DFT table and ALIGNN models (one time) =="
python - <<'EOF'
import predictor as P
P.jarvis()
P.models()
try:
    from alignn.ff.calculators import AlignnAtomwiseCalculator
    AlignnAtomwiseCalculator(device="cpu")
except Exception as exc:      # the force field also downloads on first relaxation if this fails
    print("force-field pre-download skipped:", exc)
print("Setup complete.")
EOF
echo "== Done. The app starts automatically; if not, run:  streamlit run app.py =="
