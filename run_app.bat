@echo off
rem Double-click to open the Ceramic Property Predictor in your web browser.
rem Needs the environment at C:\venvs\cdp with requirements.txt installed (see README.md).
pushd "%~dp0"
if exist "C:\venvs\cdp\Scripts\python.exe" (
    "C:\venvs\cdp\Scripts\python.exe" -m streamlit run app.py
) else (
    echo Python environment not found at C:\venvs\cdp on this computer.
    echo Set it up once with:
    echo     python -m venv C:\venvs\cdp
    echo     C:\venvs\cdp\Scripts\python.exe -m pip install -r requirements.txt
)
popd
pause
