@echo off
REM One-command launcher (Windows)
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
