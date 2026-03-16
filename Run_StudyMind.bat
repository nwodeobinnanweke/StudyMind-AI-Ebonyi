@echo off
echo Starting StudyMind AI Engine...
start /b ollama serve
timeout /t 5
echo Launching Offline Interface...
python -m streamlit run app.py
pause