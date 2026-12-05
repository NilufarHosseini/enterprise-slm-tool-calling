Set-Location (Split-Path -Parent $PSScriptRoot)
& '.\.venv-demo\Scripts\python.exe' -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
