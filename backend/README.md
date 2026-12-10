# Landslide Watch backend — integration foundation

Copy the `backend` folder into the existing Landslide_ML repository. If you already have a backend, compare files first; do not replace existing custom work blindly. Existing frontend, scripts, models, data, and root requirements are not included or modified.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements-dev.txt
python -m pytest backend/tests -q
python -m uvicorn backend.main:app --reload
```

Endpoints:
- GET / — project/version/running
- GET /api/v1/health — process health, not model readiness
- GET /api/v1/integration/status — explicitly disconnected model/weather/sensor flags and presence of scripts/run_v1_decision_demo.py (file presence only)
- GET /docs — FastAPI documentation

Existing frontend health polling needs no changes. CORS permits localhost:5173 and 127.0.0.1:5173 only. If Vite uses another port, add that exact origin to backend/main.py. The integration status endpoint is optional and is not consumed by the existing frontend.

## Not implemented
Real prediction endpoints, adapters, weather, sensors, database, and hardware control are deliberately absent. The actual model interfaces and decision script have not been inspected for this bundle. No synthetic or operational prediction is returned. For the next stage, inspect scripts/run_v1_decision_demo.py, model loaders, inference feature schemas, and saved model metadata before defining the prediction API. Do not run the demo automatically from HTTP requests.

## Git
Commit backend source, tests and requirements, not .venv, __pycache__, .pytest_cache, .env.local or secrets. Check git status before staging.
