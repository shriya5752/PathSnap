# PathSnap

PathSnap reconstructs vehicle routes from noisy GPS observations using candidate road generation, a trained HistGradientBoosting classifier, and HMM/Viterbi decoding. Route Atlas displays the observations and reconstruction on an interactive map.

## Run the trained sample catalog locally

Use PowerShell with Python 3.14 and Node 22 (22.13 or newer in the 22.x series). From the repository root, install the backend dependencies, regenerate the checked-in samples, and start the API.

```powershell
python -m pip install -r backend/requirements-model.txt
python scripts/generate_sample_trips.py
$env:PATHSNAP_MODE = 'trained'
$env:PATHSNAP_TRIP_ROOT = (Resolve-Path 'sample_data').Path
$env:PATHSNAP_MODEL = (Resolve-Path 'artifacts/person2/hgb_full_train.joblib').Path
$env:PATHSNAP_EVALUATE_REFERENCE = '1'
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

The API validates its configured model and catalog before serving. Check trained readiness from another PowerShell with `Invoke-RestMethod http://127.0.0.1:8000/ready`.

From a second PowerShell at the repository root, start the frontend. The session variables override any saved Vite environment settings.

```powershell
Set-Location frontend
npm.cmd ci
$env:VITE_DEMO_MODE = 'false'
$env:VITE_API_URL = 'http://127.0.0.1:8000'
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

Open http://localhost:5173, choose a trip, and select **Reconstruct Route**. The model in the reconstruction details should be **HistGradientBoostingClassifier + HMM/Viterbi**. See the [sample catalog](sample_data/README.md) for trip IDs and how to interpret results.

Run the tests from a PowerShell at the repository root after installing the backend dependencies. The backend tests load the checked-in classifier directly and need no running server.

```powershell
python -m pip install -r backend/requirements-test.txt
python -m pytest -p no:cacheprovider tests
Set-Location frontend
node --test tests/api.test.js
```

## Academic dataset workflow

Extract the supplied Student folder ZIP outside the repository or into an ignored directory. It must contain `train/` and `student_test/`, with numbered trip directories.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-person1.txt
python -m preprocessing.explore_data --data "../Student folder" --output results/person1
python -m visualizations.create_maps "../Student folder/train/00000001" results/person1/train_map.html
python -m unittest discover -s tests -p test_preprocessing.py
```

Open the generated HTML in a browser. Basemap tiles require network access. No raw academic data or row-level derivatives from that dataset are committed publicly. Team members regenerate those files locally from the supplied dataset. Recorded experimental results remain under `results/`.

See [Person 1 handoff](preprocessing/HANDOFF.md) for the interface, label assumptions and evaluation rules.
