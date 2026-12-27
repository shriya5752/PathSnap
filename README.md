![PathSnap · The Route Atlas — From noisy GPS to a connected route](docs/assets/banner.svg)

<p align="center">
  <a href="#run-locally">Run locally</a> ·
  <a href="#three-journeys">Sample journeys</a> ·
  <a href="#how-it-works">Architecture</a> ·
  <a href="#academic-results">Results</a> ·
  <a href="backend/README.md">API guide</a>
</p>

When two streets are 16 metres apart, a GPS reading can land closer to the wrong one. **PathSnap** uses the points before and after it to work out which sequence of roads best explains the journey. This is called *map matching*.

The repository includes a trained classifier and three generated journeys. Each click on **Reconstruct route** runs inference on your machine. You can try all three without downloading the academic dataset.

## Three journeys

Start with **Urban Turns**. Switch between **GPS**, **Route** and **Overlay** to see where the terracotta observations drift away from the teal route. This journey includes an authored reference so you can check the model's choices.

![Urban Turns in Route Atlas with 27 GPS observations, a reconstructed route and journey metrics](docs/assets/urban-turns.png)

| [Parallel Roads](docs/assets/parallel-roads.png) | [Signal Gap](docs/assets/signal-gap.png) |
| --- | --- |
| Two roads run side by side. Watch which corridor the decoder selects as the observations drift between them. | A 23-second outage exceeds the decoder's ten-second limit. The map draws two blocks and leaves the gap open. |
| [![Parallel Roads reconstruction](docs/assets/parallel-roads.png)](docs/assets/parallel-roads.png) | [![Signal Gap reconstruction with two separate route blocks](docs/assets/signal-gap.png)](docs/assets/signal-gap.png) |

Both journeys show **N/A** for accuracy because neither has a reference route. Continuity counts connected transitions among eligible pairs and excludes invalid time gaps. A continuous route can still follow the wrong street.

All three screenshots show local trained inference on [generated roads and observations](sample_data/README.md). Timing varies by machine. These examples illustrate model behaviour and cannot establish real-world accuracy.

## How it works

![React sends a trip ID to FastAPI. A spatial index finds candidate roads, eight features feed the classifier, and HMM transitions and Viterbi produce route blocks for Leaflet.](docs/assets/architecture.svg)

1. **Find nearby roads.** [Preprocessing](preprocessing/) searches a spatial index for directed road segments near each observation.
2. **Score each candidate.** Eight features describe how well the road fits the GPS reading and movement. The [trained classifier](artifacts/person2/model_metadata.json) scores each candidate.
3. **Connect observations.** The [hidden Markov model](backend/hmm.py) accounts for travel between candidate roads. [Viterbi](backend/viterbi.py) selects a sequence for each uninterrupted block.
4. **Inspect the result.** [Route Atlas](frontend/src/components/RouteMap.jsx) draws each block independently and lets you compare it with the input points.

## Academic results

On ten student-test trips, adding Viterbi to the same classifier improved pointwise accuracy by **4.78 percentage points**. The largest improvement was in how closely the predicted road sequence matched the reference.

| Metric | Classifier alone | Classifier + Viterbi |
| --- | ---: | ---: |
| Pointwise accuracy | 88.45% | **93.23%** |
| Route continuity | 88.58% | **99.92%** |
| Mean sequence similarity | 42.39% | **73.29%** |

These [historical results](results/hgb_student_test_viterbi.csv) pool correct observations and connected pairs over their respective eligible totals. Sequence similarity is the mean of the ten trip scores. The three examples above are separate from this evaluation.

<details>
<summary>Team 067 experiments and model selection</summary>

The [academic dataset](results/person1/partition_summary.csv) contained 208,417 observations across 80 training trips and 19,160 observations across ten student-test trips. The team aligned observations to the reference route in travel order and excluded ambiguous or distant matches from supervised learning.

The team compared five classifiers using [trip-grouped cross-validation](results/person2/sampled_80trip_summary.csv). The table shows the original model comparison before route decoding.

| Classifier | CV macro F1 | Student-test top-1 | Student-test macro F1 | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.8417 | 0.8730 | 0.8509 | 0.1284 |
| KNN | 0.8719 | 0.8458 | 0.8868 | 0.2806 |
| Decision tree | 0.8874 | 0.8572 | 0.9028 | 0.2706 |
| Random forest | 0.9006 | 0.8845 | 0.9155 | 0.0779 |
| Histogram gradient boosting | 0.9058 | 0.8825 | 0.9198 | 0.0713 |

The [20-trial Optuna experiment](results/person2/bayesian_trials.csv) reached a best grouped CV macro F1 of 0.906262. The decoder comparison and Route Atlas use the [separately trained model](artifacts/person2/model_metadata.json) with 100 iterations and 31 maximum leaf nodes. See the [tuning comparison](results/person2/tuned_vs_untuned_student_test.csv) for the other model.

The pooled results hide some trade-offs. On trip `00000007`, continuity rose from 90.10% to 100% while pointwise accuracy fell from 92.28% to 88.58%.

</details>

## Run locally

Use Python 3.14 and Node.js 22.13 or newer in the 22.x series. Open PowerShell in the repository root.

**Terminal 1 · FastAPI and the trained model**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-model.txt
$env:PATHSNAP_MODE = 'trained'
$env:PATHSNAP_TRIP_ROOT = (Resolve-Path 'sample_data').Path
$env:PATHSNAP_MODEL = (Resolve-Path 'artifacts/person2/hgb_full_train.joblib').Path
$env:PATHSNAP_EVALUATE_REFERENCE = '1'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

The API validates its configured model and catalog before serving. Check trained readiness from another PowerShell with `Invoke-RestMethod http://127.0.0.1:8000/ready`.

**Terminal 2 · React and Leaflet**

Start in the repository root again.

```powershell
Set-Location frontend
npm.cmd ci
$env:VITE_DEMO_MODE = 'false'
$env:VITE_API_URL = 'http://127.0.0.1:8000'
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

Open http://localhost:5173, choose a journey, and select **Reconstruct route**. The model in reconstruction details should be **HistGradientBoostingClassifier + HMM/Viterbi**. The generated road layer is drawn from the trip files on a neutral map. See the [sample catalog](sample_data/README.md) for trip IDs and metric interpretation.

## Hosting the sample app

The [Render and Vercel guide](report/deployment.md) covers the Linux image, free-tier constraints, allowed origins and checks for trained inference. The public configuration serves only the three bundled journeys.

## Tests and configuration

<details>
<summary>Python, frontend and browser checks</summary>

From the repository root, use the environment created above. Optional ingestion tests require the [ingestion dependencies](report/real-world-ingestion.md).

```powershell
$env:Path = "$(Resolve-Path .venv\Scripts);$env:Path"
python -m pip install -r backend/requirements-test.txt
python -m pytest -p no:cacheprovider tests
Set-Location frontend
node --test tests/api.test.js
npm.cmd run lint
$env:VITE_API_URL = '/'
npm.cmd run build
```

The production build uses same-origin API requests by default. Serve the API at the same origin or set an HTTPS `VITE_API_URL` at build time and allow the frontend origin on the API. The public build requires trained readiness and rejects loopback API URLs and fixture mode. To use local fixtures for development, set `VITE_DEMO_MODE=true` before starting Vite.

The Playwright tests launch a trained Uvicorn instance and Vite on dedicated loopback ports. Run from `frontend/` after installing the Python and Node dependencies.

```powershell
npx.cmd playwright install chromium
npx.cmd playwright test
```

On Windows, set `$env:PATHSNAP_BROWSER_CHANNEL = 'msedge'` to use installed Microsoft Edge. Set `$env:PATHSNAP_SCREENSHOTS = (Join-Path (Get-Location) '../output/milestone3')` to capture desktop and mobile screenshots of Signal Gap.

</details>

## Data and reproducibility

The [sample generator](scripts/generate_sample_trips.py) uses seed `20261128`. Run `python scripts/generate_sample_trips.py` to regenerate the bundled catalog.

See the [GPX and OpenStreetMap workflow](report/real-world-ingestion.md) to convert a short vehicle track into a private local trip for the trained API.

<details>
<summary>Original academic dataset workflow</summary>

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

Open the generated HTML in a browser. Basemap tiles require network access. Keep private trip files and interactive maps outside version control. Folium embeds GPS coordinates and road geometry directly in the HTML. The public demo reads only the three generated journeys when started with the configuration above.

For permitted local evaluation, set `PATHSNAP_TRIP_ROOT` to the extracted `student_test` directory in the trained setup above. Enable reference evaluation only when permitted. The running API exposes [interactive documentation](http://127.0.0.1:8000/docs).

See [Person 1 handoff](preprocessing/HANDOFF.md) for the interface, label assumptions and evaluation rules.

</details>

## Credits

PathSnap began as an academic project by **Team 067** · Shriyadita Mohanty (Shriya), Shriya Vasundhara Singh, Shruti Choudhary and Shristi Shukla.

[Team report](report/Report_067.pdf) · [Original demonstration screenshots](report/screenshots/) · [Integration notes](report/integration.md) · [Original academic README](https://github.com/shriya5752/PathSnap/blob/ab17e29cf8f7df0a3b6f554b5bd056b614acac2e/README.md)

The portfolio version adds reproducible sample journeys, trained API readiness checks, interactive route comparisons and local GPX / OpenStreetMap import tools.
