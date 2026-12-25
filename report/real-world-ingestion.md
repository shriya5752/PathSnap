# Import a Bengaluru vehicle journey

Use a local GPX that you recorded or have permission to process. A short trip is best for this workflow. PathSnap keeps imported trips and OSM snapshots under the ignored `data/` directory by default. Only the bounding box and OSM query are sent to the road-data service. A tight box can reveal the area of travel, so use a previously downloaded GraphML snapshot when the trip area must stay offline.

## Convert and run

Run from the repository root in PowerShell with the Python environment used for the trained backend.

```powershell
python -m pip install -r backend/requirements-model.txt -r requirements-ingest.txt
$gpx = 'C:\path\to\local-recorded-journey.gpx'
python -m scripts.convert_trip $gpx --trip-id 00002001
$env:PATHSNAP_MODE = 'trained'
$env:PATHSNAP_TRIP_ROOT = (Resolve-Path 'data/real_trips').Path
$env:PATHSNAP_MODEL = (Resolve-Path 'artifacts/person2/hgb_full_train.joblib').Path
$env:PATHSNAP_EVALUATE_REFERENCE = '0'
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

From another PowerShell, check the backend. Use the existing [Route Atlas startup instructions](../README.md#run-the-trained-sample-catalog-locally) for the frontend. The imported trip appears by ID. The current sample metadata endpoint is for the generated catalog. Keep the imported trip in its own root when testing locally.

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/ready'
Invoke-RestMethod 'http://127.0.0.1:8000/trips'
Invoke-RestMethod 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json' -Body '{"trip_id":"00002001"}'
```

The output is a new eight-digit directory with `.track`, `.nodes`, `.arcs`, and `provenance.json`. The import requires no ground-truth route. Reference accuracy remains unavailable.

### Standalone extraction and offline replay

```powershell
# Write a track independently. Create the destination parent first.
python -m scripts.ingest_gpx $gpx 'data/recorded.track'

# Extract a short Bengaluru road network without GPS observations.
python -m scripts.extract_osm --bbox 77.589 12.969 77.594 12.974 --output data/road_example

# Or derive the road box from the recorded GPX.
python -m scripts.extract_osm --gpx $gpx --buffer-m 150 --output data/road_for_journey

# Use a cached copy of the same query. Change the ID for a separate import.
python -m scripts.convert_trip $gpx --trip-id 00002002 --offline

# Use an existing OSMnx drive GraphML snapshot without contacting Overpass.
python -m scripts.convert_trip $gpx --trip-id 00002003 --graphml 'data/osm_cache/drive-REPLACE.graphml'
```

The extractor uses OSMnx's motor-vehicle `drive` profile. It keeps all returned connected components and adjacent edges at the boundary. It caps the requested rectangle at 5 km per side. OSMnx may query an additional margin around that rectangle before truncation. GPX bounds use a default 150 m buffer. For larger tracks, record or export a shorter contiguous excerpt. The cache keeps OSMnx's raw responses and a GraphML snapshot keyed by bounds, profile, extraction settings, and OSMnx version. Keep the snapshot to replay against the same network, since a fresh query may reflect edits to OSM. Imported metadata records the GraphML and GPX SHA-256 hashes. The same inputs, settings, and graph snapshot produce the same PathSnap files.

Use `--gps-source synthetic` only for a GPX that was explicitly simulated. Import metadata labels those observations as `synthetic_gps_on_osm`; the default is `recorded_gps_on_osm`. In both cases the road source is `openstreetmap`. The separate [fully generated catalog](../sample_data/README.md) documents its procedural GPS and road provenance. Set `--graphml` only to a trusted, unprojected OSMnx drive snapshot covering the recorded area.

For offline regression tests, install `backend/requirements-test.txt` and `requirements-ingest.txt`, then run `python -m pytest -p no:cacheprovider tests`. The ingestion tests use temporary input files and a small simulated graph to exercise the real trained model. They do not download data.

### Overpass reliability and regional extract fallback

The bounded test box was `77.589 12.969 77.594 12.974` in west, south, east, north order. In the workspace sandbox both hosts were blocked at socket open with Windows error 10013. With outbound access, the primary `overpass-api.de` status probe returned HTTP 406. OSMnx 2.1.2 received a status it could not parse and entered its 60-second fallback wait. The 55-second test deadline stopped it before the interpreter POST. The alternative `overpass.private.coffee` returned HTTP 429 to a generic client and requested an identifying user agent. The identified OSMnx request timed out in the status GET after 30 seconds, and the direct identified status probe timed out after 12 seconds. These observations separate a local sandbox restriction from remote status responses and read failures. They do not establish a global outage or a rejected road query.

OSMnx uses `overpass_url` as a base and adds `/status` and `/interpreter`. The extractor accepts a base URL and a per-request timeout, sends a PathSnap user agent, leaves slot checks enabled, and keeps separate GraphML cache keys for distinct providers. A request timeout does not bound OSMnx's slot or retry waits. Use an outer deadline for unattended runs. This command makes one bounded alternative attempt.

```powershell
python -c "import subprocess, sys; subprocess.run([sys.executable, '-m', 'scripts.extract_osm', '--bbox', '77.589', '12.969', '77.594', '12.974', '--overpass-url', 'https://overpass.private.coffee/api', '--request-timeout-s', '20', '--output', 'data/bengaluru-overpass'], check=True, timeout=75)"
```

See [OSMnx settings](https://osmnx.readthedocs.io/en/stable/internals-reference.html#module-osmnx.settings) and the [Private.coffee usage policy](https://overpass.private.coffee/). Reuse a successful snapshot rather than repeatedly querying the service. The OpenStreetMap editing API is reserved for editing. [OSMF API usage policy](https://operations.osmfoundation.org/policies/api/)

The fallback used the [OpenStreetMap France Karnataka extract](https://download.openstreetmap.fr/extracts/asia/india/). The download returned HTTP 200 and transferred 129,601,477 bytes in 17.337 seconds. The snapshot reported a modification time of 27 November 2026 at 00:48:22 UTC and SHA-256 `ad166a6c7b24e863f4c6b230bb6e000563567ed047056ae07f1221752ace8f55`. The regional file is the offline source. Only the small Bengaluru box is built into a routing graph. OSM data is under ODbL 1.0. [OpenStreetMap copyright](https://www.openstreetmap.org/copyright)

If the local regional file is absent, download it once with a size and time limit. Reuse the saved file for later work. This optional parser uses OSMnx 2.2 in a separate environment and leaves the original ingestion dependency set intact. [OSMnx PBF reference](https://osmnx.readthedocs.io/en/latest/user-reference.html#osmnx.graph.graph_from_pbf)

```powershell
New-Item -ItemType Directory -Force data/osm_reliability | Out-Null
curl.exe --fail --location --connect-timeout 8 --max-time 120 --max-filesize 188743680 --user-agent "PathSnap (https://github.com/shriya5752/PathSnap)" --output data/osm_reliability/karnataka.download "https://download.openstreetmap.fr/extracts/asia/india/karnataka-latest.osm.pbf"
if ($LASTEXITCODE -ne 0) { throw 'OSM extract download failed' }
Move-Item -LiteralPath data/osm_reliability/karnataka.download -Destination data/osm_reliability/karnataka.osm.pbf
Get-FileHash data/osm_reliability/karnataka.osm.pbf -Algorithm SHA256
```

```powershell
python -m venv data/osm-pbf-env
$pbfPython = 'data/osm-pbf-env/Scripts/python.exe'
& $pbfPython -m pip install -r requirements-ingest-pbf.txt
& $pbfPython -m scripts.extract_osm_pbf data/osm_reliability/karnataka.osm.pbf --bbox 77.589 12.969 77.594 12.974 --output data/osm_reliability/bengaluru-central
```

Use a new output directory when reproducing the export. The clip retains highway ways with at least one node in the box and includes all nodes referenced by those ways. OSMnx applies the drive profile and truncates the directed graph to the box plus adjacent boundary nodes. A road that crosses the box with no node inside can be missed. The output includes a clipped PBF, WGS84 GraphML, and matching PathSnap road files. The existing `--graphml` option in the trip converter accepts the saved snapshot for a future GPX import.

The saved Bengaluru graph at `data/osm_reliability/bengaluru-central/drive.graphml` has 57 nodes and 58 directed edges. All 58 edge records carry the one-way flag, with zero reverse edges sharing the same OSM way ID. The graph has two weakly connected components of 45 and 12 nodes, and every strongly connected component is a singleton. The unsimplified graph retains the vertices of 11 curved chains. Both PathSnap road files passed the existing reader, and the export preserved the directed edge counts and component sizes. Local clipping took 839.669 seconds, and graph building and export took 2.031 seconds. The graph is a small road extract with limited directed reachability. Validation covered road data and file conversion.

## GPX requirements

- GPX 1.0 or 1.1 with exactly one `trk`, at least two `trkpt` observations, and an ISO timestamp with a time zone for every point. Waypoints and planned routes are outside this format.
- Target one point per second when recording. Regular intervals of one to five seconds give the decoder consecutive observations within its ten-second limit.
- Timestamps stay in file order and are converted to elapsed seconds from the first observation. Duplicate timestamps, time reversals, missing timestamps, malformed XML, empty segments and out-of-range coordinates cause an error. Repeated coordinates at different times can represent a stopped vehicle and are retained.
- Gaps over ten seconds are preserved and counted. Use `--max-gap-s` to reject intervals above a chosen limit. If an explicit GPX segment boundary has an interval of ten seconds or less, export the segments separately to prevent the decoder from joining them. The importer does not resample GPS.

## Compatibility audit

| Existing behavior | Implication for imported trips |
|---|---|
| `preprocessing/load_data.py` expects whitespace-delimited WGS84 longitude, latitude and elapsed seconds in `.track`. `.nodes` uses longitude then latitude. `.arcs` uses zero-based ordered node indices. | GPX attributes and OSMnx coordinates are written in that order. The API flips geographic pairs to latitude, longitude when serializing. |
| `preprocessing/create_features.py` projects coordinates into local metres using the mean observation latitude. | Keep a local WGS84 extract. An already projected graph, dateline crossing, or large geographic extent is unsuitable. |
| The classifier sees straight oriented arcs and the original eight features. | OSMnx keeps OSM shape vertices by disabling simplification. If a supplied GraphML edge includes a curve, split it into consecutive chords through its shape vertices. Arc length and heading then follow those chords. Short OSM chords and dense road networks can differ from the classifier's training distribution. |
| `backend/routing.py` uses an adjacency list, bounded shortest paths, and integer arc IDs. | Keep original travel direction, one-way edges, and parallel multiedges. Sort original node IDs and edge keys before export. Intermediate vertices on curved supplied edges stay edge-local to avoid joining unrelated crossings. Turn restrictions, lanes, and time-dependent access rules are outside the existing decoder. |
| Candidates use an approximate midpoint and endpoint index before selecting up to ten by distance. | Dense parallel roads, grade-separated geometry, GPS drift, or a road cut off by the download boundary can crowd out the correct candidate. Increase the buffer within the region limit when a trip hugs the edge. |
| Movement heading comes from successive fixes. Movement under one metre makes heading invalid. The decoder accepts gaps up to ten seconds and uses a 55 m/s transition bound plus distance slack. | GPS jitter during stops and large position jumps can distort heading or speed. Gaps over ten seconds split the route. Continuity excludes those gaps. Reference-free continuity does not measure correctness. |
| The model uses `distance_m`, `heading_diff_deg`, `speed_mps`, `segment_length_m`, `time_gap_s`, `projection_fraction`, `heading_valid`, and `time_valid`. | Conversion preserves units and feature order. The original model and decoder run without changes. A successful response alone does not establish model quality on Bengaluru recordings. |

## Attribution and data handling

Credit **© OpenStreetMap contributors** and link to the [OpenStreetMap copyright and license page](https://www.openstreetmap.org/copyright) wherever OSM-derived road data is displayed or distributed. OSM data is available under the ODbL 1.0. Review the [OSMF attribution guidelines](https://osmfoundation.org/wiki/Licence/Attribution_Guidelines) and the ODbL's derivative database share-alike terms before publishing the imported network. The source GPX has its own ownership and permissions. Keep precise coordinates, cached data, provenance, and imported trip files local unless you have reviewed the applicable permissions.
