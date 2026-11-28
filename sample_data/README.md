# Public sample journeys

These artificial GPS tracks and directed road graphs were generated independently of the academic dataset. They contain no recorded journeys or third-party map geometry and are intended for redistribution with PathSnap. Map coordinates place the examples near Bengaluru. The generated streets may differ from the basemap.

The existing trained HistGradientBoosting classifier scores candidates when the samples are served with the model configured. HMM/Viterbi reconstructs a route on demand. The generator creates inputs and one authored reference from a planned path. It performs no inference and stores no predictions.

| Trip ID | Name | Observations | Nodes | Directed arcs | Reference |
|---|---|---:|---:|---:|---|
| `00001001` | Urban Turns | 27 | 30 | 98 | Yes |
| `00001002` | Parallel Roads | 15 | 12 | 32 | No |
| `00001003` | Signal Gap | 15 | 15 | 44 | No |

Urban Turns follows a connected grid through several right-angle turns. Parallel Roads has corridors 16 metres apart and enough GPS noise for both to be plausible candidates. Signal Gap has one 23-second interval, which forces a decoding break. The API returns every block in `predicted_route_blocks`, and its arc IDs and metrics span all blocks. The existing frontend displays the longest block via the legacy `predicted_route` field. The gap is excluded from the continuity denominator, so continuity can be 100% even when the response contains multiple blocks.

## Regenerate

Run from the repository root. The generator uses the Python standard library and a fixed seed of `20261128`. It lays out the road networks in local metres, samples each traversed arc three times, and adds bounded independent GPS noise on both axes. Normal observations are spaced three seconds apart.

```powershell
python scripts/generate_sample_trips.py
```

To generate into a separate destination, pass `--output` with the destination directory. The script writes the trip files and `catalog.json`, which records sample metadata separately from the inference inputs.

## File formats

Each trip lives inside a directory named for its eight-digit ID. Files share that ID as the basename and contain whitespace-delimited values without a header.

| Suffix | Columns |
|---|---|
| `.track` | Longitude, latitude, and time in seconds |
| `.nodes` | Longitude and latitude. Node IDs are zero-based row indices |
| `.arcs` | Start node ID and end node ID, directed in row order. Arc IDs are zero-based row indices |
| `.route` | One reference arc ID per row in travel order. Used only after inference when reference evaluation is enabled |

Use the samples to demonstrate the data flow, optional metrics, and behavior under ambiguity or signal loss. Urban Turns accuracy measures agreement on usable reference-aligned observations for that generated journey. It cannot establish real-world performance.
