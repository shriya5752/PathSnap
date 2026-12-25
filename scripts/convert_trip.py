"""Package local GPX observations and an OSM drive graph for trained PathSnap."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from preprocessing.load_data import load_trip

from .extract_osm import DEFAULT_CACHE, cached_graph, gpx_bbox, graph_to_rows, osmnx_module, write_roads
from .ingest_gpx import DECODER_GAP_S, read_gpx, sampling_summary, track_rows


DEFAULT_TRIP_ROOT = Path("data/real_trips")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def convert_trip(gpx, trip_root, trip_id, *, buffer_m=150, cache_dir=DEFAULT_CACHE,
                 offline=False, graphml=None, max_gap_s=None, gps_source="recorded"):
    if not re.fullmatch(r"[0-9]{8}", trip_id):
        raise ValueError("Trip ID must be eight ASCII digits.")
    if gps_source not in {"recorded", "synthetic"}:
        raise ValueError("GPS source must be recorded or synthetic.")
    destination = trip_root / trip_id
    if destination.exists():
        raise FileExistsError(f"Trip directory already exists: {destination}")

    gpx_hash = digest(gpx)
    observations = read_gpx(gpx, max_gap_s)
    bbox = None
    if graphml is None:
        bbox = gpx_bbox(observations, buffer_m)
        graph, snapshot = cached_graph(bbox, cache_dir, offline)
    else:
        snapshot = graphml
        graph = osmnx_module().load_graphml(snapshot)
    nodes, arcs = graph_to_rows(graph)
    if digest(gpx) != gpx_hash:
        raise ValueError("The GPX file changed during conversion.")
    metadata = {
        "schema_version": 1,
        "trip_id": trip_id,
        "input_kind": f"{gps_source}_gps_on_osm",
        "gps": {"source": gps_source, "source_sha256": gpx_hash, "clock": "elapsed_seconds"},
        "roads": {
            "source": "openstreetmap",
            "profile": "drive" if bbox is not None else "provided_graphml",
            "graphml_sha256": digest(snapshot),
            "query_bbox_wsen": bbox,
            "node_count": len(nodes),
            "directed_arc_count": len(arcs),
            "attribution": "© OpenStreetMap contributors",
            "license": "ODbL 1.0",
            "license_url": "https://www.openstreetmap.org/copyright",
        },
        "reference_available": False,
        "decoder_gap_threshold_s": DECODER_GAP_S,
        "sampling": sampling_summary(observations),
    }
    trip_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pathsnap-import-", dir=trip_root) as staging:
        directory = Path(staging) / trip_id
        directory.mkdir()
        with (directory / f"{trip_id}.track").open("w", encoding="utf-8", newline="\n") as track:
            track.writelines(track_rows(observations))
        write_roads(directory, trip_id, nodes, arcs)
        load_trip(directory)
        (directory / "provenance.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
        directory.rename(destination)
    return destination, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpx", type=Path)
    parser.add_argument("--trip-id", required=True)
    parser.add_argument("--trip-root", type=Path, default=DEFAULT_TRIP_ROOT)
    parser.add_argument("--buffer-m", type=float, default=150)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--offline", action="store_true", help="Use only a previously cached graph")
    parser.add_argument("--graphml", type=Path, help="Use an existing unprojected OSMnx drive graph")
    parser.add_argument("--max-gap-s", type=float, help="Reject gaps above this many seconds")
    parser.add_argument("--gps-source", choices=["recorded", "synthetic"], default="recorded")
    args = parser.parse_args()
    try:
        destination, metadata = convert_trip(
            args.gpx, args.trip_root, args.trip_id, buffer_m=args.buffer_m, cache_dir=args.cache_dir,
            offline=args.offline, graphml=args.graphml, max_gap_s=args.max_gap_s, gps_source=args.gps_source,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Created {destination}")
    print(json.dumps(metadata["sampling"], indent=2))


if __name__ == "__main__":
    main()
