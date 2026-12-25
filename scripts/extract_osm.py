"""Extract a bounded OSM drive graph into PathSnap's directed road files."""

import argparse
from hashlib import sha256
from math import cos, isfinite, radians
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from .ingest_gpx import coordinate, read_gpx


DEFAULT_CACHE = Path("data/osm_cache")
DEFAULT_OVERPASS_URL = "https://overpass-api.de/api"
DEFAULT_REQUEST_TIMEOUT_S = 30
USER_AGENT = "PathSnap (https://github.com/shriya5752/PathSnap)"
MAX_SIDE_M = 5_000
METRES_PER_DEGREE = 111_195


def validate_bbox(bbox):
    west, south, east, north = bbox
    coordinate(west, south)
    coordinate(east, north)
    if not (west < east and south < north):
        raise ValueError("Use an ordered WGS84 box (west, south, east, north).")
    nearest_equator = 0 if south <= 0 <= north else min(abs(south), abs(north))
    width = (east - west) * METRES_PER_DEGREE * cos(radians(nearest_equator))
    if max(width, (north - south) * METRES_PER_DEGREE) > MAX_SIDE_M:
        raise ValueError(f"The extraction region must be at most {MAX_SIDE_M}m on each side.")
    return west, south, east, north


def gpx_bbox(observations, buffer_m=150):
    if not (isfinite(buffer_m) and buffer_m > 0):
        raise ValueError("Buffer must be finite and positive.")
    longitudes = [point.longitude for point in observations]
    latitudes = [point.latitude for point in observations]
    lat_margin = buffer_m / METRES_PER_DEGREE
    lon_margin = lat_margin / cos(radians(max(abs(lat) for lat in latitudes)))
    return validate_bbox((
        min(longitudes) - lon_margin, min(latitudes) - lat_margin,
        max(longitudes) + lon_margin, max(latitudes) + lat_margin,
    ))


def osmnx_module():
    try:
        import osmnx
    except ModuleNotFoundError as error:
        if error.name != "osmnx":
            raise
        raise ValueError("Install requirements-ingest.txt to extract OSM graphs.") from error
    return osmnx


def cached_graph(bbox, cache_dir, offline=False, *, overpass_url=None, request_timeout_s=DEFAULT_REQUEST_TIMEOUT_S):
    """Return a graph and the immutable GraphML snapshot used for the export."""
    bbox = validate_bbox(bbox)
    ox = osmnx_module()
    endpoint = (overpass_url or ox.settings.overpass_url).rstrip("/")
    url = urlsplit(endpoint)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
            or url.query or url.fragment or url.path.endswith(("/status", "/interpreter"))):
        raise ValueError("Provide the Overpass base URL, without /status or /interpreter.")
    if request_timeout_s <= 0:
        raise ValueError("Overpass request timeout must be positive.")
    scope = (ox.__version__, "drive", False, True, True, bbox)
    if endpoint != DEFAULT_OVERPASS_URL:
        scope = (*scope, endpoint)
    scope = repr(scope).encode("utf-8")
    graph_path = cache_dir / f"drive-{sha256(scope).hexdigest()[:20]}.graphml"
    if graph_path.is_file():
        return ox.load_graphml(graph_path), graph_path
    if offline:
        raise ValueError(f"No cached drive graph for this region: {graph_path}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "use_cache": True,
        "cache_folder": cache_dir / "overpass",
        "overpass_url": endpoint,
        "requests_timeout": request_timeout_s,
        "http_user_agent": USER_AGENT,
    }
    previous = {key: getattr(ox.settings, key) for key in settings}
    try:
        for key, value in settings.items():
            setattr(ox.settings, key, value)
        graph = ox.graph_from_bbox(
            bbox, network_type="drive", simplify=False, retain_all=True, truncate_by_edge=True,
        )
    finally:
        for key, value in previous.items():
            setattr(ox.settings, key, value)
    with NamedTemporaryFile(dir=cache_dir, suffix=".graphml", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        ox.save_graphml(graph, temporary)
        temporary.replace(graph_path)
    finally:
        temporary.unlink(missing_ok=True)
    return graph, graph_path


def geometry_chain(geometry, start, end):
    if geometry is None:
        return []
    if geometry.geom_type != "LineString" or geometry.is_empty:
        raise ValueError("Expected a nonempty LineString for a curved road edge.")
    coords = [coordinate(x, y) for x, y, *_ in geometry.coords]

    def same(first, second):
        return all(abs(a - b) <= 1e-8 for a, b in zip(first, second))

    if not (same(coords[0], start) and same(coords[-1], end)):
        if same(coords[0], end) and same(coords[-1], start):
            coords.reverse()
        else:
            raise ValueError("Road geometry endpoints do not match its graph nodes.")
    interior = []
    previous = start
    for point in coords[1:-1]:
        if point != previous:
            interior.append(point)
            previous = point
    if interior and interior[-1] == end:
        interior.pop()
    return interior


def graph_to_rows(graph):
    """Preserve every directed multiedge as an ordered chain of PathSnap arcs."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    if not graph.is_directed() or not graph.is_multigraph():
        raise ValueError("Expected an OSMnx directed multigraph.")
    try:
        crs = CRS.from_user_input(graph.graph.get("crs"))
    except CRSError as error:
        raise ValueError("Graph must declare an unprojected WGS84 CRS.") from error
    if not crs.equals(CRS.from_epsg(4326), ignore_axis_order=True):
        raise ValueError("Graph coordinates must be unprojected WGS84.")
    node_ids = sorted(graph.nodes)
    index = {node: row for row, node in enumerate(node_ids)}
    nodes = [coordinate(graph.nodes[node]["x"], graph.nodes[node]["y"]) for node in node_ids]
    arcs = []
    for start, end, key in sorted(graph.edges(keys=True)):
        first, last = index[start], index[end]
        geometry = graph.edges[start, end, key].get("geometry")
        middle = geometry_chain(geometry, nodes[first], nodes[last])
        if first == last and not middle:
            continue
        # Interior vertices are edge-local so crossings and parallel edges do not create junctions.
        chain = [first, *range(len(nodes), len(nodes) + len(middle)), last]
        nodes.extend(middle)
        arcs.extend(zip(chain, chain[1:]))
    if not arcs:
        raise ValueError("No drivable road arcs were found in this graph.")
    return nodes, arcs


def write_roads(directory, trip_id, nodes, arcs):
    (directory / f"{trip_id}.nodes").write_text(
        "".join(f"{lon:.9f} {lat:.9f}\n" for lon, lat in nodes), encoding="utf-8", newline="\n",
    )
    (directory / f"{trip_id}.arcs").write_text(
        "".join(f"{start} {end}\n" for start, end in arcs), encoding="utf-8", newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    region = parser.add_mutually_exclusive_group(required=True)
    region.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    region.add_argument("--gpx", type=Path)
    region.add_argument("--graphml", type=Path, help="Export a saved WGS84 graph without a network request")
    parser.add_argument("--buffer-m", type=float, default=150)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--overpass-url", help="Overpass base URL, for example https://overpass.private.coffee/api")
    parser.add_argument("--request-timeout-s", type=int, default=DEFAULT_REQUEST_TIMEOUT_S)
    parser.add_argument("--output", type=Path, required=True, help="New directory for road files")
    args = parser.parse_args()
    try:
        if args.graphml is not None:
            snapshot = args.graphml
            graph = osmnx_module().load_graphml(snapshot)
        else:
            bbox = args.bbox if args.bbox is not None else gpx_bbox(read_gpx(args.gpx), args.buffer_m)
            graph, snapshot = cached_graph(
                bbox, args.cache_dir, args.offline,
                overpass_url=args.overpass_url, request_timeout_s=args.request_timeout_s,
            )
        nodes, arcs = graph_to_rows(graph)
        args.output.mkdir(parents=True, exist_ok=False)
        write_roads(args.output, args.output.name, nodes, arcs)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Exported {len(nodes)} nodes and {len(arcs)} directed arcs from {snapshot}")


if __name__ == "__main__":
    main()
