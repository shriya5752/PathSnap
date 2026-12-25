from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("defusedxml")
nx = pytest.importorskip("networkx")
pytest.importorskip("pyproj")
LineString = pytest.importorskip("shapely.geometry").LineString

from backend.inference import TripStore
from backend.main import create_app
from backend.scoring import ModelScorer
from preprocessing.load_data import load_trip
from scripts import convert_trip, extract_osm
from scripts.ingest_gpx import read_gpx, sampling_summary, track_rows


def write_gpx(path, *segments):
    body = "".join(f"<trkseg>{segment}</trkseg>" for segment in segments)
    path.write_text(
        f'<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1"><trk>{body}</trk></gpx>',
        encoding="utf-8",
    )
    return path


def point(timestamp, lon=77.59, lat=12.97):
    time = f"<time>{timestamp}</time>" if timestamp else ""
    return f'<trkpt lon="{lon}" lat="{lat}">{time}</trkpt>'


def test_gpx_preserves_file_order_coordinates_and_elapsed_seconds(tmp_path):
    first = point("2026-11-28T13:00:00+05:30")
    second = point("2026-11-28T07:30:01.250Z")  # Stationary fix.
    third = point("2026-11-28T07:30:14Z", lon=77.5902)
    path = write_gpx(tmp_path / "test.gpx", first + second, third)
    observations = read_gpx(path)
    assert list(track_rows(observations)) == [
        "77.590000000 12.970000000 0.000000\n",
        "77.590000000 12.970000000 1.250000\n",
        "77.590200000 12.970000000 14.000000\n",
    ]
    assert sampling_summary(observations)["gaps_over_decoder_threshold"] == 1
    with pytest.raises(ValueError, match="exceeds the configured maximum"):
        read_gpx(path, max_gap_s=10)


@pytest.mark.parametrize(("last", "message"), [
    (point(None), "Missing or invalid ISO timestamp"),
    (point("2026-11-28T07:30:01"), "UTC offset"),
    (point("2026-11-28T07:30:00Z"), "duplicate or out-of-order"),
    (point("2026-11-28T07:29:59Z"), "duplicate or out-of-order"),
    (point("2026-11-28T07:30:01Z", lat=91), "Coordinates"),
])
def test_invalid_gpx_observation_is_rejected(tmp_path, last, message):
    path = write_gpx(tmp_path / "test.gpx", point("2026-11-28T07:30:00Z") + last)
    with pytest.raises(ValueError, match=message):
        read_gpx(path)


def test_malformed_gpx_empty_and_short_segment_break_are_rejected(tmp_path):
    path = tmp_path / "test.gpx"
    path.write_text("<gpx", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid GPX XML"):
        read_gpx(path)
    with pytest.raises(ValueError, match="empty"):
        read_gpx(write_gpx(path, ""))
    with pytest.raises(ValueError, match="segment boundary"):
        read_gpx(write_gpx(path, point("2026-11-28T07:30:00Z"), point("2026-11-28T07:30:01Z")))


def road_graph():
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    graph.add_node(30, x=77.5904, y=12.97)
    graph.add_node(10, x=77.59, y=12.97)
    graph.add_node(20, x=77.5902, y=12.97)
    graph.add_edge(20, 30, key=0)
    graph.add_edge(10, 20, key=1)
    graph.add_edge(10, 20, key=0, geometry=LineString([
        (77.5902, 12.97), (77.5901, 12.97006), (77.59, 12.97),
    ]))
    return graph


def test_export_preserves_curvature_parallel_edges_and_one_way_connectivity():
    graph = road_graph()
    nodes, arcs = extract_osm.graph_to_rows(graph)
    assert nodes == [(77.59, 12.97), (77.5902, 12.97), (77.5904, 12.97), (77.5901, 12.97006)]
    assert arcs == [(0, 3), (3, 1), (0, 1), (1, 2)]
    reversed_insert_order = nx.MultiDiGraph(crs=graph.graph["crs"])
    reversed_insert_order.add_nodes_from(reversed(list(graph.nodes(data=True))))
    reversed_insert_order.add_edges_from(reversed(list(graph.edges(keys=True, data=True))))
    assert extract_osm.graph_to_rows(reversed_insert_order) == (nodes, arcs)
    graph.graph["crs"] = "EPSG:3857"
    with pytest.raises(ValueError, match="WGS84"):
        extract_osm.graph_to_rows(graph)


def test_graph_cache_replays_offline_and_enforces_local_bounds(tmp_path, monkeypatch):
    calls = []
    graph = road_graph()

    def fetch(bbox, **options):
        calls.append((bbox, options, ox.settings.overpass_url, ox.settings.requests_timeout))
        return graph

    def save_graphml(graph, path):
        assert graph is not None
        path.write_text("graph fixture", encoding="utf-8")

    ox = SimpleNamespace(
        __version__="test", settings=SimpleNamespace(
            use_cache=False, cache_folder=None, overpass_url=extract_osm.DEFAULT_OVERPASS_URL,
            requests_timeout=180, http_user_agent="original",
        ), graph_from_bbox=fetch,
        save_graphml=save_graphml, load_graphml=lambda path: graph if path.is_file() else None,
    )
    monkeypatch.setattr(extract_osm, "osmnx_module", lambda: ox)
    bbox = (77.589, 12.969, 77.594, 12.974)
    with pytest.raises(ValueError, match="No cached drive graph"):
        extract_osm.cached_graph(bbox, tmp_path, offline=True)
    fetched, snapshot = extract_osm.cached_graph(bbox, tmp_path)
    assert extract_osm.cached_graph(bbox, tmp_path, offline=True) == (fetched, snapshot)
    options = {"network_type": "drive", "simplify": False, "retain_all": True, "truncate_by_edge": True}
    assert calls == [(bbox, options, extract_osm.DEFAULT_OVERPASS_URL, extract_osm.DEFAULT_REQUEST_TIMEOUT_S)]
    alternative = "https://overpass.private.coffee/api"
    with pytest.raises(ValueError, match="No cached drive graph"):
        extract_osm.cached_graph(bbox, tmp_path, offline=True, overpass_url=alternative)
    _, alternative_snapshot = extract_osm.cached_graph(bbox, tmp_path, overpass_url=alternative, request_timeout_s=12)
    assert alternative_snapshot != snapshot
    assert calls[-1] == (bbox, options, alternative, 12)
    assert ox.settings.overpass_url == extract_osm.DEFAULT_OVERPASS_URL
    assert ox.settings.requests_timeout == 180
    with pytest.raises(ValueError, match="Overpass base URL"):
        extract_osm.cached_graph(bbox, tmp_path, overpass_url=alternative + "/interpreter")
    with pytest.raises(ValueError, match="at most 5000m"):
        extract_osm.cached_graph((77.4, 12.8, 77.8, 13.2), tmp_path)


def test_trip_packaging_and_trained_inference_with_simulated_inputs(tmp_path):
    ox = pytest.importorskip("osmnx")
    path = write_gpx(tmp_path / "synthetic.gpx",
        point("2026-11-28T07:30:00Z") +
        point("2026-11-28T07:30:02Z", lon=77.59011) +
        point("2026-11-28T07:30:04Z", lon=77.59033))
    snapshot = tmp_path / "test.graphml"
    ox.save_graphml(road_graph(), snapshot)
    root = tmp_path / "trips"
    trip_dir, metadata = convert_trip.convert_trip(path, root, "00002001", graphml=snapshot, gps_source="synthetic")
    regenerated, _ = convert_trip.convert_trip(
        path, tmp_path / "replay", "00002001", graphml=snapshot, gps_source="synthetic",
    )
    assert {file.name: file.read_bytes() for file in trip_dir.iterdir()} == {
        file.name: file.read_bytes() for file in regenerated.iterdir()
    }
    assert metadata["input_kind"] == "synthetic_gps_on_osm"
    assert metadata["reference_available"] is False
    store = TripStore(root)
    store.validate()
    assert store.trip_ids() == ["00002001"]
    assert load_trip(trip_dir).track.shape == (3, 3)
    artifact = Path(__file__).resolve().parents[1] / "artifacts/person2/hgb_full_train.joblib"
    with TestClient(create_app(store, ModelScorer(artifact, validate=True), require_trained=True)) as client:
        assert client.get("/ready").json()["inference_mode"] == "trained"
        assert client.get("/trips").json() == ["00002001"]
        response = client.post("/predict", json={"trip_id": "00002001"})
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["inference_mode"] == "trained"
    assert prediction["predicted_route_blocks"]
    assert prediction["metrics"]["accuracy"] is None
    with pytest.raises(FileExistsError):
        convert_trip.convert_trip(path, root, "00002001")


def test_offline_pbf_filters_roads_and_retains_boundary_nodes(tmp_path):
    ox = pytest.importorskip("osmnx")
    if not hasattr(ox.graph, "graph_from_pbf"):
        pytest.skip("Requires the optional OSMnx PBF environment")
    osmium = pytest.importorskip("osmium")
    from scripts.extract_osm_pbf import extract_pbf

    xml = tmp_path / "fixture.osm"
    xml.write_text("""<osm version="0.6">
<node id="10" lat="12.9700" lon="77.5889" version="1"/>
<node id="11" lat="12.9701" lon="77.5901" version="1"/>
<node id="12" lat="12.9700" lon="77.5902" version="1"/>
<node id="13" lat="12.9710" lon="77.5903" version="1"/>
<way id="20" version="1"><nd ref="10"/><nd ref="11"/><nd ref="12"/>
<tag k="highway" v="residential"/><tag k="oneway" v="yes"/></way>
<way id="21" version="1"><nd ref="12"/><nd ref="13"/><tag k="highway" v="footway"/></way>
</osm>
""", encoding="utf-8")
    pbf = tmp_path / "fixture.osm.pbf"
    with osmium.SimpleWriter(str(pbf)) as writer:
        osmium.apply(str(xml), writer)
    output = tmp_path / "roads"
    nodes, arcs, *_ = extract_pbf(pbf, (77.589, 12.969, 77.594, 12.974), output)
    graph = ox.load_graphml(output / "drive.graphml")
    assert (nodes, arcs) == (3, 2)
    assert set(graph.edges()) == {(10, 11), (11, 12)}
    assert (output / "roads.arcs").read_text(encoding="utf-8").splitlines() == ["0 1", "1 2"]
