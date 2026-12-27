from fastapi.testclient import TestClient
import pytest

from backend.main import configured_app
from models.predict import load_model
from scripts.generate_sample_trips import DEFAULT_ROOT, generate


MODEL = DEFAULT_ROOT.parent / "artifacts" / "person2" / "hgb_full_train.joblib"
MODEL_NAME = "HistGradientBoostingClassifier + HMM/Viterbi"


@pytest.fixture(autouse=True)
def clear_backend_environment(monkeypatch):
    for variable in (
        "PATHSNAP_MODE", "PATHSNAP_TRIP_ROOT", "PATHSNAP_MODEL", "PATHSNAP_PUBLIC",
        "PATHSNAP_EVALUATE_REFERENCE", "PATHSNAP_EXTRA_ORIGINS",
    ):
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def trained_settings(monkeypatch, tmp_path):
    generate(tmp_path)
    monkeypatch.setenv("PATHSNAP_MODE", "trained")
    monkeypatch.setenv("PATHSNAP_TRIP_ROOT", str(tmp_path))
    monkeypatch.setenv("PATHSNAP_MODEL", str(MODEL))
    monkeypatch.setenv("PATHSNAP_EVALUATE_REFERENCE", "1")
    return tmp_path


def test_public_configuration_and_cors(monkeypatch):
    monkeypatch.chdir(DEFAULT_ROOT.parent)
    monkeypatch.setenv("PATHSNAP_PUBLIC", "1")
    with pytest.raises(ValueError, match="bundled"):
        configured_app()
    monkeypatch.setenv("PATHSNAP_MODE", "trained")
    monkeypatch.setenv("PATHSNAP_TRIP_ROOT", "sample_data")
    monkeypatch.setenv("PATHSNAP_MODEL", "artifacts/person2/hgb_full_train.joblib")
    for invalid in ("", "*", "http://localhost:5173", "https://example.org/"):
        monkeypatch.setenv("PATHSNAP_EXTRA_ORIGINS", invalid)
        with pytest.raises(ValueError, match="HTTPS"):
            configured_app()
    origin = "https://pathsnap.example.org"
    monkeypatch.setenv("PATHSNAP_EXTRA_ORIGINS", origin)
    client = TestClient(configured_app())
    assert client.get("/trips").json() == ["00001001", "00001002", "00001003"]
    for site in [origin, "http://localhost:5173", "https://other.example.org"]:
        response = client.options("/predict", headers={
            "Origin": site, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        assert response.headers.get("access-control-allow-origin") == (origin if site == origin else None)


def test_trained_http_prediction_for_catalog(trained_settings):
    with TestClient(configured_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json() == {"status": "ready", "inference_mode": "trained", "model_name": MODEL_NAME}
        trips = client.get("/trips")
        assert trips.status_code == 200
        assert trips.json() == ["00001001", "00001002", "00001003"]
        catalog = client.get("/catalog").json()["trips"]
        assert [item["trip_id"] for item in catalog] == trips.json()
        assert [item["name"] for item in catalog] == ["Urban Turns", "Parallel Roads", "Signal Gap"]
        for trip_id in trips.json():
            response = client.post("/predict", json={"trip_id": trip_id})
            assert response.status_code == 200
            result = response.json()
            assert result["trip_id"] == trip_id
            assert result["model_name"] == MODEL_NAME
            assert result["inference_mode"] == "trained"
            assert result["inference_ms"] >= 0
            assert result["road_network"]
            assert result["predicted_route"] in result["predicted_route_blocks"]
            metrics = result["metrics"]
            assert len(result["predicted_route_blocks"]) == metrics["route_blocks"]
            assert sum(len(block) - 1 for block in result["predicted_route_blocks"]) == len(result["predicted_arc_ids"])
            if trip_id == "00001001":
                assert metrics["accuracy"] is not None
                assert metrics["usable_observations"] > 0
            else:
                assert metrics["accuracy"] is None
            if trip_id == "00001003":
                assert len(result["predicted_route_blocks"]) == 2
                first, second = result["predicted_route_blocks"]
                assert len(result["predicted_route"]) < len(first) + len(second) - 1


def test_bad_requests_and_cors(trained_settings, monkeypatch):
    monkeypatch.setenv("PATHSNAP_EXTRA_ORIGINS", " https://atlas.example ,")
    headers = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    with TestClient(configured_app()) as client:
        assert client.post("/predict", json={}).status_code == 422
        assert client.post("/predict", json={"trip_id": "../00001001"}).status_code == 404
        assert client.post("/predict", json={"trip_id": "99999999"}).status_code == 404
        for origin in ("https://atlas.example", "http://localhost:5173"):
            allowed = client.options("/predict", headers={**headers, "Origin": origin})
            assert allowed.status_code == 200
            assert allowed.headers["access-control-allow-origin"] == origin
        denied = client.options("/predict", headers={**headers, "Origin": "https://unlisted.example"})
        assert denied.status_code == 400
        assert "access-control-allow-origin" not in denied.headers


def test_legacy_demo_and_geometry_remain_available(monkeypatch):
    with TestClient(configured_app()) as client:
        assert client.get("/ready").status_code == 503
        assert client.get("/trips").json() == ["00000001"]
        demo = client.post("/predict", json={"trip_id": "00000001"}).json()
        assert demo["model_name"] == "Synthetic Viterbi demo"
        assert demo["inference_mode"] == "synthetic"
        assert demo["inference_ms"] is None
        assert demo["road_network"] is None
        assert demo["metrics"] is None
        assert demo["predicted_route_blocks"] == [demo["predicted_route"]]

    monkeypatch.setenv("PATHSNAP_TRIP_ROOT", str(DEFAULT_ROOT))
    with TestClient(configured_app()) as client:
        assert client.get("/ready").status_code == 503
        baseline = client.post("/predict", json={"trip_id": "00001001"}).json()
        assert baseline["model_name"] == "Geometry baseline + HMM/Viterbi"
        assert baseline["inference_mode"] == "geometry"
        assert baseline["metrics"]["accuracy"] is None


@pytest.mark.parametrize("variable", ["PATHSNAP_MODEL", "PATHSNAP_TRIP_ROOT"])
def test_trained_mode_requires_both_paths(trained_settings, monkeypatch, variable):
    monkeypatch.delenv(variable)
    with pytest.raises(ValueError, match="requires PATHSNAP_TRIP_ROOT and PATHSNAP_MODEL"):
        configured_app()


@pytest.mark.parametrize("suffix", ["track", "route"])
def test_trained_mode_rejects_malformed_catalog(trained_settings, suffix):
    path = trained_settings / "00001001" / f"00001001.{suffix}"
    path.write_text("invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid trip 00001001"):
        configured_app()


def test_trained_mode_rejects_incomplete_and_empty_catalog(trained_settings, monkeypatch):
    (trained_settings / "00001004").mkdir()
    with pytest.raises(ValueError, match="Incomplete or inaccessible trip directory: 00001004"):
        configured_app()
    empty = trained_settings / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATHSNAP_TRIP_ROOT", str(empty))
    with pytest.raises(ValueError, match="Trip catalog has no complete trips"):
        configured_app()


def test_trained_mode_rejects_invalid_model(trained_settings, monkeypatch):
    invalid = trained_settings / "invalid.joblib"
    invalid.write_bytes(b"invalid artifact")
    monkeypatch.setenv("PATHSNAP_MODEL", str(invalid))
    with pytest.raises(ValueError, match="PATHSNAP_MODEL could not be loaded or validated"):
        configured_app()


def test_trained_mode_rejects_incompatible_feature_order(trained_settings, monkeypatch):
    model = load_model(str(MODEL))
    monkeypatch.setattr(model, "feature_names_in_", model.feature_names_in_[::-1])
    with pytest.raises(ValueError, match="Model feature order or class labels do not match"):
        configured_app()


def test_reference_evaluation_can_be_disabled(trained_settings, monkeypatch):
    (trained_settings / "00001001" / "00001001.route").write_text("invalid\n", encoding="utf-8")
    monkeypatch.delenv("PATHSNAP_EVALUATE_REFERENCE")
    with TestClient(configured_app()) as client:
        response = client.post("/predict", json={"trip_id": "00001001"})
    assert response.status_code == 200
    assert response.json()["metrics"]["accuracy"] is None


def test_external_catalog_exposes_ids_without_sample_geometry(trained_settings):
    (trained_settings / "catalog.json").unlink()
    with TestClient(configured_app()) as client:
        assert client.get("/catalog").json() == {"trips": []}
        assert "00001001" in client.get("/trips").json()
        assert client.post("/predict", json={"trip_id": "00001001"}).json()["road_network"] is None


def test_invalid_trip_after_startup_returns_generic_error(trained_settings):
    with TestClient(configured_app()) as client:
        path = trained_settings / "00001001" / "00001001.track"
        path.write_text("invalid\n", encoding="utf-8")
        response = client.post("/predict", json={"trip_id": "00001001"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Unable to reconstruct this trip."}
