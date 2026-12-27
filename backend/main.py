"""FastAPI endpoints for synthetic and real PathSnap trips."""

import json
import logging
import os
import re
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, JsonValue

from .demo import ARC_ENDPOINTS, GPS_POINTS, TRIP_ID, demo_arc_ids
from .evaluation import evaluate_prediction
from .inference import TripStore, predict_trip
from .scoring import GeometryScorer, ModelScorer


logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    trip_id: str = Field(examples=[TRIP_ID])


class PredictionResponse(BaseModel):
    trip_id: str
    gps_points: list[tuple[float, float]]
    predicted_route: list[tuple[float, float]]
    predicted_route_blocks: list[list[tuple[float, float]]]
    predicted_arc_ids: list[int]
    metrics: dict[str, JsonValue] | None
    model_name: str
    inference_mode: Literal["trained", "geometry", "synthetic"]
    inference_ms: float | None = None
    road_network: list[tuple[tuple[float, float], tuple[float, float]]] | None = None


class SampleJourney(BaseModel):
    trip_id: str = Field(pattern=r"^[0-9]{8}$")
    name: str
    description: str
    provenance: str
    reference_available: bool
    observation_count: int = Field(gt=0)
    node_count: int = Field(gt=0)
    directed_arc_count: int = Field(gt=0)
    expected_characteristics: str


class SampleCatalog(BaseModel):
    trips: list[SampleJourney]


def _demo_response():
    arc_ids = demo_arc_ids()
    route = [ARC_ENDPOINTS[arc_ids[0]][0], *(ARC_ENDPOINTS[arc][1] for arc in arc_ids)]
    return {
        "trip_id": TRIP_ID,
        "gps_points": GPS_POINTS,
        "predicted_route": route,
        "predicted_route_blocks": [route],
        "predicted_arc_ids": arc_ids,
        "metrics": None,
        "model_name": "Synthetic Viterbi demo",
        "inference_mode": "synthetic",
    }


def create_app(store=None, scorer=None, evaluate_reference=False, extra_origins=(), *, require_trained=False, public=False):
    if require_trained:
        if store is None or not isinstance(scorer, ModelScorer):
            raise ValueError("Trained serving requires a trip catalog and model scorer.")
        store.validate(evaluate_reference)
    app = FastAPI(title="PathSnap", description="Map matching and route reconstruction")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(extra_origins) if public else ["http://localhost:5173", *extra_origins],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    scorer = scorer if scorer is not None else GeometryScorer()
    samples = {}
    if store is not None and (catalog_path := store.root / "catalog.json").is_file():
        catalog = SampleCatalog.model_validate(json.loads(catalog_path.read_text(encoding="utf-8")))
        samples = {item.trip_id: item for item in catalog.trips}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> dict[str, str]:
        if not require_trained:
            raise HTTPException(status_code=503, detail="Startup validation requires PATHSNAP_MODE=trained.")
        return {"status": "ready", "inference_mode": "trained", "model_name": scorer.name}

    @app.get("/trips")
    async def trips() -> list[str]:
        return store.trip_ids() if store is not None else [TRIP_ID]

    @app.get("/catalog")
    async def sample_catalog() -> SampleCatalog:
        ids = store.trip_ids() if store is not None else []
        return SampleCatalog(trips=[samples[trip_id] for trip_id in ids if trip_id in samples])

    def real_response(directory):
        started = perf_counter()
        prediction = predict_trip(directory, scorer)
        inference_ms = round((perf_counter() - started) * 1000, 2)
        metrics = evaluate_prediction(prediction, directory if evaluate_reference else None)
        trip = prediction.trip
        network = None
        if trip.trip_id in samples and len(trip.arcs) <= 2000:
            # Suppress duplicates for opposite directions in this visual layer only.
            edges = dict.fromkeys(tuple(sorted(arc)) for arc in trip.arcs.tolist())
            network = [trip.nodes[[start, end], ::-1].tolist() for start, end in edges]
        return PredictionResponse(
            **prediction.response(metrics),
            inference_mode="trained" if isinstance(scorer, ModelScorer) else "geometry",
            inference_ms=inference_ms,
            road_network=network,
        )

    @app.post("/predict")
    async def predict(request: PredictionRequest) -> PredictionResponse:
        if store is None and request.trip_id == TRIP_ID:
            return PredictionResponse(**_demo_response())
        if store is not None:
            try:
                directory = store.directory(request.trip_id)
            except KeyError:
                pass
            else:
                try:
                    return await run_in_threadpool(real_response, directory)
                except (OSError, ValueError) as error:
                    logger.exception("Prediction failed for trip %s", request.trip_id)
                    raise HTTPException(status_code=500, detail="Unable to reconstruct this trip.") from error
        raise HTTPException(status_code=404, detail="Unknown trip ID.")

    return app


def configured_app():
    public = os.environ.get("PATHSNAP_PUBLIC") == "1"
    origins = [item.strip() for item in os.environ.get("PATHSNAP_EXTRA_ORIGINS", "").split(",") if item.strip()]
    mode = os.environ.get("PATHSNAP_MODE", "auto")
    root = os.environ.get("PATHSNAP_TRIP_ROOT")
    model = os.environ.get("PATHSNAP_MODEL")
    if public:
        if mode != "trained" or root != "sample_data" or model != "artifacts/person2/hgb_full_train.joblib":
            raise ValueError("Public serving requires the bundled trained model and sample_data.")
        if not origins or any(not re.fullmatch(r"https://[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", origin) for origin in origins):
            raise ValueError("Set PATHSNAP_EXTRA_ORIGINS to exact HTTPS origins without trailing slashes.")
        if set(TripStore(root).trip_ids()) != {"00001001", "00001002", "00001003"}:
            raise ValueError("Public serving requires exactly the three sample journeys.")
    if mode not in {"auto", "trained"}:
        raise ValueError("PATHSNAP_MODE must be 'auto' or 'trained'.")
    require_trained = mode == "trained"
    if require_trained and not (root and model):
        raise ValueError("PATHSNAP_MODE=trained requires PATHSNAP_TRIP_ROOT and PATHSNAP_MODEL.")
    try:
        scorer = ModelScorer(model, validate=require_trained) if model else None
    except Exception as error:
        raise ValueError(f"PATHSNAP_MODEL could not be loaded or validated: {error}") from error
    return create_app(
        store=TripStore(root) if root else None,
        scorer=scorer,
        evaluate_reference=os.environ.get("PATHSNAP_EVALUATE_REFERENCE") == "1",
        extra_origins=origins,
        public=public,
        require_trained=require_trained,
    )


app = configured_app()
