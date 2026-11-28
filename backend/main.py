"""FastAPI endpoints for synthetic and real PathSnap trips."""

import logging
import os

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
    }


def create_app(store=None, scorer=None, evaluate_reference=False, extra_origins=(), *, require_trained=False):
    if require_trained:
        if store is None or not isinstance(scorer, ModelScorer):
            raise ValueError("Trained serving requires a trip catalog and model scorer.")
        store.validate(evaluate_reference)
    app = FastAPI(title="PathSnap", description="Map matching and route reconstruction")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", *extra_origins],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    scorer = scorer if scorer is not None else GeometryScorer()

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

    def real_response(directory):
        prediction = predict_trip(directory, scorer)
        metrics = evaluate_prediction(prediction, directory if evaluate_reference else None)
        return PredictionResponse(**prediction.response(metrics))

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
    mode = os.environ.get("PATHSNAP_MODE", "auto")
    root = os.environ.get("PATHSNAP_TRIP_ROOT")
    model = os.environ.get("PATHSNAP_MODEL")
    if mode not in {"auto", "trained"}:
        raise ValueError("PATHSNAP_MODE must be 'auto' or 'trained'.")
    require_trained = mode == "trained"
    if require_trained and not (root and model):
        raise ValueError("PATHSNAP_MODE=trained requires PATHSNAP_TRIP_ROOT and PATHSNAP_MODEL.")
    try:
        scorer = ModelScorer(model, validate=require_trained) if model else None
    except Exception as error:
        raise ValueError(f"PATHSNAP_MODEL could not be loaded or validated: {error}") from error
    origins = os.environ.get("PATHSNAP_EXTRA_ORIGINS", "").split(",")
    return create_app(
        store=TripStore(root) if root else None,
        scorer=scorer,
        evaluate_reference=os.environ.get("PATHSNAP_EVALUATE_REFERENCE") == "1",
        extra_origins=[origin.strip() for origin in origins if origin.strip()],
        require_trained=require_trained,
    )


app = configured_app()
