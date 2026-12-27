FROM python:3.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PATHSNAP_PUBLIC=1 PATHSNAP_MODE=trained PATHSNAP_TRIP_ROOT=sample_data \
    PATHSNAP_MODEL=artifacts/person2/hgb_full_train.joblib PATHSNAP_EVALUATE_REFERENCE=1
COPY backend/requirements.txt backend/requirements-model.txt backend/
RUN python -m pip install --no-cache-dir --only-binary=:all: -r backend/requirements-model.txt
COPY backend/*.py backend/
COPY preprocessing/*.py preprocessing/
COPY models/predict.py models/
COPY artifacts/person2/hgb_full_train.joblib artifacts/person2/
COPY sample_data/ sample_data/
USER 10001:10001
EXPOSE 10000
CMD ["sh", "-c", "exec python -m uvicorn backend.main:app --host 0.0.0.0 --port \"${PORT:-10000}\" --workers 1 --limit-concurrency 8"]
