# Service de l'assistant (pipeline_glpi.py). Les modèles tournent sur des serveurs externes :
# image légère, sans GPU.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt requirements-test.txt ./
# requirements-test : pour `python -m banc_test smoke` (vérifier les serveurs de modèles).
RUN pip install -r requirements.txt -r requirements-test.txt

# Code du service seulement (voir .dockerignore) ; banc_test sert à `smoke`.
COPY *.py meilleur_pipeline.env ./
COPY banc_test ./banc_test

RUN useradd --create-home --uid 1000 assistant && mkdir -p /data && chown assistant /data
USER assistant
VOLUME ["/data"]

CMD ["python", "pipeline_glpi.py", "run", "--live"]
