ARG AIRFLOW_IMAGE=apache/airflow:3.4.0-python3.13
FROM ${AIRFLOW_IMAGE}

USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /opt/cardioagent /opt/cardio-venv /tmp/cardio-requirements && \
    chown airflow:root /opt/cardioagent /opt/cardio-venv /tmp/cardio-requirements

USER airflow
WORKDIR /opt/cardioagent

COPY --chown=airflow:root audio_engine/requirements.txt /tmp/cardio-requirements/requirements.txt
COPY --chown=airflow:root audio_engine/requirements-train.txt /tmp/cardio-requirements/requirements-train.txt
RUN python -m venv /opt/cardio-venv && \
    /opt/cardio-venv/bin/pip install --no-cache-dir \
      -r /tmp/cardio-requirements/requirements-train.txt && \
    /opt/cardio-venv/bin/pip check

COPY --chown=airflow:root audio_engine/app ./audio_engine/app
COPY --chown=airflow:root audio_engine/training ./audio_engine/training
COPY --chown=airflow:root scripts ./scripts

ENV CARDIO_REPOSITORY_ROOT=/opt/cardioagent \
    CARDIO_TRAINING_PYTHON=/opt/cardio-venv/bin/python
