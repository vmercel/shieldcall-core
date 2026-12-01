# Hosting the core sidecar

The detector runs as a small FastAPI service (`scripts/run_sidecar.py`). It needs no GPU: the serving dependencies are in `requirements-serve.txt`.

## Local

    pip install -r requirements-serve.txt
    SHIELDCALL_SIDECAR_TOKEN=change-me python scripts/run_sidecar.py
    curl http://127.0.0.1:8765/health

## Container

    docker build -t shieldcall-core .
    docker run -p 8765:8765 -e SHIELDCALL_SIDECAR_TOKEN=change-me shieldcall-core

## Render (free web service)

`render.yaml` in the repository root defines the service. In Render choose New, Blueprint, and select this repository. Render generates the bearer token; read it from the service environment. Health check: `/health`.

## Status

The service refuses to start without a bearer token, recommends actions only, and fails open if the process dies. The hosted instance is a research demo: it has not been validated on real calls and must not be used to make safety decisions.
