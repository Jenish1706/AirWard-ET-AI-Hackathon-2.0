"""
AirWard API: the officer screen's routes, a health check and start-up.

Run from the repository root:  uvicorn api.main:app --app-dir backend
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.officer_routes import DEFAULT_TIME, router  # noqa: E402
from core.cities import CITIES, DEFAULT_CITY  # noqa: E402
from core.config import CORS_ORIGINS  # noqa: E402
from core.officer import get_officer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("airward")


def _warm() -> None:
    """Load the default city's screen so the first visitor does not wait for it."""
    try:
        service = get_officer(DEFAULT_CITY)
        service.screen(service.clamp(DEFAULT_TIME))
        logger.info("default city loaded")
    except Exception:  # the health check and the request itself report it
        logger.exception("warm-up failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("AIRWARD_WARM", "1") == "1" and CITIES[DEFAULT_CITY].is_ready():
        # in the background, so the port opens at once
        threading.Thread(target=_warm, daemon=True).start()
    yield


app = FastAPI(title="AirWard API", version="1.0.0", lifespan=lifespan,
              docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1024)
# The deployed screen calls the API on its own address; only local development
# needs another origin.
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST", "PATCH"],
                   allow_headers=["Content-Type", "X-Write-Token", "X-Demo-Session"])
app.include_router(router)


@app.get("/api/healthz")
def healthz():
    """Which files each city needs and lacks.  Does not load any model."""
    cities = {key: {"missing": city.missing_files()} for key, city in CITIES.items()}
    ok = not any(c["missing"] for c in cities.values())
    return JSONResponse({"status": "ok" if ok else "degraded", "cities": cities}, status_code=200 if ok else 503)
